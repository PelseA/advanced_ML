"""
Модель фузирования: Cross-Attention (Q=text, K/V=image patches).
"""

import torch
import torch.nn as nn
from transformers import CLIPModel, BertModel


class FusionModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 8,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 1,
    ):
        super().__init__()

        # === Image encoder: CLIP ViT-B/32 ===
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        
        for param in self.clip.parameters():
            param.requires_grad = False                               # Замораживает все веса CLIP
        self.clip.eval()                                              # Переводит в режим инференса (Dropout off, BatchNorm использует running stats).
        #  Внутри предобученной модели два энкодера: vision_model (ViT) и text_model (Transformer). Нам нужен только визуальный: обращаемся к нему self.clip.vision_model
        self.image_dim = self.clip.vision_model.config.hidden_size    # 768

        # === Text encoder: RuBERTa-base ===
        self.bert = BertModel.from_pretrained("ai-forever/ruBert-base")
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()
        self.text_dim = self.bert.config.hidden_size  # 768

        # === Проекционные слои ===
        self.img_proj = nn.Linear(self.image_dim, d_model)
        self.text_proj = nn.Linear(self.text_dim, d_model)

        # === Cross-Attention layers ===
        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(
                embed_dim=d_model,
                num_heads=n_heads,
                batch_first=True,
            )
            for _ in range(n_layers)
        ])
        self.cross_attn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])

        # === Classification head ===
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        self.bert.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        with torch.no_grad():
            vision_out = self.clip.vision_model(pixel_values=images)
            image_patches = vision_out.last_hidden_state  # (B, 50, 768)

            bert_out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            text_tokens = bert_out.last_hidden_state      # (B, L, 768)

        img_kv = self.img_proj(image_patches)   # (B, 50, d_model)
        text_q = self.text_proj(text_tokens)     # (B, L, d_model)

        h = text_q
        for attn, norm in zip(self.cross_attn_layers, self.cross_attn_norms):
            residual = h
            h = norm(h)
            # соединяем уже готовые смысловые представления двух модальностей через механизм внимания
            attn_out, _ = attn(
                query=h,        # текстовое представление (Q)
                key=img_kv,     # визуальное представление (K)
                value=img_kv,   # визуальное представление (V)
            )
            h = residual + attn_out

        mask = attention_mask.unsqueeze(-1).float()
        #  L токенов, но часть — padding (нули). Берём среднее только по реальным токенам ->
        # Результат: один вектор 256d на объявление, в котором зашито и текстовое, и визуальное понимание.
        pooled = (h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)

        return self.head(pooled)


class ImageOnlyBaseline(nn.Module):
    """Бейзлайн: только изображение через CLIP ViT-B/32."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        for param in self.clip.parameters():
            param.requires_grad = False
        self.clip.eval()

        dim = self.clip.config.projection_dim  # 512
        self.head = nn.Sequential(
            nn.LayerNorm(dim),
            nn.Dropout(0.1),
            nn.Linear(dim, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        return self

    def forward(self, images, input_ids=None, attention_mask=None):
        with torch.no_grad():
            features = self.clip.get_image_features(images)  # (B, 512)
            features = features / features.norm(dim=-1, keepdim=True)
        return self.head(features)


class TextOnlyBaseline(nn.Module):
    """Бейзлайн: только текст через RuBERTa с mean-pooling."""

    def __init__(self, num_classes: int = 8):
        super().__init__()
        self.bert = BertModel.from_pretrained("ai-forever/ruBert-base")
        for param in self.bert.parameters():
            param.requires_grad = False
        self.bert.eval()

        self.head = nn.Sequential(
            nn.LayerNorm(768),
            nn.Dropout(0.1),
            nn.Linear(768, num_classes),
        )

    def train(self, mode: bool = True):
        super().train(mode)
        self.bert.eval()
        return self

    def forward(self, images=None, input_ids=None, attention_mask=None):
        with torch.no_grad():
            out = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        # Mean-pooling с учётом attention_mask вместо [CLS]
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (out.last_hidden_state * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return self.head(pooled)
