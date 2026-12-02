"""
Multi-Task Learning (MTL) модель на базе Cross-Attention Fusion.

Общий ствол (Shared Backbone): CLIP ViT-B/32 + ruBERT-base + Cross-Attention
Три головы (Task-Specific Heads):
  1. Классификация категории (8 классов)
  2. Регрессия вероятности сделки deal_probability (0..1)
  3. Регрессия нормализованной логарифмической цены log_price
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import CLIPModel, BertModel


class MTLFusionModel(nn.Module):
    def __init__(
        self,
        num_classes: int = 8,
        d_model: int = 256,
        n_heads: int = 8,
        n_layers: int = 1,
    ):
        super().__init__()

        # === Замороженные энкодеры ===
        self.clip = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
        for p in self.clip.parameters():
            p.requires_grad = False
        self.clip.eval()

        self.bert = BertModel.from_pretrained("ai-forever/ruBert-base")
        for p in self.bert.parameters():
            p.requires_grad = False
        self.bert.eval()

        # === Shared Backbone (проекции + Cross-Attention) ===
        self.img_proj = nn.Linear(self.clip.vision_model.config.hidden_size, d_model)
        self.text_proj = nn.Linear(self.bert.config.hidden_size, d_model)

        self.cross_attn_layers = nn.ModuleList([
            nn.MultiheadAttention(embed_dim=d_model, num_heads=n_heads, batch_first=True)
            for _ in range(n_layers)
        ])
        self.cross_attn_norms = nn.ModuleList([
            nn.LayerNorm(d_model) for _ in range(n_layers)
        ])
        self.shared_norm = nn.LayerNorm(d_model)

        # === Task-Specific Heads ===
        # Задача 1: Категория (8 классов)
        self.cat_head = nn.Sequential(
            nn.Dropout(0.1),
            nn.Linear(d_model, num_classes),
        )
        # Задача 2: Вероятность сделки deal_probability
        self.deal_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )
        # Задача 3: Логарифм цены log_price
        self.price_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(64, 1),
        )

        # Обучаемые log(sigma^2) для автоматической балансировки 3 лоссов (Kendall et al.)
        self.log_vars = nn.Parameter(torch.zeros(3))

    def train(self, mode: bool = True):
        super().train(mode)
        self.clip.eval()
        self.bert.eval()
        return self

    def forward(self, images, input_ids, attention_mask):
        with torch.no_grad():
            image_patches = self.clip.vision_model(pixel_values=images).last_hidden_state
            text_tokens = self.bert(input_ids=input_ids, attention_mask=attention_mask).last_hidden_state

        img_kv = self.img_proj(image_patches)
        h = self.text_proj(text_tokens)

        for attn, norm in zip(self.cross_attn_layers, self.cross_attn_norms):
            residual = h
            h = norm(h)
            attn_out, _ = attn(query=h, key=img_kv, value=img_kv)
            h = residual + attn_out

        mask = attention_mask.unsqueeze(-1).float()
        shared_repr = self.shared_norm((h * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1))

        cat_logits = self.cat_head(shared_repr)               # (B, 8)
        deal_logit = self.deal_head(shared_repr).squeeze(-1)  # (B,)
        price_pred = self.price_head(shared_repr).squeeze(-1) # (B,)

        return cat_logits, deal_logit, price_pred


def compute_mtl_loss(
    cat_logits, deal_logit, price_pred,
    labels, deal_targets, price_targets, price_mask,
    class_weights=None,
    task_weights=(1.0, 1.0, 0.5),
    use_uncertainty_weighting: bool = False,
    log_vars: torch.Tensor = None,
):
    """
    Вычисляет общий MTL loss и возвращает словарь лоссов по каждой задаче.
    """
    # 1. Классификация категории
    loss_cat = F.cross_entropy(cat_logits, labels, weight=class_weights)

    # 2. Регрессия deal_probability (BCEWithLogitsLoss отлично подходит для таргетов в)
    loss_deal = F.binary_cross_entropy_with_logits(deal_logit, deal_targets)

    # 3. Регрессия цены (только по объектам, где цена указана: price_mask == 1)
    raw_price_loss = F.smooth_l1_loss(price_pred, price_targets, reduction="none")
    loss_price = (raw_price_loss * price_mask).sum() / price_mask.sum().clamp(min=1.0)

    if use_uncertainty_weighting and log_vars is not None:
        # Автоматическая балансировка задач (Kendall et al., CVPR 2018)
        p0 = torch.exp(-log_vars[0])
        p1 = torch.exp(-log_vars[1])
        p2 = torch.exp(-log_vars[2])
        total_loss = (
            p0 * loss_cat + 0.5 * log_vars[0]
            + p1 * loss_deal + 0.5 * log_vars[1]
            + p2 * loss_price + 0.5 * log_vars[2]
        )
    else:
        w1, w2, w3 = task_weights
        total_loss = w1 * loss_cat + w2 * loss_deal + w3 * loss_price

    return total_loss, {
        "total": total_loss.item(),
        "cat": loss_cat.item(),
        "deal": loss_deal.item(),
        "price": loss_price.item(),
    }
