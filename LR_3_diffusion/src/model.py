"""
Реализация генеративных моделей для Fashion-MNIST:
1. EvalClassifier — внешний CNN-классификатор для оценки качества генерации (CAS / Diversity).
2. ConditionalVAE (Baseline) — условный вариационный автоэнкодер.
3. ConditionalUNetDDPM — диффузионная модель с синусоидальными timestep embeddings
   и поддержкой Classifier-Free Guidance (CFG).
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class EvalClassifier(nn.Module):
    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
        )
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def train_eval_classifier(train_loader, test_loader, device: torch.device, epochs: int = 3) -> EvalClassifier:
    clf = EvalClassifier().to(device)
    opt = torch.optim.AdamW(clf.parameters(), lr=1e-3)
    for ep in range(1, epochs + 1):
        clf.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = F.cross_entropy(clf(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()

    clf.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for x, y in test_loader:
            x, y = x.to(device), y.to(device)
            correct += (clf(x).argmax(dim=-1) == y).sum().item()
            total += y.size(0)
    print(f"EvalClassifier обучен | Точность на реальном Test: {correct / total:.4f}")
    return clf


class ConditionalVAE(nn.Module):
    def __init__(self, num_classes: int = 10, latent_dim: int = 32):
        super().__init__()
        self.num_classes = num_classes
        self.latent_dim = latent_dim
        self.label_emb = nn.Embedding(num_classes, 16)

        self.enc_conv = nn.Sequential(
            nn.Conv2d(1, 32, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1),
            nn.GELU(),
            nn.Flatten(),
        )
        self.fc_mu = nn.Linear(64 * 7 * 7 + 16, latent_dim)
        self.fc_logvar = nn.Linear(64 * 7 * 7 + 16, latent_dim)

        self.dec_fc = nn.Sequential(
            nn.Linear(latent_dim + 16, 64 * 7 * 7),
            nn.GELU(),
        )
        self.dec_conv = nn.Sequential(
            nn.ConvTranspose2d(64, 32, 4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(32, 1, 4, stride=2, padding=1),
            nn.Tanh(),
        )

    def encode(self, x: torch.Tensor, y: torch.Tensor):
        h = torch.cat([self.enc_conv(x), self.label_emb(y)], dim=-1)
        return self.fc_mu(h), self.fc_logvar(h)

    def decode(self, z: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        h = torch.cat([z, self.label_emb(y)], dim=-1)
        h = self.dec_fc(h).view(-1, 64, 7, 7)
        return self.dec_conv(h)

    def forward(self, x: torch.Tensor, y: torch.Tensor):
        mu, logvar = self.encode(x, y)         # получаем параметры распределения для входного батча
        std = torch.exp(0.5 * logvar)          # вычисляем стандартное отклонение
        z = mu + std * torch.randn_like(std)   # сэмплируем случайную точку z
        recon = self.decode(z, y)              # декодируем z обратно в картинку и возвращаем её вместе с mu и logvar
        return recon, mu, logvar

    @torch.no_grad()
    def sample(self, labels: torch.Tensor, device: torch.device) -> torch.Tensor:
        self.eval()
        z = torch.randn(labels.size(0), self.latent_dim, device=device)
        return self.decode(z, labels.to(device))


def train_cvae(train_loader, device: torch.device, epochs: int = 12, lr: float = 1e-3):
    model = ConditionalVAE().to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    losses = list()

    for ep in range(1, epochs + 1):
        model.train()
        ep_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            recon, mu, logvar = model(x, y)
            recon_loss = F.mse_loss(recon, x, reduction="mean")
            kl_loss = -0.5 * torch.mean(1 + logvar - mu.pow(2) - logvar.exp())
            loss = recon_loss + 0.02 * kl_loss

            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        avg_loss = ep_loss / len(train_loader)
        losses.append(avg_loss)
        if ep % 3 == 0 or ep == 1:
            print(f"[CVAE Baseline] Эпоха {ep:02d}/{epochs} | Loss: {avg_loss:.4f}")
    return model, losses


class SinusoidalTimeEmbedding(nn.Module):
    """Кодирование шага диффузии t (timestep) синусоидами."""
    def __init__(self, dim: int):
        super().__init__()
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        half_dim = self.dim // 2
        emb_scale = math.log(10000) / (half_dim - 1)
        emb = torch.exp(torch.arange(half_dim, device=t.device, dtype=torch.float32) * -emb_scale)
        emb = t.float().unsqueeze(1) * emb.unsqueeze(0)
        return torch.cat([torch.sin(emb), torch.cos(emb)], dim=-1)


class ResBlockWithCond(nn.Module):
    """Остаточный свёрточный блок с внедрением эмбеддинга шага t и класса y."""
    def __init__(self, in_ch: int, out_ch: int, cond_dim: int):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.cond_proj = nn.Sequential(
            nn.SiLU(),
            nn.Linear(cond_dim, out_ch * 2),
        )
        self.shortcut = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(self.conv1(x)))
        scale, shift = self.cond_proj(cond).unsqueeze(-1).unsqueeze(-1).chunk(2, dim=1)
        h = h * (1.0 + scale) + shift
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.shortcut(x)


class ConditionalUNet(nn.Module):
    """Компактная U-Net архитектура для предсказания шума eps_theta(x_t, t, y)."""
    def __init__(self, num_classes: int = 10, base_ch: int = 64, cond_dim: int = 128):
        super().__init__()
        self.time_mlp = nn.Sequential(
            SinusoidalTimeEmbedding(cond_dim),
            nn.Linear(cond_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.null_class_id = num_classes
        self.class_emb = nn.Embedding(num_classes + 1, cond_dim)

        self.in_conv = nn.Conv2d(1, base_ch, 3, padding=1)
        self.down1 = ResBlockWithCond(base_ch, base_ch, cond_dim)
        self.pool1 = nn.Conv2d(base_ch, base_ch, 3, stride=2, padding=1)
        self.down2 = ResBlockWithCond(base_ch, base_ch * 2, cond_dim)
        self.pool2 = nn.Conv2d(base_ch * 2, base_ch * 2, 3, stride=2, padding=1)

        self.mid = ResBlockWithCond(base_ch * 2, base_ch * 2, cond_dim)

        self.up1 = nn.ConvTranspose2d(base_ch * 2, base_ch * 2, 4, stride=2, padding=1)
        self.dec1 = ResBlockWithCond(base_ch * 4, base_ch, cond_dim)
        self.up2 = nn.ConvTranspose2d(base_ch, base_ch, 4, stride=2, padding=1)
        self.dec2 = ResBlockWithCond(base_ch * 2, base_ch, cond_dim)

        self.out_conv = nn.Conv2d(base_ch, 1, 1)

    def forward(self, x: torch.Tensor, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        cond = self.time_mlp(t) + self.class_emb(y)

        x0 = self.in_conv(x)
        d1 = self.down1(x0, cond)
        p1 = self.pool1(d1)

        d2 = self.down2(p1, cond)
        p2 = self.pool2(d2)

        m = self.mid(p2, cond)

        u1 = self.up1(m)
        u1 = self.dec1(torch.cat([u1, d2], dim=1), cond)

        u2 = self.up2(u1)
        u2 = self.dec2(torch.cat([u2, d1], dim=1), cond)
        return self.out_conv(u2)

class DDPM(nn.Module):
    """
    Denoising Diffusion Probabilistic Model (DDPM):
    - Прямой процесс q(x_t | x_0): линейное расписание шума beta_t на T шагах (timesteps).
    - Обратный процесс p_theta(x_{t-1} | x_t, t, y): пошаговое удаление шума с CFG.
    """
    def __init__(self, eps_model: ConditionalUNet, n_steps: int = 400, beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        self.eps_model = eps_model
        self.n_steps = n_steps

        betas = torch.linspace(beta_start, beta_end, n_steps)
        alphas = 1.0 - betas
        alpha_bars = torch.cumprod(alphas, dim=0)

        self.register_buffer("betas", betas)
        self.register_buffer("alphas", alphas)
        self.register_buffer("alpha_bars", alpha_bars)
        self.register_buffer("sqrt_alpha_bars", torch.sqrt(alpha_bars))
        self.register_buffer("sqrt_one_minus_alpha_bars", torch.sqrt(1.0 - alpha_bars))

    def q_sample(self, x0: torch.Tensor, t: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """Прямой процесс диффузии: добавление шума на произвольный шаг t за один проход."""
        s_ab = self.sqrt_alpha_bars[t].view(-1, 1, 1, 1)
        s_omab = self.sqrt_one_minus_alpha_bars[t].view(-1, 1, 1, 1)
        return s_ab * x0 + s_omab * noise

    def training_loss(self, x0: torch.Tensor, y: torch.Tensor, p_uncond: float = 0.15) -> torch.Tensor:
        b = x0.size(0)
        t = torch.randint(0, self.n_steps, (b,), device=x0.device)
        noise = torch.randn_like(x0)
        xt = self.q_sample(x0, t, noise)

        drop_mask = torch.rand(b, device=x0.device) < p_uncond
        y_cond = torch.where(drop_mask, torch.full_like(y, self.eps_model.null_class_id), y)

        pred_noise = self.eps_model(xt, t, y_cond)
        return F.mse_loss(pred_noise, noise)

    @torch.no_grad()
    def sample(
        self,
        labels: torch.Tensor,
        device: torch.device,
        cfg_scale: float = 2.0,
        record_steps: list[int] | None = None,
    ):
        """Обратный процесс диффузии от чистого шума x_T до x_0."""
        self.eval()
        n = labels.size(0)
        labels = labels.to(device)
        null_labels = torch.full_like(labels, self.eps_model.null_class_id)

        x = torch.randn(n, 1, 28, 28, device=device)
        trajectory = {}

        for step in reversed(range(self.n_steps)):
            t_batch = torch.full((n,), step, device=device, dtype=torch.long)

            if cfg_scale > 0.0:
                eps_cond = self.eps_model(x, t_batch, labels)
                eps_uncond = self.eps_model(x, t_batch, null_labels)
                eps = eps_uncond + cfg_scale * (eps_cond - eps_uncond)
            else:
                eps = self.eps_model(x, t_batch, labels)

            alpha = self.alphas[step]
            alpha_bar = self.alpha_bars[step]
            beta = self.betas[step]

            z = torch.randn_like(x) if step > 0 else torch.zeros_like(x)
            x = (1.0 / torch.sqrt(alpha)) * (x - ((1.0 - alpha) / torch.sqrt(1.0 - alpha_bar)) * eps) + torch.sqrt(beta) * z

            if record_steps is not None and step in record_steps:
                trajectory[step] = x.clamp(-1.0, 1.0).cpu()

        x_final = x.clamp(-1.0, 1.0)
        if record_steps is not None:
            return x_final, trajectory
        return x_final


def train_ddpm(train_loader, device: torch.device, epochs: int = 15, n_steps: int = 400, lr: float = 2e-4):
    unet = ConditionalUNet(num_classes=10, base_ch=64, cond_dim=128)
    ddpm = DDPM(unet, n_steps=n_steps).to(device)
    opt = torch.optim.AdamW(ddpm.parameters(), lr=lr)
    losses = list()

    for ep in range(1, epochs + 1):
        ddpm.train()
        ep_loss = 0.0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            loss = ddpm.training_loss(x, y, p_uncond=0.15)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ep_loss += loss.item()
        avg_loss = ep_loss / len(train_loader)
        losses.append(avg_loss)
        if ep % 3 == 0 or ep == 1:
            print(f"[U-Net DDPM] Эпоха {ep:02d}/{epochs} | Noise MSE Loss: {avg_loss:.4f}")
    return ddpm, losses


@torch.no_grad()
def evaluate_generator(gen_fn, clf: EvalClassifier, device: torch.device, samples_per_class: int = 50) -> dict:
    """
    Генерирует samples_per_class картинок для каждого из 10 классов и оценивает:
    - Classifier Accuracy (CAS): доля картинок, верно распознанных внешним классификатором.
    - Target Confidence: средняя уверенность классификатора в целевом классе.
    - Intra-Class Diversity: среднее попарное L2-расстояние внутри класса.
    """
    clf.eval()
    all_imgs = list()
    all_labels = list()
    diversities = list()

    for c in range(10):
        labels = torch.full((samples_per_class,), c, dtype=torch.long, device=device)
        imgs = gen_fn(labels)
        all_imgs.append(imgs)
        all_labels.append(labels)

        flat = imgs.view(samples_per_class, -1)
        pdist = torch.pdist(flat, p=2).mean().item()
        diversities.append(pdist)

    X_gen = torch.cat(all_imgs, dim=0)
    y_gen = torch.cat(all_labels, dim=0)

    logits = clf(X_gen)
    probs = F.softmax(logits, dim=-1)
    preds = logits.argmax(dim=-1)

    cas = (preds == y_gen).float().mean().item()
    conf = probs[torch.arange(len(y_gen)), y_gen].mean().item()

    return {
        "Classifier Acc (CAS)": round(cas, 4),
        "Target Confidence": round(conf, 4),
        "Intra-Class Diversity": round(sum(diversities) / len(diversities), 4),
    }
