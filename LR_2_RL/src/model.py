"""
Модели для сравнения Supervised Baseline и Reinforcement Learning (GRPO, PPO-Clip)
с инициализацией от SFT-бейзлайна для прямой оптимизации Macro-F1 на редких классах.
"""
import copy
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.distributions import Categorical
from sklearn.metrics import accuracy_score, f1_score


class LanguageIDEnv:
    """
    Среда Contextual Bandit для определения языка:
    - Состояние (state): эмбеддинг аудио из GigaAM-v4
    - Действие (action): индекс языка (0 .. num_classes - 1)
    - Награда (reward): повышенная награда за редкие классы + штраф за их пропуск
    """
    def __init__(self, X: torch.Tensor, y: torch.Tensor, reward_weights: torch.Tensor):
        self.X = X
        self.y = y
        # Усиливаем разницу между редкими и частыми классами для роста Macro-F1
        self.reward_weights = reward_weights ** 1.5
        self.n_samples = len(y)

    def sample_batch(self, batch_size: int, device: torch.device):
        idx = torch.randint(0, self.n_samples, (batch_size,))
        return self.X[idx].to(device), self.y[idx].to(device)

    def compute_reward(self, actions: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        weights = self.reward_weights.to(actions.device)[targets]
        correct = (actions == targets).float()
        return torch.where(correct > 0, weights, -0.5 * weights)


class PolicyMLP(nn.Module):
    """Нейросеть-политика pi(a|s) (общая архитектура для Supervised Baseline и RL-агентов)."""
    def __init__(self, emb_dim: int, num_classes: int, hidden_dim: int = 256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, state: torch.Tensor) -> torch.Tensor:
        return self.net(state)


class ActorCriticNet(nn.Module):
    """Actor-Critic для PPO с возможностью переноса весов из предобученной PolicyMLP."""
    def __init__(self, base_policy: PolicyMLP, emb_dim: int, hidden_dim: int = 256):
        super().__init__()
        self.actor = copy.deepcopy(base_policy)
        self.critic = nn.Sequential(
            nn.Linear(emb_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, state: torch.Tensor):
        logits = self.actor(state)
        value = self.critic(state).squeeze(-1)
        return logits, value


@torch.no_grad()
def evaluate_agent(model: nn.Module, env: LanguageIDEnv, device: torch.device) -> dict:
    """Оценка модели/агента на валидации по Accuracy, Macro-F1, Weighted-F1 и Mean Reward."""
    model.eval()
    states = env.X.to(device)
    targets = env.y.to(device)

    out = model(states)
    logits = out[0] if isinstance(out, tuple) else out
    preds = logits.argmax(dim=-1)

    rewards = env.compute_reward(preds, targets)
    y_true = targets.cpu().numpy()
    y_pred = preds.cpu().numpy()

    return {
        "Accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "Macro-F1": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "Weighted-F1": round(float(f1_score(y_true, y_pred, average="weighted", zero_division=0)), 4),
        "Mean Reward": round(float(rewards.mean().item()), 4),
    }


def train_supervised_baseline(
    train_env: LanguageIDEnv,
    val_env: LanguageIDEnv,
    num_classes: int,
    steps: int = 800,
    batch_size: int = 64,
    lr: float = 1e-3,
    device: torch.device = torch.device("cuda"),
):
    """1. Baseline: стандартное обучение с учителем (CrossEntropyLoss)."""
    emb_dim = train_env.X.shape[1]
    model = PolicyMLP(emb_dim, num_classes).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)

    history = []
    for step in range(1, steps + 1):
        model.train()
        states, targets = train_env.sample_batch(batch_size, device)
        logits = model(states)
        loss = F.cross_entropy(logits, targets)

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 50 == 0 or step == 1:
            metrics = evaluate_agent(model, val_env, device)
            metrics["step"] = step
            history.append(metrics)

    final_metrics = evaluate_agent(model, val_env, device)
    return model, final_metrics, history


def train_grpo_agent(
    base_model: PolicyMLP,
    train_env: LanguageIDEnv,
    val_env: LanguageIDEnv,
    steps: int = 500,
    batch_size: int = 64,
    group_size: int = 8,
    kl_coef: float = 0.05,
    lr: float = 3e-4,
    device: torch.device = torch.device("cuda"),
):
    """
    2. RL-агент: GRPO (Group Relative Policy Optimization) поверх SFT-бейзлайна.
    Для каждого примера сэмплируется группа из G=8 действий, преимущества считаются внутри группы,
    а KL-штраф удерживает политику от забывания частых классов.
    """
    ref_model = copy.deepcopy(base_model).to(device).eval()
    policy = copy.deepcopy(base_model).to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=lr, weight_decay=1e-4)

    history = []
    for step in range(1, steps + 1):
        policy.train()
        states, targets = train_env.sample_batch(batch_size, device)

        logits = policy(states)  # (B, C)
        with torch.no_grad():
            ref_logits = ref_model(states)

        dist = Categorical(logits=logits)
        # Сэмплируем группу из group_size действий на каждое состояние -> (G, B)
        actions = dist.sample((group_size,))
        log_probs = dist.log_prob(actions)  # (G, B)

        # Считаем награды и нормируем внутри каждой группы (GRPO advantage)
        rewards = torch.stack([train_env.compute_reward(actions[g], targets) for g in range(group_size)], dim=0)
        mean_r = rewards.mean(dim=0, keepdim=True)
        std_r = rewards.std(dim=0, keepdim=True) + 1e-8
        advantages = (rewards - mean_r) / std_r

        pg_loss = -(log_probs * advantages.detach()).mean()
        kl_loss = F.kl_div(
            F.log_softmax(logits, dim=-1),
            F.softmax(ref_logits, dim=-1),
            reduction="batchmean",
        )
        loss = pg_loss + kl_coef * kl_loss

        opt.zero_grad()
        loss.backward()
        opt.step()

        if step % 50 == 0 or step == 1:
            metrics = evaluate_agent(policy, val_env, device)
            metrics["step"] = step
            history.append(metrics)

    final_metrics = evaluate_agent(policy, val_env, device)
    return policy, final_metrics, history


def train_ppo_agent(
    base_model: PolicyMLP,
    train_env: LanguageIDEnv,
    val_env: LanguageIDEnv,
    steps: int = 500,
    batch_size: int = 128,
    ppo_epochs: int = 4,
    clip_eps: float = 0.2,
    kl_coef: float = 0.05,
    lr: float = 3e-4,
    device: torch.device = torch.device("cuda"),
):
    """3. RL-агент: PPO-Clip (Actor-Critic) с RL-дообучением поверх SFT-бейзлайна."""
    emb_dim = train_env.X.shape[1]
    ref_model = copy.deepcopy(base_model).to(device).eval()
    ac_net = ActorCriticNet(base_model, emb_dim).to(device)
    opt = torch.optim.AdamW(ac_net.parameters(), lr=lr, weight_decay=1e-4)

    history = []
    for step in range(1, steps + 1):
        ac_net.eval()
        states, targets = train_env.sample_batch(batch_size, device)
        with torch.no_grad():
            old_logits, old_values = ac_net(states)
            ref_logits = ref_model(states)
            old_dist = Categorical(logits=old_logits)
            actions = old_dist.sample()
            old_log_probs = old_dist.log_prob(actions)
            rewards = train_env.compute_reward(actions, targets)
            advantages = rewards - old_values
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        ac_net.train()
        for _ in range(ppo_epochs):
            logits, values = ac_net(states)
            dist = Categorical(logits=logits)
            log_probs = dist.log_prob(actions)

            ratio = torch.exp(log_probs - old_log_probs)
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * advantages

            actor_loss = -torch.min(surr1, surr2).mean()
            critic_loss = F.mse_loss(values, rewards)
            kl_loss = F.kl_div(
                F.log_softmax(logits, dim=-1),
                F.softmax(ref_logits, dim=-1),
                reduction="batchmean",
            )

            loss = actor_loss + 0.5 * critic_loss + kl_coef * kl_loss
            opt.zero_grad()
            loss.backward()
            opt.step()

        if step % 50 == 0 or step == 1:
            metrics = evaluate_agent(ac_net, val_env, device)
            metrics["step"] = step
            history.append(metrics)

    final_metrics = evaluate_agent(ac_net, val_env, device)
    return ac_net, final_metrics, history
