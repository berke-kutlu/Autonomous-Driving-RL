"""
PPO (Proximal Policy Optimization) Eğitim Döngüsü
==================================================
Rollout buffer + mini-batch güncelleme.
"""
import numpy as np
import torch
import torch.nn as nn
from dataclasses import dataclass


@dataclass
class PPOConfig:
    """PPO hiperparametreleri."""
    rollout_steps: int = 2048       # Her güncelleme öncesi toplanan adım sayısı
    epochs_per_update: int = 10     # Her rollout için kaç epoch güncelleme
    mini_batch_size: int = 64
    gamma: float = 0.99             # İndirim faktörü
    gae_lambda: float = 0.95        # GAE lambda
    clip_epsilon: float = 0.2       # PPO clip aralığı
    entropy_coef: float = 0.01      # Entropi bonusu katsayısı
    value_coef: float = 0.5         # Value loss katsayısı
    max_grad_norm: float = 0.5      # Gradient clipping
    lr: float = 3e-4
    total_timesteps: int = 200_000  # Toplam eğitim adımı


class RolloutBuffer:
    """Rollout verilerini toplar."""

    def __init__(self, size: int, obs_shape: tuple, act_dim: int, device: torch.device):
        self.size = size
        self.device = device
        self.obs      = np.zeros((size, *obs_shape), dtype=np.float32)
        self.actions  = np.zeros((size, act_dim),    dtype=np.float32)
        self.rewards  = np.zeros(size, dtype=np.float32)
        self.dones    = np.zeros(size, dtype=np.float32)
        self.log_probs = np.zeros(size, dtype=np.float32)
        self.values    = np.zeros(size, dtype=np.float32)
        self.advantages = np.zeros(size, dtype=np.float32)
        self.returns    = np.zeros(size, dtype=np.float32)
        self.ptr = 0

    def store(self, obs, action, reward, done, log_prob, value):
        i = self.ptr
        self.obs[i]       = obs
        self.actions[i]   = action
        self.rewards[i]   = reward
        self.dones[i]     = done
        self.log_probs[i] = log_prob
        self.values[i]    = value
        self.ptr += 1

    def compute_gae(self, last_value: float, gamma: float, lam: float):
        """Generalized Advantage Estimation hesaplar."""
        gae = 0.0
        for t in reversed(range(self.size)):
            if t == self.size - 1:
                next_value = last_value
                next_non_terminal = 1.0 - self.dones[t]
            else:
                next_value = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t]

            delta = self.rewards[t] + gamma * next_value * next_non_terminal - self.values[t]
            gae = delta + gamma * lam * next_non_terminal * gae
            self.advantages[t] = gae

        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int):
        """Mini-batch indekslerini üretir."""
        indices = np.arange(self.size)
        np.random.shuffle(indices)
        for start in range(0, self.size, batch_size):
            end = start + batch_size
            if end > self.size:
                break
            batch_idx = indices[start:end]
            yield {
                "obs":        torch.tensor(self.obs[batch_idx],       device=self.device),
                "actions":    torch.tensor(self.actions[batch_idx],   device=self.device),
                "log_probs":  torch.tensor(self.log_probs[batch_idx], device=self.device),
                "advantages": torch.tensor(self.advantages[batch_idx], device=self.device),
                "returns":    torch.tensor(self.returns[batch_idx],   device=self.device),
            }

    def reset(self):
        self.ptr = 0


def ppo_update(policy, optimizer, buffer: RolloutBuffer, cfg: PPOConfig):
    """Bir PPO güncelleme iterasyonu. Ortalama loss değerlerini döndürür."""
    total_policy_loss = 0.0
    total_value_loss  = 0.0
    total_entropy     = 0.0
    num_updates = 0

    for _ in range(cfg.epochs_per_update):
        for batch in buffer.get_batches(cfg.mini_batch_size):
            obs        = batch["obs"]
            old_actions = batch["actions"]
            old_log_p  = batch["log_probs"]
            advantages = batch["advantages"]
            returns    = batch["returns"]

            # Advantage normalizasyonu
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

            # Yeni log prob ve value hesapla
            _, new_log_p, entropy, new_values = policy.get_action_and_value(obs, old_actions)

            # Policy loss (clipped surrogate)
            ratio = (new_log_p - old_log_p).exp()
            surr1 = ratio * advantages
            surr2 = torch.clamp(ratio, 1.0 - cfg.clip_epsilon, 1.0 + cfg.clip_epsilon) * advantages
            policy_loss = -torch.min(surr1, surr2).mean()

            # Value loss
            value_loss = nn.functional.mse_loss(new_values, returns)

            # Toplam loss
            loss = policy_loss + cfg.value_coef * value_loss - cfg.entropy_coef * entropy.mean()

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), cfg.max_grad_norm)
            optimizer.step()

            total_policy_loss += policy_loss.item()
            total_value_loss  += value_loss.item()
            total_entropy     += entropy.mean().item()
            num_updates += 1

    return {
        "policy_loss": total_policy_loss / max(num_updates, 1),
        "value_loss":  total_value_loss  / max(num_updates, 1),
        "entropy":     total_entropy     / max(num_updates, 1),
    }
