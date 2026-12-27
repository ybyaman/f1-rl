import sys
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn
from torch.distributions import Normal

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.f1_env import F1LapEnv

MODEL_PATH = ROOT_DIR / "models" / "scratch_ppo.pt"


def layer_init(layer: nn.Linear, std: float = np.sqrt(2), bias_const: float = 0.0) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, std)
    nn.init.constant_(layer.bias, bias_const)
    return layer


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int = 16, act_dim: int = 2):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, 128)),
            nn.Tanh(),
            layer_init(nn.Linear(128, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

    def act_deterministic(self, obs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)
            action = torch.tanh(self.actor_mean(obs_t))
        return action.squeeze(0).numpy()

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = torch.tanh(self.actor_mean(obs))
        std = torch.exp(torch.clamp(self.actor_logstd, -2.0, 0.0)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float = 0.99,
    gae_lambda: float = 0.95,
) -> tuple[torch.Tensor, torch.Tensor]:
    advantages = torch.zeros_like(rewards)
    last_gae = 0.0

    for t in reversed(range(len(rewards))):
        non_terminal = 1.0 - dones[t]
        delta = rewards[t] + gamma * next_value * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
        next_value = values[t]

    returns = advantages + values
    return advantages, returns

def evaluate_lap(agent: ActorCritic) -> tuple[bool, float, float, float]:
    env = F1LapEnv(random_start=False)
    obs, _ = env.reset()
    total_reward = 0.0

    while True:
        action = agent.act_deterministic(obs)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            return (
                info["lap_completed"],
                info["lap_time"],
                info["progress_pct"],
                total_reward,
            )


def train():
    n_envs = 8
    n_steps = 512
    batch_size = 256
    n_epochs = 10
    total_updates = 75  # 75 * 4096 = 307,200 adim
    clip_eps = 0.2

    envs = gym.vector.SyncVectorEnv(
        [lambda: F1LapEnv(random_start=True) for _ in range(n_envs)]
    )
    agent = ActorCritic()
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_lap: float | None = None
    start_time = time.perf_counter()

    obs_np, _ = envs.reset(seed=42)
    obs = torch.tensor(obs_np, dtype=torch.float32)

    print("Sifirdan PyTorch PPO egitimi basliyor...")

    for update in range(1, total_updates + 1):
        b_obs = torch.zeros((n_steps, n_envs, 16))
        b_act = torch.zeros((n_steps, n_envs, 2))
        b_logp = torch.zeros((n_steps, n_envs))
        b_rew = torch.zeros((n_steps, n_envs))
        b_done = torch.zeros((n_steps, n_envs))
        b_val = torch.zeros((n_steps, n_envs))

        # 1. Deneyim Toplama (Rollout)
        for t in range(n_steps):
            b_obs[t] = obs
            with torch.no_grad():
                act, logp, _, val = agent.get_action_and_value(obs)

            b_act[t] = act
            b_logp[t] = logp
            b_val[t] = val

            next_obs_np, rew, term, trunc, _ = envs.step(act.numpy())
            b_rew[t] = torch.tensor(rew, dtype=torch.float32)
            b_done[t] = torch.tensor(term | trunc, dtype=torch.float32)
            obs = torch.tensor(next_obs_np, dtype=torch.float32)

        # 2. GAE Avantaj Hesabi
        with torch.no_grad():
            next_val = agent.get_value(obs)
            advantages, returns = compute_gae(b_rew, b_val, b_done, next_val)

        # 3. PPO Sinir Agi Guncellemesi (10 Epoch Minibatch)
        f_obs = b_obs.reshape(-1, 16)
        f_act = b_act.reshape(-1, 2)
        f_logp = b_logp.reshape(-1)
        f_adv = advantages.reshape(-1)
        f_ret = returns.reshape(-1)

        indices = np.arange(n_steps * n_envs)
        for _ in range(n_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                mb = indices[start : start + batch_size]

                _, new_logp, entropy, new_val = agent.get_action_and_value(f_obs[mb], f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()

                mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss - 0.002 * entropy.mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        # Her 15 guncellemede bir siralama turu testi yap ve en hizli modeli kaydet
        if update % 15 == 0:
            completed, lap_time, pct, rew = evaluate_lap(agent)
            elapsed = time.perf_counter() - start_time
            if completed and (best_lap is None or lap_time < best_lap):
                best_lap = lap_time
                torch.save(agent.state_dict(), MODEL_PATH)

            status = f"TUR BITTI ({lap_time:.2f} sn)" if completed else f"Kaza/Limit (%{pct:.1f})"
            print(
                f"[Update {update:2d}/{total_updates} | {update * n_steps * n_envs:6d} adim | {elapsed:4.1f}s] "
                f"{status} | Odul: {rew:.1f}"
            )

    if not MODEL_PATH.exists():
        torch.save(agent.state_dict(), MODEL_PATH)

    if best_lap:
        print(f"\nEn hizli PyTorch PPO modeli kaydedildi: {MODEL_PATH} (Rekor: {best_lap:.2f} sn)")
    else:
        print(f"\nModel kaydedildi: {MODEL_PATH}")


if __name__ == "__main__":
    train()