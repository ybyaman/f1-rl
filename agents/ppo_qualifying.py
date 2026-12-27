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
from agents.ppo_scratch import layer_init, compute_gae

QUALIFYING_MODEL_PATH = ROOT_DIR / "models" / "qualifying_ppo.pt"


class QualifyingActorCritic(nn.Module):
    """
    24D Telemetri + [256, 256] genis sinir agi + 1.4 * tanh pedal doygunluk cozumu
    (Boylece ag %-100 tam karbon fren ve %+100 tam gaza gradyan kaybi olmadan ulasir).
    """

    def __init__(self, obs_dim: int = 24, act_dim: int = 2):
        super().__init__()
        self.critic = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 1), std=1.0),
        )
        self.actor_mean = nn.Sequential(
            layer_init(nn.Linear(obs_dim, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, 256)),
            nn.Tanh(),
            layer_init(nn.Linear(256, act_dim), std=0.01),
        )
        self.actor_logstd = nn.Parameter(torch.full((1, act_dim), -0.5))

    def act_deterministic(self, obs_np: np.ndarray) -> np.ndarray:
        with torch.no_grad():
            obs_t = torch.tensor(obs_np, dtype=torch.float32).unsqueeze(0)
            scaled_mean = 1.4 * torch.tanh(self.actor_mean(obs_t))
            action = torch.clamp(scaled_mean, -1.0, 1.0)
        return action.squeeze(0).numpy()

    def get_value(self, obs: torch.Tensor) -> torch.Tensor:
        return self.critic(obs).squeeze(-1)

    def get_action_and_value(self, obs: torch.Tensor, action: torch.Tensor | None = None):
        mean = 1.4 * torch.tanh(self.actor_mean(obs))
        std = torch.exp(torch.clamp(self.actor_logstd, -3.0, 0.0)).expand_as(mean)
        dist = Normal(mean, std)

        if action is None:
            action = dist.sample()

        log_prob = dist.log_prob(action).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        value = self.critic(obs).squeeze(-1)
        return action, log_prob, entropy, value


def evaluate_qualifying(agent: QualifyingActorCritic) -> tuple[bool, float, float, float, float]:
    env = F1LapEnv(random_start=False, qualifying=True)
    obs, _ = env.reset()
    max_speed = 0.0
    max_brake = 0.0

    while True:
        action = agent.act_deterministic(obs)
        obs, _, terminated, truncated, info = env.step(action)
        max_speed = max(max_speed, info["speed_kmh"])
        max_brake = min(max_brake, float(action[1]))
        if terminated or truncated:
            return (
                info["lap_completed"],
                info["lap_time"],
                info["progress_pct"],
                max_speed,
                max_brake,
            )


def train_qualifying():
    n_envs = 12
    n_steps = 512
    batch_size = 512
    n_epochs = 8
    phase1_updates = 70   # Faz 1: Tum virajlarda yuksek hizli giris & apex kesfi
    phase2_updates = 90   # Faz 2: Start cizgisinden Q3 lazer hassasiyetinde siralama turu cilasi
    total_updates = phase1_updates + phase2_updates
    clip_eps = 0.2

    QUALIFYING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    agent = QualifyingActorCritic(obs_dim=24, act_dim=2)
    optimizer = torch.optim.Adam(agent.parameters(), lr=3e-4, eps=1e-5)

    print("=== F1 Q3 SIRALAMA TURU (QUALIFYING) 2 ASAMALI PPO EGITIMI ===")
    print("Referanslar -> Merkez Cizgisi Fizik Limiti: 29.86 sn | Eski Rekor: 27.81 sn")
    print(f"Faz 1 (Update 1..{phase1_updates}): Rastgele virajlarda agresif apex ve fren noktasi kesfi")
    print(f"Faz 2 (Update {phase1_updates + 1}..{total_updates}): Dusuk gurultu (std -> 0.05) ile bordurlere milimetrik Q3 ince ayari\n")

    envs = gym.vector.SyncVectorEnv(
        [lambda: F1LapEnv(random_start=True, qualifying=True) for _ in range(n_envs)]
    )
    obs_np, _ = envs.reset(seed=42)
    obs = torch.tensor(obs_np, dtype=torch.float32)

    best_lap: float | None = None
    start_time = time.perf_counter()

    for update in range(1, total_updates + 1):
        # Faz 2 gecisi: Start cizgisi moduna gec ve direksiyon titremesini (std) kis!
        if update == phase1_updates + 1:
            print("\n>>> FAZ 2 BASLIYOR: Q3 Siralama Turu Modu (Bordur/Apex Lazer Ince Ayari) <<<")
            if best_lap is not None and QUALIFYING_MODEL_PATH.exists():
                agent.load_state_dict(torch.load(QUALIFYING_MODEL_PATH, map_location="cpu", weights_only=True))
            envs = gym.vector.SyncVectorEnv(
                [lambda: F1LapEnv(random_start=False, qualifying=True) for _ in range(n_envs)]
            )
            obs_np, _ = envs.reset(seed=101)
            obs = torch.tensor(obs_np, dtype=torch.float32)

        if update <= phase1_updates:
            p1 = (update - 1.0) / phase1_updates
            optimizer.param_groups[0]["lr"] = 3e-4 * (1.0 - 0.55 * p1)
        else:
            p2 = (update - phase1_updates - 1.0) / phase2_updates
            optimizer.param_groups[0]["lr"] = 1.3e-4 * (1.0 - 0.75 * p2)
            # Kesif titremesini std=0.14'ten std=0.05'e indir ki bordurlere 10cm yaklasabilsin!
            max_logstd = -1.95 - 1.05 * p2
            with torch.no_grad():
                agent.actor_logstd.clamp_(min=-3.0, max=max_logstd)

        b_obs = torch.zeros((n_steps, n_envs, 24))
        b_act = torch.zeros((n_steps, n_envs, 2))
        b_logp = torch.zeros((n_steps, n_envs))
        b_rew = torch.zeros((n_steps, n_envs))
        b_done = torch.zeros((n_steps, n_envs))
        b_val = torch.zeros((n_steps, n_envs))

        for t in range(n_steps):
            b_obs[t] = obs
            with torch.no_grad():
                act, logp, _, val = agent.get_action_and_value(obs)
            b_act[t], b_logp[t], b_val[t] = act, logp, val

            next_obs_np, rew, term, trunc, _ = envs.step(act.numpy())
            b_rew[t] = torch.tensor(rew, dtype=torch.float32)
            b_done[t] = torch.tensor(term | trunc, dtype=torch.float32)
            obs = torch.tensor(next_obs_np, dtype=torch.float32)

        with torch.no_grad():
            next_val = agent.get_value(obs)
            advantages, returns = compute_gae(b_rew, b_val, b_done, next_val, gamma=0.996)

        f_obs = b_obs.reshape(-1, 24)
        f_act = b_act.reshape(-1, 2)
        f_logp = b_logp.reshape(-1)
        f_adv = advantages.reshape(-1)
        f_ret = returns.reshape(-1)

        indices = np.arange(n_steps * n_envs)
        for _ in range(n_epochs):
            np.random.shuffle(indices)
            for start in range(0, len(indices), batch_size):
                mb = indices[start : start + batch_size]
                _, new_logp, _, new_val = agent.get_action_and_value(f_obs[mb], f_act[mb])
                ratio = (new_logp - f_logp[mb]).exp()
                mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)

                pg_loss1 = -mb_adv * ratio
                pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                pg_loss = torch.max(pg_loss1, pg_loss2).mean()
                v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()
                loss = pg_loss + 0.5 * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        check_interval = 10 if update <= phase1_updates else 5
        if update % check_interval == 0:
            completed, lap_time, pct, vmax, bmin = evaluate_qualifying(agent)
            elapsed = time.perf_counter() - start_time
            is_new_record = False
            if completed and (best_lap is None or lap_time < best_lap):
                best_lap = lap_time
                is_new_record = True
                torch.save(agent.state_dict(), QUALIFYING_MODEL_PATH)

            cur_std = float(torch.exp(agent.actor_logstd).mean().item())
            tag = " ★ YENI REKOR!" if is_new_record else ""
            status = f"Tur: {lap_time:.2f} sn" if completed else f"Kaza (%{pct:.1f})"
            best_str = f"{best_lap:.2f} sn" if best_lap else "--.--"
            print(
                f"[Upd {update:3d}/{total_updates} | {elapsed:5.1f}s] {status:15s} | "
                f"En Iyi: {best_str} | Hiz: {vmax:3.0f} km/s | Fren: {bmin:5.2f} | std: {cur_std:.2f}{tag}"
            )

    print(f"\nQ3 Qualifying Egitimi Tamamlandi! En Hizli Tur: {best_lap:.2f} sn -> {QUALIFYING_MODEL_PATH}")


if __name__ == "__main__":
    train_qualifying()
