import sys
import time
from pathlib import Path
import numpy as np
import gymnasium as gym
import torch
import torch.nn as nn

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.f1_env import F1LapEnv
from agents.ppo_scratch import compute_gae
from agents.ppo_qualifying import QualifyingActorCritic, QUALIFYING_MODEL_PATH

FLYING_MODEL_PATH = ROOT_DIR / "models" / "flying_lap_ppo.pt"


def evaluate_stint(agent: QualifyingActorCritic, num_laps: int = 3) -> tuple[list[float], float, float]:
    """
    Gercek F1 Siralama Stinti:
    Tur 1: Out-Lap (0 km/s durarak kalkis -> ~26.7 sn)
    Tur 2 ve Tur 3: Flying Hot-Lap (~194 km/s cizgi gecisi, 260+ km/s duzluk -> <24.0 sn!)
    """
    env = F1LapEnv(random_start=False, qualifying=True, continuous_laps=True, max_steps=2400)
    obs, _ = env.reset()
    lap_times: list[float] = []
    max_speed = 0.0
    max_brake = 0.0

    while len(lap_times) < num_laps:
        action = agent.act_deterministic(obs)
        obs, _, terminated, truncated, info = env.step(action)
        if info["completed_laps"] >= 1:
            max_speed = max(max_speed, info["speed_kmh"])
            max_brake = min(max_brake, float(action[1]))
        if info["lap_completed"] and info["last_lap_time"] is not None:
            lap_times.append(info["last_lap_time"])
        if terminated or truncated:
            break

    return lap_times, max_speed, max_brake


def train_flying_lap():
    if not QUALIFYING_MODEL_PATH.exists():
        raise FileNotFoundError(f"Once ppo_qualifying.py calistirilmalidir: {QUALIFYING_MODEL_PATH}")

    agent = QualifyingActorCritic(obs_dim=24, act_dim=2)
    agent.load_state_dict(torch.load(QUALIFYING_MODEL_PATH, map_location="cpu", weights_only=True))
    with torch.no_grad():
        # Cerrah hassasiyetinde Flying-Lap kesif seviyesi (std ~ 0.033)
        agent.actor_logstd.fill_(-3.4)

    print("=== F1 FLYING LAP (HAREKETLI SIRALAMA TURU) UZMANLASMA EGITIMI ===")
    print("Teorik Geometrik Flying-Lap Fizik Limiti: 26.07 sn (Trail-braking olmadan)")

    base_laps, base_vmax, base_brk = evaluate_stint(agent, num_laps=3)
    best_flying = min(base_laps[1:]) if len(base_laps) >= 2 else 999.0
    print(
        f"[Baslangic 3-Tur Stint] Out-Lap: {base_laps[0]:.2f} sn | "
        f"Flying Turlar: {[round(x, 3) for x in base_laps[1:]]} sn | "
        f"Duzluk Hizi: {base_vmax:.1f} km/s\n"
    )

    FLYING_MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(agent.state_dict(), FLYING_MODEL_PATH)

    n_envs = 8
    n_steps = 512
    batch_size = 512
    n_epochs = 6
    warmup_updates = 4   # Critic Warmup: Ilk 4 guncellemede sadece Critic yeni 24sn ufkuna isinir!
    total_updates = 30
    clip_eps = 0.10      # Ince ayar icin daraltilmis %10 PPO guvenlik bandi

    # Start/Finish cizgisini ~193.7 km/s (53.8 m/s) hizla gecerek baslayan Flying-Lap egitim ortami
    envs = gym.vector.SyncVectorEnv(
        [lambda: F1LapEnv(random_start=False, qualifying=True, flying_start_speed=53.8) for _ in range(n_envs)]
    )
    optimizer = torch.optim.Adam(agent.parameters(), lr=3.0e-5, eps=1e-5)

    obs_np, _ = envs.reset(seed=5)
    obs = torch.tensor(obs_np, dtype=torch.float32)
    start_time = time.perf_counter()

    for update in range(1, total_updates + 1):
        freeze_actor = update <= warmup_updates
        if freeze_actor:
            optimizer.param_groups[0]["lr"] = 1.5e-4
        else:
            p = (update - warmup_updates - 1.0) / max(1, total_updates - warmup_updates)
            optimizer.param_groups[0]["lr"] = 3.0e-5 * (1.0 - 0.65 * p)
            with torch.no_grad():
                agent.actor_logstd.clamp_(min=-3.9, max=-3.4 - 0.4 * p)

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
            advantages, returns = compute_gae(b_rew, b_val, b_done, next_val, gamma=0.997)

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
                v_loss = 0.5 * ((new_val - f_ret[mb]) ** 2).mean()

                if freeze_actor:
                    loss = v_loss
                else:
                    ratio = (new_logp - f_logp[mb]).exp()
                    mb_adv = (f_adv[mb] - f_adv[mb].mean()) / (f_adv[mb].std() + 1e-8)
                    pg_loss1 = -mb_adv * ratio
                    pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
                    loss = torch.max(pg_loss1, pg_loss2).mean() + 0.5 * v_loss

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(agent.parameters(), 0.5)
                optimizer.step()

        if update == warmup_updates:
            print(f"[Upd {update:2d}/{total_updates}] Critic Warmup tamamlandi, Flying-Lap fren noktasi ince ayari basliyor...")
        elif update > warmup_updates and update % 3 == 0:
            laps, vmax, bmin = evaluate_stint(agent, num_laps=3)
            elapsed = time.perf_counter() - start_time
            is_record = False
            if len(laps) >= 2:
                fastest_fly = min(laps[1:])
                if fastest_fly < best_flying:
                    best_flying = fastest_fly
                    is_record = True
                    torch.save(agent.state_dict(), FLYING_MODEL_PATH)
                fly_str = f"Fly1: {laps[1]:.3f}s" + (f", Fly2: {laps[2]:.3f}s" if len(laps) >= 3 else "")
                out_str = f"Out: {laps[0]:.2f}s"
            else:
                fly_str = "Kaza!"
                out_str = f"Tamamlanan: {len(laps)} tur"

            tag = " ★ YENI FLYING REKORU!" if is_record else ""
            print(
                f"[Upd {update:2d}/{total_updates} | {elapsed:4.1f}s] {out_str} | {fly_str} | "
                f"En Iyi: {best_flying:.3f} sn | Duzluk: {vmax:.1f} km/s | Fren: {bmin:.2f}{tag}"
            )

    print(f"\nFlying-Lap Sampiyon Modeli Kaydedildi: {FLYING_MODEL_PATH} (En Hizli Flying Lap: {best_flying:.3f} sn)")


if __name__ == "__main__":
    train_flying_lap()
