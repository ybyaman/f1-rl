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
from agents.ppo_scratch import ActorCritic, compute_gae, MODEL_PATH as BASE_MODEL_PATH

TIME_ATTACK_PATH = ROOT_DIR / "models" / "time_attack_ppo.pt"


def create_warm_start_agent() -> ActorCritic:
    agent = ActorCritic(obs_dim=20, act_dim=2)
    if not BASE_MODEL_PATH.exists():
        print("Uyari: Temel model bulunamadi, sifirdan baslatiliyor.")
        return agent

    v1_state = torch.load(BASE_MODEL_PATH, map_location="cpu", weights_only=True)
    with torch.no_grad():
        for net_name in ["critic", "actor_mean"]:
            first_layer = getattr(agent, net_name)[0]
            first_layer.weight.zero_()
            first_layer.weight[:, :16].copy_(v1_state[f"{net_name}.0.weight"])
            first_layer.bias.copy_(v1_state[f"{net_name}.0.bias"])

            for idx in [2, 4]:
                getattr(agent, net_name)[idx].weight.copy_(v1_state[f"{net_name}.{idx}.weight"])
                getattr(agent, net_name)[idx].bias.copy_(v1_state[f"{net_name}.{idx}.bias"])

        agent.actor_logstd.fill_(-1.1)

    print("Agirlik Transferi tamamlandi: 16D sampiyon beyin -> 20D Time-Attack agina aktarildi!")
    return agent


def evaluate_time_attack(agent: ActorCritic) -> tuple[bool, float, float, float]:
    env = F1LapEnv(random_start=False, time_attack=True)
    obs, _ = env.reset()
    max_speed = 0.0
    max_brake = 0.0

    while True:
        action = agent.act_deterministic(obs)
        obs, _, terminated, truncated, info = env.step(action)
        max_speed = max(max_speed, info["speed_kmh"])
        max_brake = min(max_brake, float(action[1]))
        if terminated or truncated:
            return info["lap_completed"], info["lap_time"], max_speed, max_brake


def train_time_attack():
    n_envs = 8
    n_steps = 512
    batch_size = 256
    n_epochs = 10
    total_updates = 100
    base_lr = 1.5e-4
    clip_eps = 0.2

    envs = gym.vector.SyncVectorEnv(
        [lambda: F1LapEnv(random_start=True, time_attack=True) for _ in range(n_envs)]
    )
    agent = create_warm_start_agent()
    optimizer = torch.optim.Adam(agent.parameters(), lr=base_lr, eps=1e-5)

    print("Not: Pistin matematiksel merkez cizgisi fizik limiti = 29.86 sn")
    completed, lap_time, vmax, bmin = evaluate_time_attack(agent)
    print(f"[Update   0] Baslangic -> Tur: {lap_time:.2f} sn | Son Hiz: {vmax:.0f} km/s | Maks Fren: {bmin:.2f}")

    TIME_ATTACK_PATH.parent.mkdir(parents=True, exist_ok=True)
    best_lap = lap_time if completed else None
    if completed:
        torch.save(agent.state_dict(), TIME_ATTACK_PATH)

    obs_np, _ = envs.reset(seed=7)
    obs = torch.tensor(obs_np, dtype=torch.float32)
    start_time = time.perf_counter()

    for update in range(1, total_updates + 1):
        progress = (update - 1.0) / total_updates
        optimizer.param_groups[0]["lr"] = base_lr * (1.0 - 0.75 * progress)

        b_obs = torch.zeros((n_steps, n_envs, 20))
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
            advantages, returns = compute_gae(b_rew, b_val, b_done, next_val, gamma=0.995)

        f_obs = b_obs.reshape(-1, 20)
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

        if update % 20 == 0:
            completed, lap_time, vmax, bmin = evaluate_time_attack(agent)
            elapsed = time.perf_counter() - start_time
            if completed and (best_lap is None or lap_time < best_lap):
                best_lap = lap_time
                torch.save(agent.state_dict(), TIME_ATTACK_PATH)

            status = f"Tur: {lap_time:.2f} sn" if completed else "Kaza"
            print(
                f"[Update {update:3d}/{total_updates} | {elapsed:4.1f}s] "
                f"{status} | Son Hiz: {vmax:.0f} km/s | Maks Fren: {bmin:.2f}"
            )

    print(f"\nYeni Time-Attack Rekor Modeli Kaydedildi: {TIME_ATTACK_PATH} (En Iyi Tur: {best_lap:.2f} sn)")


if __name__ == "__main__":
    train_time_attack()