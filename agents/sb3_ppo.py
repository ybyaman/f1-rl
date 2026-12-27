import sys
from pathlib import Path
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.f1_env import F1LapEnv

MODEL_PATH = ROOT_DIR / "models" / "sb3_ppo"


def evaluate_lap(model: PPO) -> tuple[bool, float, float, float]:
    env = F1LapEnv(random_start=False)
    obs, _ = env.reset()
    total_reward = 0.0

    while True:
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        total_reward += reward
        if terminated or truncated:
            return (
                info["lap_completed"],
                info["lap_time"],
                info["progress_pct"],
                total_reward,
            )


class LapEvalCallback(BaseCallback):
    def __init__(self, check_freq: int = 50_000):
        super().__init__()
        self.check_freq = check_freq
        self.last_eval = 0

    def _on_step(self) -> bool:
        if self.num_timesteps - self.last_eval >= self.check_freq:
            self.last_eval = self.num_timesteps
            completed, lap_time, pct, rew = evaluate_lap(self.model)
            status = f"TUR BITTI ({lap_time:.2f} sn)" if completed else f"Kaza/Limit (%{pct:.1f})"
            print(f"[{self.num_timesteps:7d} adim] Test Surusu -> {status} | Odul: {rew:.1f}")
        return True


def main():
    n_envs = 8
    vec_env = DummyVecEnv([lambda: F1LapEnv(random_start=True) for _ in range(n_envs)])

    model = PPO(
        policy="MlpPolicy",
        env=vec_env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=256,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.005,
        policy_kwargs={"net_arch": [128, 128]},
        device="cpu",
        verbose=0,
    )

    print("PPO egitimi basliyor (8 paralel F1 arabasi)...")
    completed, lap_time, pct, rew = evaluate_lap(model)
    print(f"[      0 adim] Egitimsiz Ag -> Kaza/Limit (%{pct:.1f}) | Odul: {rew:.1f}")

    model.learn(total_timesteps=300_000, callback=LapEvalCallback(check_freq=50_000))

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    model.save(str(MODEL_PATH))
    print(f"\nModel kaydedildi: {MODEL_PATH}.zip")

    completed, lap_time, pct, rew = evaluate_lap(model)
    print(f"Final Test -> Tamamlandi: {completed} | Tur Suresi: {lap_time:.2f} sn | Odul: {rew:.1f}")


if __name__ == "__main__":
    main()