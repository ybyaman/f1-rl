import asyncio
import sys
from pathlib import Path
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from env.f1_env import F1LapEnv

app = FastAPI(title="F1 RL Telemetry Server")
STATIC_DIR = Path(__file__).resolve().parent / "static"

ref_env = F1LapEnv()


def load_policies() -> dict[str, object]:
    policies: dict[str, object] = {}

    sb3_file = ROOT_DIR / "models" / "sb3_ppo.zip"
    if sb3_file.exists():
        from stable_baselines3 import PPO
        sb3_model = PPO.load(str(sb3_file), device="cpu")
        policies["sb3"] = lambda obs: sb3_model.predict(obs, deterministic=True)[0]

    scratch_file = ROOT_DIR / "models" / "scratch_ppo.pt"
    if scratch_file.exists():
        import torch
        from agents.ppo_scratch import ActorCritic
        scratch_agent = ActorCritic(obs_dim=16, act_dim=2)
        scratch_agent.load_state_dict(torch.load(scratch_file, map_location="cpu", weights_only=True))
        scratch_agent.eval()
        policies["scratch"] = scratch_agent.act_deterministic

    ta_file = ROOT_DIR / "models" / "time_attack_ppo.pt"
    if ta_file.exists():
        import torch
        from agents.ppo_scratch import ActorCritic
        ta_agent = ActorCritic(obs_dim=20, act_dim=2)
        ta_agent.load_state_dict(torch.load(ta_file, map_location="cpu", weights_only=True))
        ta_agent.eval()
        policies["time_attack"] = ta_agent.act_deterministic

    q3_file = ROOT_DIR / "models" / "qualifying_ppo.pt"
    if q3_file.exists():
        import torch
        from agents.ppo_qualifying import QualifyingActorCritic
        q3_agent = QualifyingActorCritic(obs_dim=24, act_dim=2)
        q3_agent.load_state_dict(torch.load(q3_file, map_location="cpu", weights_only=True))
        q3_agent.eval()
        policies["qualifying"] = q3_agent.act_deterministic

    fly_file = ROOT_DIR / "models" / "flying_lap_ppo.pt"
    if fly_file.exists():
        import torch
        from agents.ppo_qualifying import QualifyingActorCritic
        fly_agent = QualifyingActorCritic(obs_dim=24, act_dim=2)
        fly_agent.load_state_dict(torch.load(fly_file, map_location="cpu", weights_only=True))
        fly_agent.eval()
        policies["flying_lap"] = fly_agent.act_deterministic

    return policies


def make_env_for_mode(mode: str) -> F1LapEnv:
    # Kesintisiz coklu tur (Out-Lap -> Flying Lap 2, 3, 4...)
    if mode in ("flying_lap", "qualifying", "manual"):
        return F1LapEnv(random_start=False, qualifying=True, continuous_laps=True, max_steps=100_000)
    if mode == "time_attack":
        return F1LapEnv(random_start=False, time_attack=True, continuous_laps=True, max_steps=100_000)
    return F1LapEnv(random_start=False, continuous_laps=True, max_steps=100_000)


@app.get("/")
async def index():
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/api/track")
async def get_track():
    t = ref_env.track
    return {
        "center": t.center.tolist(),
        "left_border": t.left_border.tolist(),
        "right_border": t.right_border.tolist(),
        "ray_angles": t.ray_angles.tolist(),
        "total_length": t.total_length,
        "max_ray_dist": t.max_ray_dist,
    }


@app.websocket("/ws")
async def telemetry_ws(ws: WebSocket):
    await ws.accept()
    policies = load_policies()
    if "flying_lap" in policies:
        active_mode = "flying_lap"
    elif "qualifying" in policies:
        active_mode = "qualifying"
    else:
        active_mode = "manual"

    env = make_env_for_mode(active_mode)
    obs, _ = env.reset()

    ctrl = {"mode": active_mode, "steer": 0.0, "throttle": 0.0, "reset": False}

    async def read_controls():
        try:
            while True:
                msg = await ws.receive_json()
                if "mode" in msg:
                    ctrl["mode"] = msg["mode"]
                if "steer" in msg:
                    ctrl["steer"] = float(msg["steer"])
                if "throttle" in msg:
                    ctrl["throttle"] = float(msg["throttle"])
                if msg.get("reset"):
                    ctrl["reset"] = True
        except WebSocketDisconnect:
            pass

    reader_task = asyncio.create_task(read_controls())
    episode_reward = 0.0
    best_lap_time: float | None = None
    last_lap_time: float | None = None
    best_trace: list[list[float]] = []
    current_trace: list[list[float]] = []

    try:
        while not reader_task.done():
            if ctrl["mode"] != active_mode:
                active_mode = ctrl["mode"]
                policies = load_policies()
                env = make_env_for_mode(active_mode)
                ctrl["reset"] = True

            if ctrl["reset"]:
                ctrl["reset"] = False
                obs, _ = env.reset()
                episode_reward = 0.0
                current_trace = []

            waiting_launch = (
                active_mode == "manual"
                and env.steps == 0
                and env.car.speed == 0.0
                and ctrl["throttle"] <= 0.0
            )

            reward = 0.0
            crashed = False
            lap_completed = False
            current_lap_time = 0.0
            lap_number = env.completed_laps + 1
            act_throttle = 0.0

            if not waiting_launch:
                if active_mode in policies:
                    action = policies[active_mode](obs)
                else:
                    action = np.array([ctrl["steer"], ctrl["throttle"]], dtype=np.float32)

                act_throttle = float(action[1])
                obs, reward, terminated, truncated, info = env.step(action)
                episode_reward += reward
                crashed = terminated or truncated
                lap_completed = info["lap_completed"]
                current_lap_time = info["current_lap_time"]
                lap_number = info["lap_number"]
                current_trace.append([env.car.x, env.car.y, env.car.yaw])

                if lap_completed and info["last_lap_time"] is not None:
                    last_lap_time = info["last_lap_time"]
                    if best_lap_time is None or last_lap_time < best_lap_time:
                        best_lap_time = last_lap_time
                        best_trace = list(current_trace)
                    # Kesintisiz yeni tur: araba 200 km/s ile devam ederken yeni turun Ghost izini baslat!
                    current_trace = [[env.car.x, env.car.y, env.car.yaw]]

            idx = min(len(current_trace), len(best_trace) - 1) if best_trace else -1
            ghost = best_trace[idx] if idx >= 0 else None

            await ws.send_json({
                "x": env.car.x,
                "y": env.car.y,
                "yaw": env.car.yaw,
                "speed_kmh": env.car.speed * 3.6,
                "steer": env.car.steer_angle / env.car.max_steer,
                "throttle": act_throttle,
                "slip_ratio": env.car.slip_ratio,
                "rays": env.last_rays.tolist(),
                "obs": obs.tolist(),
                "reward": reward,
                "episode_reward": episode_reward,
                "progress_pct": min(100.0, max(0.0, (env.lap_progress / env.track.total_length) * 100.0)),
                "lap_time": current_lap_time,
                "last_lap_time": last_lap_time,
                "best_lap_time": best_lap_time,
                "lap_number": lap_number,
                "done": crashed,
                "lap_completed": lap_completed,
                "waiting_launch": waiting_launch,
                "ghost": ghost,
                "mode": active_mode,
                "available_modes": ["manual"] + list(policies.keys()),
            })

            if crashed:
                await asyncio.sleep(0.7)
                obs, _ = env.reset()
                episode_reward = 0.0
                current_trace = []
            else:
                await asyncio.sleep(env.dt)

    except WebSocketDisconnect:
        pass
    finally:
        reader_task.cancel()


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
