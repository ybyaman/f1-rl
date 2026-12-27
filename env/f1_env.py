import math
import numpy as np
import gymnasium as gym
from gymnasium import spaces

try:
    from env.car_physics import F1Car
    from env.track import F1Track
except ModuleNotFoundError:
    from car_physics import F1Car
    from track import F1Track


LOOKAHEAD_DISTS = np.array([20.0, 50.0, 85.0, 125.0], dtype=np.float64)
QUALIFYING_LOOKAHEAD = np.array([15.0, 35.0, 60.0, 90.0, 125.0, 165.0], dtype=np.float64)


class F1LapEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(
        self,
        dt: float = 0.05,
        max_steps: int = 1200,
        random_start: bool = False,
        time_attack: bool = False,
        qualifying: bool = False,
        flying_start_speed: float = 0.0,
        continuous_laps: bool = False,
    ):
        super().__init__()
        self.dt = dt
        self.max_steps = max_steps
        self.random_start = random_start
        self.time_attack = time_attack
        self.qualifying = qualifying
        self.flying_start_speed = flying_start_speed
        self.continuous_laps = continuous_laps

        self.track = F1Track()
        self.car = F1Car()

        self.action_space = spaces.Box(low=-1.0, high=1.0, shape=(2,), dtype=np.float32)

        if qualifying:
            obs_dim = 24
        elif time_attack:
            obs_dim = 20
        else:
            obs_dim = 16
        self.observation_space = spaces.Box(low=-1.0, high=1.0, shape=(obs_dim,), dtype=np.float32)

        self.prev_s = 0.0
        self.total_progress = 0.0
        self.lap_progress = 0.0
        self.lap_start_time = 0.0
        self.completed_laps = 0
        self.last_lap_time: float | None = None
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.steps = 0
        self.last_rays = np.zeros(self.track.num_rays, dtype=np.float32)

    def _project_signed(self, x: float, y: float) -> tuple[float, float, float, bool]:
        p = np.array([x, y], dtype=np.float64)
        rel = p - self.track.center
        t = np.clip(np.sum(rel * self.track.seg_vec, axis=1) / self.track.seg_len_sq, 0.0, 1.0)
        proj = self.track.center + t[:, None] * self.track.seg_vec
        diff = p - proj
        dists_sq = np.sum(diff ** 2, axis=1)

        idx = int(np.argmin(dists_sq))
        s = float(self.track.cum_dist[idx] + t[idx] * self.track.seg_len[idx])
        track_yaw = float(self.track.seg_yaw[idx])
        lateral_dist = math.sqrt(float(dists_sq[idx]))

        usable_half = self.track.half_width - 0.8
        sign = -math.sin(track_yaw) * diff[idx, 0] + math.cos(track_yaw) * diff[idx, 1]
        signed_norm = math.copysign(lateral_dist, sign) / usable_half
        off_track = lateral_dist > usable_half
        return s, signed_norm, track_yaw, off_track

    def _get_obs(self, s: float, signed_norm: float, track_yaw: float) -> np.ndarray:
        self.last_rays = self.track.cast_rays(self.car.x, self.car.y, self.car.yaw)
        norm_rays = self.last_rays / self.track.max_ray_dist

        norm_speed = min(1.0, self.car.speed / 90.0)
        norm_steer = self.car.steer_angle / self.car.max_steer
        norm_slip = self.car.slip_ratio / 2.0

        heading_err = self.car.yaw - track_yaw
        sin_err = math.sin(heading_err)
        cos_err = math.cos(heading_err)

        if self.qualifying:
            state_vec = np.array([
                norm_speed,
                norm_steer,
                norm_slip,
                sin_err,
                cos_err,
                max(-1.0, min(1.0, signed_norm)),
                self.prev_throttle,
            ], dtype=np.float32)
            targets = (s + QUALIFYING_LOOKAHEAD) % self.track.total_length
            idxs = np.searchsorted(self.track.cum_dist, targets) % len(self.track.center)
            future_yaws = self.track.seg_yaw[idxs]
            curv = ((future_yaws - self.car.yaw + math.pi) % (2.0 * math.pi) - math.pi) / math.pi
            obs = np.concatenate([norm_rays, state_vec, curv.astype(np.float32)])
            return np.clip(obs, -1.0, 1.0).astype(np.float32)

        parts = [
            norm_rays,
            np.array([norm_speed, norm_steer, norm_slip, sin_err, cos_err], dtype=np.float32),
        ]

        if self.time_attack:
            targets = (s + LOOKAHEAD_DISTS) % self.track.total_length
            idxs = np.searchsorted(self.track.cum_dist, targets) % len(self.track.center)
            future_yaws = self.track.seg_yaw[idxs]
            curv = ((future_yaws - track_yaw + math.pi) % (2.0 * math.pi) - math.pi) / math.pi
            parts.append(curv.astype(np.float32))

        obs = np.concatenate(parts)
        return np.clip(obs, -1.0, 1.0).astype(np.float32)

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed=seed)

        if self.random_start:
            idx = int(self.np_random.integers(0, len(self.track.center)))
            x0 = float(self.track.center[idx, 0])
            y0 = float(self.track.center[idx, 1])
            yaw0 = float(self.track.seg_yaw[idx])
        else:
            x0, y0, yaw0 = self.track.start_pose()

        self.car.reset(x0, y0, yaw0)
        if self.flying_start_speed > 0.0:
            self.car.speed = self.flying_start_speed
        elif self.random_start and self.qualifying:
            self.car.speed = float(self.np_random.uniform(10.0, 55.0))
        elif self.random_start and self.time_attack:
            self.car.speed = float(self.np_random.uniform(0.0, 25.0))

        s0, signed_norm, track_yaw, _ = self._project_signed(self.car.x, self.car.y)

        self.prev_s = s0
        self.total_progress = 0.0
        self.lap_progress = 0.0
        self.lap_start_time = 0.0
        self.completed_laps = 0
        self.last_lap_time = None
        self.prev_steer = 0.0
        self.prev_throttle = 0.0
        self.steps = 0

        return self._get_obs(s0, signed_norm, track_yaw), {}

    def step(self, action: np.ndarray):
        steer = float(np.clip(action[0], -1.0, 1.0))
        throttle = float(np.clip(action[1], -1.0, 1.0))

        self.car.step(steer, throttle, dt=self.dt)
        self.steps += 1

        s, signed_norm, track_yaw, off_track = self._project_signed(self.car.x, self.car.y)

        delta_s = s - self.prev_s
        half_len = 0.5 * self.track.total_length
        if delta_s < -half_len:
            delta_s += self.track.total_length
        elif delta_s > half_len:
            delta_s -= self.track.total_length

        self.prev_s = s
        self.total_progress += delta_s
        self.lap_progress += delta_s

        steer_diff = abs(steer - self.prev_steer)
        self.prev_steer = steer
        self.prev_throttle = throttle
        slip_excess = max(0.0, self.car.slip_ratio - 1.0)

        if self.qualifying:
            v_along = max(0.0, delta_s / self.dt)
            reward = (
                0.10 * delta_s
                + 0.12 * ((v_along / 50.0) ** 2)
                - 0.08
                - 0.015 * steer_diff
                - 0.04 * slip_excess
            )
        elif self.time_attack:
            reward = (
                0.12 * delta_s
                - 0.10
                - 0.02 * steer_diff
                - 0.05 * slip_excess
            )
        else:
            reward = (
                0.1 * delta_s
                - 0.02
                - 0.02 * steer_diff
                - 0.02 * slip_excess
            )

        terminated = False
        lap_completed = False
        current_lap_time = self.steps * self.dt - self.lap_start_time
        reported_lap_time = current_lap_time

        stalled = self.steps > 50 and self.car.speed < 1.5
        wrong_way = self.lap_progress < -15.0

        if off_track or stalled or wrong_way:
            reward -= 7.0 if self.qualifying else 5.0
            terminated = True
        elif self.lap_progress >= self.track.total_length:
            overshoot = self.lap_progress - self.track.total_length
            frac = 1.0 - (overshoot / delta_s) if delta_s > 1e-6 else 1.0
            crossing_time = (self.steps - 1 + max(0.0, min(1.0, frac))) * self.dt
            finished_time = crossing_time - self.lap_start_time

            self.last_lap_time = finished_time
            reported_lap_time = finished_time
            self.completed_laps += 1
            lap_completed = True

            if self.qualifying:
                reward += 15.0 + max(0.0, (35.0 - finished_time) * 2.5)
            else:
                speed_bonus = 1.5 if self.time_attack else 1.0
                reward += 10.0 + max(0.0, (40.0 - finished_time) * speed_bonus)

            if self.continuous_laps:
                self.lap_start_time = crossing_time
                self.lap_progress -= self.track.total_length
            else:
                terminated = True

        truncated = (not terminated) and (self.steps >= self.max_steps)
        obs = self._get_obs(s, signed_norm, track_yaw)
        info = {
            "speed_kmh": self.car.speed * 3.6,
            "progress_pct": min(100.0, max(0.0, (self.lap_progress / self.track.total_length) * 100.0)),
            "lap_time": reported_lap_time,
            "current_lap_time": self.steps * self.dt - self.lap_start_time,
            "last_lap_time": self.last_lap_time,
            "lap_number": self.completed_laps + 1,
            "completed_laps": self.completed_laps,
            "lap_completed": lap_completed,
            "off_track": off_track,
            "slip_ratio": self.car.slip_ratio,
        }
        return obs, float(reward), terminated, truncated, info


if __name__ == "__main__":
    from gymnasium.utils.env_checker import check_env

    check_env(F1LapEnv())
    check_env(F1LapEnv(time_attack=True))
    check_env(F1LapEnv(qualifying=True))
    check_env(F1LapEnv(qualifying=True, flying_start_speed=53.8))
    print("Tum modlar (16D, 20D, 24D Q3 ve Flying Lap) check_env testini basariyla gecti!")
