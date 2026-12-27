import math
import numpy as np


WAYPOINTS = np.array([
    [0.0, 0.0],
    [160.0, 0.0],
    [250.0, 10.0],
    [275.0, 55.0],
    [235.0, 95.0],
    [245.0, 150.0],
    [185.0, 195.0],
    [70.0, 185.0],
    [-20.0, 150.0],
    [-95.0, 165.0],
    [-145.0, 105.0],
    [-125.0, 30.0],
    [-60.0, 2.0],
], dtype=np.float64)


class F1Track:
    def __init__(self, half_width: float = 9.0, num_rays: int = 11, max_ray_dist: float = 120.0):
        self.half_width = half_width
        self.num_rays = num_rays
        self.max_ray_dist = max_ray_dist
        self.ray_angles = np.linspace(-math.pi / 2, math.pi / 2, num_rays)

        self.center = self._catmull_rom_closed(WAYPOINTS, samples_per_seg=24)

        # Teget (pist yonu) ve normal (sol/sag dikme) vektorleri
        diffs = np.roll(self.center, -1, axis=0) - np.roll(self.center, 1, axis=0)
        tangents = diffs / np.linalg.norm(diffs, axis=1, keepdims=True)
        normals = np.column_stack([-tangents[:, 1], tangents[:, 0]])

        self.left_border = self.center + normals * half_width
        self.right_border = self.center - normals * half_width

        # Merkez cizgisi parcalari ve toplam pist uzunlugu
        self.seg_vec = np.roll(self.center, -1, axis=0) - self.center
        self.seg_len = np.linalg.norm(self.seg_vec, axis=1)
        self.seg_len_sq = self.seg_len ** 2
        self.seg_yaw = np.arctan2(self.seg_vec[:, 1], self.seg_vec[:, 0])
        self.cum_dist = np.concatenate([[0.0], np.cumsum(self.seg_len[:-1])])
        self.total_length = float(self.seg_len.sum())

        # Lidar icin sol ve sag duvar cizgi parcalari
        self.wall_a = np.vstack([self.left_border, self.right_border])
        wall_b = np.vstack([
            np.roll(self.left_border, -1, axis=0),
            np.roll(self.right_border, -1, axis=0),
        ])
        self.wall_v = wall_b - self.wall_a

    @staticmethod
    def _catmull_rom_closed(pts: np.ndarray, samples_per_seg: int = 24) -> np.ndarray:
        n = len(pts)
        t = np.linspace(0.0, 1.0, samples_per_seg, endpoint=False)[:, None]
        segments = []
        for i in range(n):
            p0 = pts[(i - 1) % n]
            p1 = pts[i]
            p2 = pts[(i + 1) % n]
            p3 = pts[(i + 2) % n]
            seg = 0.5 * (
                2.0 * p1
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * (t ** 2)
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * (t ** 3)
            )
            segments.append(seg)
        return np.vstack(segments)

    def start_pose(self) -> tuple[float, float, float]:
        return float(self.center[0, 0]), float(self.center[0, 1]), float(self.seg_yaw[0])
    def project(self, x: float, y: float) -> tuple[float, float, float, bool]:
        p = np.array([x,y], dtype=np.float64)
        rel = p-self.center
        t = np.clip(np.sum(rel * self.seg_vec, axis=1) / self.seg_len_sq, 0.0, 1.0)
        proj = self.center + t[:, None] * self.seg_vec
        dists_sq = np.sum((p-proj)**2, axis=1)

        idx = int(np.argmin(dists_sq))
        s = float(self.cum_dist[idx] + t[idx] * self.seg_len[idx])
        lateral_dist = math.sqrt(float(dists_sq[idx]))
        track_yaw = float(self.seg_yaw[idx])
        off_track = lateral_dist > (self.half_width - 0.8)
        return s, lateral_dist, track_yaw, off_track
    def cast_rays(self, x: float, y: float, yaw: float) -> np.ndarray:
        angles = yaw + self.ray_angles
        dirs = np.column_stack([np.cos(angles), np.sin(angles)])
        oa = self.wall_a - np.array([x, y], dtype=np.float64)

        denom = (
            dirs[:, None, 0] * self.wall_v[None, :, 1]
            - dirs[:, None, 1] * self.wall_v[None, :, 0]
        )
        oa_cross_v = oa[:, 0] * self.wall_v[:, 1] - oa[:, 1] * self.wall_v[:, 0]
        oa_cross_d = (
            oa[None, :, 0] * dirs[:, None, 1]
            - oa[None, :, 1] * dirs[:, None, 0]
        )

        valid = np.abs(denom) > 1e-9
        safe_denom = np.where(valid, denom, 1.0)
        t_ray = oa_cross_v[None, :] / safe_denom
        u_seg = oa_cross_d / safe_denom

        hit = valid & (t_ray > 0.0) & (u_seg >= 0.0) & (u_seg <= 1.0)
        dists = np.where(hit, t_ray, self.max_ray_dist).min(axis=1)
        return np.minimum(dists, self.max_ray_dist).astype(np.float32)


if __name__ == "__main__":
    track = F1Track()
    x0, y0, yaw0 = track.start_pose()
    rays = track.cast_rays(x0, y0, yaw0)
    print(f"Toplam Pist Uzunlugu: {track.total_length:.1f} metre")
    print(f"Baslangic Noktasi Lidar Mesafeleri (m):\n{np.round(rays, 1)}")