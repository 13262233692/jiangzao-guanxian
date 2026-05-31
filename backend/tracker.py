import numpy as np


class KalmanFilter2D:
    def __init__(self, dt: float = 0.01, process_noise: float = 1e-3, measurement_noise: float = 1e-2):
        self.dt = dt

        self.x = np.zeros((4, 1), dtype=np.float64)

        self.F = np.array([
            [1, 0, dt, 0],
            [0, 1, 0, dt],
            [0, 0, 1, 0],
            [0, 0, 0, 1],
        ], dtype=np.float64)

        self.H = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
        ], dtype=np.float64)

        self.P = np.eye(4, dtype=np.float64) * 10.0

        q = process_noise
        self.Q = np.array([
            [q, 0, 0, 0],
            [0, q, 0, 0],
            [0, 0, q * 10, 0],
            [0, 0, 0, q * 10],
        ], dtype=np.float64)

        self.R = np.eye(2, dtype=np.float64) * measurement_noise

    def predict(self, dt: float = None):
        if dt is not None and abs(dt - self.dt) > 1e-6:
            self.F[0, 2] = dt
            self.F[1, 3] = dt

        self.x = self.F @ self.x
        self.P = self.F @ self.P @ self.F.T + self.Q
        return self.x

    def update(self, z: np.ndarray):
        z = z.reshape(2, 1)

        y = z - self.H @ self.x
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)

        self.x = self.x + K @ y
        self.P = (np.eye(4) - K @ self.H) @ self.P

    def get_state(self) -> tuple:
        x, y, vx, vy = float(self.x[0, 0]), float(self.x[1, 0]), float(self.x[2, 0]), float(self.x[3, 0])
        return x, y, vx, vy

    def get_position(self) -> tuple:
        return float(self.x[0, 0]), float(self.x[1, 0])


class TrackedObject:
    def __init__(self, track_id: int, init_x: float, init_y: float, init_t: int,
                 sensor_width: int = 346, sensor_height: int = 260):
        self.id = track_id
        self.kf = KalmanFilter2D(dt=0.001, process_noise=1e-2, measurement_noise=5e-2)
        self.kf.x[0, 0] = init_x
        self.kf.x[1, 0] = init_y

        self.last_t = init_t
        self.created_t = init_t
        self.hits = 0
        self.misses = 0
        self.max_misses = 50
        self.confirmed = False

        self.sensor_width = sensor_width
        self.sensor_height = sensor_height

        self.min_x = init_x
        self.max_x = init_x
        self.min_y = init_y
        self.max_y = init_y
        self.bbox_margin = 15

    def predict(self, current_t: int) -> tuple:
        dt_us = current_t - self.last_t
        dt_s = max(dt_us / 1e6, 1e-6)
        self.kf.predict(dt_s)
        return self.kf.get_position()

    def update(self, measurements: np.ndarray, current_t: int) -> bool:
        if len(measurements) == 0:
            self.misses += 1
            return False

        x, y = self.kf.get_position()
        distances = np.sqrt((measurements[:, 0] - x) ** 2 + (measurements[:, 1] - y) ** 2)
        best_idx = np.argmin(distances)

        if distances[best_idx] < 30:
            self.kf.update(measurements[best_idx])
            self.hits += 1
            self.misses = 0
            self.last_t = current_t

            mx, my = measurements[best_idx]
            self.min_x = min(self.min_x, mx)
            self.max_x = max(self.max_x, mx)
            self.min_y = min(self.min_y, my)
            self.max_y = max(self.max_y, my)

            if self.hits >= 3:
                self.confirmed = True
            return True
        else:
            self.misses += 1
            return False

    def get_bbox_2d(self) -> tuple:
        cx, cy = self.kf.get_position()
        w = max(self.max_x - self.min_x, 20) + self.bbox_margin * 2
        h = max(self.max_y - self.min_y, 20) + self.bbox_margin * 2
        return cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2

    def get_bbox_3d(self, time_window_us: int = 50000) -> dict:
        x1, y1, x2, y2 = self.get_bbox_2d()
        x, y, vx, vy = self.kf.get_state()

        current_t = self.last_t
        t_start = current_t - time_window_us
        t_end = current_t

        return {
            "id": self.id,
            "x1": max(0, x1),
            "y1": max(0, y1),
            "x2": min(self.sensor_width, x2),
            "y2": min(self.sensor_height, y2),
            "t_start": t_start,
            "t_end": t_end,
            "cx": x,
            "cy": y,
            "vx": vx,
            "vy": vy,
        }

    def is_alive(self) -> bool:
        return self.misses < self.max_misses


class TrackerManager:
    def __init__(self, sensor_width: int = 346, sensor_height: int = 260,
                 time_window_us: int = 50000):
        self.tracks: dict[int, TrackedObject] = {}
        self.next_id = 0
        self.sensor_width = sensor_width
        self.sensor_height = sensor_height
        self.time_window_us = time_window_us
        self.current_t = 0

    def add_track(self, x: float, y: float) -> int:
        track_id = self.next_id
        self.next_id += 1
        self.tracks[track_id] = TrackedObject(
            track_id, x, y, self.current_t,
            self.sensor_width, self.sensor_height
        )
        return track_id

    def remove_track(self, track_id: int):
        if track_id in self.tracks:
            del self.tracks[track_id]

    def process_events(self, events: dict) -> list:
        n = len(events["t"])
        if n == 0:
            return []

        self.current_t = int(events["t"][-1])

        points = np.column_stack([
            events["x"].astype(np.float64),
            events["y"].astype(np.float64),
        ])

        for track in list(self.tracks.values()):
            track.predict(self.current_t)

        unused_mask = np.ones(len(points), dtype=bool)

        for track in list(self.tracks.values()):
            if not unused_mask.any():
                break
            available = points[unused_mask]
            if track.update(available, self.current_t):
                x, y = track.kf.get_position()
                dists = np.sqrt((points[:, 0] - x) ** 2 + (points[:, 1] - y) ** 2)
                if dists.min() < 30:
                    unused_mask[np.argmin(dists)] = False

            if not track.is_alive():
                del self.tracks[track.id]

        bboxes = []
        for track in self.tracks.values():
            if track.confirmed:
                bboxes.append(track.get_bbox_3d(self.time_window_us))

        return bboxes

    def get_all_bboxes(self) -> list:
        return [
            t.get_bbox_3d(self.time_window_us)
            for t in self.tracks.values()
            if t.confirmed
        ]

    def reset(self):
        self.tracks.clear()
        self.next_id = 0
        self.current_t = 0
