import numpy as np


class BackgroundActivityFilter:
    def __init__(
        self,
        delta_t: int = 50000,
        sx: int = 1,
        sy: int = 1,
        min_neighbors: int = 1,
        clean_interval: int = 100000,
        sensor_width: int = 1280,
        sensor_height: int = 720,
    ):
        self.delta_t = delta_t
        self.sx = sx
        self.sy = sy
        self.min_neighbors = min_neighbors
        self.clean_interval = clean_interval
        self._event_count = 0

        self._capacity = sensor_width * sensor_height
        self._timestamps = np.zeros(self._capacity, dtype=np.int64)

    def _idx(self, x: int, y: int) -> int:
        return int(y) * 1280 + int(x)

    def reset(self):
        self._timestamps.fill(0)
        self._event_count = 0

    def filter_chunk(self, events: dict) -> dict:
        t = events["t"]
        x = events["x"]
        y = events["y"]
        pol = events["pol"]
        n = len(t)
        if n == 0:
            return events

        mask = np.zeros(n, dtype=bool)

        for i in range(n):
            ti, xi, yi = int(t[i]), int(x[i]), int(y[i])

            if self._check_neighbors(xi, yi, ti):
                mask[i] = True

            idx = self._idx(xi, yi)
            if 0 <= idx < self._capacity:
                self._timestamps[idx] = ti

            self._event_count += 1

        self._cleanup_if_needed()

        return {
            "t": t[mask],
            "x": x[mask],
            "y": y[mask],
            "pol": pol[mask],
        }

    def _check_neighbors(self, x: int, y: int, t: int) -> bool:
        count = 0
        for dx in range(-self.sx, self.sx + 1):
            for dy in range(-self.sy, self.sy + 1):
                if dx == 0 and dy == 0:
                    continue
                nx, ny = x + dx, y + dy
                if nx < 0 or ny < 0:
                    continue
                idx = self._idx(nx, ny)
                if idx >= self._capacity:
                    continue
                ts = self._timestamps[idx]
                if ts > 0 and (t - ts) <= self.delta_t:
                    count += 1
                    if count >= self.min_neighbors:
                        return True
        return False

    def _cleanup_if_needed(self):
        if self._event_count >= self.clean_interval:
            self._event_count = 0


class RefractoryPeriodFilter:
    def __init__(
        self,
        refractory_us: int = 1000,
        sensor_width: int = 1280,
        sensor_height: int = 720,
    ):
        self.refractory_us = refractory_us
        self._capacity = sensor_width * sensor_height
        self._last_t = np.zeros(self._capacity, dtype=np.int64)

    def _idx(self, x: int, y: int) -> int:
        return int(y) * 1280 + int(x)

    def reset(self):
        self._last_t.fill(0)

    def filter_chunk(self, events: dict) -> dict:
        t = events["t"]
        x = events["x"]
        y = events["y"]
        pol = events["pol"]
        n = len(t)
        if n == 0:
            return events

        mask = np.zeros(n, dtype=bool)
        for i in range(n):
            ti, xi, yi = int(t[i]), int(x[i]), int(y[i])
            idx = self._idx(xi, yi)
            if idx < 0 or idx >= self._capacity:
                continue
            last = self._last_t[idx]
            if last == 0 or (ti - last) >= self.refractory_us:
                mask[i] = True
            self._last_t[idx] = ti

        return {
            "t": t[mask],
            "x": x[mask],
            "y": y[mask],
            "pol": pol[mask],
        }


class CombinedFilter:
    def __init__(
        self,
        delta_t: int = 50000,
        sx: int = 1,
        sy: int = 1,
        min_neighbors: int = 1,
        refractory_us: int = 1000,
        sensor_width: int = 1280,
        sensor_height: int = 720,
    ):
        self.ba_filter = BackgroundActivityFilter(
            delta_t, sx, sy, min_neighbors,
            sensor_width=sensor_width,
            sensor_height=sensor_height,
        )
        self.ref_filter = RefractoryPeriodFilter(
            refractory_us,
            sensor_width=sensor_width,
            sensor_height=sensor_height,
        )

    def reset(self):
        self.ba_filter.reset()
        self.ref_filter.reset()

    def filter_chunk(self, events: dict) -> dict:
        events = self.ba_filter.filter_chunk(events)
        events = self.ref_filter.filter_chunk(events)
        return events
