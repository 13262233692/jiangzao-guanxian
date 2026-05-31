import struct
import numpy as np
import h5py


AEDAT4_HEADER_MAGIC = b"#!AER-DAT4.0\r\n"


def parse_aedat4(filepath: str) -> dict:
    with open(filepath, "rb") as f:
        header_end = _skip_header(f)
        f.seek(header_end)
        with h5py.File(f, "r") as hf:
            ds = _find_dataset(hf)
            if ds is None:
                return _empty_events()

            data = ds[:]
            if data.dtype.names:
                return _structured_to_dict(data)
            return _infer_columns(data)


def stream_aedat4(filepath: str, chunk_size: int = 50000):
    with open(filepath, "rb") as f:
        header_end = _skip_header(f)
        f.seek(header_end)
        with h5py.File(f, "r") as hf:
            ds = _find_dataset(hf)
            if ds is None:
                return

            n = ds.shape[0]
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                chunk = ds[start:end]

                if chunk.dtype.names:
                    yield _structured_to_dict(chunk)
                else:
                    yield _infer_columns(chunk)

                del chunk


def _skip_header(f) -> int:
    pos = 0
    while True:
        line = f.readline()
        if not line:
            break
        stripped = line.strip()
        if stripped == b"#!End-Header" or stripped.startswith(b"End-Header"):
            return f.tell()
        if not line.startswith(b"#!"):
            return pos
        pos = f.tell()
    return pos


def _find_dataset(hf):
    for group_name in ("data", "events"):
        if group_name in hf:
            group = hf[group_name]
            if isinstance(group, h5py.Dataset):
                return group
            for name in ("events", "polarity", "extTriggerEvents"):
                if name in group:
                    return group[name]
            for key in group.keys():
                if isinstance(group[key], h5py.Dataset):
                    return group[key]

    for key in hf.keys():
        val = hf[key]
        if isinstance(val, h5py.Dataset):
            return val
        for k in val.keys():
            if isinstance(val[k], h5py.Dataset):
                return val[k]

    return None


def _structured_to_dict(data: np.ndarray) -> dict:
    fields = data.dtype.names
    if not fields:
        return _empty_events()

    result = {}
    for field in fields:
        col = data[field]
        col.setflags(write=False)
        result[field] = col

    x_col = None
    y_col = None
    for field in fields:
        if field in ("x", "X", "x_coord", "xCoord"):
            x_col = field
        elif field in ("y", "Y", "y_coord", "yCoord"):
            y_col = field

    if x_col is None or y_col is None:
        spatial = [f for f in fields if f not in ("timestamp", "t", "time", "polarity", "pol")]
        if len(spatial) >= 2:
            x_col = x_col or spatial[0]
            y_col = y_col or spatial[1]

    if x_col and x_col != "x":
        result["x"] = result.pop(x_col)
    if y_col and y_col != "y":
        result["y"] = result.pop(y_col)

    for src, dst in (("timestamp", "t"), ("time", "t"), ("polarity", "pol")):
        if src in result and dst not in result:
            result[dst] = result.pop(src)

    return result


def _infer_columns(data: np.ndarray) -> dict:
    if data.ndim == 1:
        return _empty_events()

    n_cols = data.shape[1]
    if n_cols >= 4:
        return {
            "t": np.ascontiguousarray(data[:, 0], dtype=np.int64),
            "x": np.ascontiguousarray(data[:, 1], dtype=np.int16),
            "y": np.ascontiguousarray(data[:, 2], dtype=np.int16),
            "pol": np.ascontiguousarray(data[:, 3], dtype=np.int8),
        }

    return _empty_events()


def _empty_events() -> dict:
    return {
        "t": np.array([], dtype=np.int64),
        "x": np.array([], dtype=np.int16),
        "y": np.array([], dtype=np.int16),
        "pol": np.array([], dtype=np.int8),
    }
