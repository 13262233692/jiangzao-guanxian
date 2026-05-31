import asyncio
import json
import argparse
import gc
import time
import numpy as np
from aedat4_parser import stream_aedat4
from noise_filter import CombinedFilter
from tracker import TrackerManager

CLIENTS = set()
STATE = {
    "playing": False,
    "file": None,
    "filter": None,
    "stream_task": None,
    "tracker": None,
    "bbox_interval": 2,
}

MAX_QUEUE_SIZE = 32
SEND_TIMEOUT = 0.5
YIELD_INTERVAL = 4

_sensor_width = 346
_sensor_height = 260


def set_sensor_size(w: int, h: int):
    global _sensor_width, _sensor_height
    _sensor_width = w
    _sensor_height = h


async def register(ws):
    CLIENTS.add(ws)
    try:
        await asyncio.wait_for(
            ws.send(json.dumps({
                "type": "status",
                "playing": STATE["playing"],
                "file": STATE["file"],
            })),
            timeout=SEND_TIMEOUT,
        )
        await ws.wait_closed()
    except Exception:
        pass
    finally:
        CLIENTS.discard(ws)


def _encode_binary(events: dict) -> bytes:
    n = len(events["t"])
    if n == 0:
        return b""

    header = b"\x00EVT1"
    count = n.to_bytes(4, "little")

    t_arr = np.asarray(events["t"], dtype=np.int64)
    x_arr = np.asarray(events["x"], dtype=np.int16)
    y_arr = np.asarray(events["y"], dtype=np.int16)
    pol_arr = np.asarray(events["pol"], dtype=np.int8)

    return header + count + t_arr.tobytes() + x_arr.tobytes() + y_arr.tobytes() + pol_arr.tobytes()


async def broadcast_binary(binary: bytes):
    if not binary:
        return
    dead = set()
    for ws in CLIENTS:
        try:
            await asyncio.wait_for(ws.send(binary), timeout=SEND_TIMEOUT)
        except Exception:
            dead.add(ws)
    if dead:
        CLIENTS.difference_update(dead)


async def broadcast_json(message: dict):
    payload = json.dumps(message)
    dead = set()
    for ws in CLIENTS:
        try:
            await asyncio.wait_for(ws.send(payload), timeout=SEND_TIMEOUT)
        except Exception:
            dead.add(ws)
    if dead:
        CLIENTS.difference_update(dead)


async def broadcast_bboxes():
    if STATE["tracker"] is None:
        return
    bboxes = STATE["tracker"].get_all_bboxes()
    await broadcast_json({
        "type": "bboxes",
        "bboxes": bboxes,
    })


async def _stream_producer(filepath: str, queue: asyncio.Queue, filt: CombinedFilter,
                           tracker: TrackerManager):
    loop = asyncio.get_event_loop()
    chunk_idx = 0
    bbox_countdown = 0

    try:
        for chunk in stream_aedat4(filepath, chunk_size=25000):
            if not STATE["playing"]:
                break

            filtered = filt.filter_chunk(chunk)
            n = len(filtered["t"])

            if n > 0:
                tracker.process_events(filtered)

                bbox_countdown -= 1
                if bbox_countdown <= 0:
                    bbox_countdown = STATE["bbox_interval"]
                    bboxes = tracker.get_all_bboxes()
                    if bboxes:
                        await broadcast_json({
                            "type": "bboxes",
                            "bboxes": bboxes,
                        })

                binary = await loop.run_in_executor(None, _encode_binary, filtered)
                if binary:
                    try:
                        await asyncio.wait_for(
                            queue.put((binary, int(filtered["t"][0]), int(filtered["t"][-1]))),
                            timeout=0.05,
                        )
                    except asyncio.TimeoutError:
                        pass

            chunk_idx += 1
            if chunk_idx % YIELD_INTERVAL == 0:
                await asyncio.sleep(0)

    except Exception as e:
        print(f"[ERROR] Producer failed: {e}")
    finally:
        await queue.put(None)


async def _stream_consumer(queue: asyncio.Queue, speed: float):
    prev_t = None
    total_sent = 0
    start_time = time.time()
    last_report = start_time

    while STATE["playing"]:
        item = await queue.get()
        if item is None:
            break

        binary, t_first, t_last = item

        if speed > 0 and prev_t is not None:
            chunk_dt = t_last - prev_t
            wait = min(chunk_dt / 1e6 / speed, 0.03)
            if wait > 0:
                await asyncio.sleep(wait)

        prev_t = t_last

        await broadcast_binary(binary)
        total_sent += (len(binary) - 9) // 13

        now = time.time()
        if now - last_report >= 5.0:
            eps = total_sent / (now - start_time)
            qsize = queue.qsize()
            num_tracks = len(STATE["tracker"].tracks) if STATE["tracker"] else 0
            print(f"[STATS] {eps:.0f} EPS, queue: {qsize}/{MAX_QUEUE_SIZE}, tracks: {num_tracks}, clients: {len(CLIENTS)}")
            last_report = now
            gc.collect()

    print(f"[DONE] Stream ended, total events sent: {total_sent}")
    gc.collect()


async def stream_file(filepath: str, speed: float = 1.0):
    filt = CombinedFilter(
        delta_t=50000,
        sx=1,
        sy=1,
        min_neighbors=1,
        refractory_us=1000,
        sensor_width=_sensor_width,
        sensor_height=_sensor_height,
    )
    tracker = TrackerManager(
        sensor_width=_sensor_width,
        sensor_height=_sensor_height,
        time_window_us=50000,
    )
    STATE["filter"] = filt
    STATE["tracker"] = tracker
    STATE["file"] = filepath
    STATE["playing"] = True

    await broadcast_json({
        "type": "status",
        "playing": True,
        "file": filepath,
    })

    queue = asyncio.Queue(maxsize=MAX_QUEUE_SIZE)

    producer = asyncio.create_task(_stream_producer(filepath, queue, filt, tracker))
    consumer = asyncio.create_task(_stream_consumer(queue, speed))

    done, pending = await asyncio.wait(
        [producer, consumer],
        return_when=asyncio.FIRST_COMPLETED,
    )

    for t in pending:
        t.cancel()
        try:
            await t
        except asyncio.CancelledError:
            pass

    STATE["playing"] = False
    STATE["stream_task"] = None

    await broadcast_json({"type": "status", "playing": False, "file": filepath})

    filt.reset()
    tracker.reset()
    del filt, tracker
    gc.collect()


async def handle_control(ws, message: dict):
    msg_type = message.get("type")

    if msg_type == "load":
        filepath = message.get("file")
        if STATE["playing"]:
            STATE["playing"] = False
            if STATE["stream_task"]:
                STATE["stream_task"].cancel()
                try:
                    await STATE["stream_task"]
                except asyncio.CancelledError:
                    pass
                STATE["stream_task"] = None
        speed = message.get("speed", 1.0)
        task = asyncio.create_task(stream_file(filepath, speed=speed))
        STATE["stream_task"] = task

    elif msg_type == "pause":
        STATE["playing"] = False

    elif msg_type == "resume":
        if STATE["file"] and not STATE["playing"]:
            speed = message.get("speed", 1.0)
            STATE["playing"] = True
            task = asyncio.create_task(stream_file(STATE["file"], speed=speed))
            STATE["stream_task"] = task

    elif msg_type == "stop":
        STATE["playing"] = False
        if STATE["stream_task"]:
            STATE["stream_task"].cancel()
            try:
                await STATE["stream_task"]
            except asyncio.CancelledError:
                pass
            STATE["stream_task"] = None
        if STATE["filter"]:
            STATE["filter"].reset()
        if STATE["tracker"]:
            STATE["tracker"].reset()
        await broadcast_json({"type": "status", "playing": False, "file": STATE["file"]})
        gc.collect()

    elif msg_type == "add_track":
        if STATE["tracker"] is not None:
            x = float(message.get("x", 0))
            y = float(message.get("y", 0))
            track_id = STATE["tracker"].add_track(x, y)
            print(f"[TRACK] Added track {track_id} at ({x:.1f}, {y:.1f})")
            await broadcast_bboxes()

    elif msg_type == "remove_track":
        if STATE["tracker"] is not None:
            track_id = int(message.get("id", -1))
            STATE["tracker"].remove_track(track_id)
            print(f"[TRACK] Removed track {track_id}")
            await broadcast_bboxes()

    elif msg_type == "clear_tracks":
        if STATE["tracker"] is not None:
            STATE["tracker"].reset()
            print(f"[TRACK] Cleared all tracks")
            await broadcast_bboxes()


async def main():
    parser = argparse.ArgumentParser(description="DVS Event Stream Server")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--sensor-width", type=int, default=346)
    parser.add_argument("--sensor-height", type=int, default=260)
    args = parser.parse_args()

    set_sensor_size(args.sensor_width, args.sensor_height)

    import websockets

    async def ws_handler(ws):
        control_task = asyncio.create_task(_recv_control(ws))
        await register(ws)
        control_task.cancel()
        try:
            await control_task
        except asyncio.CancelledError:
            pass

    async def _recv_control(ws):
        try:
            async for raw in ws:
                try:
                    msg = json.loads(raw)
                    await handle_control(ws, msg)
                except Exception:
                    pass
        except Exception:
            pass

    async with websockets.serve(
        ws_handler,
        args.host,
        args.port,
        max_size=2 ** 24,
        max_queue=8,
        write_limit=2 ** 20,
    ):
        print(f"DVS Event Server listening on ws://{args.host}:{args.port}")
        print(f"Sensor size: {_sensor_width}x{_sensor_height}")
        print(f"Kalman tracker enabled")
        await asyncio.Future()


if __name__ == "__main__":
    asyncio.run(main())
