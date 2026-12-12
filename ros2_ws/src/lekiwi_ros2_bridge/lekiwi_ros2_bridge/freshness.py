"""Versioned local transport. All peers must share one host/boot monotonic clock.

Packets from another clock domain and legacy untimestamped peers fail closed.
Do not compare monotonic clocks across machines. ROS runtime peers use localhost.
"""
import math
from pathlib import Path
import platform
import time
import uuid


def _clock_id():
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    except OSError:
        return platform.node() + ":" + str(uuid.getnode())


CLOCK_ID = _clock_id()
VERSION = 1


def stamp(sampled_at=None):
    return {"version": VERSION, "clock": CLOCK_ID,
            "sampled_at": time.monotonic() if sampled_at is None else sampled_at}


def source_time(packet, max_age, now=None):
    meta = packet.get("_lekiwi") if isinstance(packet, dict) else None
    if not isinstance(meta, dict) or meta.get("version") != VERSION or meta.get("clock") != CLOCK_ID:
        raise ValueError("Incompatible LeKiwi transport: restart all peers on the same computer/boot")
    sampled_at = meta.get("sampled_at")
    if isinstance(sampled_at, bool) or not isinstance(sampled_at, (int, float)) or not math.isfinite(sampled_at):
        raise ValueError("Invalid LeKiwi source timestamp")
    age = (time.monotonic() if now is None else now) - sampled_at
    if not math.isfinite(age) or age < -1e-6 or age > max_age:
        raise ValueError(f"Expired LeKiwi source sample ({age:.3f}s, limit {max_age:.3f}s)")
    return sampled_at


def command_packet(action, sampled_at=None, max_age=0.3, *, expires_at=None):
    if isinstance(max_age, bool) or not isinstance(max_age, (int, float)) or not math.isfinite(max_age) or max_age <= 0:
        raise ValueError("Command lifetime must be finite and positive")
    meta = stamp(sampled_at)
    deadline = meta["sampled_at"] + min(float(max_age), 0.3)
    if expires_at is not None:
        if (isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
                or not math.isfinite(expires_at) or expires_at <= meta["sampled_at"]):
            raise ValueError("Invalid original command deadline")
        deadline = min(deadline, expires_at)
    meta["expires_at"] = deadline
    return {"_lekiwi": meta, "action": dict(action)}


def unpack_command(packet, max_age, now=None):
    now = time.monotonic() if now is None else now
    sampled_at = source_time(packet, min(max_age, 0.3), now)
    if set(packet) != {"_lekiwi", "action"} or not isinstance(packet["action"], dict):
        raise ValueError("Malformed LeKiwi command envelope")
    expires_at = packet["_lekiwi"].get("expires_at")
    if (isinstance(expires_at, bool) or not isinstance(expires_at, (int, float))
            or not math.isfinite(expires_at) or not sampled_at < expires_at <= sampled_at + 0.3
            or now > expires_at):
        raise ValueError("Expired or invalid LeKiwi command deadline")
    return packet["action"], sampled_at
