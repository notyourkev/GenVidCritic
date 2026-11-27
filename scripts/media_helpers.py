"""Media helpers shared by the training and inference entry points."""
import datetime as dt
import hashlib
import subprocess

def utcnow():
    return dt.datetime.now(dt.timezone.utc)


def file_sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1024 * 1024), b""):
            h.update(part)
    return h.hexdigest()


def check_deadline(deadline):
    if utcnow() >= deadline:
        raise TimeoutError("deadline_or_termination_requested")


def fit_size(width, height, short_edge, long_edge):
    scale = min(1.0, short_edge / min(width, height), long_edge / max(width, height))
    w, h = int(width * scale) // 32 * 32, int(height * scale) // 32 * 32
    if min(w, h) < 32:
        raise ValueError("Aspect ratio cannot fit the 32-pixel grid within budget")
    return w, h


def run_process(command, timeout, deadline):
    check_deadline(deadline)
    remaining = (deadline - utcnow()).total_seconds()
    result = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            timeout=max(0.01, min(timeout, remaining)), check=False)
    if result.returncode:
        raise RuntimeError(f"Media tool failed ({result.returncode}): " + result.stderr.decode("utf-8", "replace")[-2000:])
    check_deadline(deadline)
    return result.stdout
