import time
from contextlib import contextmanager


def steps_to_threshold(losses, threshold: float) -> int | None:
    for i, val in enumerate(losses, 1):
        if val <= threshold:
            return i
    return None


@contextmanager
def time_block():
    """Context manager for wall-clock timing."""
    start = time.time()
    try:
        yield lambda: time.time() - start
    finally:
        pass
