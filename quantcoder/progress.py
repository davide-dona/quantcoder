import threading
import time
from collections.abc import Callable


def progress_printer(*, total: int, every: int, noun: str) -> Callable[[], None]:
    """Return a thread-safe callback that prints progress every `every` calls and at the last.

    The elapsed time is measured from when this function is called.

    Args:
        total: The number of calls expected.
        every: The number of calls between two printed lines.
        noun: What one call counts, such as "responses", shown in each line.

    Returns:
        Callable[[], None]: The callback to call once per finished item.
    """
    start = time.perf_counter()
    lock = threading.Lock()
    done = 0

    def on_done() -> None:
        nonlocal done
        with lock:
            done += 1
            if done % every == 0 or done == total:
                print(
                    f"  {done}/{total} {noun}  {time.perf_counter() - start:.0f}s",
                    flush=True,
                )

    return on_done
