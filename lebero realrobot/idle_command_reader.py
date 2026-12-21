"""Read commands while polling health on the owning (serial) thread.

Only stdin is read in a background thread. The callback must be observational;
it must not move or release a loaded robot merely because input is idle.
"""
import queue
import threading


def commands_with_idle_poll(stream, observe, interval=5.0):
    if interval <= 0:
        raise ValueError("Positive polling interval required")
    messages = queue.Queue()

    def read():
        try:
            for line in stream:
                messages.put(("line", line))
        except Exception as exc:
            messages.put(("error", exc))
        finally:
            messages.put(("eof", None))

    threading.Thread(target=read, name="stdin-only-reader", daemon=True).start()
    while True:
        try:
            kind, value = messages.get(timeout=interval)
        except queue.Empty:
            observe()
            continue
        if kind == "eof":
            return
        if kind == "error":
            raise value
        yield value
