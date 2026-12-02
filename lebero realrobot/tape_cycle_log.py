"""Buffer one critical control cycle; flush outside inference-to-write path."""
import json
import time


class CycleLog:
    def __init__(self, stream, clock=time.monotonic, capacity=128):
        self.stream=stream
        self.clock=clock
        self.capacity=capacity
        self.pending=[]
        self.deferred=False

    def save(self, record):
        stamped={'logged_monotonic':self.clock(),**record}
        if self.deferred:
            if len(self.pending)>=self.capacity:
                raise RuntimeError('Control log buffer full; stop required')
            self.pending.append(stamped)
        else:
            self.stream.write(json.dumps(stamped,allow_nan=False)+'\n')

    def begin_cycle(self):
        if self.pending:
            raise RuntimeError('Previous control log cycle was not flushed')
        self.deferred=True

    def flush(self):
        # Preserve the original event clocks, not the disk-flush time.
        text=''.join(json.dumps(r,allow_nan=False)+'\n' for r in self.pending)
        if text:
            self.stream.write(text)
            self.stream.flush()
        self.pending.clear()
        self.deferred=False
