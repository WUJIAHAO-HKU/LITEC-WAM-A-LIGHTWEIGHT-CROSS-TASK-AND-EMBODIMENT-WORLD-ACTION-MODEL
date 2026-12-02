"""Turn console interrupts into stop requests, not exceptions inside serial I/O.

The active SDK transaction must finish/timeout normally before verified stop.
This does not repair stuck drivers, clear SDK busy flags, or bypass a fault lock.
Repeated interrupts during shutdown do not interrupt torque-off/readback.
"""
import signal
import threading


class DeferredInterruptStop:
    def __init__(self):
        self.requested=False
        self._handlers={}

    def _handle(self, signum, frame):
        # No locks, I/O, or exceptions inside a signal handler. A second
        # interrupt must not deadlock by re-entering an Event/Condition lock.
        self.requested=True

    def check(self):
        if self.requested:
            raise RuntimeError('Operator requested stop (Ctrl+C / Ctrl+Break)')

    def __enter__(self):
        if threading.current_thread() is not threading.main_thread():
            raise RuntimeError('Console stop handler requires the main thread')
        if self._handlers:
            raise RuntimeError('Stop handler already installed')
        try:
            for name in ('SIGINT','SIGBREAK'):
                sig=getattr(signal,name,None)
                if sig is not None:
                    self._handlers[sig]=signal.signal(sig,self._handle)
        except BaseException:
            self.__exit__(None,None,None)
            raise
        return self

    def __exit__(self, *args):
        for sig,previous in self._handlers.items():
            signal.signal(sig,previous)
        self._handlers.clear()
