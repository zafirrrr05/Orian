"""
leaky_bucket.py — Leaky bucket algorithm for traffic shaping.

The leaky bucket drains requests at a fixed rate, smoothing bursty traffic
into a steady stream. Unlike the token bucket, excess requests queue up
rather than being immediately dropped.

Used alongside the token bucket for dual-layer traffic shaping.
"""

import threading
import time
import queue


class LeakyBucket:
    """
    Leaky bucket traffic shaper.

    Requests are queued and drained at a fixed `drain_rate` per second.
    If the queue is full, new requests are dropped.

    Usage:
        leaky = LeakyBucket(drain_rate=5.0, max_queue=100)
        leaky.start()
        accepted = leaky.enqueue(request_fn)
        leaky.stop()
    """

    def __init__(
        self,
        drain_rate: float = 5.0,
        max_queue: int = 100,
    ) -> None:
        """
        Args:
            drain_rate: Requests processed per second
            max_queue:  Maximum queue depth before dropping
        """
        self.drain_rate = drain_rate
        self.max_queue = max_queue

        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._total_enqueued = 0
        self._total_dropped = 0
        self._total_drained = 0

    def start(self) -> None:
        """Start the drain thread."""
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._drain_loop,
            daemon=True,
            name="orian-leaky-bucket",
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the drain thread."""
        self._stop_event.set()
        if self._thread:
            self._thread.join(timeout=2.0)

    def enqueue(self, fn: "Callable[[], None]") -> bool:
        """
        Enqueue a callable to be executed at the drain rate.

        Args:
            fn: Zero-argument callable to execute

        Returns:
            True if enqueued, False if queue is full (dropped)
        """
        try:
            self._queue.put_nowait(fn)
            self._total_enqueued += 1
            return True
        except queue.Full:
            self._total_dropped += 1
            return False

    def _drain_loop(self) -> None:
        """Drain the queue at drain_rate requests per second."""
        interval = 1.0 / max(self.drain_rate, 1e-6)
        while not self._stop_event.is_set():
            try:
                fn = self._queue.get(timeout=interval)
                try:
                    fn()
                except Exception:
                    pass
                self._total_drained += 1
            except queue.Empty:
                pass
            time.sleep(interval)

    @property
    def queue_depth(self) -> int:
        return self._queue.qsize()

    @property
    def total_dropped(self) -> int:
        return self._total_dropped

    @property
    def total_drained(self) -> int:
        return self._total_drained
