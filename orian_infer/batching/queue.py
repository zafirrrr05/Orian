"""
queue.py — Thread-safe priority request queue for batch inference scheduling.

Requests arrive asynchronously and are queued with a priority level.
High-priority requests (e.g. paid users) are served before standard requests.
Each request carries a Future-like result container so the caller can
block until their response is ready.
"""

import threading
import queue
import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class InferenceRequest:
    """
    A single inference request submitted to the batch scheduler.

    Attributes:
        prompt:      Input text
        max_tokens:  Maximum tokens to generate
        priority:    0 = standard, 1 = high-priority
        request_id:  Unique request identifier
        submit_time: Unix timestamp when the request was submitted
    """
    prompt: str
    max_tokens: int = 100
    priority: int = 0
    request_id: str = field(default_factory=lambda: str(time.monotonic_ns()))
    submit_time: float = field(default_factory=time.time)

    # Internal: result container set by scheduler when complete
    _result: str | None = field(default=None, init=False, repr=False)
    _error: Exception | None = field(default=None, init=False, repr=False)
    _event: threading.Event = field(
        default_factory=threading.Event, init=False, repr=False
    )

    def set_result(self, text: str) -> None:
        """Called by scheduler when generation is complete."""
        self._result = text
        self._event.set()

    def set_error(self, error: Exception) -> None:
        """Called by scheduler on failure."""
        self._error = error
        self._event.set()

    def wait(self, timeout: float | None = None) -> str:
        """
        Block until result is ready.

        Args:
            timeout: Maximum seconds to wait (None = wait forever)

        Returns:
            Generated text

        Raises:
            TimeoutError: If timeout expires before result is ready
            RuntimeError: If the request failed
        """
        if not self._event.wait(timeout=timeout):
            raise TimeoutError(f"Request {self.request_id} timed out after {timeout}s")
        if self._error is not None:
            raise RuntimeError(f"Request failed: {self._error}") from self._error
        return self._result or ""

    def __lt__(self, other: "InferenceRequest") -> bool:
        """Higher priority sorts first; ties broken by submit_time."""
        if self.priority != other.priority:
            return self.priority > other.priority
        return self.submit_time < other.submit_time


class RequestQueue:
    """
    Thread-safe priority queue for inference requests.

    High-priority requests (priority=1) are always dequeued before
    standard requests (priority=0). Within the same priority level,
    requests are served in FIFO order (by submit_time).

    Usage:
        q = RequestQueue()

        # Producer thread
        req = q.put("Hello, world!", max_tokens=50, priority=1)

        # Consumer thread
        batch = q.get_batch(max_batch_size=8)
        for req in batch:
            result = engine.generate(req.prompt, req.max_tokens)
            req.set_result(result)

        # Original caller (blocks until result is ready)
        text = req.wait(timeout=30.0)
    """

    def __init__(self, maxsize: int = 0) -> None:
        """
        Args:
            maxsize: Maximum queue size (0 = unlimited)
        """
        self._queue: queue.PriorityQueue = queue.PriorityQueue(maxsize=maxsize)
        self._total_submitted: int = 0
        self._total_completed: int = 0
        self._lock = threading.Lock()

    def put(
        self,
        prompt: str,
        max_tokens: int = 100,
        priority: int = 0,
        request_id: str | None = None,
    ) -> InferenceRequest:
        """
        Submit an inference request to the queue.

        Args:
            prompt:     Input text
            max_tokens: Maximum tokens to generate
            priority:   0 = standard, 1 = high-priority
            request_id: Optional custom request ID

        Returns:
            InferenceRequest (call .wait() on it to get the result)
        """
        req = InferenceRequest(
            prompt=prompt,
            max_tokens=max_tokens,
            priority=priority,
            request_id=request_id or str(time.monotonic_ns()),
        )
        # PriorityQueue sorts ascending; negate priority so high-priority sorts first
        sort_key = (-req.priority, req.submit_time)
        self._queue.put((sort_key, req))
        with self._lock:
            self._total_submitted += 1
        return req

    def get_batch(
        self,
        max_batch_size: int = 8,
        timeout: float = 0.1,
    ) -> list[InferenceRequest]:
        """
        Dequeue up to max_batch_size requests.

        Blocks for up to `timeout` seconds waiting for the first request.
        After getting the first request, drains additional available requests
        without blocking.

        Args:
            max_batch_size: Maximum requests to return in one batch
            timeout:        Seconds to wait for the first request

        Returns:
            List of InferenceRequest (may be empty if queue is empty)
        """
        batch: list[InferenceRequest] = []

        try:
            # Wait for first request
            _, req = self._queue.get(timeout=timeout)
            batch.append(req)
        except queue.Empty:
            return batch

        # Drain additional requests without blocking
        while len(batch) < max_batch_size:
            try:
                _, req = self._queue.get_nowait()
                batch.append(req)
            except queue.Empty:
                break

        return batch

    def mark_completed(self, count: int = 1) -> None:
        """Track completed requests for monitoring."""
        with self._lock:
            self._total_completed += count

    def qsize(self) -> int:
        """Return approximate queue depth."""
        return self._queue.qsize()

    @property
    def total_submitted(self) -> int:
        return self._total_submitted

    @property
    def total_completed(self) -> int:
        return self._total_completed
