"""
scheduler.py — Continuous batch scheduler for CPU inference.

Runs a background thread that:
  1. Pulls requests from the RequestQueue
  2. Groups them into batches respecting the token budget
  3. Runs a batched forward pass through the Engine
  4. Dispatches results back to waiting callers

This is the key technique behind vLLM's throughput gains — instead of
processing one request at a time, we amortize the fixed overhead of a
forward pass across multiple requests.
"""

import threading
import time
from orian_infer.batching.queue import RequestQueue, InferenceRequest
from orian_infer.batching.budget import BatchBudget


class BatchScheduler:
    """
    Background batch inference scheduler.

    Pulls requests from a queue, batches them, runs the engine,
    and delivers results back to waiting callers.

    Usage:
        scheduler = BatchScheduler(engine, max_batch_size=8)
        scheduler.start()

        req = scheduler.submit("Hello world", max_tokens=50)
        text = req.wait(timeout=60)

        scheduler.stop()
    """

    def __init__(
        self,
        engine: "Engine",
        max_batch_size: int = 8,
        max_tokens_per_batch: int = 4096,
        poll_interval: float = 0.05,
    ) -> None:
        """
        Args:
            engine:               Orian Infer Engine instance
            max_batch_size:       Maximum requests per batch
            max_tokens_per_batch: Maximum total tokens per batch
            poll_interval:        Seconds between queue polls
        """
        self.engine = engine
        self.max_batch_size = max_batch_size
        self.poll_interval = poll_interval

        self._queue = RequestQueue()
        self._budget = BatchBudget(max_tokens=max_tokens_per_batch)
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._total_batches = 0
        self._total_requests = 0

    def start(self) -> None:
        """Start the background scheduling thread."""
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._run_loop,
            name="orian-batch-scheduler",
            daemon=True,
        )
        self._thread.start()

    def stop(self, timeout: float = 5.0) -> None:
        """Stop the background thread gracefully."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def submit(
        self,
        prompt: str,
        max_tokens: int = 100,
        priority: int = 0,
    ) -> InferenceRequest:
        """
        Submit an inference request. Returns immediately.

        Call .wait() on the returned request to block for the result.

        Args:
            prompt:     Input text
            max_tokens: Maximum tokens to generate
            priority:   0 = standard, 1 = high-priority

        Returns:
            InferenceRequest with a .wait() method
        """
        return self._queue.put(prompt, max_tokens=max_tokens, priority=priority)

    def _run_loop(self) -> None:
        """Main scheduling loop — runs in background thread."""
        while not self._stop_event.is_set():
            batch = self._queue.get_batch(
                max_batch_size=self.max_batch_size,
                timeout=self.poll_interval,
            )
            if not batch:
                continue

            # Apply token budget filter
            accepted, rejected = self._budget.filter(
                batch, self.engine.tokenizer.encode
            )

            # Re-queue rejected requests (they'll be retried next cycle)
            for req in rejected:
                self._queue._queue.put(
                    ((-req.priority, req.submit_time), req)
                )

            if not accepted:
                time.sleep(self.poll_interval)
                continue

            self._process_batch(accepted)
            self._total_batches += 1
            self._total_requests += len(accepted)
            self._queue.mark_completed(len(accepted))

    def _process_batch(self, requests: list[InferenceRequest]) -> None:
        """Run the engine on a batch of requests and deliver results."""
        # For simplicity on CPU, process requests sequentially within the batch
        # (True batching requires same-length sequences + padding complexity)
        for req in requests:
            try:
                result = self.engine.generate(req.prompt, max_tokens=req.max_tokens)
                req.set_result(result)
            except Exception as e:
                req.set_error(e)

    @property
    def queue_depth(self) -> int:
        """Current number of requests waiting in queue."""
        return self._queue.qsize()

    @property
    def total_batches(self) -> int:
        return self._total_batches

    @property
    def total_requests(self) -> int:
        return self._total_requests
