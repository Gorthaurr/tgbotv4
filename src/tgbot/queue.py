from __future__ import annotations

import asyncio
import logging
from typing import Any, Awaitable, Callable

logger = logging.getLogger(__name__)

_Task = Callable[[], Awaitable[Any]]


class TaskQueue:
    """
    Bounded async task queue with a fixed worker pool.

    Workers pick coroutine factories from the queue and execute them
    sequentially within each worker (but in parallel across workers).

    Usage:
        queue = TaskQueue(workers=5)
        await queue.start()

        fut = await queue.put(my_coroutine_factory)
        result = await fut   # wait for result

        await queue.stop()
    """

    def __init__(self, workers: int = 5) -> None:
        self._workers = max(1, workers)
        self._queue: asyncio.Queue[tuple[_Task, asyncio.Future[Any]]] = asyncio.Queue()
        self._tasks: list[asyncio.Task[None]] = []

    async def start(self) -> None:
        logger.info("TaskQueue starting %s workers", self._workers)
        for i in range(self._workers):
            task = asyncio.create_task(self._worker(i), name=f"tq-worker-{i}")
            self._tasks.append(task)

    async def stop(self) -> None:
        logger.info("TaskQueue stopping")
        for _ in self._tasks:
            await self._queue.put((self._sentinel, asyncio.get_event_loop().create_future()))
        await asyncio.gather(*self._tasks, return_exceptions=True)
        self._tasks.clear()
        logger.info("TaskQueue stopped")

    async def put(self, factory: _Task) -> asyncio.Future[Any]:
        """
        Enqueue a coroutine factory. Returns a Future that resolves
        to the coroutine's return value (or raises its exception).
        """
        loop = asyncio.get_event_loop()
        fut: asyncio.Future[Any] = loop.create_future()
        await self._queue.put((factory, fut))
        qsize = self._queue.qsize()
        if qsize > self._workers * 2:
            logger.warning("TaskQueue backlog=%s (workers=%s)", qsize, self._workers)
        return fut

    async def _worker(self, worker_id: int) -> None:
        logger.debug("TaskQueue worker-%s started", worker_id)
        while True:
            factory, fut = await self._queue.get()
            if factory is self._sentinel:
                self._queue.task_done()
                logger.debug("TaskQueue worker-%s received stop signal", worker_id)
                break
            try:
                result = await factory()
                if not fut.done():
                    fut.set_result(result)
            except Exception as exc:  # noqa: BLE001
                logger.exception("TaskQueue worker-%s task failed: %s", worker_id, exc)
                if not fut.done():
                    fut.set_exception(exc)
            finally:
                self._queue.task_done()

    @staticmethod
    async def _sentinel() -> None:
        """Poison pill to stop workers."""
