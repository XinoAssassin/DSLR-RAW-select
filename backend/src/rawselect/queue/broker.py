"""Job queue and progress pub/sub (docs/architecture.md §4, §5.2).

The server enqueues a job when the user presses "scan and process"; a worker dequeues it, runs
the stages shoot by shoot and publishes progress events, which the server relays over SSE.
Two implementations share the JobBroker protocol:

- ValkeyJobBroker: RPUSH/BLPOP on `rawselect:jobs:queue`, PUBLISH on `rawselect:jobs:events`.
- InMemoryJobBroker: same semantics in one process, for tests and single-process runs. It is
  safe to use from several threads and several event loops at once.
"""
from __future__ import annotations

import asyncio
import contextlib
import json
import threading
import time
import uuid
from collections import deque
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from typing import Any, Protocol, Self, runtime_checkable

JOBS_QUEUE_KEY = "rawselect:jobs:queue"
JOBS_EVENTS_CHANNEL = "rawselect:jobs:events"


class JobStatus(StrEnum):
    """Stored in jobs.status, so never rename a value."""
    QUEUED = "queued"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass(frozen=True)
class Job:
    job_type: str                                  # e.g. "scan_and_process"
    params: dict[str, Any] = field(default_factory=dict)
    job_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> Job:
        d = json.loads(raw)
        return cls(job_type=d["job_type"], params=dict(d.get("params") or {}), job_id=d["job_id"])


@dataclass(frozen=True)
class JobEvent:
    """One progress update: {job_id, status, stage, done, total, message}."""
    job_id: str
    status: JobStatus
    stage: str | None = None
    done: int = 0
    total: int = 0
    message: str = ""

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["status"] = str(self.status)
        return d

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_json(cls, raw: str | bytes) -> JobEvent:
        d = json.loads(raw)
        return cls(job_id=d["job_id"], status=JobStatus(d["status"]), stage=d.get("stage"),
                   done=int(d.get("done") or 0), total=int(d.get("total") or 0),
                   message=d.get("message") or "")


@runtime_checkable
class EventSubscription(Protocol):
    """Progress events published after subscribe() returned. Iterate it, or poll get()."""

    async def get(self, timeout: float | None = None) -> JobEvent | None: ...
    async def close(self) -> None: ...
    def __aiter__(self) -> EventSubscription: ...
    async def __anext__(self) -> JobEvent: ...
    async def __aenter__(self) -> EventSubscription: ...
    async def __aexit__(self, *exc: object) -> None: ...


@runtime_checkable
class JobBroker(Protocol):
    async def enqueue(self, job: Job) -> str: ...
    async def dequeue(self, timeout: float | None = None) -> Job | None: ...
    async def queue_length(self) -> int: ...
    async def publish(self, event: JobEvent) -> None: ...
    async def subscribe(self) -> EventSubscription: ...
    async def close(self) -> None: ...


class _SubscriptionBase:
    async def get(self, timeout: float | None = None) -> JobEvent | None:
        raise NotImplementedError

    async def close(self) -> None:
        raise NotImplementedError

    def __aiter__(self) -> Self:
        return self

    async def __anext__(self) -> JobEvent:
        ev = await self.get(None)
        if ev is None:
            raise StopAsyncIteration
        return ev

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.close()


# ---------------------------------------------------------------------------
# in-memory
# ---------------------------------------------------------------------------

class _ThreadSafeAsyncQueue:
    """FIFO that any thread may put to and any event loop may await. Waiters register a future
    on their own loop; put() wakes all of them through call_soon_threadsafe and they race for
    the item under the lock, so a waiter that timed out never swallows a wake-up."""

    def __init__(self) -> None:
        self._items: deque[Any] = deque()
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]] = []
        self._closed = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def put(self, item: Any) -> None:
        with self._lock:
            if self._closed:
                return
            self._items.append(item)
            waiters, self._waiters = self._waiters, []
        self._wake(waiters)

    def close(self) -> None:
        with self._lock:
            self._closed = True
            waiters, self._waiters = self._waiters, []
        self._wake(waiters)

    @staticmethod
    def _wake(waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Future[None]]]) -> None:
        for loop, fut in waiters:
            with contextlib.suppress(RuntimeError):         # that loop is already closed
                loop.call_soon_threadsafe(_resolve, fut)

    async def get(self, timeout: float | None = None) -> Any | None:
        """Next item, or None on timeout or once closed and drained."""
        loop = asyncio.get_running_loop()
        deadline = None if timeout is None else time.monotonic() + timeout
        while True:
            with self._lock:
                if self._items:
                    return self._items.popleft()
                if self._closed:
                    return None
                fut: asyncio.Future[None] = loop.create_future()
                self._waiters.append((loop, fut))
            remaining = None if deadline is None else deadline - time.monotonic()
            try:
                if remaining is not None and remaining <= 0:
                    raise TimeoutError
                await asyncio.wait_for(fut, remaining)
            except TimeoutError:
                self._drop_waiter(fut)
                with self._lock:
                    return self._items.popleft() if self._items else None
            except BaseException:
                self._drop_waiter(fut)
                raise

    def _drop_waiter(self, fut: asyncio.Future[None]) -> None:
        with self._lock:
            self._waiters = [w for w in self._waiters if w[1] is not fut]


def _resolve(fut: asyncio.Future[None]) -> None:
    if not fut.done():
        fut.set_result(None)


class _InMemorySubscription(_SubscriptionBase):
    def __init__(self, broker: InMemoryJobBroker) -> None:
        self._broker = broker
        self._queue = _ThreadSafeAsyncQueue()

    async def get(self, timeout: float | None = None) -> JobEvent | None:
        return await self._queue.get(timeout)

    async def close(self) -> None:
        self._broker._unsubscribe(self)
        self._queue.close()


class InMemoryJobBroker:
    """In-process JobBroker. Events go to every subscription open at publish time, like
    Valkey pub/sub (no history, no replay)."""

    def __init__(self) -> None:
        self._jobs = _ThreadSafeAsyncQueue()
        self._subs: list[_InMemorySubscription] = []
        self._lock = threading.Lock()

    async def enqueue(self, job: Job) -> str:
        self._jobs.put(Job.from_json(job.to_json()))    # a copy, as if it crossed the wire
        return job.job_id

    async def dequeue(self, timeout: float | None = None) -> Job | None:
        return await self._jobs.get(timeout)

    async def queue_length(self) -> int:
        return len(self._jobs)

    async def publish(self, event: JobEvent) -> None:
        with self._lock:
            subs = list(self._subs)
        for s in subs:
            s._queue.put(event)

    async def subscribe(self) -> _InMemorySubscription:
        sub = _InMemorySubscription(self)
        with self._lock:
            self._subs.append(sub)
        return sub

    def _unsubscribe(self, sub: _InMemorySubscription) -> None:
        with self._lock:
            if sub in self._subs:
                self._subs.remove(sub)

    async def close(self) -> None:
        with self._lock:
            subs, self._subs = self._subs, []
        for s in subs:
            s._queue.close()
        self._jobs.close()


# ---------------------------------------------------------------------------
# Valkey
# ---------------------------------------------------------------------------

class _ValkeySubscription(_SubscriptionBase):
    def __init__(self, pubsub: Any, channel: str) -> None:
        self._pubsub = pubsub
        self._channel = channel
        self._closed = False

    async def get(self, timeout: float | None = None) -> JobEvent | None:
        deadline = None if timeout is None else time.monotonic() + timeout
        while not self._closed:
            remaining = None if deadline is None else max(0.0, deadline - time.monotonic())
            msg = await self._pubsub.get_message(ignore_subscribe_messages=True,
                                                 timeout=remaining)
            if msg is not None and msg.get("type") == "message":
                return JobEvent.from_json(msg["data"])
            if deadline is not None and time.monotonic() >= deadline:
                return None
        return None

    async def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        with contextlib.suppress(Exception):
            await self._pubsub.unsubscribe(self._channel)
        await self._pubsub.aclose()


class ValkeyJobBroker:
    """JobBroker on Valkey (Redis protocol) via redis.asyncio. `client` lets tests inject a
    fake; otherwise one is made from valkey_url."""

    def __init__(self, valkey_url: str, *, client: Any = None,
                 queue_key: str = JOBS_QUEUE_KEY,
                 events_channel: str = JOBS_EVENTS_CHANNEL) -> None:
        if client is None:
            import redis.asyncio as aioredis
            # redis-py 8.x sets a 5 s default socket_timeout, which races with blocking BLPOP
            # and pubsub keepalive waits (15 s). Blocking commands enforce their own timeouts.
            client = aioredis.Redis.from_url(
                valkey_url,
                decode_responses=True,
                socket_timeout=None,
                socket_connect_timeout=5.0,
                health_check_interval=30,
            )
        self.valkey_url = valkey_url
        self._client = client
        self._queue_key = queue_key
        self._channel = events_channel

    async def ping(self) -> bool:
        return bool(await self._client.ping())

    async def enqueue(self, job: Job) -> str:
        await self._client.rpush(self._queue_key, job.to_json())
        return job.job_id

    async def dequeue(self, timeout: float | None = None) -> Job | None:
        if timeout is not None and timeout <= 0:
            raw = await self._client.lpop(self._queue_key)
            return None if raw is None else Job.from_json(raw)
        res = await self._client.blpop([self._queue_key], timeout=timeout or 0)  # 0 = forever
        return None if res is None else Job.from_json(res[1])

    async def queue_length(self) -> int:
        return int(await self._client.llen(self._queue_key))

    async def publish(self, event: JobEvent) -> None:
        await self._client.publish(self._channel, event.to_json())

    async def subscribe(self) -> _ValkeySubscription:
        pubsub = self._client.pubsub()
        await pubsub.subscribe(self._channel)
        return _ValkeySubscription(pubsub, self._channel)

    async def close(self) -> None:
        await self._client.aclose()
