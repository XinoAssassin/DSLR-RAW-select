"""Pluggable stages for the engine base (docs/architecture.md §5.3 `stage_states`, §7).

A stage processes a batch of photos and returns one StageResult per photo. The registry orders
stages by their declared dependencies and decides, per photo, what still needs to run:

- no state, or a state from an older stage version  -> run
- ok at the current version                          -> skip
- failed at the current version                      -> skip, unless retry_failed=True
- a required stage is not ok for that photo          -> skip (nothing to build on)

States live in a StageStateStore; the in-memory one here mirrors the stage_states table.
"""
from __future__ import annotations

import time
import traceback
from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar, Protocol

from rawselect.common import StageStatus


class StageDependencyError(ValueError):
    """A stage requires a stage that is not registered, or the dependencies form a cycle."""


@dataclass(frozen=True)
class StageResult:
    photo_id: int
    status: StageStatus
    backend: str
    duration_ms: int
    payload: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@dataclass(frozen=True)
class StageState:
    """One stage_states row: PRIMARY KEY (photo_id, stage)."""
    photo_id: int
    stage: str
    version: int
    backend: str
    status: StageStatus
    duration_ms: int
    error: str | None = None


@dataclass
class StageContext:
    """What a stage may use besides the photo ids: settings, the ML client, and anything a
    scheduler wants to hand down (db pool, job id...)."""
    settings: Any = None
    ml_client: Any = None
    extras: dict[str, Any] = field(default_factory=dict)


class Stage(ABC):
    name: ClassVar[str]
    version: ClassVar[int] = 1
    requires_stages: ClassVar[tuple[str, ...]] = ()
    uses_gpu_ml: ClassVar[bool] = False

    @abstractmethod
    def run(self, photo_ids: Sequence[int], ctx: StageContext) -> list[StageResult]:
        """Process photo_ids and return one result per photo. Per-photo failures are returned
        as FAILED results; an exception fails the whole batch."""

    def __repr__(self) -> str:
        return f"<Stage {self.name} v{self.version}>"


class StageStateStore(Protocol):
    def get(self, photo_id: int, stage: str) -> StageState | None: ...
    def put(self, state: StageState) -> None: ...


class InMemoryStageStateStore:
    def __init__(self) -> None:
        self._rows: dict[tuple[int, str], StageState] = {}

    def get(self, photo_id: int, stage: str) -> StageState | None:
        return self._rows.get((photo_id, stage))

    def put(self, state: StageState) -> None:
        self._rows[(state.photo_id, state.stage)] = state

    def __len__(self) -> int:
        return len(self._rows)


class StageRegistry:
    def __init__(self, state_store: StageStateStore | None = None) -> None:
        self._stages: dict[str, Stage] = {}
        self.state_store: StageStateStore = state_store or InMemoryStageStateStore()

    # -- registration and ordering -----------------------------------------

    def register(self, stage: Stage) -> Stage:
        """Add a stage. Dependencies may be registered later; ordered_stages() validates."""
        name = getattr(stage, "name", None)
        if not name:
            raise ValueError(f"{type(stage).__name__} has no name")
        if name in self._stages:
            raise ValueError(f"stage {name!r} is already registered")
        if name in stage.requires_stages:
            raise StageDependencyError(f"stage {name!r} requires itself")
        self._stages[name] = stage
        return stage

    def get(self, name: str) -> Stage:
        try:
            return self._stages[name]
        except KeyError:
            raise KeyError(f"no stage named {name!r}") from None

    def __contains__(self, name: object) -> bool:
        return name in self._stages

    def __len__(self) -> int:
        return len(self._stages)

    def validate(self) -> None:
        self.ordered_stages()

    def ordered_stages(self) -> list[Stage]:
        """Topological order (Kahn); ties keep registration order, so the order is stable."""
        for s in self._stages.values():
            missing = [r for r in s.requires_stages if r not in self._stages]
            if missing:
                raise StageDependencyError(f"stage {s.name!r} requires unregistered {missing}")
        indeg = {n: len(set(s.requires_stages)) for n, s in self._stages.items()}
        users: dict[str, list[str]] = {n: [] for n in self._stages}
        for n, s in self._stages.items():
            for r in set(s.requires_stages):
                users[r].append(n)
        ready = [n for n in self._stages if indeg[n] == 0]
        out: list[Stage] = []
        while ready:
            n = ready.pop(0)
            out.append(self._stages[n])
            for u in users[n]:
                indeg[u] -= 1
                if indeg[u] == 0:
                    ready.append(u)
            ready.sort(key=list(self._stages).index)
        if len(out) != len(self._stages):
            cyc = sorted(n for n, d in indeg.items() if d > 0)
            raise StageDependencyError(f"dependency cycle among stages {cyc}")
        return out

    # -- incremental state ---------------------------------------------------

    def _is_ok(self, photo_id: int, stage: Stage) -> bool:
        st = self.state_store.get(photo_id, stage.name)
        return st is not None and st.status == StageStatus.OK and st.version == stage.version

    def pending_photo_ids(self, stage_name: str, photo_ids: Iterable[int], *,
                          retry_failed: bool = False) -> list[int]:
        stage = self.get(stage_name)
        reqs = [self.get(r) for r in stage.requires_stages]
        out = []
        for pid in photo_ids:
            if not all(self._is_ok(pid, r) for r in reqs):
                continue
            st = self.state_store.get(pid, stage.name)
            if st is None or st.version != stage.version:
                out.append(pid)
            elif st.status == StageStatus.FAILED and retry_failed:
                out.append(pid)
        return out

    def record(self, stage_name: str, results: Iterable[StageResult]) -> None:
        stage = self.get(stage_name)
        for r in results:
            self.state_store.put(StageState(
                photo_id=r.photo_id, stage=stage.name, version=stage.version, backend=r.backend,
                status=StageStatus(r.status), duration_ms=int(r.duration_ms), error=r.error))

    def run_stage(self, stage_name: str, photo_ids: Sequence[int], ctx: StageContext, *,
                  retry_failed: bool = False) -> list[StageResult]:
        """Run one stage on the photos that need it and record every outcome. A stage that
        raises fails its whole batch; a photo the stage returned no result for is failed too,
        so it is skipped next time instead of silently retried forever."""
        stage = self.get(stage_name)
        todo = self.pending_photo_ids(stage_name, photo_ids, retry_failed=retry_failed)
        if not todo:
            return []
        t0 = time.perf_counter()
        try:
            results = list(stage.run(todo, ctx))
        except Exception as e:
            ms = int((time.perf_counter() - t0) * 1000)
            err = f"{type(e).__name__}: {e}\n{traceback.format_exc(limit=5)}"
            results = [StageResult(pid, StageStatus.FAILED, "none", ms, error=err) for pid in todo]
        wanted = set(todo)
        results = [r for r in results if r.photo_id in wanted]
        seen = {r.photo_id for r in results}
        results += [StageResult(pid, StageStatus.FAILED, "none", 0,
                                error="stage returned no result for this photo")
                    for pid in todo if pid not in seen]
        self.record(stage_name, results)
        return results

    def run_all(self, photo_ids: Sequence[int], ctx: StageContext, *,
                retry_failed: bool = False) -> dict[str, list[StageResult]]:
        return {s.name: self.run_stage(s.name, photo_ids, ctx, retry_failed=retry_failed)
                for s in self.ordered_stages()}
