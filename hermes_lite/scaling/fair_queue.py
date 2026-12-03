"""Fair scheduling between tenants (lesson 38).

Rate limits stop a tenant from exceeding its quota. They don't decide who
goes FIRST when the shared workers (or the shared provider quota) are
saturated. With a single FIFO queue, a tenant that submits 10,000 batch jobs
makes everyone behind them wait hours: head-of-line blocking.

**Deficit Round Robin (DRR)** fixes it with O(1) work per item: each tenant
has its own FIFO; the scheduler visits tenants in turn, gives each a
"quantum" of credit proportional to its weight, and serves its jobs while
the credit covers their cost (tokens, not just count: a 30k-token job costs
more than a 300-token one). Result: every active tenant gets throughput
proportional to its weight, whatever the others submit.

Combine with **priority lanes**: interactive chat requests and offline batch
jobs share capacity, but interactive work shouldn't wait behind batch jobs.
Give the lanes weights (say 4:1) rather than strict priority, so batch work
still progresses and never starves.
"""

from __future__ import annotations

import threading
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import Any


@dataclass
class Job:
    tenant: str
    item: Any
    cost: float = 1.0


class FairQueue:
    def __init__(self, quantum: float = 1000.0) -> None:
        self.quantum = quantum
        self._queues: OrderedDict[str, deque[Job]] = OrderedDict()
        self._deficit: dict[str, float] = {}
        self._weights: dict[str, float] = {}
        self._lock = threading.Lock()

    def set_weight(self, tenant: str, weight: float) -> None:
        self._weights[tenant] = weight

    def put(self, tenant: str, item: Any, cost: float = 1.0) -> None:
        with self._lock:
            if tenant not in self._queues:
                self._queues[tenant] = deque()
                self._deficit[tenant] = 0.0
            self._queues[tenant].append(Job(tenant, item, cost))

    def __len__(self) -> int:
        return sum(len(q) for q in self._queues.values())

    def get(self) -> Job | None:
        """Next job by Deficit Round Robin, or None when empty."""
        with self._lock:
            # Each visit to a tenant that can't afford its next job adds quantum*weight credit and
            # sends it to the back of the round. A job costing more than one quantum is served
            # once enough credit has built up over several rounds.
            while self._queues:
                tenant, q = next(iter(self._queues.items()))
                if not q:
                    del self._queues[tenant]
                    self._deficit.pop(tenant, None)
                    continue
                if self._deficit[tenant] >= q[0].cost:
                    job = q.popleft()
                    self._deficit[tenant] -= job.cost
                    if not q:  # an idle tenant doesn't bank credit for later bursts
                        del self._queues[tenant]
                        self._deficit.pop(tenant, None)
                    return job
                # Not enough credit: top up and move this tenant to the back of the round.
                self._deficit[tenant] += self.quantum * self._weights.get(tenant, 1.0)
                self._queues.move_to_end(tenant)
            return None


def drain_order(q: FairQueue, n: int) -> list[str]:
    """Tenants of the next n jobs: handy to see fairness at a glance."""
    out = []
    for _ in range(n):
        job = q.get()
        if job is None:
            break
        out.append(job.tenant)
    return out
