# Atomic gang placement

`Scheduler.reserve(job, members, spread=...)` places every member of a multi-worker workload against current capacity. Each member declares a slot count and can restrict its eligible workers. Rack spread uses at most one member per rack. The solver retries earlier choices if a later member cannot fit. The selected assignments and reserved capacity become visible in a single SQLite transaction. Failed searches and reservation writes leave no partial placement. `release(job)` frees the whole layout.

The fixed worker catalog supports up to 16 workers and 12 members per request. Search takes up to 50,000 candidate visits and reports exhaustion separately in its error message. A reservation is an allocation decision for the caller to use. The scheduler does not launch or monitor jobs. Coordinate job IDs with the caller and release capacity after termination.

## Guard specs (in-pool emergency layout)

Each library may hold at most one emergency *guard* layout. `Scheduler.set_guard(members, *, spread=False)` stores the spec using the same `Member`, eligibility and `spread` rules (and the same member/slot/catalog limits) as a normal reservation. Replacing the spec is allowed, and `set_guard(None)` clears it. Setting succeeds silently (`None`); when the complete spec cannot be placed in the current inventory it raises `NoPlacement` and leaves the previous spec untouched. Setting a spec creates no job and pins no worker. The spec persists across processes in the library.

Once a spec is in force, new local jobs still arrive through `reserve`. When physical capacity and eligibility allow it, an ordinary job must pick a layout that keeps the full guard placeable. If physical layouts exist but every one of them breaks the guard, `reserve` raises `GuardBlocked` (a subclass of `NoPlacement`) without reserving anything. `Scheduler.claim_guard(job)` completes the whole emergency layout against the current inventory, consumes the spec, and returns the same `{member: worker}` mapping as `reserve`; the job can then be used through the ordinary `placement`/`release`. Claiming with no spec, a duplicate job name or invalid input raises `ValueError`; a failed claim leaves no partial layout and keeps the spec. A missing spec means the plain local behaviour is unchanged.

## Cross-pool gang reservations

`Federation(path, pools)` coordinates gang reservations spanning two or three independent libraries. `path` is the coordination database; `pools` maps pool names to existing `Scheduler` instances. Each pool file must differ and live on the same machine. A pool belongs to a single coordination database: reopening the same `path` must use the same pool names/files. Each coordination database holds at most 16 live cross-pool jobs and runs at most one cross-pool change at a time. A fully released job may reuse the same identity.

`Federation.reserve(job, members, *, spread=False, checkpoint=None)` takes `FederatedMember(name, slots, eligible=())`, where `eligible` is a sequence of `(pool, worker)` pairs; an empty sequence means any registered worker, and a non-empty one may not name a worker outside the catalog. A member offers at most as many candidates as the combined catalogs. A cross-pool rack identity is `(pool, rack)`, so `spread=True` forbids two members from sharing it. On success it returns `{member: (pool, worker)}`, which `Federation.placement(job)` also returns (or `{}` when absent). At least two pools must actually receive members. `Federation.release(job)` frees a whole reservation and returns the member count (`0` when absent). Invalid input, duplicate identity or reaching the 16-job cap raises `ValueError`.

Admission requires a complete layout that satisfies eligibility, racks and physical capacity, *and* leaves every participating pool able to honour its own guard spec. A candidate that eats a guard is skipped; if every physical candidate breaks a guard, `GuardBlocked` is raised, while a genuine physical shortage stays `NoPlacement`. The 50,000-candidate budget is shared by the whole call (ordinary, cross-pool and guard probes all tick the same counter); exhaustion and proven infeasibility are reported separately, and neither leaves a reservation. Cross-pool reservations share physical slots with local jobs, so local `reserve`/`claim_guard` cannot use a slot already held. A pool that is draining accepts no cross-pool reservation and cannot set or claim a guard; a pool holding a guard spec or cross-pool occupancy must have it cleared/released before a drain may begin (`DrainConflict`). Local job identity is independent of cross-pool identity even when the names match.

### Crash safety and recovery

Cross-pool reservations and releases take effect as a whole job. A local job cannot use a slot that is still being released. If the coordination result fully committed, recovery finishes it; a normal failure withdraws its preparation and occupancy before returning. If a process dies before the final commit, `Federation.placement` never exposes a partial job. While a prepared slot remains in a pool, any local allocation counts it; pools without such preparation still take ordinary local work normally. `Federation.recover()` is called by a restarted process: it clears unfinished preparations and keeps fully-applied jobs and all other reservations. It is idempotent and returns `None`. It must not undo a live process's in-flight change; when an unresolved change exists, a new cross-pool change must recover first (`FederationConflict`).

`checkpoint` is an optional no-argument callable used to reproduce process failure locally. During a cross-pool reserve it is called once, after the first pool's chosen slots are prepared but before the next pool accepts and before the complete job is published; the preparation may be an uncommitted transaction or held-but-not-startable slots. A normal return lets the call proceed; a raised error withdraws the preparation and propagates. Use it only to exit synchronously or inject failure — never to call back into the scheduler.

### What the demo shows

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from gang import (FederatedMember, Federation, GuardBlocked, Member,
                  Scheduler, Worker)

east_workers = (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2))
west_workers = (Worker('w1', 'r1', 2),)
guard = (Member('signal', 2, ('e1', 'e2')), Member('router', 1, ('e2',)))
narrow = (FederatedMember('compute', 1, (('east', 'e1'),)),
          FederatedMember('feed', 1, (('west', 'w1'),)))
wide = (FederatedMember('compute', 1, (('east', 'e1'), ('east', 'e2'))),
        FederatedMember('feed', 1, (('west', 'w1'),)))

with TemporaryDirectory() as temp:
    east = Scheduler(Path(temp) / 'east.db', east_workers)
    west = Scheduler(Path(temp) / 'west.db', west_workers)
    fed = Federation(Path(temp) / 'coord.db', {'east': east, 'west': west})

    fed.reserve('burst', narrow, spread=True)   # admissible before a guard
    fed.release('burst')

    east.set_guard(guard, spread=True)
    try:
        fed.reserve('burst', narrow, spread=True)
    except GuardBlocked:
        print('guard changed the cross-pool layout')

    print(fed.reserve('burst', wide, spread=True))   # compute moves to east/e2
    print(east.claim_guard('emergency'))             # signal + router still start

    # After a crash between the two staging steps, recovery frees the leftovers.
    fresh = Federation(Path(temp) / 'coord.db', {
        'east': Scheduler(Path(temp) / 'east.db', east_workers),
        'west': Scheduler(Path(temp) / 'west.db', west_workers)})
    fresh.recover()
```

Run `python3 -B federation_demo.py`; it also starts a child process that exits at the checkpoint and reopens the pools afterwards.

## Draining a running worker


A worker that must go offline is *drained*. Registered jobs keep running while their members are migrated to other eligible workers through `START`/`STOP` actions that an executor confirms.

- `Scheduler.begin_drain(worker, profiles)` registers the drain. Each profile maps a job to
  `{"members": ..., "spread": ..., "min_running": ...}`. At most three jobs and six members may
  be registered; member names and slot counts must match the reserved layout. `min_running`
  (1..member count) is the logical running-member floor maintained throughout the drain. The
  target worker stops accepting reservations and new replicas, while keeping its current
  occupancy until it is released. Only one drain may be active per library.
- `Scheduler.next_action(worker)` returns the next `{"id", "kind", "job", "member", "worker"}`
  action, or `None` when the drain is finished. A `START` reserves its target physical slots
  when it is issued; a `STOP` keeps its source occupied until confirmed. Repeated calls, or a
  second process reopening the database, receive the same outstanding action.
- `Scheduler.ack_action(worker, action_id, *, ok=True)` reports the executor's boolean result.
  The first confirmation returns `True`; re-sending the latest action with the same result
  returns `False`; any mismatched or unknown acknowledgement raises `DrainConflict`. A failed
  `START` releases its target reservation; a failed `STOP` leaves the source running.
- `Scheduler.drain_status(worker)` returns `{"state", "pending", "holds"}`. Each hold is a
  `live`, `starting` or `retiring` replica with its `job`, `member`, `worker` and `slots`.

New jobs still arrive through `reserve`. A reservation is admitted only when a complete
physical layout exists **and** that layout leaves the drain completable through legal actions.
If every fitting layout strands the drain, `reserve` raises `DrainBlocked` (a subclass of
`NoPlacement`) without reserving anything; ordinary physical shortage still raises plain
`NoPlacement`. Retiring replicas, unacknowledged `START` targets and allocated slots all count
toward capacity. Releasing a job registered to an active drain raises `DrainConflict`; once the
drain finishes the worker stays disabled in that library.

### Minimal drain example

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from gang import DrainBlocked, Member, Scheduler, Worker

workers = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
with TemporaryDirectory() as temp:
    scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
    scheduler.reserve('training',
                      (Member('compute', 2, ('a', 'b')), Member('coordinator', 1, ('c',))))

    # 1. Register the drain of worker a.
    scheduler.begin_drain('a', {'training': {
        'members': (Member('compute', 2, ('a', 'b')), Member('coordinator', 1, ('c',))),
        'spread': False, 'min_running': 1}})

    # 2. A new job that would strand the drain is rejected with no reservation.
    try:
        scheduler.reserve('blocker', (Member('m', 1, ('b',)),))
    except DrainBlocked:
        print('blocker rejected; partial reservation:', scheduler.placement('blocker'))

    # 3. Drive the drain: fetch, confirm and re-fetch the same action until None.
    while True:
        action = scheduler.next_action('a')
        if action is None:
            break
        print('action:', action)
        assert scheduler.ack_action('a', action['id'], ok=True) is True
        # Re-fetching the just-confirmed action with the same result is a harmless dup.
        assert scheduler.ack_action('a', action['id'], ok=True) is False

    print('final layout:', scheduler.placement('training'))   # compute -> b
```

Run it with `python3 -B drain_demo.py`.

## Run locally

Python 3.9+ and its standard-library SQLite module. The demo uses synthetic workers and a temporary reservation database.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
.venv/bin/python -B drain_demo.py
.venv/bin/python -B federation_demo.py
```

Expected demonstration output

```text
layout=cpu-a,cpu-b second_gang=rejected partial_slots=0 released_then_admitted=true
```

`federation_demo.py` prints which pool each member landed in, whether the guard
changed the cross-pool layout, and that recovery exposes no half burst:

```text
first=compute@east/e1,feed@west/w1
guard_changed_layout=True
wide=compute@east/e2,feed@west/w1
claim=router@e2,signal@e1
half_burst_visible={}
recovered=compute@east/e2,feed@west/w1
```
