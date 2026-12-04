# Atomic gang placement

`Scheduler.reserve(job, members, spread=...)` places every member of a multi-worker workload against current capacity. Each member declares a slot count and can restrict its eligible workers. Rack spread uses at most one member per rack. The solver retries earlier choices if a later member cannot fit. The selected assignments and reserved capacity become visible in a single SQLite transaction. Failed searches and reservation writes leave no partial placement. `release(job)` frees the whole layout.

The fixed worker catalog supports up to 16 workers and 12 members per request. Search takes up to 50,000 candidate visits and reports exhaustion separately in its error message. A reservation is an allocation decision for the caller to use. The scheduler does not launch or monitor jobs. Coordinate job IDs with the caller and release capacity after termination.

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
```

Expected demonstration output

```text
layout=cpu-a,cpu-b second_gang=rejected partial_slots=0 released_then_admitted=true
```
