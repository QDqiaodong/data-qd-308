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

## Launching a reserved group

An ordinary `reserve` only allocates slots; it does not prepare physical resources. A
*launch* is the whole-group handoff from a plain reservation to the process, endpoints and
other start resources on each worker. It binds the reservation's current members and workers
and never changes the layout or slot count. Each worker agent prepares/discards resources
through pull actions and idempotent acknowledgements, and the coordinator starts the job only
from one complete start list.

- `Scheduler.begin_launch(job)` returns a non-empty, never-reused `launch_id` for an existing
  plain reservation. Input errors, a missing plain reservation, a second record for the same
  reservation, or a fifth live record in one library raise `ValueError`. A library keeps at
  most four launch records; each reservation has at most one. Releasing the original
  reservation deletes its record once its cleanup has finished, and reserving the same name
  again yields a fresh `launch_id`.
- `Scheduler.connect_launch_worker(launch_id, worker, generation, held)` registers the worker
  agent. `generation` is an integer in `[1, 1_000_000_000]` and strictly increases per launch
  and worker; before reporting a new generation the worker stops the old agent from making
  new physical changes. `held` is `{member: handle}` listing every preparation resource that
  actually still exists on that worker for members placed there (at most one non-empty string
  per member, unique per worker). The first report or a higher generation returns `True`;
  re-reporting the current generation with the same `held` returns `False` and does not roll
  back later operations. A different `held` for the current generation, or an older
  generation, raises `LaunchConflict`. After a new generation the old generation's pending
  operations and confirmations can no longer change state: an unchanged confirmed handle may
  be inherited, any other reported resource must be discarded before the member is prepared
  again, and unreported resources are treated as gone.
- `Scheduler.next_launch_action(launch_id, worker, generation)` returns the next
  `{"id", "kind", "member", "handle"}` (`kind` is `PREPARE` or `DISCARD`; `handle` is `None`
  for `PREPARE` and the real handle for `DISCARD`), or `None` when nothing can be issued.
  Each worker has at most one outstanding action at a time; an unacknowledged action is
  returned unchanged on repeat calls, including from a reopened SQLite connection.
- `Scheduler.ack_launch_action(launch_id, worker, generation, action_id, *, ok, handle=None)`
  records the result. The first confirmation returns `True`. A successful `PREPARE` must carry
  a new resource handle; anything else leaves `handle` empty. A failed preparation means no
  resource remains and may be retried; a failed cleanup means the resource is still there and
  its `DISCARD` is driven again. Re-sending the current generation's latest confirmed action
  with the identical result returns `False`; other older actions, older generations, the wrong
  worker, unknown identities, or an opposite result raise `LaunchConflict`. Malformed input
  raises `ValueError`. Agents deduplicate by action id; a process that is not yet ready does
  not run the job itself.

### Claiming the start list

`Scheduler.open_launch(launch_id)` is the coordinator's single entry point. While any member
is not ready or any action is still awaiting acknowledgement it returns `None`. Once every
member of the group is ready at each worker's current generation it atomically returns the
complete `{"job", "launch_id", "members": {member: {"worker", "generation", "handle"}}}`. All
handles in that list are usable current-generation resources. Later `open_launch` calls return
the same frozen list; agents that try to re-register or re-acknowledge that record afterwards
raise `LaunchConflict`. This is the handoff point: the caller that received the list now owns
running, exiting and eventually releasing the job. The scheduler does not take over the
process.

### Abandoning a launch

`Scheduler.cancel_launch(launch_id)` returns `None`. It never issues a start list and issues
no new `PREPARE` actions. A preparation already issued may still succeed later; whichever
resource it leaves behind must then be discarded. The cancellation finishes only after every
known resource has been cleaned up and no unresolved preparation remains. Repeat cancels
return `None`; a launch that already produced a start list cannot be cancelled, and
`open_launch` during/after cancellation raises `LaunchConflict`.

`release(job)` on a reservation whose launch is preparing or whose cleanup is unfinished
raises `LaunchConflict`; after the cancellation completes the original `release` returns the
whole group's slots as usual. `open_launch` after a start list is authoritative, so an opened
record no longer blocks the original `release`/drain capability. Preparing/cancelling records
and live workers are mutually exclusive: `begin_launch` while a drain is in progress raises
`LaunchConflict`, and `begin_drain` while a launch is preparing or cancelling raises the same
error. Launch state lives in the same SQLite library and survives process restarts. Local,
guard, timed-window and cross-pool reservations keep their existing behaviour; only ordinary
local reservations gain a launch entry point.

## Timed windows and backfill

A pool keeps its own integer-tick clock, starting at 0 and ranging through
1,000,000,000. `Scheduler.advance_time(now)` is the only way to move it:
repeating the current tick is allowed and returns `None`, while going backwards
or out of range raises `ValueError`. Every window below is half-open
`[start, end)`; the caller runs inside a window and stops holding slots at its
right boundary, and the next window may only start after the previous one's
successful acknowledgement. Clock and all timeline state live in the same
SQLite library and survive process restarts.

### Fixed group reservations

`Scheduler.reserve_window(job, members, *, start, end, spread=False)` reserves a
fixed-window job from `start` to `end` (`start >= now`, `end > start`) and
returns the same `{member: worker}` mapping as an ordinary reservation. Each
member keeps one worker for the whole window, using the same `Member`,
eligibility, slot and rack-`spread` rules as `reserve`. Every used worker must
offer the required slots throughout the whole window; if no single complete
layout covers every tick, `NoPlacement` is raised (or `SearchBudgetExhausted`
when the shared 50,000-candidate budget runs out).

`Scheduler.window_placement(job)` returns that identical mapping from
reception until the window end; an unknown or expired window returns `{}`. An
ordinary indefinite `reserve` already takes received-but-not-started windows
into account: it keeps searching until it finds a complete layout that never
collides with any received window, so an unbounded reservation cannot pre-empt
a calibration slot. Ordinary and window jobs may share a name; a fixed job's
name becomes reusable once its window expires. Ordinary `placement`/`release`
continue to handle plain reservations.

### Backfill jobs with checkpoints and failure replanning

`Scheduler.plan_backfill(job, members, *, earliest, deadline, work, checkpoint,
spread=False)` schedules background work of `work` integer ticks (1..256)
inside `now <= earliest < deadline`. `checkpoint` is the extra tick cost of
writing one checkpoint (1..256), or `None` to forbid splitting. The plan is
either one continuous segment, or — when checkpoints are allowed — two
positive-work segments: the first segment's checkpoint keeps its whole layout,
counts toward the segment length but not toward the work, and the second
segment may use a different layout that crosses an occupied gap. Every segment
satisfies the same eligibility, whole-group slot, real-interval and rack rules
as a fixed window. On success it returns
`{"state": "planned", "attempt": 1, "remaining": work, "segments": [...]}`,
where each segment is `{"start", "end", "work", "placement"}` ordered by time;
`backfill_status(job)` returns the same structure, or `None` for an unknown
job. Once received, a plan's intervals and layouts are protected like fixed
windows.

`Scheduler.report_backfill(job, attempt, segment, *, ok)` confirms a segment
(numbered from 0 within the attempt) in order; the clock must be at or past the
segment's end. The first confirmation returns `True`; re-sending an already
confirmed segment with the same result inside the same attempt returns
`False`. An old attempt, an out-of-order or premature acknowledgement, an
opposite result, or an acknowledgement in a non-`planned` state raises
`TimelineConflict`. A success deducts the segment's `work` from `remaining`;
when all segments are confirmed the state becomes `done`. A failure keeps the
work (no deduction), preserves progress confirmed earlier, cancels the segments
that had not run, and sets the state to `failed`. No other job's intervals
change, and a failure without checkpoint support saves no half-segment
progress.

`Scheduler.retry_backfill(job, *, earliest, deadline)` only accepts a `failed`
job and replans its `remaining` work with the original members, rack and
checkpoint parameters, keeping the confirmed progress; `attempt` increases
strictly. If nothing fits, the failure state and progress are kept unchanged.
`Scheduler.discard_backfill(job)` only removes `done`/`failed` records
(returning `None`); any other state raises `TimelineConflict`, and records
otherwise persist until explicitly discarded. Unexpired fixed windows plus
not-yet-discarded backfill records share one 16-entry namespace; invalid
arguments, duplicate names and reaching the cap raise `ValueError`.

### Minimal operation sequence

Advancing the clock, confirming a failed segment and replanning takes only
these public calls:

```python
from tempfile import TemporaryDirectory
from pathlib import Path
from gang import Member, Scheduler, Worker

with TemporaryDirectory() as temp:
    s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
    # A fixed calibration window occupies both slots of a on [4, 7).
    s.reserve_window('calibration', (Member('probe', 2, ('a',)),), start=4, end=7)
    # Five work ticks, one tick may be spent writing a checkpoint.
    plan = s.plan_backfill('scavenger', (Member('s', 2, ('a',)),),
                           earliest=0, deadline=16, work=5, checkpoint=1)
    # Confirm segments in order; advance the clock to each segment end first.
    for seq, segment in enumerate(plan['segments']):
        s.advance_time(segment['end'])
        ok = seq != len(plan['segments']) - 1      # let the last segment fail
        assert s.report_backfill('scavenger', plan['attempt'], seq, ok=ok) is True
    failed = s.backfill_status('scavenger')        # state == 'failed', progress kept
    # Reopen the library any time; the remaining work is durable.
    s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
    retried = s.retry_backfill('scavenger', earliest=16, deadline=32)
    for seq, segment in enumerate(retried['segments']):
        s.advance_time(segment['end'])
        assert s.report_backfill('scavenger', retried['attempt'], seq, ok=True) is True
    assert s.backfill_status('scavenger')['state'] == 'done'
    assert s.discard_backfill('scavenger') is None
```

### Coexistence with drains, guards and federations

A pool that is draining, holds an emergency guard spec, or has joined a
cross-pool `Federation` rejects new fixed windows and new backfill plans or
retries with `TimelineConflict`. Conversely, while a pool has unfinished timed
occupancy (an unexpired window or a `planned` backfill), starting a drain,
setting/claiming a guard or joining a federation raises the same error. Workers
already disabled by a drain stay disabled. A library that never uses timed
occupancy behaves exactly as before, and old database files open and migrate
transparently.

## Run locally

Python 3.9+ and its standard-library SQLite module. The demo uses synthetic workers and a temporary reservation database.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B test_launch.py
.venv/bin/python -B demo.py
.venv/bin/python -B drain_demo.py
.venv/bin/python -B federation_demo.py
.venv/bin/python -B window_acceptance.py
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
