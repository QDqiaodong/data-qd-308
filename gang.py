"""Place an entire multi-worker job before committing any slot reservations.

The scheduler also supports draining a worker: registered jobs are migrated to
other eligible workers through START/STOP actions that an executor confirms.
Physical slot occupancy (including unacknowledged START targets and retiring
copies) is tracked in ``copies``; ``placements`` keeps the durable anchor of
each logical member.
"""
import copy
import fcntl
import hashlib
import json
import os
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass

SEARCH_BUDGET = 50_000


@dataclass(frozen=True)
class Worker:
    name: str
    rack: str
    slots: int


@dataclass(frozen=True)
class Member:
    name: str
    slots: int
    eligible: tuple = ()


@dataclass(frozen=True)
class FederatedMember:
    name: str
    slots: int
    eligible: tuple = ()


class NoPlacement(ValueError):
    pass


class SearchBudgetExhausted(NoPlacement):
    """The per-call candidate inspection budget was used up."""


class DrainBlocked(NoPlacement):
    """A physical layout exists, but every option strands the active drain."""


class GuardBlocked(NoPlacement):
    """A physical layout exists, but every option breaks the guard spec."""


class FabricBlocked(NoPlacement):
    """A slot layout exists, but no set of link paths can carry the flows."""


class FabricConflict(Exception):
    """A fabric operation conflicts with a pending or unfinished change."""


class DrainConflict(Exception):
    """A drain registration, query or acknowledgement is not permitted."""


class FederationConflict(Exception):
    """Another cross-pool change is still executing, or a pending one exists."""


class TimelineConflict(Exception):
    """A fixed-window or backfill timeline rule rejects the operation."""


class LaunchConflict(Exception):
    """A launch handoff, worker generation or action acknowledgement conflicts."""


class CheckpointConflict(Exception):
    """A checkpoint takeover, save, pause, resume or read conflicts with state."""


MAX_TICK = 1_000_000_000
TIMELINE_LIMIT = 16
LAUNCH_LIMIT = 4
MAX_GENERATION = 1_000_000_000
CHECKPOINT_BLOCK_SIZE = 4096
CHECKPOINT_MAX_BLOCKS = 16
CHECKPOINT_MAX_STEP = 1_000_000_000
CHECKPOINT_SPACE_HEADROOM = 8192


class _Budget:
    def __init__(self, limit=SEARCH_BUDGET):
        self.n = limit

    def tick(self):
        self.n -= 1
        if self.n < 0:
            raise SearchBudgetExhausted('placement search budget exhausted')


class _State:
    """Mutable planner state: copies, anchors, physical usage and drain config."""

    def __init__(self, workers, anchors, copies, jobs, drain_worker, extra_usage=None):
        self.workers = workers          # name -> (rack, capacity)
        self.anchors = anchors          # (job, member) -> anchor worker
        self.copies = copies            # (job, member) -> [[worker, slots, role], ...]
        self.jobs = jobs                # job -> config dict
        self.W = drain_worker
        self.usage = {name: 0 for name in workers}
        for rows in copies.values():
            for worker, slots, _ in rows:
                self.usage[worker] += slots
        for worker, slots in (extra_usage or {}).items():
            if worker in self.usage:
                self.usage[worker] += slots

    def solved(self):
        for job, cfg in self.jobs.items():
            for member in cfg['members']:
                rows = self.copies[(job, member)]
                if any(worker == self.W for worker, _, _ in rows):
                    return False
                if len(rows) != 1 or rows[0][2] != 'live' or rows[0][0] != self.anchors[(job, member)]:
                    return False
        return True

    def _live_racks(self, job):
        cfg = self.jobs[job]
        return {self.workers[worker][0]
                for member in cfg['members']
                for worker, _, role in self.copies[(job, member)] if role == 'live'}

    def candidates(self):
        acts = []
        for job, cfg in self.jobs.items():
            live_count = sum(1 for member in cfg['members']
                             if any(role == 'live' for _, _, role in self.copies[(job, member)]))
            for member, slots in cfg['members'].items():
                rows = self.copies[(job, member)]
                roles = {role: worker for worker, _, role in rows}
                anchor = self.anchors[(job, member)]
                retiring_host = roles.get('retiring')
                if retiring_host is not None:
                    # A replaced source copy still waits for its confirmed STOP.
                    acts.append(('STOP', job, member, retiring_host, slots))
                    continue
                # A failed STOP can leave a non-anchor live extra replica; it still has
                # to leave before the member settles on a single logical copy.
                extra_live = [worker for worker, _, role in rows
                              if role == 'live' and worker != anchor]
                for host in extra_live:
                    acts.append(('STOP', job, member, host, slots))
                if extra_live:
                    continue
                sole_live = len(rows) == 1 and rows[0][2] == 'live'
                if sole_live and rows[0][0] == self.W and live_count - 1 >= cfg['min_running']:
                    # Stop-before-start is only legal if a restart target exists.
                    restartable = any(
                        dst != self.W and dst in self.workers
                        and self.usage[dst] + slots <= self.workers[dst][1]
                        and (not cfg['spread'] or self.workers[dst][0] not in self._live_racks_without(job, member))
                        for dst in cfg['eligible'][member])
                    if restartable:
                        acts.append(('STOP', job, member, rows[0][0], slots))
                # A START restores a withdrawn member, or adds one extra replica while a
                # live source keeps running. At most one extra replica per member.
                if 'starting' not in roles and len(rows) <= 1:
                    for dst in cfg['eligible'][member]:
                        if dst == self.W or dst not in self.workers:
                            continue
                        if any(worker == dst for worker, _, _ in rows):
                            continue
                        if self.usage[dst] + slots > self.workers[dst][1]:
                            continue
                        if cfg['spread'] and self.workers[dst][0] in self._live_racks(job):
                            continue
                        acts.append(('START', job, member, dst, slots))
        acts.sort(key=lambda a: (a[0], a[1], a[2], a[3]))
        return acts

    def _live_racks_without(self, job, member):
        cfg = self.jobs[job]
        return {self.workers[worker][0]
                for other in cfg['members']
                if other != member
                for worker, _, role in self.copies[(job, other)] if role == 'live'}

    def apply(self, act):
        kind, job, member, worker, slots = act
        rows = self.copies[(job, member)]
        if kind == 'START':
            rows.append([worker, slots, 'live'])
            self.usage[worker] += slots
            old_anchor = self.anchors[(job, member)]
            for row in rows:
                if row[0] == old_anchor and row[2] == 'live':
                    row[2] = 'retiring'
            self.anchors[(job, member)] = worker
            return ('START', job, member, worker, slots, old_anchor)
        # STOP success: retiring copy leaves, or a sole live copy is withdrawn.
        for index, row in enumerate(rows):
            if row[0] == worker and row[2] in ('retiring', 'live'):
                del rows[index]
                self.usage[worker] -= slots
                return ('STOP', job, member, worker, slots, row[2])
        raise AssertionError('planned STOP lost its copy')

    def find_path(self, budget):
        # Two memoization layers keep the search both complete and loop-free:
        #  * ``on_path`` keys on the logical layout (copies + anchors) only. Reaching the
        #    same logical state again on one path is a cycle with no net progress, so the
        #    loop is cut even though transient physical usage differs along the way.
        #  * ``unsolvable`` keys on the full state including physical usage, so a state
        #    proven dead under one capacity context is never reused in another.
        unsolvable = set()
        on_path = set()
        depth_limit = 400

        def snapshot():
            return (copy.deepcopy(self.copies), dict(self.anchors), dict(self.usage))

        def restore(snap):
            copies, anchors, usage = snap
            self.copies = copy.deepcopy(copies)
            self.anchors = dict(anchors)
            self.usage = dict(usage)

        def full_key():
            copies_key = tuple(sorted((job, member, worker, slots, role)
                                      for (job, member), rows in self.copies.items()
                                      for worker, slots, role in rows))
            anchors_key = tuple(sorted((job, member, host) for (job, member), host in self.anchors.items()))
            usage_key = tuple(sorted(self.usage.items()))
            return copies_key, anchors_key, usage_key

        def logical_key():
            return tuple(sorted((job, member, worker, slots, role)
                                for (job, member), rows in self.copies.items()
                                for worker, slots, role in rows))

        def dfs(depth):
            if self.solved():
                return []
            if depth >= depth_limit:
                return None
            full = full_key()
            if full in unsolvable:
                return None
            logical = logical_key()
            if logical in on_path:
                return None
            on_path.add(logical)
            for act in self.candidates():
                budget.tick()
                snap = snapshot()
                self.apply(act)
                path = dfs(depth + 1)
                restore(snap)
                if path is not None:
                    on_path.discard(logical)
                    return [act] + path
            on_path.discard(logical)
            unsolvable.add(full)
            return None

        return dfs(0)


def _guard_fits(catalog, free, members, spread, budget):
    """Can the full guard spec be placed in ``free`` slots of ``catalog``?"""
    options = {m.name: [(name, catalog[name][0]) for name in catalog
                        if free.get(name, 0) >= m.slots and (not m.eligible or name in m.eligible)]
               for m in members}
    ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
    used, racks = {}, set()

    def search(index):
        if index == len(ordered):
            return True
        member = ordered[index]
        for name, rack in options[member.name]:
            budget.tick()
            if used.get(name, 0) + member.slots > free.get(name, 0) or (spread and rack in racks):
                continue
            used[name] = used.get(name, 0) + member.slots
            if spread:
                racks.add(rack)
            if search(index + 1):
                return True
            if spread:
                racks.remove(rack)
            used[name] -= member.slots
        return False

    return search(0)


class Scheduler:
    def __init__(self, path, workers):
        self.path = path
        rows = sorted([(w.name, w.rack, w.slots) for w in workers])
        if (not rows or len(rows) > 16 or len({w[0] for w in rows}) != len(rows)
                or any(not name or not rack or type(slots) is not int or not 1 <= slots <= 1024
                       for name, rack, slots in rows)):
            raise ValueError('invalid worker catalog')
        with self._db(write=True) as db:
            db.execute('CREATE TABLE IF NOT EXISTS workers (name TEXT PRIMARY KEY, rack TEXT, slots INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS placements (job TEXT, member TEXT, worker TEXT, slots INTEGER, '
                       'PRIMARY KEY(job,member))')
            db.execute('CREATE TABLE IF NOT EXISTS copies (id INTEGER PRIMARY KEY AUTOINCREMENT, '
                       'job TEXT, member TEXT, worker TEXT, slots INTEGER, role TEXT)')
            db.execute('CREATE INDEX IF NOT EXISTS idx_copies_lookup ON copies(job, member)')
            db.execute('CREATE TABLE IF NOT EXISTS drains (worker TEXT PRIMARY KEY, state TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS drain_jobs (job TEXT PRIMARY KEY, min_running INTEGER, spread INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS drain_members (job TEXT, member TEXT, slots INTEGER, '
                       'eligible TEXT, PRIMARY KEY(job,member))')
            db.execute('CREATE TABLE IF NOT EXISTS drain_actions (drain_worker TEXT, seq INTEGER, job TEXT, '
                       'member TEXT, kind TEXT, worker TEXT, slots INTEGER, state TEXT, result INTEGER, '
                       'PRIMARY KEY(drain_worker,seq))')
            db.execute('CREATE TABLE IF NOT EXISTS guards (id INTEGER PRIMARY KEY CHECK(id=1), '
                       'spread INTEGER, members TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS fed_occupancy (job TEXT, member TEXT, worker TEXT, '
                       'slots INTEGER, coord TEXT, state TEXT, PRIMARY KEY(job,member))')
            db.execute('CREATE TABLE IF NOT EXISTS fed_pool_owner (id INTEGER PRIMARY KEY CHECK(id=1), '
                       'coord TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS clock (id INTEGER PRIMARY KEY CHECK(id=1), now INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS windows (job TEXT PRIMARY KEY, start INTEGER, '
                       'end INTEGER, spread INTEGER, members TEXT, placement TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS backfill_jobs (job TEXT PRIMARY KEY, attempt INTEGER, '
                       'state TEXT, work INTEGER, remaining INTEGER, checkpoint INTEGER, spread INTEGER, '
                       'members TEXT, confirmed INTEGER)')
            db.execute('CREATE TABLE IF NOT EXISTS backfill_segments (job TEXT, attempt INTEGER, seq INTEGER, '
                       'start INTEGER, end INTEGER, work INTEGER, placement TEXT, state TEXT, '
                       'PRIMARY KEY(job,attempt,seq))')
            # Launch handoff for an existing plain reservation: one record per job.
            db.execute('CREATE TABLE IF NOT EXISTS launches (launch_id TEXT PRIMARY KEY, job TEXT UNIQUE, '
                       'phase TEXT, opened TEXT, members TEXT, worker_state TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS launch_seq (id INTEGER PRIMARY KEY CHECK(id=1), '
                       'value INTEGER)')
            # Whole-group checkpoint takeover: one record per library while active.
            db.execute('CREATE TABLE IF NOT EXISTS checkpoints (job TEXT PRIMARY KEY, run TEXT UNIQUE, '
                       'state TEXT, step INTEGER, spread INTEGER, blocks_per_member INTEGER, '
                       'data_dir TEXT, members TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS checkpoint_blocks (job TEXT, member TEXT, '
                       'block_index INTEGER, digest TEXT, PRIMARY KEY(job, member, block_index))')
            db.execute('CREATE TABLE IF NOT EXISTS checkpoint_run_seq (id INTEGER PRIMARY KEY CHECK(id=1), '
                       'value INTEGER)')
            if not db.execute('SELECT 1 FROM clock LIMIT 1').fetchone():
                db.execute('INSERT INTO clock VALUES (1,0)')
            current = db.execute('SELECT * FROM workers ORDER BY name').fetchall()
            if current and current != rows:
                raise ValueError('worker catalog differs from stored catalog')
            if not current:
                db.executemany('INSERT INTO workers VALUES (?,?,?)', rows)
            # One-time migration for libraries written before drains existed.
            if not db.execute('SELECT 1 FROM copies LIMIT 1').fetchone() and not \
                    db.execute('SELECT 1 FROM drains LIMIT 1').fetchone():
                db.execute("INSERT INTO copies (job, member, worker, slots, role) "
                           "SELECT job, member, worker, slots, 'live' FROM placements")

    @contextmanager
    def _db(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    # ------------------------------------------------------------------ reserve
    def reserve(self, job, members, *, spread=False):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not 1 <= len(members) <= 12
                or len({m.name for m in members}) != len(members)
                or any(not isinstance(m.name, str) or not m.name or type(m.slots) is not int
                       or not 1 <= m.slots <= 1024 for m in members)
                or not isinstance(spread, bool)):
            raise ValueError('invalid gang')
        with self._db(write=True) as db:
            if db.execute('SELECT 1 FROM placements WHERE job=? LIMIT 1', (job,)).fetchone():
                raise ValueError('job already reserved')
            if db.execute('SELECT 1 FROM checkpoints WHERE job=? LIMIT 1', (job,)).fetchone():
                raise CheckpointConflict('job name is held by a checkpoint takeover')
            if self._fabric_job_exists(db, job):
                raise ValueError('job already reserved')
            active = db.execute("SELECT worker FROM drains WHERE state='draining'").fetchone()
            if not active:
                return self._reserve_plain(db, job, members, spread)
            return self._reserve_with_drain(db, job, members, spread, active[0])

    def _free_workers(self, db):
        blocked = {row[0] for row in db.execute('SELECT worker FROM drains')}
        rows = db.execute(
            'SELECT w.name, w.rack, '
            'w.slots '
            '- COALESCE((SELECT SUM(p.slots) FROM placements p WHERE p.worker=w.name), 0) '
            '- COALESCE((SELECT SUM(f.slots) FROM fed_occupancy f WHERE f.worker=w.name), 0) '
            'FROM workers w ORDER BY w.name').fetchall()
        fabric = self._fabric_worker_usage(db)
        now = self._now(db)
        peak = self._timeline_peak(db, now)
        return [(name, rack, -1 if name in blocked else free - fabric.get(name, 0) - peak.get(name, 0))
                for name, rack, free in rows]

    @staticmethod
    def _fabric_worker_usage(db):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fabric_jobs'"
                          ).fetchone():
            return {}
        usage = {}
        for raw in db.execute('SELECT placement, members FROM fabric_jobs'):
            usage_rows = Scheduler._usage_rows([raw])
            for worker, slots in usage_rows.items():
                usage[worker] = usage.get(worker, 0) + slots
        return usage

    @staticmethod
    def _usage_rows(rows):
        usage = {}
        for raw in rows:
            placement = json.loads(raw[0])
            slots = {item['name']: item['slots'] for item in json.loads(raw[1])}
            for member, worker in placement.items():
                usage[worker] = usage.get(worker, 0) + slots[member]
        return usage

    def _reserve_plain(self, db, job, members, spread):
        workers = self._free_workers(db)
        guard = self._load_guard(db)
        budget = _Budget()
        if guard is None:
            placement = self._solve(workers, members, spread, budget=budget)
            self._insert_reservation(db, job, members, placement)
            return placement
        placement, physical, guard_blocked = self._solve_guarded(
            workers, members, spread, guard, budget)
        if placement is None:
            if physical and guard_blocked:
                raise GuardBlocked('guard blocked by new reservation')
            raise NoPlacement('no complete layout fits')
        self._insert_reservation(db, job, members, placement)
        return placement

    def _reserve_with_drain(self, db, job, members, spread, drain_worker):
        state = self._load_state(db, drain_worker)
        guard = self._load_guard(db)
        blocked = {row[0] for row in db.execute('SELECT worker FROM drains')}
        options = {}
        for member in members:
            choices = []
            for name, (rack, _) in state.workers.items():
                if name in blocked:
                    continue
                eligible = member.eligible or tuple(state.workers)
                if name in eligible and state.usage[name] + member.slots <= state.workers[name][1]:
                    choices.append((name, rack))
            options[member.name] = choices
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        budget = _Budget()
        assignment, racks = {}, set()
        physical, drain_ok, guard_break = [], [], []

        def search(index):
            if index == len(ordered):
                physical.append(True)
                if state.find_path(budget) is None:
                    return False
                drain_ok.append(True)
                if guard is not None and not _guard_fits(
                        state.workers,
                        {name: (-1 if name in blocked else state.workers[name][1] - state.usage[name])
                         for name in state.workers},
                        guard[1], guard[0], budget):
                    guard_break.append(True)
                    return False
                return True
            member = ordered[index]
            for name, rack in options[member.name]:
                budget.tick()
                if state.usage[name] + member.slots > state.workers[name][1] or (spread and rack in racks):
                    continue
                state.usage[name] += member.slots
                state.copies[(job, member.name)] = [[name, member.slots, 'live']]
                state.anchors[(job, member.name)] = name
                assignment[member.name] = name
                if spread:
                    racks.add(rack)
                if search(index + 1):
                    return True
                if spread:
                    racks.remove(rack)
                del assignment[member.name]
                del state.anchors[(job, member.name)]
                del state.copies[(job, member.name)]
                state.usage[name] -= member.slots
            return False

        if search(0):
            self._insert_reservation(db, job, members, assignment)
            return assignment
        if not physical:
            raise NoPlacement('no complete layout fits')
        if guard is not None and drain_ok and guard_break:
            raise GuardBlocked('guard blocked by new reservation')
        raise DrainBlocked('drain blocked by new reservation')

    @staticmethod
    def _insert_reservation(db, job, members, placement):
        db.executemany('INSERT INTO placements VALUES (?,?,?,?)',
                       [(job, member.name, placement[member.name], member.slots) for member in members])
        db.executemany("INSERT INTO copies (job, member, worker, slots, role) VALUES (?,?,?,?,'live')",
                       [(job, member.name, placement[member.name], member.slots) for member in members])

    @staticmethod
    def _solve(workers, members, spread, *, budget=None):
        free = {name: slots for name, _, slots in workers}
        options = {m.name: [(name, rack) for name, rack, slots in workers
                            if slots >= m.slots and (not m.eligible or name in m.eligible)] for m in members}
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        assigned, racks = {}, set()
        if budget is None:
            budget = _Budget()

        def search(index):
            if index == len(ordered):
                return True
            member = ordered[index]
            for name, rack in options[member.name]:
                budget.tick()
                if free[name] < member.slots or (spread and rack in racks):
                    continue
                free[name] -= member.slots
                assigned[member.name] = name
                if spread:
                    racks.add(rack)
                if search(index + 1):
                    return True
                if spread:
                    racks.remove(rack)
                free[name] += member.slots
                del assigned[member.name]
            return False

        if not search(0):
            raise NoPlacement('no complete layout fits')
        return assigned

    @staticmethod
    def _solve_guarded(workers, members, spread, guard, budget):
        catalog = {name: (rack, slots) for name, rack, slots in workers}
        free = {name: slots for name, _, slots in workers}
        options = {m.name: [(name, rack) for name, rack, slots in workers
                            if slots >= m.slots and (not m.eligible or name in m.eligible)] for m in members}
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        assigned, racks = {}, set()
        physical, guard_blocked = [False], [False]
        guard_spread, guard_members = guard

        def search(index):
            if index == len(ordered):
                physical[0] = True
                if _guard_fits(catalog, free, guard_members, guard_spread, budget):
                    return dict(assigned)
                guard_blocked[0] = True
                return None
            member = ordered[index]
            for name, rack in options[member.name]:
                budget.tick()
                if free[name] < member.slots or (spread and rack in racks):
                    continue
                free[name] -= member.slots
                assigned[member.name] = name
                if spread:
                    racks.add(rack)
                found = search(index + 1)
                if found is not None:
                    return found
                if spread:
                    racks.remove(rack)
                free[name] += member.slots
                del assigned[member.name]
            return None

        result = search(0)
        return result, physical[0], guard_blocked[0]

    # ------------------------------------------------------------------- guards
    @staticmethod
    def _load_guard(db):
        row = db.execute('SELECT spread, members FROM guards WHERE id=1').fetchone()
        if not row:
            return None
        spread, raw = row
        members = tuple(Member(m['name'], m['slots'], tuple(m['eligible'])) for m in json.loads(raw))
        return bool(spread), members

    @staticmethod
    def _save_guard(db, members, spread):
        raw = json.dumps([{'name': m.name, 'slots': m.slots, 'eligible': list(m.eligible)}
                          for m in members])
        db.execute('INSERT OR REPLACE INTO guards (id, spread, members) VALUES (1,?,?)',
                   (int(spread), raw))

    def set_guard(self, members, *, spread=False):
        if members is not None:
            members = tuple(members)
            if (not 1 <= len(members) <= 12
                    or len({m.name for m in members}) != len(members)
                    or any(not isinstance(m.name, str) or not m.name or type(m.slots) is not int
                           or not 1 <= m.slots <= 1024 for m in members)
                    or not isinstance(spread, bool)):
                raise ValueError('invalid guard spec')
        elif not isinstance(spread, bool):
            raise ValueError('invalid guard spec')
        with self._db(write=True) as db:
            if members is None:
                db.execute('DELETE FROM guards')
                return None
            if self._has_live_timeline(db, self._now(db)):
                raise TimelineConflict('timed window occupancy must finish before an emergency spec')
            if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
                raise DrainConflict('cannot set a guard while draining')
            catalog = {row[0] for row in db.execute('SELECT name FROM workers')}
            if any(m.eligible and any(name not in catalog for name in m.eligible) for m in members):
                raise ValueError('unknown eligible worker')
            workers = self._free_workers(db)
            self._solve(workers, members, spread, budget=_Budget())
            self._save_guard(db, members, spread)
        return None

    def claim_guard(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db(write=True) as db:
            guard = self._load_guard(db)
            if guard is None:
                raise ValueError('no guard spec')
            if self._has_live_timeline(db, self._now(db)):
                raise TimelineConflict('timed window occupancy must finish before claiming a guard')
            if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
                raise DrainConflict('cannot claim a guard while draining')
            if (db.execute('SELECT 1 FROM placements WHERE job=? LIMIT 1', (job,)).fetchone()
                    or self._fabric_job_exists(db, job)):
                raise ValueError('job already reserved')
            workers = self._free_workers(db)
            placement = self._solve(workers, guard[1], guard[0], budget=_Budget())
            self._insert_reservation(db, job, guard[1], placement)
            db.execute('DELETE FROM guards')
        return placement

    # ------------------------------------------------------------- launch groups
    @staticmethod
    def _load_launch_row(db, launch_id):
        return db.execute('SELECT launch_id, job, phase, opened, members, worker_state '
                          'FROM launches WHERE launch_id=?', (launch_id,)).fetchone()

    @staticmethod
    def _load_launch_job_row(db, job):
        return db.execute('SELECT launch_id, job, phase, opened, members, worker_state '
                          'FROM launches WHERE job=?', (job,)).fetchone()

    @staticmethod
    def _validate_launch_identity(launch_id, worker, generation):
        if (not isinstance(launch_id, str) or not launch_id
                or not isinstance(worker, str) or not worker
                or type(generation) is not int or not 1 <= generation <= MAX_GENERATION):
            raise ValueError('invalid launch identity')

    @staticmethod
    def _validate_held(held):
        if not isinstance(held, dict):
            raise ValueError('invalid held resource map')
        for member, handle in held.items():
            if (not isinstance(member, str) or not member
                    or not isinstance(handle, str) or not handle):
                raise ValueError('invalid held resource map')
        if len(set(held.values())) != len(held):
            raise ValueError('resource handles must be unique within a worker')
        return dict(held)

    def _launch_state(self, row):
        members = json.loads(row[4])
        blob = json.loads(row[5])
        return {'launch_id': row[0], 'job': row[1], 'phase': row[2], 'opened': row[3],
                'members': members, 'seq': blob['seq'], 'workers': blob['workers']}

    def _save_workers(self, db, state):
        db.execute('UPDATE launches SET worker_state=? WHERE launch_id=?',
                   (json.dumps({'seq': state['seq'], 'workers': state['workers']}, sort_keys=True),
                    state['launch_id']))

    @staticmethod
    def _launch_has_pending(state):
        return any(slot['acked'] is None for holder in state['workers'].values()
                   for slot in holder['actions'].values())

    @staticmethod
    def _launch_settled(state):
        for holder in state['workers'].values():
            if holder['held']:
                return False
            if any(slot['acked'] is None for slot in holder['actions'].values()):
                return False
        return True

    @staticmethod
    def _launch_ready_name(state, holder, name):
        """Return the handle a member can start with in the holder's current generation."""
        record = state['members'][name]
        if record['worker'] != holder['worker'] or holder['current'] is None:
            return None
        handle = holder['confirmed'].get(name)
        if handle is None or holder['held'].get(name) != handle:
            return None
        if any(slot['acked'] is None and slot['member'] == name
               for slot in holder['actions'].values()):
            return None
        return handle

    def _launch_plan(self, state):
        members_out = {}
        for name, record in state['members'].items():
            holder = state['workers'].get(record['worker'])
            if holder is None or holder['current'] is None:
                return None
            handle = self._launch_ready_name(state, holder, name)
            if handle is None:
                return None
            members_out[name] = {'worker': record['worker'],
                                 'generation': holder['current'], 'handle': handle}
        return {'job': state['job'], 'launch_id': state['launch_id'], 'members': members_out}

    def _new_action(self, state, holder, kind, member, *, handle=None, acked=None,
                    result_handle=None, slotstate='pending'):
        state['seq'] += 1
        action_id = f'{state["launch_id"]}-{state["seq"]}'
        slot = {'id': action_id, 'kind': kind, 'member': member, 'handle': handle,
                'acked': acked, 'result_handle': result_handle, 'state': slotstate}
        holder['actions'][action_id] = slot
        return slot

    def begin_launch(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db(write=True) as db:
            rows = db.execute('SELECT member, worker, slots FROM placements WHERE job=? '
                              'ORDER BY member', (job,)).fetchall()
            if not rows:
                if self._fabric_job_exists(db, job):
                    raise LaunchConflict('a network job cannot join a launch group')
                raise ValueError('no plain reservation for job')
            if db.execute('SELECT 1 FROM checkpoints WHERE job=? LIMIT 1', (job,)).fetchone():
                raise CheckpointConflict('a checkpoint takeover cannot use the launch path')
            if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
                raise LaunchConflict('a drain is in progress')
            if db.execute('SELECT 1 FROM launches WHERE job=?', (job,)).fetchone():
                raise ValueError('job already has a launch record')
            if db.execute('SELECT COUNT(*) FROM launches').fetchone()[0] >= LAUNCH_LIMIT:
                raise ValueError('launch record limit reached')
            counter = db.execute('SELECT value FROM launch_seq WHERE id=1').fetchone()
            value = counter[0] + 1 if counter else 1
            db.execute('INSERT OR REPLACE INTO launch_seq VALUES (1,?)', (value,))
            launch_id = f'L{value}'
            members = {member: {'worker': worker} for member, worker, _ in rows}
            workers = {}
            for worker in sorted({worker for _, worker, _ in rows}):
                workers[worker] = {'worker': worker, 'current': None, 'confirmed': {},
                                   'held': {}, 'actions': {}, 'last': None}
            state = {'launch_id': launch_id, 'job': job, 'phase': 'preparing', 'opened': None,
                     'members': members, 'seq': 0, 'workers': workers}
            db.execute('INSERT INTO launches VALUES (?,?,?,?,?,?)',
                       (launch_id, job, 'preparing', None, json.dumps(members, sort_keys=True),
                        json.dumps({'seq': 0, 'workers': workers}, sort_keys=True)))
        return launch_id

    def _rewrite_worker_generation(self, state, holder, generation, held, carrier):
        """Install a worker generation and derive its fresh action set.

        ``held`` is the complete set of physical resources the worker says still
        exists.  Anything not reported is treated as gone.  A confirmed handle
        reported unchanged may be adopted; any other reported resource must be
        physically removed before that member can be prepared again.
        """
        previous = dict(holder['confirmed'])
        local = [name for name, record in state['members'].items()
                 if record['worker'] == holder['worker']]
        holder['current'] = generation
        holder['confirmed'] = {}
        holder['held'] = {}
        holder['actions'] = {}
        holder['last'] = None
        for name in local:
            if name in held:
                handle = held[name]
                if carrier and previous.get(name) == handle:
                    # The old generation already confirmed this exact resource: adopt it.
                    self._new_action(state, holder, 'PREPARE', name, handle=handle,
                                     acked='ok', result_handle=handle, slotstate='done')
                    holder['confirmed'][name] = handle
                else:
                    # An unconfirmed or different physical resource must be removed first.
                    self._new_action(state, holder, 'DISCARD', name, handle=handle)
                holder['held'][name] = handle
            elif carrier:
                self._new_action(state, holder, 'PREPARE', name)

    def connect_launch_worker(self, launch_id, worker, generation, held):
        self._validate_launch_identity(launch_id, worker, generation)
        held = self._validate_held(held)
        with self._db(write=True) as db:
            row = self._load_launch_row(db, launch_id)
            if row is None:
                raise LaunchConflict('unknown launch')
            state = self._launch_state(row)
            if state['phase'] in ('opened', 'cancelled'):
                raise LaunchConflict('the launch no longer accepts a worker')
            holder = state['workers'].get(worker)
            if holder is None:
                raise LaunchConflict('unknown worker for this launch')
            owning = {name for name, record in state['members'].items()
                      if record['worker'] == worker}
            if any(member not in owning for member in held):
                raise ValueError('held member is not placed on this worker')
            if holder['current'] is not None and generation < holder['current']:
                raise LaunchConflict('stale worker generation')
            if holder['current'] == generation:
                if held != holder['held']:
                    raise LaunchConflict('held resources changed for the current generation')
                return False
            self._rewrite_worker_generation(state, holder, generation, held,
                                            carrier=state['phase'] == 'preparing')
            self._save_workers(db, state)
        return True

    def next_launch_action(self, launch_id, worker, generation):
        self._validate_launch_identity(launch_id, worker, generation)
        with self._db(write=True) as db:
            row = self._load_launch_row(db, launch_id)
            if row is None:
                raise LaunchConflict('unknown launch')
            state = self._launch_state(row)
            holder = state['workers'].get(worker)
            if holder is None:
                raise LaunchConflict('unknown worker for this launch')
            if holder['current'] != generation:
                raise LaunchConflict('generation is not current')
            if state['phase'] in ('opened', 'cancelled'):
                return None
            issued = [slot for slot in holder['actions'].values()
                      if slot['acked'] is None and slot['state'] == 'issued']
            if issued:
                slot = min(issued, key=lambda s: s['id'])
            else:
                pending = [slot for slot in holder['actions'].values()
                           if slot['acked'] is None and slot['state'] == 'pending']
                if not pending:
                    return None
                slot = min(pending, key=lambda s: s['id'])
                slot['state'] = 'issued'
                self._save_workers(db, state)
            handle = slot['handle'] if slot['kind'] == 'DISCARD' else None
            return {'id': slot['id'], 'kind': slot['kind'], 'member': slot['member'],
                    'handle': handle}

    def _resolve_discard(self, state, holder, slot, ok):
        member = slot['member']
        if ok:
            slot.update(acked='ok', result_handle=None, handle=None, state='done')
            holder['held'].pop(member, None)
            if state['phase'] == 'preparing':
                self._new_action(state, holder, 'PREPARE', member)
        else:
            # The physical resource is still present; keep driving its cleanup.
            slot.update(acked='failed', result_handle=None, state='failed')
            self._new_action(state, holder, 'DISCARD', member, handle=slot['handle'])

    def _resolve_prepare(self, state, holder, slot, ok, handle):
        member = slot['member']
        if ok:
            slot.update(acked='ok', handle=handle, result_handle=handle, state='done')
            holder['held'][member] = handle
            holder['confirmed'][member] = handle
            if state['phase'] == 'cancelling':
                # The resource now exists and must be removed before cancellation ends.
                self._new_action(state, holder, 'DISCARD', member, handle=handle)
        else:
            slot.update(acked='failed', result_handle=None, handle=None, state='failed')
            holder['held'].pop(member, None)
            holder['confirmed'].pop(member, None)
            if state['phase'] == 'preparing':
                self._new_action(state, holder, 'PREPARE', member)

    def ack_launch_action(self, launch_id, worker, generation, action_id, *, ok, handle=None):
        if (not isinstance(launch_id, str) or not launch_id
                or not isinstance(worker, str) or not worker
                or type(generation) is not int or not 1 <= generation <= MAX_GENERATION
                or not isinstance(action_id, str) or not action_id
                or not isinstance(ok, bool)
                or (handle is not None and (not isinstance(handle, str) or not handle))):
            raise ValueError('invalid launch acknowledgement')
        with self._db(write=True) as db:
            row = self._load_launch_row(db, launch_id)
            if row is None:
                raise LaunchConflict('unknown launch')
            state = self._launch_state(row)
            holder = state['workers'].get(worker)
            if holder is None:
                raise LaunchConflict('unknown worker for this launch')
            if holder['current'] != generation:
                raise LaunchConflict('generation is not current')
            slot = holder['actions'].get(action_id)
            if slot is None:
                raise LaunchConflict('unknown action')
            if state['phase'] in ('opened', 'cancelled'):
                raise LaunchConflict('the launch no longer accepts acknowledgements')
            result = [action_id, ok, handle]
            if slot['acked'] is not None:
                if holder['last'] == result:
                    return False
                raise LaunchConflict('acknowledgement does not match the latest confirmed action')
            if slot['state'] != 'issued':
                raise LaunchConflict('action was not issued')
            if slot['kind'] == 'PREPARE':
                if ok:
                    if not handle:
                        raise ValueError('successful preparation needs a new resource handle')
                    if handle in {h for h in holder['held'].values() if h is not None}:
                        raise LaunchConflict('resource handle is already in use on this worker')
                elif handle is not None:
                    raise ValueError('a failed preparation takes no handle')
                self._resolve_prepare(state, holder, slot, ok, handle if ok else None)
            else:
                if not ok and handle is not None:
                    raise ValueError('a failed cleanup takes no handle')
                if ok and slot['handle'] is not None and handle not in (None, slot['handle']):
                    raise ValueError('cleanup confirmation does not match the discarded resource')
                self._resolve_discard(state, holder, slot, ok)
            holder['last'] = result
            self._save_workers(db, state)
            if state['phase'] == 'cancelling' and self._launch_settled(state):
                state['phase'] = 'cancelled'
                db.execute('UPDATE launches SET phase=? WHERE launch_id=?',
                           ('cancelled', launch_id))
        return True

    def open_launch(self, launch_id):
        if not isinstance(launch_id, str) or not launch_id:
            raise ValueError('invalid launch')
        with self._db(write=True) as db:
            row = self._load_launch_row(db, launch_id)
            if row is None:
                raise LaunchConflict('unknown launch')
            state = self._launch_state(row)
            if state['phase'] == 'cancelling':
                raise LaunchConflict('the launch is being cancelled')
            if state['phase'] == 'cancelled':
                raise LaunchConflict('the launch was cancelled')
            if state['phase'] == 'opened':
                return json.loads(state['opened'])
            if self._launch_has_pending(state):
                return None
            plan = self._launch_plan(state)
            if plan is None:
                return None
            state['phase'] = 'opened'
            state['opened'] = json.dumps(plan, sort_keys=True)
            db.execute('UPDATE launches SET phase=?, opened=? WHERE launch_id=?',
                       ('opened', state['opened'], launch_id))
        return plan

    def cancel_launch(self, launch_id):
        if not isinstance(launch_id, str) or not launch_id:
            raise ValueError('invalid launch')
        with self._db(write=True) as db:
            row = self._load_launch_row(db, launch_id)
            if row is None:
                raise LaunchConflict('unknown launch')
            state = self._launch_state(row)
            if state['phase'] == 'opened':
                raise LaunchConflict('a started launch cannot be cancelled')
            if state['phase'] == 'cancelled':
                return None
            if state['phase'] == 'preparing':
                state['phase'] = 'cancelling'
                for holder in state['workers'].values():
                    # Never hand out fresh preparations during cancellation.
                    for slot in holder['actions'].values():
                        if slot['acked'] is None and slot['kind'] == 'PREPARE' \
                                and slot['state'] == 'pending':
                            slot.update(acked='failed', state='failed', handle=None)
                    # Any physical resource still present must be cleaned up.
                    for member, resource in list(holder['held'].items()):
                        if not any(slot['kind'] == 'DISCARD' and slot['handle'] == resource
                                   and slot['acked'] is None
                                   for slot in holder['actions'].values()):
                            self._new_action(state, holder, 'DISCARD', member, handle=resource)
                self._save_workers(db, state)
                db.execute('UPDATE launches SET phase=? WHERE launch_id=?',
                           ('cancelling', launch_id))
            if self._launch_settled(state):
                state['phase'] = 'cancelled'
                db.execute('UPDATE launches SET phase=? WHERE launch_id=?',
                           ('cancelled', launch_id))
        return None

    def _launch_blocks_release(self, db, job):
        row = self._load_launch_job_row(db, job)
        if row is None:
            return False
        phase = row[2]
        if phase in ('preparing', 'cancelling'):
            return True
        if phase == 'cancelled':
            return not self._launch_settled(self._launch_state(row))
        return False


    @staticmethod
    def _fabric_job_exists(db, job):
        """Has a network reservation in the fabric tables taken this name?"""
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fabric_jobs'"
                          ).fetchone():
            return False
        return db.execute('SELECT 1 FROM fabric_jobs WHERE job=?', (job,)).fetchone() is not None

    @staticmethod
    def _fabric_any(db):
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fabric_jobs'"
                          ).fetchone():
            return False
        return db.execute('SELECT 1 FROM fabric_jobs LIMIT 1').fetchone() is not None

    # ------------------------------------------------------------------- drains
    def begin_drain(self, worker, profiles):
        if not isinstance(worker, str) or not worker:
            raise ValueError('invalid worker')
        if not isinstance(profiles, dict):
            raise ValueError('invalid drain profiles')
        with self._db(write=True) as db:
            catalog = {name: (rack, slots)
                       for name, rack, slots in db.execute('SELECT name, rack, slots FROM workers')}
            if worker not in catalog:
                raise ValueError('unknown worker')
            if db.execute("SELECT 1 FROM checkpoints WHERE state='running' LIMIT 1").fetchone():
                raise CheckpointConflict('a running checkpoint takeover must pause before draining')
            if db.execute('SELECT 1 FROM drains WHERE worker=?', (worker,)).fetchone():
                raise DrainConflict('worker already draining or drained')
            if db.execute("SELECT 1 FROM launches WHERE phase IN ('preparing','cancelling') LIMIT 1",
                          ).fetchone():
                raise LaunchConflict('an unfinished launch group blocks a new drain')
            if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
                raise DrainConflict('another drain is in progress')
            if db.execute('SELECT 1 FROM guards WHERE id=1').fetchone():
                raise DrainConflict('a guard spec must be cleared before draining')
            if db.execute('SELECT 1 FROM fed_occupancy LIMIT 1').fetchone():
                raise DrainConflict('cross-pool reservations must be released before draining')
            if self._fabric_any(db):
                raise DrainConflict('network jobs must be released before draining')
            registered_jobs = set(profiles)
            if any(self._fabric_job_exists(db, name) for name in registered_jobs):
                raise DrainConflict('network jobs cannot join a drain registration')
            if self._has_live_timeline(db, self._now(db)):
                raise TimelineConflict('timed window occupancy must finish before draining')
            reserved = {(job, member): (host, slots)
                        for job, member, host, slots in db.execute(
                            'SELECT job, member, worker, slots FROM placements')}
            foreign = {job for (job, member), (host, slots) in reserved.items()
                       if host == worker and job not in registered_jobs}
            if foreign:
                raise ValueError('unregistered jobs still occupy the draining worker')
            jobs_by_name = {}
            total_members = 0
            if len(profiles) > 3:
                raise ValueError('at most three jobs may be registered')
            for job, profile in profiles.items():
                if not isinstance(job, str) or not job or not isinstance(profile, dict) \
                        or set(profile) != {'members', 'spread', 'min_running'}:
                    raise ValueError('invalid drain profile')
                raw_members = profile['members']
                if not isinstance(raw_members, (list, tuple)) or not raw_members \
                        or not all(isinstance(m, Member) for m in raw_members):
                    raise ValueError('invalid drain members')
                members = tuple(raw_members)
                if len({m.name for m in members}) != len(members) \
                        or any(type(m.slots) is not int or not 1 <= m.slots <= 1024 for m in members):
                    raise ValueError('invalid drain members')
                spread = profile['spread']
                min_running = profile['min_running']
                if not isinstance(spread, bool) or type(min_running) is not int \
                        or not 1 <= min_running <= len(members):
                    raise ValueError('invalid drain profile')
                known = {member: (host, slots) for (j, member), (host, slots) in reserved.items() if j == job}
                if set(known) != {m.name for m in members}:
                    raise ValueError('drain members must match the reserved layout')
                config = {'spread': spread, 'min_running': min_running, 'members': {}, 'eligible': {}}
                racks = {}
                for member in members:
                    host, slots = known[member.name]
                    if slots != member.slots:
                        raise ValueError('drain members must match the reserved layout')
                    eligible = member.eligible or tuple(catalog)
                    if not isinstance(eligible, tuple) or any(name not in catalog for name in eligible):
                        raise ValueError('unknown eligible worker')
                    if host == worker and eligible and worker not in eligible:
                        raise ValueError('draining worker is not eligible for member')
                    config['members'][member.name] = member.slots
                    config['eligible'][member.name] = tuple(eligible)
                    if spread:
                        rack = catalog[host][0]
                        if rack in racks and racks[rack] != member.name:
                            raise ValueError('reserved layout violates spread')
                        racks[rack] = member.name
                jobs_by_name[job] = config
                total_members += len(members)
            if total_members > 6:
                raise ValueError('at most six members may be registered')
            # All validation passed: commit the registration atomically.
            db.execute("INSERT INTO drains VALUES (?,'draining')", (worker,))
            db.executemany('INSERT INTO drain_jobs VALUES (?,?,?)',
                           [(job, cfg['min_running'], int(cfg['spread'])) for job, cfg in jobs_by_name.items()])
            db.executemany('INSERT INTO drain_members VALUES (?,?,?,?)',
                           [(job, member, slots, json.dumps(list(cfg['eligible'][member])))
                            for job, cfg in jobs_by_name.items()
                            for member, slots in cfg['members'].items()])
        return None

    def next_action(self, worker):
        with self._db(write=True) as db:
            self._require_drain(db, worker)
            pending = db.execute(
                'SELECT seq, job, member, kind, worker, slots FROM drain_actions '
                "WHERE drain_worker=? AND state='pending' ORDER BY seq DESC LIMIT 1", (worker,)).fetchone()
            if pending:
                return self._action_dict(worker, pending)
            if db.execute("SELECT state FROM drains WHERE worker=?", (worker,)).fetchone()[0] == 'drained':
                return None
            state = self._load_state(db, worker)
            if state.solved():
                db.execute("UPDATE drains SET state='drained' WHERE worker=?", (worker,))
                return None
            path = state.find_path(_Budget())
            if path is None:
                raise NoPlacement('drain cannot complete')
            kind, job, member, target, slots = path[0]
            seq = db.execute('SELECT COALESCE(MAX(seq),0)+1 FROM drain_actions WHERE drain_worker=?',
                             (worker,)).fetchone()[0]
            db.execute('INSERT INTO drain_actions VALUES (?,?,?,?,?,?,?,?,?)',
                       (worker, seq, job, member, kind, target, slots, 'pending', None))
            if kind == 'START':
                # The target physical slots are held as soon as the action is issued.
                db.execute("INSERT INTO copies (job, member, worker, slots, role) "
                           "VALUES (?,?,?,?,'starting')", (job, member, target, slots))
            else:
                # Issuing a STOP keeps the source occupied; mark the target copy retiring.
                # The target is normally a live source (or an already-retiring replica
                # re-driven after a failure); both match the role filter below.
                changed = db.execute(
                    "UPDATE copies SET role='retiring' WHERE job=? AND member=? AND worker=? "
                    "AND role IN ('live','retiring')",
                    (job, member, target)).rowcount
                if changed != 1:
                    raise NoPlacement('drain cannot complete')
            return self._action_dict(worker, (seq, job, member, kind, target, slots))

    def ack_action(self, worker, action_id, *, ok):
        if not isinstance(ok, bool):
            raise ValueError('ok must be a bool')
        with self._db(write=True) as db:
            self._require_drain(db, worker)
            row = db.execute(
                'SELECT seq, job, member, kind, worker, slots, state, result FROM drain_actions '
                'WHERE drain_worker=? ORDER BY seq DESC LIMIT 1', (worker,)).fetchone()
            if row is None:
                raise DrainConflict('unknown action acknowledgement')
            seq, job, member, kind, target, slots, state, result = row
            if action_id != f'a{seq}':
                raise DrainConflict('unknown action acknowledgement')
            if state == 'done':
                if bool(result) == ok:
                    return False
                raise DrainConflict('acknowledgement result does not match confirmed action')
            if kind == 'START':
                if ok:
                    old_anchor = db.execute(
                        'SELECT worker FROM placements WHERE job=? AND member=?', (job, member)).fetchone()[0]
                    db.execute("UPDATE copies SET role='live' WHERE job=? AND member=? AND worker=? AND role='starting'",
                               (job, member, target))
                    db.execute("UPDATE copies SET role='retiring' WHERE job=? AND member=? AND worker=? AND role='live'",
                               (job, member, old_anchor))
                    db.execute('UPDATE placements SET worker=? WHERE job=? AND member=?', (target, job, member))
                else:
                    db.execute("DELETE FROM copies WHERE job=? AND member=? AND worker=? AND role='starting'",
                               (job, member, target))
            else:
                if ok:
                    # Retiring copy leaves, or a sole live copy withdrawn before restart.
                    db.execute("DELETE FROM copies WHERE job=? AND member=? AND worker=? AND role IN ('retiring','live')",
                               (job, member, target))
                else:
                    # The source is still running: restore its logical live role, keep occupancy.
                    db.execute("UPDATE copies SET role='live' WHERE job=? AND member=? AND worker=? AND role='retiring'",
                               (job, member, target))
            db.execute('UPDATE drain_actions SET state=?, result=? WHERE drain_worker=? AND seq=?',
                       ('done', int(ok), worker, seq))
            return True

    def drain_status(self, worker):
        with self._db() as db:
            self._require_drain(db, worker)
            state = db.execute('SELECT state FROM drains WHERE worker=?', (worker,)).fetchone()[0]
            pending_row = db.execute(
                'SELECT seq, job, member, kind, worker, slots FROM drain_actions '
                "WHERE drain_worker=? AND state='pending' ORDER BY seq DESC LIMIT 1", (worker,)).fetchone()
            pending = self._action_dict(worker, pending_row) if pending_row else None
            if state == 'drained':
                return {'state': 'drained', 'pending': None, 'holds': []}
            holds = [{'job': job, 'member': member, 'worker': host, 'slots': slots, 'role': role}
                     for job, member, host, slots, role in db.execute(
                         'SELECT c.job,c.member,c.worker,c.slots,c.role FROM copies c '
                         'JOIN drain_jobs d ON d.job=c.job ORDER BY c.job,c.member,c.role')]
            return {'state': 'draining', 'pending': pending, 'holds': holds}

    # -------------------------------------------------------------------- reads
    def placement(self, job):
        with self._db() as db:
            if self._fabric_job_exists(db, job):
                return dict(json.loads(db.execute(
                    'SELECT placement FROM fabric_jobs WHERE job=?', (job,)).fetchone()[0]))
            if db.execute('SELECT 1 FROM drains LIMIT 1').fetchone():
                return dict(db.execute(
                    "SELECT member,worker FROM copies WHERE job=? AND role='live'", (job,)))
            return dict(db.execute('SELECT member, worker FROM placements WHERE job=?', (job,)))

    def release(self, job):
        with self._db(write=True) as db:
            if self._fabric_job_exists(db, job):
                raise FabricConflict('a network job must be released through fabric.release')
            if db.execute('SELECT 1 FROM checkpoints WHERE job=? LIMIT 1', (job,)).fetchone():
                raise CheckpointConflict('the checkpoint takeover must forget the job before release')
            if self._launch_blocks_release(db, job):
                raise LaunchConflict('the launch group has not finished cleanup')
            if db.execute("SELECT 1 FROM drain_jobs WHERE job=? "
                          "AND EXISTS (SELECT 1 FROM drains WHERE state='draining')", (job,)).fetchone():
                raise DrainConflict('registered job cannot be released while draining')
            db.execute('DELETE FROM copies WHERE job=?', (job,))
            db.execute('DELETE FROM launches WHERE job=?', (job,))
            return db.execute('DELETE FROM placements WHERE job=?', (job,)).rowcount

    # ======================================================= gang checkpoints
    @staticmethod
    def _fsync_dir(path):
        fd = os.open(str(path), os.O_RDONLY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)

    def _cp_members_json(self, members):
        return json.dumps([{'name': m.name, 'slots': m.slots, 'eligible': list(m.eligible)}
                           for m in members], sort_keys=True)

    @staticmethod
    def _cp_members_from_json(raw):
        return tuple(Member(m['name'], m['slots'], tuple(m['eligible'])) for m in json.loads(raw))

    def _cp_load(self, db, job):
        row = db.execute(
            'SELECT run, state, step, spread, blocks_per_member, data_dir, members '
            'FROM checkpoints WHERE job=?', (job,)).fetchone()
        if row is None:
            return None
        return {'run': row[0], 'state': row[1], 'step': row[2], 'spread': bool(row[3]),
                'blocks_per_member': row[4], 'data_dir': row[5],
                'members': self._cp_members_from_json(row[6])}

    def _cp_new_run(self, db):
        row = db.execute('SELECT value FROM checkpoint_run_seq WHERE id=1').fetchone()
        value = row[0] + 1 if row else 1
        db.execute('INSERT OR REPLACE INTO checkpoint_run_seq VALUES (1,?)', (value,))
        return f'R{value}'

    def _cp_gc_objects(self, data_dir, referenced):
        obj_dir = os.path.join(data_dir, 'obj')
        if not os.path.isdir(obj_dir):
            return
        for name in os.listdir(obj_dir):
            if name not in referenced:
                try:
                    os.unlink(os.path.join(obj_dir, name))
                except FileNotFoundError:
                    pass

    def enable_checkpoint(self, job, members, *, spread=False, blocks_per_member, data_dir):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not 1 <= len(members) <= 12
                or len({m.name for m in members}) != len(members)
                or any(not isinstance(m.name, str) or not m.name or type(m.slots) is not int
                       or not 1 <= m.slots <= 1024 or not isinstance(m.eligible, tuple)
                       for m in members)
                or not isinstance(spread, bool)
                or type(blocks_per_member) is not int
                or not 1 <= blocks_per_member <= CHECKPOINT_MAX_BLOCKS):
            raise ValueError('invalid checkpoint takeover spec')
        if not isinstance(data_dir, (str, os.PathLike)):
            raise ValueError('invalid checkpoint data directory')
        data_dir = os.path.abspath(os.fspath(data_dir))
        with self._db(write=True) as db:
            if db.execute('SELECT 1 FROM checkpoints LIMIT 1').fetchone():
                raise CheckpointConflict('the pool already owns a checkpoint takeover')
            if db.execute('SELECT 1 FROM drains LIMIT 1').fetchone():
                raise CheckpointConflict('an evacuating pool cannot take over checkpoints')
            if db.execute('SELECT 1 FROM launches WHERE job=?', (job,)).fetchone():
                raise CheckpointConflict('a job with a launch record cannot be taken over')
            if self._fabric_job_exists(db, job):
                raise CheckpointConflict('a network job cannot be taken over as a checkpoint')
            rows = db.execute('SELECT member, worker, slots FROM placements WHERE job=? '
                              'ORDER BY member', (job,)).fetchall()
            if not rows:
                raise ValueError('no plain reservation for job')
            reserved = {member: (worker, slots) for member, worker, slots in rows}
            if set(reserved) != {m.name for m in members}:
                raise ValueError('checkpoint members must match the reserved layout')
            catalog = {name: (rack, slots)
                       for name, rack, slots in db.execute(
                           'SELECT name, rack, slots FROM workers')}
            racks_in_use = set()
            for member in members:
                host, slots = reserved[member.name]
                if slots != member.slots:
                    raise ValueError('checkpoint members must match the reserved layout')
                eligible = member.eligible or tuple(catalog)
                if any(name not in catalog for name in eligible):
                    raise ValueError('unknown eligible worker')
                if host not in eligible:
                    raise ValueError('reserved layout violates the member eligibility')
                rack = catalog[host][0]
                if spread and rack in racks_in_use:
                    raise ValueError('reserved layout violates spread')
                racks_in_use.add(rack)
            if not os.path.isdir(data_dir):
                raise ValueError('checkpoint data directory does not exist')
            if os.listdir(data_dir):
                raise ValueError('checkpoint data directory must be empty')
            run = self._cp_new_run(db)
            db.execute('INSERT INTO checkpoints VALUES (?,?,?,?,?,?,?,?)',
                       (job, run, 'running', None, int(spread), blocks_per_member,
                        data_dir, self._cp_members_json(members)))
        os.makedirs(os.path.join(data_dir, 'obj'), exist_ok=True)
        self._fsync_dir(data_dir)
        return run

    @staticmethod
    def _cp_validate_patches(patches, members):
        if not isinstance(patches, dict):
            raise ValueError('invalid checkpoint patches')
        member_names = {m.name for m in members}
        for member, block_map in patches.items():
            if not isinstance(member, str) or not member:
                raise ValueError('invalid checkpoint patches')
            if member not in member_names:
                raise CheckpointConflict('patch names an unknown member')
            if not isinstance(block_map, dict) or not block_map:
                raise ValueError('invalid checkpoint patches')
            for index, blob in block_map.items():
                if type(index) is not int or index < 0:
                    raise ValueError('invalid block index')
                if not isinstance(blob, (bytes, bytearray)) \
                        or len(blob) != CHECKPOINT_BLOCK_SIZE:
                    raise ValueError('each checkpoint block must be exactly 4096 bytes')

    def save_checkpoint(self, job, run, step, patches, *, fault=None):
        if fault is not None and not callable(fault):
            raise ValueError('fault hook must be callable')
        if type(step) is not int or not 0 <= step <= CHECKPOINT_MAX_STEP:
            raise ValueError('invalid checkpoint step')
        with self._db(write=True) as db:
            meta = self._cp_load(db, job)
            if meta is None:
                raise CheckpointConflict('unknown checkpoint')
            if run != meta['run']:
                raise CheckpointConflict('stale run identity')
            if meta['state'] != 'running':
                raise CheckpointConflict('checkpoint is not running')
            members = meta['members']
            blocks_per_member = meta['blocks_per_member']
            self._cp_validate_patches(patches, members)
            for block_map in patches.values():
                if any(index >= blocks_per_member for index in block_map):
                    raise ValueError('block index is outside the member block range')
            if step == 0:
                if meta['step'] is not None:
                    raise CheckpointConflict('step 0 may only be published once')
                if set(patches) != {m.name for m in members}:
                    raise CheckpointConflict('the first step must cover every member')
                for member in members:
                    block_map = patches[member.name]
                    if set(block_map) != set(range(blocks_per_member)):
                        raise CheckpointConflict('the first step must publish every block')
            else:
                if meta['step'] != step - 1:
                    raise CheckpointConflict('checkpoint steps must be published in order')
                total_blocks = sum(len(block_map) for block_map in patches.values())
                if not 1 <= total_blocks <= 2:
                    raise CheckpointConflict('a later step changes one or two blocks')
            ordered = sorted(
                ((member, index, bytes(blob))
                 for member, block_map in patches.items()
                 for index, blob in block_map.items()),
                key=lambda item: (item[0], item[1]))
            current = {
                (member, index): digest
                for member, index, digest in db.execute(
                    'SELECT member, block_index, digest FROM checkpoint_blocks WHERE job=?', (job,))}
            data_dir = meta['data_dir']
            obj_dir = os.path.join(data_dir, 'obj')
            os.makedirs(obj_dir, exist_ok=True)
            tmp_path = os.path.join(data_dir, 'tmp')
            # Deterministic cleanup of payloads from an abandoned update.  A tmp
            # file only exists when a previous update was interrupted, so the very
            # first publish never triggers this sweep.
            if os.path.exists(tmp_path):
                self._cp_gc_objects(data_dir, set(current.values()))
            try:
                durable = []
                first_hook = step != 0 and fault is not None
                for member, index, blob in ordered:
                    digest = hashlib.sha256(blob).hexdigest()
                    obj_path = os.path.join(obj_dir, digest)
                    if not os.path.exists(obj_path):
                        with open(tmp_path, 'wb') as handle:
                            handle.write(blob)
                            handle.flush()
                            os.fsync(handle.fileno())
                        os.replace(tmp_path, obj_path)
                        self._fsync_dir(obj_dir)
                    durable.append((member, index, digest))
                    if first_hook:
                        first_hook = False
                        fault('block_durable')
                # Re-check the takeover inside the same write transaction before the
                # atomic metadata switch that publishes the new complete image.
                state_row = db.execute('SELECT run, state, step FROM checkpoints WHERE job=?',
                                       (job,)).fetchone()
                if state_row is None or state_row[0] != run or state_row[1] != 'running' \
                        or state_row[2] != meta['step']:
                    raise CheckpointConflict('checkpoint state changed during the save')
                db.executemany(
                    'INSERT INTO checkpoint_blocks VALUES (?,?,?,?) '
                    'ON CONFLICT(job, member, block_index) DO UPDATE SET digest=excluded.digest',
                    [(job, member, index, digest) for member, index, digest in durable])
                db.execute('UPDATE checkpoints SET step=? WHERE job=? AND run=?',
                           (step, job, run))
                referenced = {digest for (digest,) in db.execute(
                    'SELECT DISTINCT digest FROM checkpoint_blocks WHERE job=?', (job,))}
            finally:
                if os.path.exists(tmp_path):
                    try:
                        os.unlink(tmp_path)
                    except FileNotFoundError:
                        pass
            # Steady-state rule: after a stable publish only one complete image
            # worth of payloads remains, leaving the full headroom for the next step.
            self._cp_gc_objects(data_dir, referenced)
        if step != 0 and fault is not None:
            fault('published')
        return step

    def read_checkpoint(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db() as db:
            meta = self._cp_load(db, job)
            if meta is None:
                raise CheckpointConflict('unknown checkpoint')
            blocks = {member.name: [] for member in meta['members']}
            digests = {}
            for member, index, digest in db.execute(
                    'SELECT member, block_index, digest FROM checkpoint_blocks WHERE job=? '
                    'ORDER BY member, block_index', (job,)):
                digests[(member, index)] = digest
            data_dir = meta['data_dir']
            for (member, index), digest in sorted(digests.items()):
                obj_path = os.path.join(data_dir, 'obj', digest)
                with open(obj_path, 'rb') as handle:
                    blob = handle.read()
                if len(blob) != CHECKPOINT_BLOCK_SIZE \
                        or hashlib.sha256(blob).hexdigest() != digest:
                    raise CheckpointConflict('checkpoint payload is corrupt')
                blocks[member].append(blob)
        return {'run': meta['run'], 'state': meta['state'], 'step': meta['step'],
                'blocks': {member: tuple(blobs) for member, blobs in blocks.items()}}

    def pause_checkpoint(self, job, run, step, stopped):
        if not isinstance(stopped, (set, frozenset, list, tuple)) \
                or any(not isinstance(name, str) or not name for name in stopped) \
                or len(set(stopped)) != len(stopped):
            raise ValueError('invalid stopped member set')
        if type(step) is not int:
            raise ValueError('invalid checkpoint step')
        with self._db(write=True) as db:
            meta = self._cp_load(db, job)
            if meta is None:
                raise CheckpointConflict('unknown checkpoint')
            if run != meta['run']:
                raise CheckpointConflict('stale run identity')
            if meta['state'] != 'running':
                raise CheckpointConflict('checkpoint is not running')
            if meta['step'] is None or step != meta['step']:
                raise CheckpointConflict('the paused step is not the published step')
            if set(stopped) != {m.name for m in meta['members']}:
                raise CheckpointConflict('stop confirmation must cover the whole group')
            # I/O state flips to paused and the whole group gives back its slots in
            # this single transaction.
            db.execute("UPDATE checkpoints SET state='paused' WHERE job=? AND run=?",
                       (job, run))
            db.execute('DELETE FROM placements WHERE job=?', (job,))
            db.execute('DELETE FROM copies WHERE job=?', (job,))
            returned = len(meta['members'])
        return returned

    def resume_checkpoint(self, job, run, step):
        if type(step) is not int:
            raise ValueError('invalid checkpoint step')
        with self._db(write=True) as db:
            meta = self._cp_load(db, job)
            if meta is None:
                raise CheckpointConflict('unknown checkpoint')
            if run != meta['run']:
                raise CheckpointConflict('stale run identity')
            if meta['state'] != 'paused':
                raise CheckpointConflict('checkpoint is not paused')
            if meta['step'] != step:
                raise CheckpointConflict('the resume step is not the published step')
            if db.execute('SELECT 1 FROM drains LIMIT 1').fetchone():
                raise CheckpointConflict('an evacuating pool cannot resume checkpoints')
            if any(self._fabric_job_exists(db, name) for name in (job,)):
                raise CheckpointConflict('a network job cannot resume as a checkpoint')
            members = meta['members']
            # Re-reserve the whole group under the current capacity and the old
            # admission rules (eligible sets, spread, timeline peaks and guards).
            workers = self._free_workers(db)
            guard = self._load_guard(db)
            budget = _Budget()
            if guard is None:
                placement = self._solve(workers, members, meta['spread'], budget=budget)
            else:
                placement, physical, guard_blocked = self._solve_guarded(
                    workers, members, meta['spread'], guard, budget)
                if placement is None:
                    if physical and guard_blocked:
                        raise GuardBlocked('guard blocked by checkpoint resume')
                    raise NoPlacement('no complete layout fits')
            self._insert_reservation(db, job, members, placement)
            new_run = self._cp_new_run(db)
            db.execute("UPDATE checkpoints SET run=?, state='running' WHERE job=? AND run=?",
                       (new_run, job, run))
        return {'run': new_run, 'placement': dict(placement)}

    def forget_checkpoint(self, job, run):
        with self._db(write=True) as db:
            meta = self._cp_load(db, job)
            if meta is None:
                raise CheckpointConflict('unknown checkpoint')
            if run != meta['run']:
                raise CheckpointConflict('stale run identity')
            data_dir = meta['data_dir']
            db.execute('DELETE FROM checkpoint_blocks WHERE job=?', (job,))
            db.execute('DELETE FROM checkpoints WHERE job=?', (job,))
        obj_dir = os.path.join(data_dir, 'obj')
        if os.path.isdir(obj_dir):
            for name in os.listdir(obj_dir):
                try:
                    os.unlink(os.path.join(obj_dir, name))
                except FileNotFoundError:
                    pass
            try:
                os.rmdir(obj_dir)
            except OSError:
                pass
        tmp_path = os.path.join(data_dir, 'tmp')
        if os.path.exists(tmp_path):
            try:
                os.unlink(tmp_path)
            except FileNotFoundError:
                pass
        return None

    def recover_checkpoint(self):
        with self._db() as db:
            rows = db.execute('SELECT job, data_dir FROM checkpoints').fetchall()
        for job, data_dir in rows:
            with self._db() as db:
                referenced = {digest for (digest,) in db.execute(
                    'SELECT DISTINCT digest FROM checkpoint_blocks WHERE job=?', (job,))}
            # Payload objects are immutable and content-addressed: anything the
            # metadata does not point at is an aborted update's leftover.
            self._cp_gc_objects(data_dir, referenced)
            tmp_path = os.path.join(data_dir, 'tmp')
            if os.path.exists(tmp_path):
                try:
                    os.unlink(tmp_path)
                except FileNotFoundError:
                    pass
        return None

    # =========================================================== timed windows
    @staticmethod
    def _valid_gang(members):
        return (1 <= len(members) <= 12
                and len({m.name for m in members}) == len(members)
                and all(isinstance(m.name, str) and m.name and type(m.slots) is int
                        and 1 <= m.slots <= 1024 and isinstance(m.eligible, tuple) for m in members))

    @staticmethod
    def _members_json(members):
        return json.dumps([{'name': m.name, 'slots': m.slots, 'eligible': list(m.eligible)}
                           for m in members])

    @staticmethod
    def _members_from_json(raw):
        return tuple(Member(m['name'], m['slots'], tuple(m['eligible'])) for m in json.loads(raw))

    def _now(self, db):
        return db.execute('SELECT now FROM clock WHERE id=1').fetchone()[0]

    def advance_time(self, now):
        if type(now) is not int or not 0 <= now <= MAX_TICK:
            raise ValueError('time must be an integer tick in [0, 1_000_000_000]')
        with self._db(write=True) as db:
            current = self._now(db)
            if now < current:
                raise ValueError('the pool clock cannot move backwards')
            if now != current:
                db.execute('UPDATE clock SET now=? WHERE id=1', (now,))
        return None

    def _prune_windows(self, db, now):
        db.execute('DELETE FROM windows WHERE end<=?', (now,))

    def _timeline_intervals(self, db, now):
        """All protected (start, end, worker, slots) intervals still open at ``now``."""
        intervals = []
        for start, end, members_raw, placement_raw in db.execute(
                'SELECT start, end, members, placement FROM windows WHERE end>? ORDER BY start, end',
                (now,)):
            placement = json.loads(placement_raw)
            slots = {m['name']: m['slots'] for m in json.loads(members_raw)}
            for member, worker in placement.items():
                intervals.append((start, end, worker, slots[member]))
        member_slots = {
            job: {m['name']: m['slots'] for m in json.loads(raw)}
            for job, raw in db.execute('SELECT job, members FROM backfill_jobs')}
        for start, end, job, placement_raw in db.execute(
                "SELECT s.start, s.end, s.job, s.placement FROM backfill_segments s "
                "JOIN backfill_jobs j ON j.job=s.job AND j.attempt=s.attempt "
                "WHERE j.state='planned' AND s.end>? ORDER BY s.start, s.end", (now,)):
            slots = member_slots[job]
            for member, worker in json.loads(placement_raw).items():
                intervals.append((start, end, worker, slots[member]))
        return intervals

    def _timeline_peak(self, db, now):
        """Per-worker maximum slot count protected concurrently after ``now``."""
        events = {}
        for start, end, worker, slots in self._timeline_intervals(db, now):
            events.setdefault(worker, []).append((start, slots))
            events.setdefault(worker, []).append((end, -slots))
        peak = {}
        for worker, changes in events.items():
            running = best = 0
            for tick in sorted({tick for tick, _ in changes}):
                running += sum(delta for at, delta in changes if at == tick)
                best = max(best, running)
            peak[worker] = best
        return peak

    def _slices(self, db, now, lo, hi):
        """Free-slot maps over the constant-occupancy slices covering [lo, hi)."""
        intervals = self._timeline_intervals(db, now)
        bounds = {lo, hi}
        for start, end, _, _ in intervals:
            if start < hi and end > lo:
                bounds.add(max(lo, start))
                bounds.add(min(hi, end))
        points = sorted(bounds)
        catalog = {name: (rack, slots)
                   for name, rack, slots in db.execute('SELECT name, rack, slots FROM workers')}
        blocked = {row[0] for row in db.execute('SELECT worker FROM drains')}
        fabric = self._fabric_worker_usage(db)
        slices = []
        for index in range(len(points) - 1):
            left, right = points[index], points[index + 1]
            if right <= left:
                continue
            used = {name: 0 for name in catalog}
            for start, end, worker, slots in intervals:
                if start < right and end > left:
                    used[worker] += slots
            free = {}
            for name, (_, capacity) in catalog.items():
                free[name] = (-1 if name in blocked
                              else capacity - used[name] - fabric.get(name, 0))
            workers = [(name, catalog[name][0], free[name]) for name in sorted(free)]
            slices.append((left, right, workers, free))
        return slices

    @staticmethod
    def _solve_one(workers, members, spread, budget):
        """Find one complete gang layout; raise NoPlacement/SearchBudgetExhausted."""
        return Scheduler._solve(workers, members, spread, budget=budget)

    @staticmethod
    def _solve_all_maps(slices, members, spread, budget):
        """One fixed mapping that fits every slice; each member keeps one worker."""
        options = {}
        for member in members:
            choices = None
            for _, _, workers, _ in slices:
                here = {name for name, _, slots in workers
                        if slots >= member.slots and (not member.eligible or name in member.eligible)}
                choices = here if choices is None else choices & here
            options[member.name] = sorted(choices or ())
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        racks_by_worker = {}
        for _, _, workers, _ in slices:
            for name, rack, _ in workers:
                racks_by_worker[name] = rack
        assigned, racks = {}, set()

        def fits(worker, member):
            return all(free_map[worker] >= member.slots
                       for _, _, _, free_map in slices)

        def search(index):
            if index == len(ordered):
                return True
            member = ordered[index]
            for worker in options[member.name]:
                budget.tick()
                rack = racks_by_worker[worker]
                if not fits(worker, member) or (spread and rack in racks):
                    continue
                assigned[member.name] = worker
                if spread:
                    racks.add(rack)
                if search(index + 1):
                    return True
                if spread:
                    racks.remove(rack)
                del assigned[member.name]
            return False

        if not search(0):
            return None
        return assigned

    def _timeline_blocked(self, db):
        if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
            return True
        if db.execute('SELECT 1 FROM guards WHERE id=1').fetchone():
            return True
        if db.execute('SELECT 1 FROM fed_pool_owner LIMIT 1').fetchone():
            return True
        return False

    def _has_live_timeline(self, db, now):
        if db.execute('SELECT 1 FROM windows WHERE end>? LIMIT 1', (now,)).fetchone():
            return True
        if db.execute("SELECT 1 FROM backfill_jobs WHERE state='planned' LIMIT 1").fetchone():
            return True
        return False

    def _timeline_count(self, db, now):
        windows = db.execute('SELECT COUNT(*) FROM windows WHERE end>?', (now,)).fetchone()[0]
        backfills = db.execute('SELECT COUNT(*) FROM backfill_jobs').fetchone()[0]
        return windows + backfills

    def reserve_window(self, job, members, *, start, end, spread=False):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not self._valid_gang(members)
                or not isinstance(spread, bool)
                or type(start) is not int or type(end) is not int):
            raise ValueError('invalid fixed window')
        with self._db(write=True) as db:
            now = self._now(db)
            if not (start >= now and end > start):
                raise ValueError('window must start at or after now and end after start')
            self._prune_windows(db, now)
            if self._timeline_blocked(db):
                raise TimelineConflict('pool is draining, holds a guard, or joins cross-pool coordination')
            if (db.execute('SELECT 1 FROM windows WHERE job=?', (job,)).fetchone()
                    or db.execute('SELECT 1 FROM backfill_jobs WHERE job=?', (job,)).fetchone()):
                raise ValueError('timeline job name already in use')
            catalog = {row[0] for row in db.execute('SELECT name FROM workers')}
            if any(m.eligible and any(name not in catalog for name in m.eligible) for m in members):
                raise ValueError('unknown eligible worker')
            if self._timeline_count(db, now) >= TIMELINE_LIMIT:
                raise ValueError('timeline job limit reached')
            slices = self._slices(db, now, start, end)
            budget = _Budget()
            placement = self._solve_all_maps(slices, members, spread, budget)
            if placement is None:
                raise NoPlacement('no complete layout fits the whole window')
            db.execute('INSERT INTO windows VALUES (?,?,?,?,?,?)',
                       (job, start, end, int(spread), self._members_json(members),
                        json.dumps(placement)))
            return dict(placement)

    def window_placement(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db() as db:
            now = self._now(db)
            row = db.execute('SELECT placement, end FROM windows WHERE job=?', (job,)).fetchone()
            if not row or row[1] <= now:
                return {}
            return dict(json.loads(row[0]))

    # ------------------------------------------------------------- backfills
    def _plan_segments(self, db, now, earliest, deadline, members, work, checkpoint, spread, budget):
        """Return a feasible one- or two-segment plan, or None if nothing fits."""
        slices = self._slices(db, now, earliest, deadline)
        runs = []
        for left, right, workers, _ in slices:
            if runs and runs[-1][1] == left and runs[-1][2] == workers:
                runs[-1] = (runs[-1][0], right, workers)
            else:
                runs.append((left, right, workers))
        layouts = {}

        def layout(run_index):
            if run_index not in layouts:
                layouts[run_index] = self._solve_one(
                    runs[run_index][2], members, spread, budget)
            return layouts[run_index]

        # First preference: one continuous segment with a single layout.
        for run_index, (left, right, workers) in enumerate(runs):
            if right - left >= work:
                try:
                    placement = layout(run_index)
                except SearchBudgetExhausted:
                    raise
                except NoPlacement:
                    continue
                return [{'start': left, 'end': left + work, 'work': work,
                         'placement': dict(placement)}]
        if checkpoint is None:
            return None
        # Second preference: two positive-work segments joined by a checkpoint.
        # The first segment starts at a run's left edge; the second one lands in
        # a strictly later run, so the checkpoint can straddle the occupied gap.
        for run_index, (left, right, workers) in enumerate(runs):
            span = right - left
            max_first = min(work - 1, span - checkpoint)
            if max_first < 1:
                continue
            try:
                first_map = layout(run_index)
            except SearchBudgetExhausted:
                raise
            except NoPlacement:
                continue
            for first_work in range(1, max_first + 1):
                seg1_end = left + first_work + checkpoint
                second_work = work - first_work
                for next_index in range(run_index + 1, len(runs)):
                    next_left, next_right, _ = runs[next_index]
                    cand_start = max(next_left, seg1_end)
                    if next_right - cand_start < second_work:
                        continue
                    try:
                        second_map = layout(next_index)
                    except SearchBudgetExhausted:
                        raise
                    except NoPlacement:
                        continue
                    return [
                        {'start': left, 'end': seg1_end, 'work': first_work,
                         'placement': dict(first_map)},
                        {'start': cand_start, 'end': cand_start + second_work,
                         'work': second_work, 'placement': dict(second_map)},
                    ]
        return None

    def plan_backfill(self, job, members, *, earliest, deadline, work, checkpoint, spread=False):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not self._valid_gang(members)
                or not isinstance(spread, bool)
                or type(earliest) is not int or type(deadline) is not int
                or type(work) is not int or not 1 <= work <= 256
                or (checkpoint is not None
                    and (type(checkpoint) is not int or not 1 <= checkpoint <= 256))):
            raise ValueError('invalid backfill plan')
        with self._db(write=True) as db:
            now = self._now(db)
            if not (now <= earliest < deadline):
                raise ValueError('backfill window must satisfy now <= earliest < deadline')
            self._prune_windows(db, now)
            if self._timeline_blocked(db):
                raise TimelineConflict('pool is draining, holds a guard, or joins cross-pool coordination')
            if (db.execute('SELECT 1 FROM windows WHERE job=?', (job,)).fetchone()
                    or db.execute('SELECT 1 FROM backfill_jobs WHERE job=?', (job,)).fetchone()):
                raise ValueError('timeline job name already in use')
            catalog = {row[0] for row in db.execute('SELECT name FROM workers')}
            if any(m.eligible and any(name not in catalog for name in m.eligible) for m in members):
                raise ValueError('unknown eligible worker')
            if self._timeline_count(db, now) >= TIMELINE_LIMIT:
                raise ValueError('timeline job limit reached')
            budget = _Budget()
            segments = self._plan_segments(db, now, earliest, deadline, members, work,
                                           checkpoint, spread, budget)
            if segments is None:
                raise NoPlacement('the required work cannot fit inside the window')
            db.execute('INSERT INTO backfill_jobs VALUES (?,?,?,?,?,?,?,?,?)',
                       (job, 1, 'planned', work, work,
                        checkpoint if checkpoint is None else checkpoint,
                        int(spread), self._members_json(members), 0))
            self._insert_segments(db, job, 1, segments)
            return self._backfill_status(db, job)

    @staticmethod
    def _insert_segments(db, job, attempt, segments):
        for seq, segment in enumerate(segments):
            db.execute('INSERT INTO backfill_segments VALUES (?,?,?,?,?,?,?,?)',
                       (job, attempt, seq, segment['start'], segment['end'], segment['work'],
                        json.dumps(segment['placement']), 'pending'))

    def _backfill_status(self, db, job):
        row = db.execute('SELECT attempt, state, remaining FROM backfill_jobs WHERE job=?',
                         (job,)).fetchone()
        if not row:
            return None
        attempt, state, remaining = row
        segments = [{'start': start, 'end': end, 'work': work,
                     'placement': dict(json.loads(placement_raw))}
                    for start, end, work, placement_raw in db.execute(
                        'SELECT start, end, work, placement FROM backfill_segments '
                        'WHERE job=? AND attempt=? ORDER BY seq', (job, attempt))]
        return {'state': state, 'attempt': attempt, 'remaining': remaining, 'segments': segments}

    def backfill_status(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db() as db:
            status = self._backfill_status(db, job)
            return None if status is None else status

    def report_backfill(self, job, attempt, segment, *, ok):
        if (not isinstance(job, str) or not job or type(attempt) is not int
                or type(segment) is not int or not isinstance(ok, bool)):
            raise ValueError('invalid backfill acknowledgement')
        with self._db(write=True) as db:
            now = self._now(db)
            row = db.execute('SELECT state, attempt, confirmed FROM backfill_jobs WHERE job=?',
                             (job,)).fetchone()
            if not row:
                raise TimelineConflict('unknown backfill job')
            state, current_attempt, confirmed = row
            if attempt != current_attempt:
                raise TimelineConflict('acknowledgement does not match the active attempt')
            seg_row = db.execute(
                'SELECT seq, start, end, work, state FROM backfill_segments '
                'WHERE job=? AND attempt=? ORDER BY seq', (job, attempt)).fetchall()
            if segment < 0 or segment >= len(seg_row):
                raise TimelineConflict('unknown segment')
            seq, start, end, work, seg_state = seg_row[segment]
            # An already-finalized segment only accepts an idempotent replay with
            # the same result, whether the attempt itself is still planned or not.
            if seg_state in ('done', 'failed'):
                if seg_state == ('done' if ok else 'failed'):
                    return False
                raise TimelineConflict('acknowledgement result does not match confirmed segment')
            if state != 'planned':
                raise TimelineConflict('acknowledgement does not match the active attempt')
            if segment != confirmed:
                raise TimelineConflict('segments must be acknowledged in order')
            if now < end:
                raise TimelineConflict('segment cannot be confirmed before its end tick')
            if ok:
                db.execute("UPDATE backfill_segments SET state='done' WHERE job=? AND attempt=? AND seq=?",
                           (job, attempt, seq))
                db.execute('UPDATE backfill_jobs SET confirmed=?, remaining=remaining-? WHERE job=?',
                           (confirmed + 1, work, job))
                if confirmed + 1 == len(seg_row):
                    db.execute("UPDATE backfill_jobs SET state='done' WHERE job=?", (job,))
            else:
                db.execute("UPDATE backfill_segments SET state='failed' WHERE job=? AND attempt=? AND seq=?",
                           (job, attempt, seq))
                db.execute("UPDATE backfill_segments SET state='cancelled' WHERE job=? AND attempt=? AND seq>?",
                           (job, attempt, seq))
                db.execute("UPDATE backfill_jobs SET state='failed' WHERE job=?", (job,))
            return True

    def retry_backfill(self, job, *, earliest, deadline):
        if (not isinstance(job, str) or not job or type(earliest) is not int
                or type(deadline) is not int):
            raise ValueError('invalid backfill retry')
        with self._db(write=True) as db:
            now = self._now(db)
            if not (now <= earliest < deadline):
                raise ValueError('backfill window must satisfy now <= earliest < deadline')
            row = db.execute(
                'SELECT attempt, state, remaining, work, checkpoint, spread, members '
                'FROM backfill_jobs WHERE job=?', (job,)).fetchone()
            if not row:
                raise TimelineConflict('unknown backfill job')
            attempt, state, remaining, work, checkpoint, spread, members_raw = row
            if state != 'failed':
                raise TimelineConflict('only failed backfill jobs may be retried')
            if self._timeline_blocked(db):
                raise TimelineConflict('pool is draining, holds a guard, or joins cross-pool coordination')
            self._prune_windows(db, now)
            if self._timeline_count(db, now) >= TIMELINE_LIMIT:
                raise ValueError('timeline job limit reached')
            members = self._members_from_json(members_raw)
            budget = _Budget()
            segments = self._plan_segments(db, now, earliest, deadline, members, remaining,
                                           checkpoint, bool(spread), budget)
            if segments is None:
                return self._backfill_status(db, job)
            new_attempt = attempt + 1
            db.execute('UPDATE backfill_jobs SET attempt=?, state=?, remaining=?, confirmed=? WHERE job=?',
                       (new_attempt, 'planned', remaining, 0, job))
            self._insert_segments(db, job, new_attempt, segments)
            return self._backfill_status(db, job)

    def discard_backfill(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db(write=True) as db:
            state = db.execute('SELECT state FROM backfill_jobs WHERE job=?', (job,)).fetchone()
            if not state:
                raise TimelineConflict('unknown backfill job')
            if state[0] not in ('done', 'failed'):
                raise TimelineConflict('only finished backfill records may be discarded')
            db.execute('DELETE FROM backfill_segments WHERE job=?', (job,))
            db.execute('DELETE FROM backfill_jobs WHERE job=?', (job,))
        return None

    # ----------------------------------------------------------------- helpers
    @staticmethod
    def _require_drain(db, worker):
        if not db.execute('SELECT 1 FROM drains WHERE worker=?', (worker,)).fetchone():
            raise DrainConflict('worker is not draining')

    @staticmethod
    def _action_dict(worker, row):
        seq, job, member, kind, target, slots = row
        return {'id': f'a{seq}', 'kind': kind, 'job': job, 'member': member, 'worker': target}

    def _load_state(self, db, drain_worker):
        workers = {name: (rack, slots) for name, rack, slots in db.execute(
            'SELECT name, rack, slots FROM workers')}
        anchors = {(job, member): host
                   for job, member, host, _ in db.execute('SELECT job,member,worker,slots FROM placements')}
        copies = {}
        for job, member, host, slots, role in db.execute(
                'SELECT job,member,worker,slots,role FROM copies ORDER BY job,member,role'):
            copies.setdefault((job, member), []).append([host, slots, role])
        jobs = {}
        for job, min_running, spread in db.execute('SELECT job,min_running,spread FROM drain_jobs'):
            cfg = {'min_running': min_running, 'spread': bool(spread), 'members': {}, 'eligible': {}}
            for member, slots, eligible in db.execute(
                    'SELECT member,slots,eligible FROM drain_members WHERE job=?', (job,)):
                cfg['members'][member] = slots
                cfg['eligible'][member] = tuple(json.loads(eligible))
            jobs[job] = cfg
        for job, cfg in jobs.items():
            for member in cfg['members']:
                copies.setdefault((job, member), [])
        extra = {}
        for worker, slots in db.execute('SELECT worker, SUM(slots) FROM fed_occupancy GROUP BY worker'):
            extra[worker] = extra.get(worker, 0) + slots
        for worker, slots in Scheduler._fabric_worker_usage(db).items():
            extra[worker] = extra.get(worker, 0) + slots
        return _State(workers, anchors, copies, jobs, drain_worker, extra)


# ===================================================================== federation
class Federation:
    """Coordinate gang reservations that span two or three independent pools.

    ``path`` is a coordination SQLite database.  Each pool is an existing
    :class:`Scheduler` backed by its own SQLite file.  A pool belongs to at most
    one coordination database; the ownership is recorded in the pool itself.
    """

    MAX_JOBS = 16

    def __init__(self, path, pools):
        if not isinstance(pools, dict) or not 2 <= len(pools) <= 3:
            raise ValueError('a federation needs two or three pools')
        if any(not isinstance(name, str) or not name for name in pools):
            raise ValueError('invalid pool name')
        if any(not isinstance(sched, Scheduler) for sched in pools.values()):
            raise ValueError('invalid pool scheduler')
        self.path = os.path.abspath(str(path))
        self.pools = dict(pools)
        pool_paths = [os.path.abspath(str(s.path)) for s in self.pools.values()]
        if len(set(pool_paths)) != len(pool_paths):
            raise ValueError('pool files must be distinct')
        if self.path in pool_paths:
            raise ValueError('coordination file must differ from pool files')
        if not all(os.path.exists(p) for p in pool_paths):
            raise ValueError('unknown pool file')
        self._pool_paths = dict(zip(self.pools, pool_paths))
        self._lock_path = self.path + '.lock'
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS fed_pools (name TEXT PRIMARY KEY, path TEXT)')
            db.execute('CREATE TABLE IF NOT EXISTS fed_jobs '
                       '(job TEXT PRIMARY KEY, members TEXT, spread INTEGER, placement TEXT)')
            stored = dict(db.execute('SELECT name, path FROM fed_pools'))
            requested = {name: self._pool_paths[name] for name in self.pools}
            if stored and stored != requested:
                raise ValueError('coordination file belongs to a different pool set')
            if not stored:
                db.executemany('INSERT INTO fed_pools VALUES (?,?)', sorted(requested.items()))
        for name, sched in self.pools.items():
            with closing(sqlite3.connect(sched.path, timeout=3)) as db, db:
                db.execute('CREATE TABLE IF NOT EXISTS fed_occupancy (job TEXT, member TEXT, '
                           'worker TEXT, slots INTEGER, coord TEXT, state TEXT, '
                           'PRIMARY KEY(job,member))')
                db.execute('CREATE TABLE IF NOT EXISTS fed_pool_owner '
                           '(id INTEGER PRIMARY KEY CHECK(id=1), coord TEXT)')
                db.execute('CREATE TABLE IF NOT EXISTS clock (id INTEGER PRIMARY KEY CHECK(id=1), now INTEGER)')
                db.execute('CREATE TABLE IF NOT EXISTS windows (job TEXT PRIMARY KEY, start INTEGER, '
                           'end INTEGER, spread INTEGER, members TEXT, placement TEXT)')
                db.execute('CREATE TABLE IF NOT EXISTS backfill_jobs (job TEXT PRIMARY KEY, attempt INTEGER, '
                           'state TEXT, work INTEGER, remaining INTEGER, checkpoint INTEGER, spread INTEGER, '
                           'members TEXT, confirmed INTEGER)')
                db.execute('CREATE TABLE IF NOT EXISTS backfill_segments (job TEXT, attempt INTEGER, seq INTEGER, '
                           'start INTEGER, end INTEGER, work INTEGER, placement TEXT, state TEXT, '
                           'PRIMARY KEY(job,attempt,seq))')
                if not db.execute('SELECT 1 FROM clock LIMIT 1').fetchone():
                    db.execute('INSERT INTO clock VALUES (1,0)')
                now = db.execute('SELECT now FROM clock WHERE id=1').fetchone()[0]
                if (db.execute('SELECT 1 FROM windows WHERE end>? LIMIT 1', (now,)).fetchone()
                        or db.execute("SELECT 1 FROM backfill_jobs WHERE state='planned' LIMIT 1").fetchone()):
                    raise TimelineConflict(
                        'a pool with unfinished timed window occupancy cannot join cross-pool coordination')
                owner = db.execute('SELECT coord FROM fed_pool_owner WHERE id=1').fetchone()
                if owner and owner[0] != self.path:
                    raise ValueError('pool already belongs to another federation')
                if not owner:
                    db.execute('INSERT INTO fed_pool_owner VALUES (1,?)', (self.path,))
            self._ensure_rollback_journal(sched.path)
        self._ensure_rollback_journal(self.path)

    @staticmethod
    def _ensure_rollback_journal(path):
        # Multi-database atomic commit requires rollback-journal mode.
        with closing(sqlite3.connect(path, timeout=3)) as db:
            try:
                db.execute('PRAGMA journal_mode=DELETE')
            except sqlite3.OperationalError:
                pass

    @contextmanager
    def _locked(self, blocking=True):
        with closing(open(self._lock_path, 'a+')) as handle:
            flags = fcntl.LOCK_EX if blocking else fcntl.LOCK_EX | fcntl.LOCK_NB
            try:
                fcntl.flock(handle.fileno(), flags)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    # ---------------------------------------------------------------- snapshots
    @staticmethod
    def _pool_usage(conn):
        catalog = {name: (rack, slots) for name, rack, slots in
                   conn.execute('SELECT name, rack, slots FROM workers')}
        local = {worker: slots for worker, slots in
                 conn.execute('SELECT worker, SUM(slots) FROM placements GROUP BY worker')}
        fed = {worker: slots for worker, slots in
               conn.execute('SELECT worker, SUM(slots) FROM fed_occupancy GROUP BY worker')}
        fabric = {}
        if conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='fabric_jobs'"
                        ).fetchone():
            fabric = Scheduler._usage_rows(conn.execute('SELECT placement, members FROM fabric_jobs'))
        free = {name: catalog[name][1] - local.get(name, 0) - fed.get(name, 0)
                - fabric.get(name, 0) for name in catalog}
        all_drains = {row[0] for row in conn.execute('SELECT worker FROM drains')}
        active = conn.execute("SELECT 1 FROM drains WHERE state='draining'").fetchone() is not None
        guard_row = conn.execute('SELECT spread, members FROM guards WHERE id=1').fetchone()
        guard = None
        if guard_row:
            spread, raw = guard_row
            guard_members = tuple(Member(m['name'], m['slots'], tuple(m['eligible']))
                                  for m in json.loads(raw))
            guard = (bool(spread), guard_members)
        return {'catalog': catalog, 'free': free, 'drains': all_drains,
                'draining': active, 'guard': guard}

    def _snapshot(self):
        snaps = {}
        for name, sched in self.pools.items():
            with closing(sqlite3.connect(sched.path, timeout=3)) as db:
                snaps[name] = self._pool_usage(db)
        return snaps

    def _has_pending(self):
        for sched in self.pools.values():
            with closing(sqlite3.connect(sched.path, timeout=3)) as db:
                if db.execute("SELECT 1 FROM fed_occupancy WHERE coord=? AND state!='ready' LIMIT 1",
                              (self.path,)).fetchone():
                    return True
        return False

    # ----------------------------------------------------------------- reserve
    @staticmethod
    def _validate(job, members, spread, checkpoint):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not 1 <= len(members) <= 12
                or len({m.name for m in members}) != len(members)
                or any(not isinstance(m, FederatedMember) or not isinstance(m.name, str) or not m.name
                       or type(m.slots) is not int or not 1 <= m.slots <= 1024 for m in members)
                or not isinstance(spread, bool)
                or (checkpoint is not None and not callable(checkpoint))):
            raise ValueError('invalid federated gang')
        for member in members:
            if not isinstance(member.eligible, (tuple, list)):
                raise ValueError('invalid federated eligibility')
            for item in member.eligible:
                if (not isinstance(item, (tuple, list)) or len(item) != 2
                        or not isinstance(item[0], str) or not isinstance(item[1], str)):
                    raise ValueError('invalid federated eligibility')
        return members

    def reserve(self, job, members, *, spread=False, checkpoint=None):
        members = self._validate(job, members, spread, checkpoint)
        with self._locked():
            if self._has_pending():
                raise FederationConflict('a previous cross-pool change must be recovered first')
            snaps = self._snapshot()
            for member in members:
                for pool, worker in member.eligible:
                    if pool not in snaps or worker not in snaps[pool]['catalog']:
                        raise ValueError('eligible worker is outside the pool catalog')
            with closing(sqlite3.connect(self.path, timeout=3)) as db:
                if db.execute('SELECT 1 FROM fed_jobs WHERE job=?', (job,)).fetchone():
                    raise ValueError('job already reserved')
                count = db.execute('SELECT COUNT(*) FROM fed_jobs').fetchone()[0]
                if count >= self.MAX_JOBS:
                    raise ValueError('cross-pool job limit reached')
            budget = _Budget()
            layout = self._select(members, spread, snaps, budget)
            pools_used = sorted({pool for pool, _ in layout.values()})
            per_pool = {pool: [] for pool in pools_used}
            member_by_name = {m.name: m for m in members}
            for name, (pool, worker) in layout.items():
                per_pool[pool].append((name, worker, member_by_name[name].slots))
            try:
                for index, pool in enumerate(pools_used):
                    outcome = self._stage_pool(pool, job, per_pool[pool], budget)
                    if outcome != 'ok':
                        if outcome == 'guard':
                            raise GuardBlocked('guard blocked by cross-pool reservation')
                        raise NoPlacement('no complete layout fits')
                    if index == 0 and checkpoint is not None:
                        checkpoint()
                self._publish_reserve(job, members, spread, layout, per_pool, pools_used, budget)
            except BaseException:
                self._drop_preparing(job)
                raise
            return {name: (pool, worker) for name, (pool, worker) in layout.items()}

    def _select(self, members, spread, snaps, budget):
        available = {}
        for pool, snap in snaps.items():
            if snap['draining']:
                continue
            for worker, (rack, _) in snap['catalog'].items():
                if worker in snap['drains']:
                    continue
                free = snap['free'].get(worker, 0)
                if free > 0:
                    available[(pool, worker)] = (rack, free)
        candidates = {}
        for member in members:
            options, seen = [], set()
            for pool, worker in (member.eligible or sorted(available)):
                key = (pool, worker)
                if key in seen or key not in available or available[key][1] < member.slots:
                    continue
                seen.add(key)
                options.append((key, available[key][0]))
            candidates[member.name] = options
        ordered = sorted(members, key=lambda m: (len(candidates[m.name]), -m.slots, m.name))
        free = {key: value[1] for key, value in available.items()}
        racks, assign = set(), {}
        physical, guard_blocked = [False], [False]

        def guard_ok(used_pools):
            for pool in used_pools:
                snap = snaps[pool]
                if snap['guard'] is None:
                    continue
                guard_spread, guard_members = snap['guard']
                pool_free = {worker: free.get((pool, worker), 0) for worker in snap['catalog']}
                if not _guard_fits(snap['catalog'], pool_free, guard_members, guard_spread, budget):
                    return False
            return True

        def search(index):
            if index == len(ordered):
                used = {pool for (pool, _) in assign.values()}
                if len(used) < 2:
                    return None
                physical[0] = True
                if not guard_ok(used):
                    guard_blocked[0] = True
                    return None
                return dict(assign)
            member = ordered[index]
            for (pool, worker), rack in candidates[member.name]:
                budget.tick()
                if free[(pool, worker)] < member.slots or (spread and (pool, rack) in racks):
                    continue
                free[(pool, worker)] -= member.slots
                assign[member.name] = (pool, worker)
                if spread:
                    racks.add((pool, rack))
                found = search(index + 1)
                if found is not None:
                    return found
                if spread:
                    racks.remove((pool, rack))
                free[(pool, worker)] += member.slots
                del assign[member.name]
            return None

        result = search(0)
        if result is None:
            if physical[0] and guard_blocked[0]:
                raise GuardBlocked('guard blocked by cross-pool reservation')
            raise NoPlacement('no complete layout fits')
        return result

    def _stage_pool(self, pool, job, items, budget):
        path = self._pool_paths[pool]
        conn = sqlite3.connect(path, timeout=3, isolation_level=None)
        try:
            conn.execute('BEGIN IMMEDIATE')
            snap = self._pool_usage(conn)
            if snap['draining']:
                conn.execute('ROLLBACK')
                return 'capacity'
            free = dict(snap['free'])
            for _, worker, slots in items:
                if worker in snap['drains'] or free.get(worker, 0) < slots:
                    conn.execute('ROLLBACK')
                    return 'capacity'
                free[worker] -= slots
            if snap['guard'] is not None:
                if not _guard_fits(snap['catalog'], free, snap['guard'][1],
                                   snap['guard'][0], budget):
                    conn.execute('ROLLBACK')
                    return 'guard'
            for member, worker, slots in items:
                conn.execute('INSERT INTO fed_occupancy VALUES (?,?,?,?,?,?)',
                             (job, member, worker, slots, self.path, 'preparing'))
            conn.execute('COMMIT')
            return 'ok'
        except BaseException:
            try:
                conn.execute('ROLLBACK')
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    def _attached(self):
        conn = sqlite3.connect(self.path, timeout=3, isolation_level=None)
        aliases = {}
        for index, name in enumerate(self.pools):
            alias = f'pool_{index}'
            conn.execute(f'ATTACH DATABASE ? AS {alias}', (self._pool_paths[name],))
            aliases[name] = alias
        return conn, aliases

    def _publish_reserve(self, job, members, spread, layout, per_pool, pools_used, budget):
        conn, aliases = self._attached()
        try:
            conn.execute('BEGIN IMMEDIATE')
            for pool in pools_used:
                alias = aliases[pool]
                # Touch our held rows first: this acquires the pool's write lock,
                # so the verification below cannot race a local allocator.
                changed = conn.execute(
                    f"UPDATE {alias}.fed_occupancy SET state='ready' "
                    "WHERE job=? AND coord=? AND state='preparing'", (job, self.path)).rowcount
                if changed != len(per_pool[pool]):
                    conn.execute('ROLLBACK')
                    self._drop_preparing(job)
                    raise NoPlacement('no complete layout fits')
                snap = self._pool_usage_alias(conn, alias)
                # ``snap['free']`` already excludes our just-published rows: it is the
                # capacity the pool would have left for others.  Reconstruct the
                # pre-reservation view to confirm capacity was not oversubscribed.
                after = dict(snap['free'])
                prior = dict(after)
                for _, worker, slots in per_pool[pool]:
                    prior[worker] = prior.get(worker, 0) + slots
                for _, worker, slots in per_pool[pool]:
                    if prior.get(worker, 0) < slots or worker in snap['drains']:
                        conn.execute('ROLLBACK')
                        self._drop_preparing(job)
                        raise NoPlacement('no complete layout fits')
                if snap['guard'] is not None:
                    # The guard must still be claimable with only the capacity this
                    # reservation leaves behind.
                    if not _guard_fits(snap['catalog'], after, snap['guard'][1],
                                      snap['guard'][0], budget):
                        conn.execute('ROLLBACK')
                        self._drop_preparing(job)
                        raise GuardBlocked('guard blocked by cross-pool reservation')
            placement = {name: [pool, worker] for name, (pool, worker) in layout.items()}
            conn.execute('INSERT INTO fed_jobs VALUES (?,?,?,?)',
                         (job, json.dumps([{'name': m.name, 'slots': m.slots,
                                            'eligible': [list(e) for e in m.eligible]}
                                           for m in members]),
                          int(spread), json.dumps(placement)))
            conn.execute('COMMIT')
        except BaseException:
            try:
                conn.execute('ROLLBACK')
            except sqlite3.Error:
                pass
            raise
        finally:
            conn.close()

    @staticmethod
    def _pool_usage_alias(conn, alias):
        catalog = {name: (rack, slots) for name, rack, slots in
                   conn.execute(f'SELECT name, rack, slots FROM {alias}.workers')}
        local = {worker: slots for worker, slots in
                 conn.execute(f'SELECT worker, SUM(slots) FROM {alias}.placements GROUP BY worker')}
        fed = {worker: slots for worker, slots in
               conn.execute(f'SELECT worker, SUM(slots) FROM {alias}.fed_occupancy GROUP BY worker')}
        fabric = {}
        if conn.execute(f"SELECT 1 FROM {alias}.sqlite_master WHERE type='table' "
                        "AND name='fabric_jobs'").fetchone():
            fabric = Scheduler._usage_rows(conn.execute(
                f'SELECT placement, members FROM {alias}.fabric_jobs'))
        free = {name: catalog[name][1] - local.get(name, 0) - fed.get(name, 0)
                - fabric.get(name, 0) for name in catalog}
        drains = {row[0] for row in conn.execute(f'SELECT worker FROM {alias}.drains')}
        guard_row = conn.execute(f'SELECT spread, members FROM {alias}.guards WHERE id=1').fetchone()
        guard = None
        if guard_row:
            spread, raw = guard_row
            guard = (bool(spread), tuple(Member(m['name'], m['slots'], tuple(m['eligible']))
                                         for m in json.loads(raw)))
        return {'catalog': catalog, 'free': free, 'drains': drains, 'guard': guard}

    def _drop_preparing(self, job):
        for sched in self.pools.values():
            with closing(sqlite3.connect(sched.path, timeout=3)) as db, db:
                db.execute("DELETE FROM fed_occupancy WHERE job=? AND coord=? AND state!='ready'",
                           (job, self.path))

    # ------------------------------------------------------------ reads/release
    def placement(self, job):
        with closing(sqlite3.connect(self.path, timeout=3)) as db:
            row = db.execute('SELECT placement FROM fed_jobs WHERE job=?', (job,)).fetchone()
        if not row:
            return {}
        return {name: (pool, worker) for name, (pool, worker) in json.loads(row[0]).items()}

    def release(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._locked():
            if self._has_pending():
                raise FederationConflict('a previous cross-pool change must be recovered first')
            with closing(sqlite3.connect(self.path, timeout=3)) as db:
                row = db.execute('SELECT placement FROM fed_jobs WHERE job=?', (job,)).fetchone()
            if not row:
                return 0
            count = len(json.loads(row[0]))
            conn, aliases = self._attached()
            try:
                conn.execute('BEGIN IMMEDIATE')
                conn.execute('DELETE FROM fed_jobs WHERE job=?', (job,))
                for alias in aliases.values():
                    conn.execute(f'DELETE FROM {alias}.fed_occupancy WHERE job=? AND coord=?',
                                 (job, self.path))
                conn.execute('COMMIT')
            except BaseException:
                try:
                    conn.execute('ROLLBACK')
                except sqlite3.Error:
                    pass
                raise
            finally:
                conn.close()
            return count

    # ---------------------------------------------------------------- recovery
    def recover(self):
        with self._locked():
            # Re-open every database so SQLite rolls back any interrupted multi-db
            # commit from its hot journal before we inspect or clean anything.
            for sched in self.pools.values():
                with closing(sqlite3.connect(sched.path, timeout=3)) as db:
                    db.execute('BEGIN')
                    db.execute('ROLLBACK')
            with closing(sqlite3.connect(self.path, timeout=3)) as db:
                db.execute('BEGIN')
                db.execute('ROLLBACK')
            # A committed result must survive; anything still preparing is undone.
            with closing(sqlite3.connect(self.path, timeout=3)) as db:
                committed = {row[0] for row in db.execute('SELECT job FROM fed_jobs')}
            for sched in self.pools.values():
                with closing(sqlite3.connect(sched.path, timeout=3)) as db, db:
                    db.execute("DELETE FROM fed_occupancy WHERE coord=? AND state!='ready'",
                               (self.path,))
                    # Defensive cleanup of a torn multi-database commit: a ready
                    # row whose job never landed in the coordination database.
                    orphans = [row[0] for row in db.execute(
                        "SELECT job FROM fed_occupancy WHERE coord=? AND state='ready'",
                        (self.path,)) if row[0] not in committed]
                    for orphan in orphans:
                        db.execute('DELETE FROM fed_occupancy WHERE coord=? AND job=?',
                                   (self.path, orphan))
        return None


# ====================================================================== fabric
class Fabric:
    """Admit a gang together with rack-link paths for its internal flows.

    One topology is registered per :class:`Scheduler` database.  ``driver`` is
    the caller's switch adapter; it is the only view of the device the fabric
    ever consults.  Paths and the entries currently receiving packets are
    published atomically in the scheduler database, while maintenance keeps a
    durable pending record so ``recover`` can undo a half-installed relayout.
    """

    MAX_JOBS = 4
    MAX_LINKS = 48
    MAX_TRANSIT = 16
    MAX_FLOWS = 8

    def __init__(self, scheduler, links, driver):
        if not isinstance(scheduler, Scheduler):
            raise ValueError('invalid scheduler')
        if not os.path.exists(str(scheduler.path)):
            raise ValueError('unknown scheduler database')
        for method in ('inspect', 'install', 'select', 'drain', 'remove'):
            if not callable(getattr(driver, method, None)):
                raise ValueError('invalid switch driver')
        self.scheduler = scheduler
        self.driver = driver
        self._db_path = os.path.abspath(str(scheduler.path))
        self._lock_path = self._db_path + '.fabric.lock'
        with closing(sqlite3.connect(self._db_path, timeout=3)) as db:
            racks = {row[0] for row in db.execute('SELECT rack FROM workers')}
        specs = self._validate_links(links, racks)
        with self._db(write=True) as db:
            self._create_tables(db)
            stored = [tuple(row) for row in db.execute(
                'SELECT name, src, dst, capacity FROM fabric_links ORDER BY name')]
            initialized = db.execute('SELECT 1 FROM fabric_meta WHERE id=1').fetchone()
            if initialized:
                if stored != specs:
                    raise ValueError('fabric topology differs from the stored one')
            else:
                db.executemany('INSERT INTO fabric_links VALUES (?,?,?,?,0)', specs)
                db.execute('INSERT INTO fabric_meta VALUES (1,1)')

    @staticmethod
    def _create_tables(db):
        db.execute('CREATE TABLE IF NOT EXISTS fabric_links '
                   '(name TEXT PRIMARY KEY, src TEXT, dst TEXT, capacity INTEGER, disabled INTEGER)')
        db.execute('CREATE TABLE IF NOT EXISTS fabric_meta (id INTEGER PRIMARY KEY CHECK(id=1), '
                   'version INTEGER)')
        db.execute('CREATE TABLE IF NOT EXISTS fabric_jobs (job TEXT PRIMARY KEY, members TEXT, '
                   'spread INTEGER, placement TEXT, flows TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS fabric_pending (id INTEGER PRIMARY KEY CHECK(id=1), '
                   'record TEXT)')

    @classmethod
    def _validate_links(cls, links, racks):
        try:
            items = list(links)
        except TypeError:
            raise ValueError('invalid fabric topology')
        if len(items) > cls.MAX_LINKS:
            raise ValueError('too many fabric links')
        seen, transit, out = set(), set(), []
        for item in items:
            if not isinstance(item, (tuple, list)) or len(item) != 4:
                raise ValueError('invalid fabric link')
            name, src, dst, capacity = item
            if (not isinstance(name, str) or not name
                    or not isinstance(src, str) or not src
                    or not isinstance(dst, str) or not dst
                    or type(capacity) is not int or not 1 <= capacity <= 1024
                    or name in seen):
                raise ValueError('invalid fabric link')
            seen.add(name)
            for node in (src, dst):
                if node not in racks:
                    transit.add(node)
            out.append((name, src, dst, capacity))
        if len(transit) > cls.MAX_TRANSIT:
            raise ValueError('too many transit nodes')
        return sorted(out, key=lambda row: row[0])

    @contextmanager
    def _db(self, *, write=False):
        with closing(sqlite3.connect(self._db_path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    @contextmanager
    def _locked(self):
        with closing(open(self._lock_path, 'a+')) as handle:
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                yield False
                return
            try:
                yield True
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    # --------------------------------------------------------------- admission
    @staticmethod
    def _validate_spec(job, members, flows, spread):
        members = tuple(members)
        flows = tuple(flows)
        if (not isinstance(job, str) or not job or not 1 <= len(members) <= 12
                or len({m.name for m in members}) != len(members)
                or any(not isinstance(m, Member) or not isinstance(m.name, str) or not m.name
                       or type(m.slots) is not int or not 1 <= m.slots <= 1024
                       for m in members)
                or not isinstance(spread, bool)):
            raise ValueError('invalid network gang')
        if not 1 <= len(flows) <= Fabric.MAX_FLOWS:
            raise ValueError('invalid flows')
        names = {m.name for m in members}
        seen = set()
        checked = []
        for item in flows:
            if not isinstance(item, (tuple, list)) or len(item) != 4:
                raise ValueError('invalid flow')
            name, src, dst, rate = item
            if (not isinstance(name, str) or not name or name in seen
                    or not isinstance(src, str) or not isinstance(dst, str)
                    or src not in names or dst not in names or src == dst
                    or type(rate) is not int or not 1 <= rate <= 1024):
                raise ValueError('invalid flow')
            seen.add(name)
            checked.append((name, src, dst, rate))
        return members, tuple(checked)

    def _graph(self, db):
        """Adjacency and residual capacities over enabled links only."""
        usage = {}
        for raw in db.execute('SELECT flows FROM fabric_jobs'):
            for flow in json.loads(raw[0]):
                for link in flow['path']:
                    usage[link] = usage.get(link, 0) + flow['rate']
        adj, residual = {}, {}
        for name, src, dst, capacity, disabled in db.execute(
                'SELECT name, src, dst, capacity, disabled FROM fabric_links ORDER BY name'):
            if disabled:
                continue
            adj.setdefault(src, []).append((name, dst))
            residual[name] = capacity - usage.get(name, 0)
        for node in adj:
            adj[node].sort()
        return adj, residual

    def _routes(self, adj, src, dst, budget, limit=256):
        """The first few simple source-to-destination paths, counting each edge.

        Every edge considered costs one unit of the shared budget.  The walk is
        depth-first in link-name order and stops early once ``limit`` paths are
        known, which keeps wide topologies from exhausting the budget while still
        leaving room to pick a different route when capacities conflict.
        """
        if src == dst:
            return [()]
        found = []

        def walk(node, path, seen):
            for link, nxt in adj.get(node, ()):
                if len(found) >= limit:
                    return
                if nxt in seen:
                    continue
                budget.tick()
                extended = path + (link,)
                if nxt == dst:
                    found.append(extended)
                else:
                    walk(nxt, extended, seen | {nxt})

        walk(src, (), {src})
        return found

    def _assign_flows(self, specs, adj, residual, budget):
        """Choose a path for every flow without exceeding link capacities."""
        ordered = sorted(specs, key=lambda spec: (-spec[1], str(spec[0])))
        cache = {}

        def candidates(src, dst):
            key = (src, dst)
            if key not in cache:
                cache[key] = self._routes(adj, src, dst, budget)
            return cache[key]

        def search(index, remaining):
            if index == len(ordered):
                return {}
            key, rate, src, dst = ordered[index]
            for path in candidates(src, dst):
                budget.tick()
                if all(remaining.get(link, 0) >= rate for link in path):
                    nxt = dict(remaining)
                    for link in path:
                        nxt[link] = nxt.get(link, 0) - rate
                    rest = search(index + 1, nxt)
                    if rest is not None:
                        rest[key] = path
                        return rest
            return None

        return search(0, dict(residual))

    def _admit(self, db, workers, members, flows, spread, guard, budget):
        catalog = {name: (rack, slots) for name, rack, slots in workers}
        free = {name: slots for name, _, slots in workers}
        options = {m.name: [(name, rack) for name, rack, slots in workers
                            if slots >= m.slots and (not m.eligible or name in m.eligible)]
                   for m in members}
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        adj, residual = self._graph(db)
        assigned, racks = {}, set()
        flow_specs = [(name, rate, src, dst) for name, src, dst, rate in flows]
        physical, guard_break, guard_ok = [False], [False], [False]

        def leaf():
            physical[0] = True
            if guard is not None and not _guard_fits(
                    catalog, free, guard[1], guard[0], budget):
                guard_break[0] = True
                return None
            guard_ok[0] = True
            specs = [((name,), rate, catalog[assigned[src]][0], catalog[assigned[dst]][0])
                     for name, rate, src, dst in flow_specs]
            plan = self._assign_flows(specs, adj, residual, budget)
            if plan is None:
                return None
            return dict(assigned), {name: plan[(name,)] for name, _, _, _ in flow_specs}

        def search(index):
            if index == len(ordered):
                return leaf()
            member = ordered[index]
            for name, rack in options[member.name]:
                budget.tick()
                if free[name] < member.slots or (spread and rack in racks):
                    continue
                free[name] -= member.slots
                assigned[member.name] = name
                if spread:
                    racks.add(rack)
                found = search(index + 1)
                if found is not None:
                    return found
                if spread:
                    racks.remove(rack)
                del assigned[member.name]
                free[name] += member.slots
            return None

        result = search(0)
        if result is not None:
            return result
        if not physical[0]:
            raise NoPlacement('no complete layout fits')
        if guard is not None and guard_break[0] and not guard_ok[0]:
            raise GuardBlocked('guard blocked by network reservation')
        raise FabricBlocked('no link paths can carry the flows')

    def _teardown(self, job, installed):
        for flow, path in installed:
            try:
                self.driver.select(job, flow, None)
            except Exception:
                pass
            try:
                self.driver.drain(job, flow, path)
            except Exception:
                pass
            try:
                self.driver.remove(job, flow, path)
            except Exception:
                pass

    def reserve(self, job, members, flows, *, spread=False):
        members, flows = self._validate_spec(job, members, flows, spread)
        with self._locked() as locked:
            if not locked:
                raise FabricConflict('another fabric operation is in progress')
            with self._db(write=True) as db:
                if db.execute('SELECT 1 FROM fabric_pending WHERE id=1').fetchone():
                    raise FabricConflict('an unfinished maintenance must be recovered first')
                if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1"
                              ).fetchone():
                    raise FabricConflict('an evacuating pool cannot admit network jobs')
                if (db.execute('SELECT 1 FROM placements WHERE job=? LIMIT 1', (job,)).fetchone()
                        or db.execute('SELECT 1 FROM fabric_jobs WHERE job=? LIMIT 1', (job,)).fetchone()):
                    raise ValueError('job already reserved')
                if db.execute('SELECT 1 FROM checkpoints WHERE job=? LIMIT 1', (job,)).fetchone():
                    raise CheckpointConflict('job name is held by a checkpoint takeover')
                if db.execute('SELECT COUNT(*) FROM fabric_jobs').fetchone()[0] >= self.MAX_JOBS:
                    raise ValueError('network job limit reached')
                workers = self.scheduler._free_workers(db)
                guard = Scheduler._load_guard(db)
                placement, paths = self._admit(
                    db, workers, members, flows, spread, guard, _Budget())
                installed = []
                try:
                    for name, src, dst, rate in flows:
                        path = paths[name]
                        self.driver.install(job, name, path, rate)
                        installed.append((name, path))
                    for name, src, dst, rate in flows:
                        self.driver.select(job, name, paths[name])
                    db.execute('INSERT INTO fabric_jobs VALUES (?,?,?,?,?)',
                               (job,
                                json.dumps([{'name': m.name, 'slots': m.slots,
                                             'eligible': list(m.eligible)} for m in members]),
                                int(spread),
                                json.dumps(placement, sort_keys=True),
                                json.dumps([{'name': name, 'src': src, 'dst': dst, 'rate': rate,
                                             'path': list(paths[name])}
                                            for name, src, dst, rate in flows], sort_keys=True)))
                except BaseException:
                    self._teardown(job, installed)
                    raise
        return {'placement': dict(placement), 'paths': {name: tuple(paths[name]) for name in paths}}

    # ---------------------------------------------------------------- status
    @staticmethod
    def _public(row):
        placement = json.loads(row[0])
        flows = json.loads(row[1])
        return {'placement': dict(placement),
                'paths': {flow['name']: tuple(flow['path']) for flow in flows}}

    def status(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._db() as db:
            row = db.execute('SELECT placement, flows FROM fabric_jobs WHERE job=?', (job,)).fetchone()
        if row is None:
            return None
        return self._public(row)

    # ------------------------------------------------------------- maintenance
    def _known_flows(self, db):
        """Every durable flow record as {job, name, src, dst, rate, path}."""
        out = []
        for job, placement, members_raw, flows_raw in db.execute(
                'SELECT job, placement, members, flows FROM fabric_jobs ORDER BY job'):
            placement = json.loads(placement)
            member_worker = {item['name']: placement[item['name']]
                             for item in json.loads(members_raw)}
            for flow in json.loads(flows_raw):
                out.append({'job': job, 'name': flow['name'], 'src': flow['src'],
                            'dst': flow['dst'], 'rate': flow['rate'],
                            'path': tuple(flow['path']),
                            'src_worker': member_worker[flow['src']],
                            'dst_worker': member_worker[flow['dst']]})
        return out

    def _affected_plans(self, db, disabled, flows, budget):
        """Re-path every flow whose published path uses ``disabled``.

        Returns ``[(job, flow, new_path)]`` for the affected flows, or ``None``
        when no legal common replacement exists.  Unaffected flows keep their
        published paths and their bandwidth is subtracted from the base capacity,
        so the replacements cannot oversell any shared link.
        """
        catalog = {name: (rack, slots) for name, rack, slots in db.execute(
            'SELECT name, rack, slots FROM workers')}
        adj, residual = self._graph(db)
        # The link is not disabled yet (a failed maintenance must leave it usable),
        # so remove it from the routing graph for this planning pass only.
        for src, links in adj.items():
            adj[src] = [(link, target) for link, target in links if link != disabled]
        base = dict(residual)
        # Flows that are rerouted vacate their old reservations.  Only their
        # non-disabled links return capacity; the disabled link is excluded
        # from the graph below anyway.  Unaffected flows keep their reservations.
        for flow in flows:
            if disabled not in flow['path']:
                continue
            for link in flow['path']:
                if link != disabled:
                    base[link] = base.get(link, 0) + flow['rate']
        affected = [flow for flow in flows if disabled in flow['path']]
        specs = [((flow['job'], flow['name']), flow['rate'], catalog[flow['src_worker']][0],
                  catalog[flow['dst_worker']][0]) for flow in affected]
        plan = self._assign_flows(specs, adj, base, budget)
        if plan is None:
            return None
        return [(flow['job'], flow, tuple(plan[(flow['job'], flow['name'])]))
                for flow in affected]

    def _deployed(self, job, flow_names=()):
        # The switch adapter is the sole source of truth for installed rules.
        deployed = {}
        for flow in flow_names or self.scheduler_flows(job):
            deployed[flow] = [tuple(path) for path in self.driver.inspect(job, flow)['paths']]
        return deployed

    def scheduler_flows(self, job):
        with self._db() as db:
            row = db.execute('SELECT flows FROM fabric_jobs WHERE job=?', (job,)).fetchone()
        return [] if row is None else [flow['name'] for flow in json.loads(row[0])]

    def maintain(self, link):
        if not isinstance(link, str) or not link:
            raise ValueError('invalid link')
        with self._locked() as locked:
            if not locked:
                raise FabricConflict('another fabric operation is in progress')
            with self._db() as db:
                if db.execute('SELECT 1 FROM fabric_pending WHERE id=1').fetchone():
                    raise FabricConflict('an unfinished maintenance must be recovered first')
                row = db.execute('SELECT disabled FROM fabric_links WHERE name=?',
                                 (link,)).fetchone()
                if row is None:
                    raise ValueError('unknown fabric link')
                if row[0]:
                    return None
                flows = self._known_flows(db)
                has_affected = any(link in flow['path'] for flow in flows)
                plans = (self._affected_plans(db, link, flows, _Budget())
                         if has_affected else [])
            deployed = {}
            for flow in flows:
                shape = self.driver.inspect(flow['job'], flow['name'])
                paths = [tuple(path) for path in shape['paths']]
                active = shape['active']
                deployed[(flow['job'], flow['name'])] = (
                    paths, None if active is None else tuple(active))
            if not has_affected:
                with self._db(write=True) as write_db:
                    write_db.execute('UPDATE fabric_links SET disabled=1 WHERE name=?',
                                     (link,))
                return None
            if plans is None:
                raise FabricBlocked('no replacement path for the affected flows')
            # The pending record becomes durable before the device is touched, so
            # a crash at any later point can always be rolled back by recover().
            with self._db(write=True) as db:
                if db.execute('SELECT 1 FROM fabric_pending WHERE id=1').fetchone():
                    raise FabricConflict('an unfinished maintenance must be recovered first')
                if db.execute('SELECT disabled FROM fabric_links WHERE name=?',
                              (link,)).fetchone()[0]:
                    return None
                record = {'link': link, 'plans': []}
                for job, flow, new_path in plans:
                    paths, active = deployed.get((job, flow['name']), ([], None))
                    rollback_entrance = flow['path'] if active is None else active
                    # Only the published path is certain to be installed and safe
                    # to depend on; other installed copies are the device's own
                    # leftovers.  Publishing keeps the public path on the old route
                    # until the new one is fully chosen, so recover() must return
                    # the entrance there before it can remove the candidate.
                    old_path = flow['path']
                    record['plans'].append({
                        'job': job, 'flow': flow['name'],
                        'old': [list(old_path)],
                        'new': list(new_path), 'rate': flow['rate'],
                        'rollback_entrance': list(rollback_entrance)})
                db.execute('INSERT OR REPLACE INTO fabric_pending VALUES (1,?)',
                           (json.dumps(record, sort_keys=True),))
            try:
                for item in record['plans']:
                    self.driver.install(item['job'], item['flow'], tuple(item['new']),
                                        item['rate'])
                for item in record['plans']:
                    self.driver.select(item['job'], item['flow'], tuple(item['new']))
                for item in record['plans']:
                    for old_path in item['old']:
                        self.driver.drain(item['job'], item['flow'], tuple(old_path))
                        self.driver.remove(item['job'], item['flow'], tuple(old_path))
                with self._db(write=True) as db:
                    self._publish_maintenance(db, record)
            except BaseException:
                try:
                    self._rollback_maintenance(record)
                except Exception:
                    # The device is still not usable: keep the pending record so a
                    # later recover() can finish the rollback.
                    pass
                else:
                    with self._db(write=True) as db:
                        db.execute('DELETE FROM fabric_pending')
                raise
        return None

    @staticmethod
    def _publish_maintenance(db, record):
        for item in record['plans']:
            row = db.execute('SELECT flows FROM fabric_jobs WHERE job=?',
                             (item['job'],)).fetchone()
            if row is None:
                continue
            flows = json.loads(row[0])
            for flow in flows:
                if flow['name'] == item['flow']:
                    flow['path'] = list(item['new'])
            db.execute('UPDATE fabric_jobs SET flows=? WHERE job=?',
                       (json.dumps(flows, sort_keys=True), item['job']))
        db.execute('UPDATE fabric_links SET disabled=1 WHERE name=? AND disabled=0',
                   (record['link'],))
        db.execute('DELETE FROM fabric_pending')

    def _rollback_maintenance(self, record):
        # Undo in the reverse order of the forward steps: hand the entrance back
        # to the old path, let its in-flight packets finish, then drop the
        # candidate paths.  Every device call tolerates a redundant repeat, so a
        # partially applied forward run is still a legal reverse run.
        for item in record['plans']:
            for old_path in item['old']:
                self.driver.install(item['job'], item['flow'], tuple(old_path), item['rate'])
            self.driver.select(item['job'], item['flow'],
                               tuple(item.get('rollback_entrance', item['old'][0])))
        for item in record['plans']:
            for old_path in item['old']:
                self.driver.drain(item['job'], item['flow'], tuple(old_path))
        for item in record['plans']:
            new = tuple(item['new'])
            if any(tuple(old) == new for old in item['old']):
                continue
            self.driver.drain(item['job'], item['flow'], new)
            self.driver.remove(item['job'], item['flow'], new)

    def recover(self):
        with self._locked() as locked:
            if not locked:
                raise FabricConflict('another fabric operation is in progress')
            with self._db() as db:
                row = db.execute('SELECT record FROM fabric_pending WHERE id=1').fetchone()
            if row is None:
                return None
            record = json.loads(row[0])
            # Restore the device to the pre-maintenance paths and entrance.  A
            # failure here leaves the pending record in place for another try.
            self._rollback_maintenance(record)
            with self._db(write=True) as db:
                db.execute('DELETE FROM fabric_pending')
        return None

    # ----------------------------------------------------------------- release
    def release(self, job):
        if not isinstance(job, str) or not job:
            raise ValueError('invalid job')
        with self._locked() as locked:
            if not locked:
                raise FabricConflict('another fabric operation is in progress')
            with self._db() as db:
                if db.execute('SELECT 1 FROM fabric_pending WHERE id=1').fetchone():
                    raise FabricConflict('an unfinished maintenance must be recovered first')
                row = db.execute('SELECT members, flows FROM fabric_jobs WHERE job=?',
                                 (job,)).fetchone()
            if row is None:
                return 0
            count = len(json.loads(row[0]))
            flows = json.loads(row[1])
            deployed = self._deployed(job, [flow['name'] for flow in flows])
            # Drain and drop every installed copy before returning the bandwidth
            # and slots.  The published path is the fallback for a device that
            # reports no rule for some flow.
            for flow in flows:
                name = flow['name']
                for path in deployed.get(name, [tuple(flow['path'])]):
                    self.driver.select(job, name, None)
                    self.driver.drain(job, name, path)
                    self.driver.remove(job, name, path)
            with self._db(write=True) as db:
                db.execute('DELETE FROM fabric_jobs WHERE job=?', (job,))
        return count

