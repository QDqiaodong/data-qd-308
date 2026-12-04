"""Place an entire multi-worker job before committing any slot reservations.

The scheduler also supports draining a worker: registered jobs are migrated to
other eligible workers through START/STOP actions that an executor confirms.
Physical slot occupancy (including unacknowledged START targets and retiring
copies) is tracked in ``copies``; ``placements`` keeps the durable anchor of
each logical member.
"""
import copy
import json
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


class NoPlacement(ValueError):
    pass


class DrainBlocked(NoPlacement):
    """A physical layout exists, but every option strands the active drain."""


class DrainConflict(Exception):
    """A drain registration, query or acknowledgement is not permitted."""


class _Budget:
    def __init__(self, limit=SEARCH_BUDGET):
        self.n = limit

    def tick(self):
        self.n -= 1
        if self.n < 0:
            raise NoPlacement('placement search budget exhausted')


class _State:
    """Mutable planner state: copies, anchors, physical usage and drain config."""

    def __init__(self, workers, anchors, copies, jobs, drain_worker):
        self.workers = workers          # name -> (rack, capacity)
        self.anchors = anchors          # (job, member) -> anchor worker
        self.copies = copies            # (job, member) -> [[worker, slots, role], ...]
        self.jobs = jobs                # job -> config dict
        self.W = drain_worker
        self.usage = {name: 0 for name in workers}
        for rows in copies.values():
            for worker, slots, _ in rows:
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


class Scheduler:
    def __init__(self, path, workers):
        self.path = path
        rows = sorted((w.name, w.rack, w.slots) for w in workers)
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
            active = db.execute("SELECT worker FROM drains WHERE state='draining'").fetchone()
            if not active:
                return self._reserve_plain(db, job, members, spread)
            return self._reserve_with_drain(db, job, members, spread, active[0])

    def _reserve_plain(self, db, job, members, spread):
        blocked = {row[0] for row in db.execute('SELECT worker FROM drains')}
        workers = db.execute('SELECT w.name,w.rack,w.slots-COALESCE(SUM(p.slots),0) '
                             'FROM workers w LEFT JOIN placements p ON w.name=p.worker '
                             'GROUP BY w.name ORDER BY w.name').fetchall()
        workers = [(name, rack, -1 if name in blocked else free) for name, rack, free in workers]
        placement = self._solve(workers, members, spread)
        self._insert_reservation(db, job, members, placement)
        return placement

    def _reserve_with_drain(self, db, job, members, spread, drain_worker):
        state = self._load_state(db, drain_worker)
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
        assignment, racks, physical = {}, set(), []

        def search(index):
            if index == len(ordered):
                physical.append(True)
                return state.find_path(budget) is not None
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
        raise DrainBlocked('drain blocked by new reservation')

    @staticmethod
    def _insert_reservation(db, job, members, placement):
        db.executemany('INSERT INTO placements VALUES (?,?,?,?)',
                       [(job, member.name, placement[member.name], member.slots) for member in members])
        db.executemany("INSERT INTO copies (job, member, worker, slots, role) VALUES (?,?,?,?,'live')",
                       [(job, member.name, placement[member.name], member.slots) for member in members])

    @staticmethod
    def _solve(workers, members, spread):
        free = {name: slots for name, _, slots in workers}
        options = {m.name: [(name, rack) for name, rack, slots in workers
                            if slots >= m.slots and (not m.eligible or name in m.eligible)] for m in members}
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        assigned, racks = {}, set()
        remaining = SEARCH_BUDGET

        def search(index):
            nonlocal remaining
            if index == len(ordered):
                return True
            member = ordered[index]
            for name, rack in options[member.name]:
                remaining -= 1
                if remaining < 0:
                    raise NoPlacement('placement search budget exhausted')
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
            if db.execute('SELECT 1 FROM drains WHERE worker=?', (worker,)).fetchone():
                raise DrainConflict('worker already draining or drained')
            if db.execute("SELECT 1 FROM drains WHERE state='draining' LIMIT 1").fetchone():
                raise DrainConflict('another drain is in progress')
            reserved = {(job, member): (host, slots)
                        for job, member, host, slots in db.execute(
                            'SELECT job, member, worker, slots FROM placements')}
            registered_jobs = set(profiles)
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
            if db.execute('SELECT 1 FROM drains LIMIT 1').fetchone():
                return dict(db.execute(
                    "SELECT member,worker FROM copies WHERE job=? AND role='live'", (job,)))
            return dict(db.execute('SELECT member, worker FROM placements WHERE job=?', (job,)))

    def release(self, job):
        with self._db(write=True) as db:
            if db.execute("SELECT 1 FROM drain_jobs WHERE job=? "
                          "AND EXISTS (SELECT 1 FROM drains WHERE state='draining')", (job,)).fetchone():
                raise DrainConflict('registered job cannot be released while draining')
            db.execute('DELETE FROM copies WHERE job=?', (job,))
            return db.execute('DELETE FROM placements WHERE job=?', (job,)).rowcount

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
        return _State(workers, anchors, copies, jobs, drain_worker)
