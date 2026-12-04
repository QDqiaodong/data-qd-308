"""Place an entire multi-worker job before committing any slot reservations."""
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass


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
            current = db.execute('SELECT * FROM workers ORDER BY name').fetchall()
            if current and current != rows:
                raise ValueError('worker catalog differs from stored catalog')
            if not current:
                db.executemany('INSERT INTO workers VALUES (?,?,?)', rows)

    @contextmanager
    def _db(self, *, write=False):
        with closing(sqlite3.connect(self.path, timeout=3)) as db, db:
            db.execute('BEGIN IMMEDIATE' if write else 'BEGIN')
            yield db

    def reserve(self, job, members, *, spread=False):
        members = tuple(members)
        if (not isinstance(job, str) or not job or not 1 <= len(members) <= 12
                or len({m.name for m in members}) != len(members)
                or any(not isinstance(m.name, str) or not m.name or type(m.slots) is not int
                       or not 1 <= m.slots <= 1024 for m in members)):
            raise ValueError('invalid gang')
        with self._db(write=True) as db:
            if db.execute('SELECT 1 FROM placements WHERE job=? LIMIT 1', (job,)).fetchone():
                raise ValueError('job already reserved')
            workers = db.execute('SELECT w.name,w.rack,w.slots-COALESCE(SUM(p.slots),0) '
                                 'FROM workers w LEFT JOIN placements p ON w.name=p.worker '
                                 'GROUP BY w.name ORDER BY w.name').fetchall()
            placement = self._solve(workers, members, spread)
            db.executemany('INSERT INTO placements VALUES (?,?,?,?)',
                           [(job, member.name, placement[member.name], member.slots) for member in members])
        return placement

    @staticmethod
    def _solve(workers, members, spread):
        free = {name: slots for name, _, slots in workers}
        options = {m.name: [(name, rack) for name, rack, slots in workers
                            if slots >= m.slots and (not m.eligible or name in m.eligible)] for m in members}
        ordered = sorted(members, key=lambda m: (len(options[m.name]), -m.slots, m.name))
        assigned, racks = {}, set()
        remaining = 50_000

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

    def placement(self, job):
        with self._db() as db:
            return dict(db.execute('SELECT member,worker FROM placements WHERE job=?', (job,)))

    def release(self, job):
        with self._db(write=True) as db:
            return db.execute('DELETE FROM placements WHERE job=?', (job,)).rowcount
