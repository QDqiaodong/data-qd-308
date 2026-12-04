import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import EXPECTED, MEMBERS, WORKERS, exercise
from gang import Member, Scheduler, Worker


class GangTests(unittest.TestCase):
    def test_reopen_and_release_entire_layout(self):
        with TemporaryDirectory() as temp:
            self.assertEqual(exercise(Path(temp) / 'fleet.db'), (EXPECTED, EXPECTED))

    def test_backtracking_changes_first_choice_to_fit_all_members(self):
        workers = (Worker('a', 'one', 2), Worker('b', 'two', 2), Worker('c', 'three', 2))
        members = (Member('first', 2, ('a', 'b')), Member('second', 2, ('a', 'c')),
                   Member('third', 2, ('a', 'c')))
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
            self.assertEqual(scheduler.reserve('job', members, spread=True),
                             {'first': 'b', 'second': 'a', 'third': 'c'})

    def test_failed_second_reservation_write_rolls_back_first(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            scheduler = Scheduler(path, WORKERS)
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("CREATE TRIGGER refuse BEFORE INSERT ON placements WHEN NEW.member='coordinator' "
                           "BEGIN SELECT RAISE(ABORT, 'reservation failed'); END")
            with self.assertRaisesRegex(sqlite3.IntegrityError, 'reservation failed'):
                scheduler.reserve('failed', MEMBERS, spread=True)
            self.assertEqual(scheduler.placement('failed'), {})
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('DROP TRIGGER refuse')
            self.assertEqual(scheduler.reserve('next', MEMBERS, spread=True), EXPECTED)
