import sqlite3
import unittest
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory

from demo import EXPECTED, MEMBERS, WORKERS, exercise
from gang import (DrainBlocked, DrainConflict, Member, NoPlacement, Scheduler,
                  Worker)

FLEET = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
TRAINING_MEMBERS = (Member('compute', 2, ('a', 'b')), Member('coordinator', 1, ('c',)))
TRAINING_PROFILE = {
    'training': {'members': TRAINING_MEMBERS, 'spread': False, 'min_running': 1},
}


def drive(scheduler, worker):
    """Ack every planned action successfully; return the executed action dicts."""
    history = []
    while True:
        action = scheduler.next_action(worker)
        if action is None:
            return history
        history.append(action)
        assert scheduler.ack_action(worker, action['id'], ok=True) is True


class OriginalRegressionTests(unittest.TestCase):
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


class DrainRegistrationTests(unittest.TestCase):
    def _scheduler(self, temp, workers=FLEET):
        path = Path(temp) / 'fleet.db'
        scheduler = Scheduler(path, workers)
        scheduler.reserve('training', TRAINING_MEMBERS)
        return scheduler

    def test_successful_registration_returns_none_and_stops_new_reservations(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            self.assertIsNone(scheduler.begin_drain('a', TRAINING_PROFILE))
            with self.assertRaises(NoPlacement):
                scheduler.reserve('on-a', (Member('q', 1, ('a',)),))

    def test_empty_worker_drains_immediately_and_stays_disabled(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            scheduler.reserve('other', (Member('e', 1, ('c',)),))
            self.assertIsNone(scheduler.begin_drain('b', {}))
            self.assertIsNone(scheduler.next_action('b'))
            self.assertEqual(scheduler.drain_status('b'),
                             {'state': 'drained', 'pending': None, 'holds': []})
            with self.assertRaises(NoPlacement):
                scheduler.reserve('on-b', (Member('q', 1, ('b',)),))
            with self.assertRaises(DrainConflict):
                scheduler.begin_drain('b', {})

    def test_repeated_registration_and_second_concurrent_drain_conflict(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            scheduler.begin_drain('a', TRAINING_PROFILE)
            with self.assertRaises(DrainConflict):
                scheduler.begin_drain('a', TRAINING_PROFILE)
            with self.assertRaises(DrainConflict):
                scheduler.begin_drain('c', {})

    def test_querying_and_acking_unregistered_drain_conflicts(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            with self.assertRaises(DrainConflict):
                scheduler.next_action('b')
            with self.assertRaises(DrainConflict):
                scheduler.drain_status('b')
            with self.assertRaises(DrainConflict):
                scheduler.ack_action('b', 'a1', ok=True)

    def test_invalid_profiles_raise_value_error_without_changing_layout(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            bad_cases = [
                'not-a-dict',
                {'training': {'members': (Member('compute', 2, ('a', 'b')),),
                              'spread': False, 'min_running': 1}},                      # missing member
                {'training': {'members': (Member('compute', 9, ('a', 'b')),
                                          Member('coordinator', 1, ('c',))),
                              'spread': False, 'min_running': 1}},                      # slots mismatch
                {'training': {'members': TRAINING_MEMBERS, 'spread': False,
                              'min_running': 0}},                                        # min_running below 1
                {'training': {'members': TRAINING_MEMBERS, 'spread': False,
                              'min_running': 3}},                                        # min_running above size
                {'training': {'members': TRAINING_MEMBERS, 'spread': False,
                              'min_running': 1, 'extra': True}},                         # unknown key
            ]
            for profiles in bad_cases:
                with self.assertRaises(ValueError):
                    scheduler.begin_drain('a', profiles)
            # a member on the drain worker must list that worker as eligible
            with self.assertRaises(ValueError):
                scheduler.begin_drain('a', {'training': {
                    'members': (Member('compute', 2, ('b',)), Member('coordinator', 1, ('c',))),
                    'spread': False, 'min_running': 1}})
            with self.assertRaises(ValueError):
                scheduler.begin_drain('zzz', TRAINING_PROFILE)
            self.assertEqual(scheduler.placement('training'),
                             {'compute': 'a', 'coordinator': 'c'})

    def test_unregistered_job_on_drain_worker_rejected(self):
        workers = (Worker('a', 'r1', 3), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
            scheduler.reserve('training', TRAINING_MEMBERS)
            # a's third slot holds a job that is deliberately left unregistered.
            scheduler.reserve('squatter', (Member('q', 1, ('a',)),))
            with self.assertRaises(ValueError):
                scheduler.begin_drain('a', TRAINING_PROFILE)

    def test_registration_caps_three_jobs_and_six_members(self):
        workers = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 16))
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
            for index in range(4):
                scheduler.reserve(f'j{index}', (Member(f'm{index}', 1, ('c',)),))
            profiles = {f'j{index}': {'members': (Member(f'm{index}', 1, ('c',)),),
                                      'spread': False, 'min_running': 1}
                        for index in range(4)}
            with self.assertRaises(ValueError):
                scheduler.begin_drain('c', profiles)
        with TemporaryDirectory() as temp:
            big_fleet = (Worker('a', 'r1', 8), Worker('b', 'r2', 2), Worker('c', 'r3', 16))
            scheduler = Scheduler(Path(temp) / 'fleet.db', big_fleet)
            members = tuple(Member(f'm{i}', 1, ('a', 'c')) for i in range(7))
            scheduler.reserve('big', members)
            with self.assertRaises(ValueError):
                scheduler.begin_drain('a', {'big': {'members': members,
                                                    'spread': False, 'min_running': 1}})

    def test_release_registered_job_conflicts_until_drain_finishes(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            scheduler.reserve('extra', (Member('e', 1, ('c',)),))
            scheduler.begin_drain('a', TRAINING_PROFILE)
            with self.assertRaises(DrainConflict):
                scheduler.release('training')
            # unregistered jobs remain releasable and free both tables
            self.assertEqual(scheduler.release('extra'), 1)
            self.assertEqual(scheduler.placement('extra'), {})


class DrainActionTests(unittest.TestCase):
    def test_full_drain_migrates_members_and_disables_worker(self):
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('training', TRAINING_MEMBERS)
            scheduler.begin_drain('a', TRAINING_PROFILE)
            history = drive(scheduler, 'a')
            self.assertTrue(history)
            self.assertTrue(all(set(action) == {'id', 'kind', 'job', 'member', 'worker'}
                                for action in history))
            self.assertTrue(all(action['id'] for action in history))
            self.assertEqual(len({action['id'] for action in history}), len(history))
            self.assertIsNone(scheduler.next_action('a'))
            self.assertEqual(scheduler.drain_status('a'),
                             {'state': 'drained', 'pending': None, 'holds': []})
            self.assertEqual(scheduler.placement('training'),
                             {'compute': 'b', 'coordinator': 'c'})
            with self.assertRaises(NoPlacement):
                scheduler.reserve('on-a', (Member('q', 1, ('a',)),))

    def test_pending_action_is_stable_across_processes_and_repeats(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            scheduler = Scheduler(path, FLEET)
            scheduler.reserve('jx', (Member('x', 1, ('a', 'b')),))
            scheduler.begin_drain('a', {'jx': {'members': (Member('x', 1, ('a', 'b')),),
                                               'spread': False, 'min_running': 1}})
            action = scheduler.next_action('a')
            reopened = Scheduler(path, FLEET)
            self.assertEqual(reopened.next_action('a'), action)
            # only one outstanding action at a time
            self.assertEqual(scheduler.next_action('a'), action)

    def test_independent_process_confirms_and_reopen_preserves_outcome(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            first = Scheduler(path, FLEET)
            first.reserve('jx', (Member('x', 1, ('a', 'b')),))
            first.begin_drain('a', {'jx': {'members': (Member('x', 1, ('a', 'b')),),
                                           'spread': False, 'min_running': 1}})
            action = first.next_action('a')
            # A separate process/connection fetches the identical pending action and confirms.
            second = Scheduler(path, FLEET)
            self.assertEqual(second.next_action('a'), action)
            self.assertTrue(second.ack_action('a', action['id'], ok=True))
            # Reopening after confirmation, the duplicate ack is idempotent and the
            # migrated layout is visible unchanged.
            third = Scheduler(path, FLEET)
            self.assertFalse(third.ack_action('a', action['id'], ok=True))
            self.assertEqual(third.placement('jx'), {'x': 'b'})

    def test_ack_dedup_and_conflict_semantics(self):
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('jx', (Member('x', 1, ('a', 'b')),))
            scheduler.begin_drain('a', {'jx': {'members': (Member('x', 1, ('a', 'b')),),
                                               'spread': False, 'min_running': 1}})
            action = scheduler.next_action('a')
            self.assertTrue(scheduler.ack_action('a', action['id'], ok=True))
            self.assertFalse(scheduler.ack_action('a', action['id'], ok=True))
            with self.assertRaises(DrainConflict):
                scheduler.ack_action('a', action['id'], ok=False)
            with self.assertRaises(DrainConflict):
                scheduler.ack_action('a', 'wrong-id', ok=True)
            with self.assertRaises(ValueError):
                scheduler.ack_action('a', action['id'], ok='nope')

    def test_failed_start_releases_target_but_keeps_source_live(self):
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('jx', (Member('x', 1, ('a', 'b')),))
            scheduler.begin_drain('a', {'jx': {'members': (Member('x', 1, ('a', 'b')),),
                                               'spread': False, 'min_running': 1}})
            action = scheduler.next_action('a')
            self.assertEqual(action['kind'], 'START')
            roles = {(h['worker'], h['role']) for h in scheduler.drain_status('a')['holds']}
            self.assertIn(('b', 'starting'), roles)
            self.assertTrue(scheduler.ack_action('a', action['id'], ok=False))
            holds = scheduler.drain_status('a')['holds']
            self.assertTrue(all(h['worker'] != 'b' for h in holds))
            self.assertEqual(scheduler.placement('jx'), {'x': 'a'})
            # planning continues and eventually completes
            drive(scheduler, 'a')
            self.assertEqual(scheduler.placement('jx'), {'x': 'b'})

    def test_failed_stop_keeps_source_running_and_restores_live_role(self):
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('jj', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))))
            scheduler.begin_drain('a', {'jj': {
                'members': (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))),
                'spread': False, 'min_running': 1}})
            stop_failed = False
            for _ in range(12):
                action = scheduler.next_action('a')
                if action is None:
                    break
                if action['kind'] == 'STOP' and not stop_failed:
                    stop_failed = True
                    scheduler.ack_action('a', action['id'], ok=False)
                    source = [h for h in scheduler.drain_status('a')['holds']
                              if h['member'] == action['member'] and h['worker'] == action['worker']]
                    self.assertTrue(source and source[0]['role'] == 'live')
                else:
                    scheduler.ack_action('a', action['id'], ok=True)
            self.assertTrue(stop_failed)
            self.assertEqual(scheduler.placement('jj'), {'m1': 'b', 'm2': 'b'})

    def test_min_running_floor_forbids_dropping_below_the_limit(self):
        # min_running equals the member count: no live member may be stopped first,
        # because that would leave fewer than the required logical running copies.
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('jj', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))))
            scheduler.begin_drain('a', {'jj': {
                'members': (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))),
                'spread': False, 'min_running': 2}})
            action = scheduler.next_action('a')
            self.assertEqual(action['kind'], 'START')
            # The whole drain completes without ever withdrawing the last running copy.
            drive(scheduler, 'a')
            self.assertEqual(scheduler.placement('jj'), {'m1': 'b', 'm2': 'b'})

    def test_stop_before_start_is_a_legal_min_running_safe_move(self):
        # With min_running=1 and two live members, withdrawing one (so it temporarily
        # leaves the logical placement) is a legal move; the planner still completes.
        import sqlite3
        from gang import _Budget
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            scheduler = Scheduler(path, FLEET)
            scheduler.reserve('jj', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))))
            scheduler.begin_drain('a', {'jj': {
                'members': (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))),
                'spread': False, 'min_running': 1}})
            with closing(sqlite3.connect(path)) as db:
                state = scheduler._load_state(db, 'a')
                stops = [action for action in state.candidates() if action[0] == 'STOP']
                self.assertTrue(stops)
                self.assertIsNotNone(state.find_path(_Budget()))

    def test_status_holds_roles_and_pending_action(self):
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            scheduler.reserve('jx', (Member('x', 1, ('a', 'b')),))
            scheduler.begin_drain('a', {'jx': {'members': (Member('x', 1, ('a', 'b')),),
                                               'spread': False, 'min_running': 1}})
            action = scheduler.next_action('a')
            status = scheduler.drain_status('a')
            self.assertEqual(status['state'], 'draining')
            self.assertEqual(status['pending'], action)
            roles = {h['role'] for h in status['holds']}
            self.assertIn('starting', roles)
            self.assertTrue(all(set(h) == {'job', 'member', 'worker', 'slots', 'role'}
                                for h in status['holds']))


class AdmissionDuringDrainTests(unittest.TestCase):
    def _draining(self, temp):
        scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
        scheduler.reserve('training', TRAINING_MEMBERS)
        scheduler.begin_drain('a', TRAINING_PROFILE)
        return scheduler

    def test_admits_layout_that_preserves_drain_path(self):
        with TemporaryDirectory() as temp:
            scheduler = self._draining(temp)
            self.assertEqual(scheduler.reserve('n1', (Member('m', 1, ('b', 'c')),)),
                             {'m': 'c'})
            drive(scheduler, 'a')
            self.assertEqual(scheduler.placement('training'),
                             {'compute': 'b', 'coordinator': 'c'})

    def test_backtracks_past_first_layout_that_would_block_drain(self):
        # The solver visits b before c, but b would strand compute's only migration.
        # It must keep searching and admit the same job onto c instead.
        with TemporaryDirectory() as temp:
            scheduler = self._draining(temp)
            self.assertEqual(scheduler.reserve('n1', (Member('m', 1, ('b', 'c')),)),
                             {'m': 'c'})
            drive(scheduler, 'a')
            self.assertEqual(scheduler.placement('training'),
                             {'compute': 'b', 'coordinator': 'c'})

    def test_blocks_layout_that_strands_drain_without_reserving(self):
        with TemporaryDirectory() as temp:
            scheduler = self._draining(temp)
            with self.assertRaises(DrainBlocked):
                scheduler.reserve('n2', (Member('m', 1, ('b',)),))
            self.assertEqual(scheduler.placement('n2'), {})
            self.assertTrue(issubclass(DrainBlocked, NoPlacement))

    def test_physical_shortage_remains_plain_no_placement(self):
        with TemporaryDirectory() as temp:
            scheduler = self._draining(temp)
            with self.assertRaises(NoPlacement):
                scheduler.reserve('huge', (Member('h', 99, ('b', 'c')),))

    def test_blocked_request_leaves_no_partial_actions_or_holds(self):
        with TemporaryDirectory() as temp:
            scheduler = self._draining(temp)
            with self.assertRaises(DrainBlocked):
                scheduler.reserve('n2', (Member('m', 1, ('b',)),))
            status = scheduler.drain_status('a')
            self.assertIsNone(status['pending'])
            self.assertNotIn('n2', {h['job'] for h in status['holds']})


class ChainedDrainTests(unittest.TestCase):
    """The end layout fits, but only one ordered chain of migrations works."""

    CHAIN_WORKERS = (Worker('a', 'r1', 1), Worker('b', 'r2', 3),
                     Worker('c', 'r3', 3), Worker('d', 'r4', 2))

    def _setup(self, temp):
        scheduler = Scheduler(Path(temp) / 'fleet.db', self.CHAIN_WORKERS)
        # Reserve order forces x->a (b is full of y), y->b, z->c.
        scheduler.reserve('jy', (Member('y', 3, ('b', 'c')),))
        scheduler.reserve('jz', (Member('z', 2, ('b', 'c', 'd')),))
        scheduler.reserve('jx', (Member('x', 1, ('a', 'b')),))
        self.assertEqual(scheduler.placement('jx'), {'x': 'a'})
        self.assertEqual(scheduler.placement('jy'), {'y': 'b'})
        self.assertEqual(scheduler.placement('jz'), {'z': 'c'})
        scheduler.begin_drain('a', {
            'jx': {'members': (Member('x', 1, ('a', 'b')),), 'spread': False, 'min_running': 1},
            'jy': {'members': (Member('y', 3, ('b', 'c')),), 'spread': False, 'min_running': 1},
            'jz': {'members': (Member('z', 2, ('b', 'c', 'd')),), 'spread': False, 'min_running': 1},
        })
        return scheduler

    def test_d_only_job_blocks_the_only_feasible_first_migration(self):
        with TemporaryDirectory() as temp:
            scheduler = self._setup(temp)
            with self.assertRaises(DrainBlocked):
                scheduler.reserve('nd', (Member('q', 1, ('d',)),))
            self.assertEqual(scheduler.placement('nd'), {})

    def test_chain_completes_and_old_replicas_hold_slots_until_stopped(self):
        with TemporaryDirectory() as temp:
            scheduler = self._setup(temp)
            retained = False
            for _ in range(20):
                action = scheduler.next_action('a')
                if action is None:
                    break
                if action['job'] == 'jy' and action['kind'] == 'START':
                    scheduler.ack_action('a', action['id'], ok=True)
                    y_holds = scheduler.drain_status('a')['holds']
                    workers_slots = {(h['worker'], h['slots']) for h in y_holds if h['job'] == 'jy'}
                    self.assertIn(('b', 3), workers_slots)
                    self.assertIn(('c', 3), workers_slots)
                    retained = True
                    # b is physically full while the old y still retires there.
                    with self.assertRaises(NoPlacement):
                        scheduler.reserve('nb', (Member('q', 2, ('b',)),))
                    self.assertEqual(scheduler.placement('nb'), {})
                else:
                    scheduler.ack_action('a', action['id'], ok=True)
            self.assertTrue(retained)
            self.assertIsNone(scheduler.next_action('a'))
            self.assertEqual(scheduler.placement('jx'), {'x': 'b'})
            self.assertEqual(scheduler.placement('jy'), {'y': 'c'})
            # End layout fills b (x+z) and c (y); d stays empty and accepts new work.
            self.assertEqual(scheduler.reserve('nd', (Member('q', 1, ('d',)),)),
                             {'q': 'd'})
            with self.assertRaises(NoPlacement):
                scheduler.reserve('nb', (Member('q', 1, ('b',)),))


class LegacyLibraryTests(unittest.TestCase):
    def test_old_database_opens_and_reads_original_reservations(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            with closing(sqlite3.connect(path)) as db, db:
                db.execute('CREATE TABLE workers (name TEXT PRIMARY KEY, rack TEXT, slots INTEGER)')
                db.execute('CREATE TABLE placements (job TEXT, member TEXT, worker TEXT, slots INTEGER, '
                           'PRIMARY KEY(job,member))')
                db.executemany('INSERT INTO workers VALUES (?,?,?)',
                               [(w.name, w.rack, w.slots) for w in FLEET])
                db.execute("INSERT INTO placements VALUES ('old','x','a',1)")
            scheduler = Scheduler(path, FLEET)
            self.assertEqual(scheduler.placement('old'), {'x': 'a'})
            self.assertEqual(scheduler.release('old'), 1)
            self.assertEqual(scheduler.placement('old'), {})


if __name__ == '__main__':
    unittest.main()
