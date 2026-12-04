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


# ============================================================= guard / federation
import os
import subprocess
import sys

from gang import (FederatedMember, Federation, FederationConflict, GuardBlocked,
                  SearchBudgetExhausted)


def make_pools(temp):
    east = Scheduler(Path(temp) / 'east.db',
                     (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2)))
    west = Scheduler(Path(temp) / 'west.db', (Worker('w1', 'r1', 2),))
    return east, west


FLEET_GUARD = (Member('signal', 2, ('a', 'b')), Member('router', 1, ('b',)))
SIGNAL_GUARD = (Member('signal', 2, ('e1', 'e2')), Member('router', 1, ('e2',)))


class GuardSpecTests(unittest.TestCase):
    def _scheduler(self, temp):
        return Scheduler(Path(temp) / 'fleet.db', FLEET)

    def test_set_clear_and_replace_spec(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            self.assertIsNone(scheduler.set_guard(FLEET_GUARD, spread=True))
            self.assertIsNone(scheduler.set_guard((Member('solo', 1, ('a',)),)))
            self.assertIsNone(scheduler.set_guard(None))
            # No guard -> the original plain path behaves as before.
            self.assertEqual(scheduler.reserve('j', (Member('m', 1, ('a',)),)), {'m': 'a'})

    def test_unplaceable_spec_raises_and_keeps_old_spec(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            scheduler.set_guard(FLEET_GUARD, spread=True)
            with self.assertRaises(NoPlacement):
                scheduler.set_guard((Member('big', 9),))
            # The original spec (signal 2 -> a|b, router 1 -> b, spread) is still enforced.
            with self.assertRaises(GuardBlocked):
                scheduler.reserve('eat', (Member('m', 2, ('a', 'b')),))

    def test_invalid_spec_raises_value_error(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            with self.assertRaises(ValueError):
                scheduler.set_guard((Member('x', 1), Member('x', 1)))
            with self.assertRaises(ValueError):
                scheduler.set_guard((Member('x', 0),))
            with self.assertRaises(ValueError):
                scheduler.set_guard((Member('x', 1, ('zzz',)),))
            self.assertEqual(scheduler.placement('j'), {})

    def test_guard_survives_reopen(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            scheduler = Scheduler(path, FLEET)
            scheduler.set_guard(FLEET_GUARD, spread=True)
            reopened = Scheduler(path, FLEET)
            with self.assertRaises(GuardBlocked):
                reopened.reserve('eat', (Member('m', 2, ('a', 'b')),))

    def test_claim_guard_returns_layout_and_consumes_spec(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            scheduler.set_guard(FLEET_GUARD, spread=True)
            claimed = scheduler.claim_guard('emergency')
            self.assertEqual(set(claimed), {'signal', 'router'})
            self.assertEqual(scheduler.placement('emergency'), claimed)
            with self.assertRaises(ValueError):
                scheduler.claim_guard('emergency')        # duplicate
            with self.assertRaises(ValueError):
                scheduler.claim_guard('again')            # consumed
            self.assertEqual(scheduler.release('emergency'), 2)

    def test_claim_without_spec_and_invalid_job(self):
        with TemporaryDirectory() as temp:
            scheduler = self._scheduler(temp)
            with self.assertRaises(ValueError):
                scheduler.claim_guard('nope')
            scheduler.set_guard(FLEET_GUARD)
            with self.assertRaises(ValueError):
                scheduler.claim_guard('')

    def test_claim_leaves_no_partial_layout_when_it_fails(self):
        workers = (Worker('a', 'r1', 2), Worker('b', 'r2', 2))
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            scheduler = Scheduler(path, workers)
            scheduler.set_guard((Member('s', 2, ('a',)),))
            # A legacy row occupies one of the only two slots the guard needs.
            with closing(sqlite3.connect(path)) as db, db:
                db.execute("INSERT INTO placements VALUES ('raw','x','a',1)")
                db.execute("INSERT INTO copies (job,member,worker,slots,role) "
                           "VALUES ('raw','x','a',1,'live')")
            with self.assertRaises(NoPlacement):
                scheduler.claim_guard('boom')
            self.assertEqual(scheduler.placement('boom'), {})
            self.assertEqual(scheduler.placement('raw'), {'x': 'a'})


class GuardAdmissionTests(unittest.TestCase):
    def test_normal_job_must_preserve_guard_layout(self):
        workers = (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2))
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
            scheduler.set_guard(SIGNAL_GUARD, spread=True)
            # m fits only on e2 with 1 slot; that still leaves the whole guard layout.
            self.assertEqual(scheduler.reserve('ok', (Member('m', 1, ('e2',)),)), {'m': 'e2'})
            self.assertEqual(set(scheduler.claim_guard('em')), {'signal', 'router'})

    def test_all_layouts_breaking_guard_raise_guard_blocked(self):
        workers = (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2))
        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', workers)
            scheduler.set_guard(SIGNAL_GUARD, spread=True)
            # A 2-slot member can only fit e1 or e2; either way the guard
            # (which needs all of e1 and one slot of e2, spread) is broken.
            with self.assertRaises(GuardBlocked):
                scheduler.reserve('eat', (Member('m', 2, ('e1', 'e2')),))
            self.assertEqual(scheduler.placement('eat'), {})
            self.assertEqual(set(scheduler.claim_guard('em')), {'signal', 'router'})

    def test_guard_blocked_is_no_placement(self):
        self.assertTrue(issubclass(GuardBlocked, NoPlacement))

    def test_budget_exhaustion_surfaces_separately(self):
        self.assertTrue(issubclass(SearchBudgetExhausted, NoPlacement))


EAST_WORKERS = (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2))
WEST_WORKERS = (Worker('w1', 'r1', 2),)
BURST_NARROW = (FederatedMember('compute', 1, (('east', 'e1'),)),
                FederatedMember('feed', 1, (('west', 'w1'),)))
BURST_WIDE = (FederatedMember('compute', 1, (('east', 'e1'), ('east', 'e2'))),
              FederatedMember('feed', 1, (('west', 'w1'),)))


def build_federation(temp):
    east = Scheduler(Path(temp) / 'east.db', EAST_WORKERS)
    west = Scheduler(Path(temp) / 'west.db', WEST_WORKERS)
    fed = Federation(Path(temp) / 'coord.db', {'east': east, 'west': west})
    return east, west, fed


class FederationAcceptanceTests(unittest.TestCase):
    def test_guard_changes_cross_pool_admission(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            # 1. Before a guard exists the narrow burst is admissible.
            first = fed.reserve('burst', BURST_NARROW, spread=True)
            self.assertEqual(first, {'compute': ('east', 'e1'), 'feed': ('west', 'w1')})
            self.assertEqual(fed.release('burst'), 2)
            self.assertEqual(fed.placement('burst'), {})
            # 2. Install the guard and the same request breaks it in east.
            east.set_guard(SIGNAL_GUARD, spread=True)
            with self.assertRaises(GuardBlocked):
                fed.reserve('burst', BURST_NARROW, spread=True)
            self.assertEqual(fed.placement('burst'), {})
            self.assertEqual(east.placement('burst'), {})
            self.assertEqual(west.placement('burst'), {})
            # 3. Widening compute to e2 gives the guard room again.
            admitted = fed.reserve('burst', BURST_WIDE, spread=True)
            self.assertEqual(admitted['compute'][0], 'east')
            self.assertEqual(admitted['feed'], ('west', 'w1'))
            # 4. The emergency spec can still be claimed afterwards.
            self.assertEqual(set(east.claim_guard('emergency')), {'signal', 'router'})
            # 5. The guard has been consumed by the claim above.
            with self.assertRaises(ValueError):
                east.claim_guard('nothing')
            self.assertEqual(fed.release('burst'), 2)

    def test_single_pool_normal_job_respects_guard(self):
        with TemporaryDirectory() as temp:
            east, _, _ = build_federation(temp)
            east.set_guard(SIGNAL_GUARD, spread=True)
            with self.assertRaises(GuardBlocked):
                east.reserve('solo', (Member('m', 2, ('e1', 'e2')),))
            self.assertEqual(east.placement('solo'), {})

    def test_identity_is_independent_of_local_jobs(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            fed.reserve('shared', BURST_WIDE)
            east.reserve('shared', (Member('x', 1, ('e2',)),))
            self.assertEqual(east.placement('shared'), {'x': 'e2'})
            self.assertEqual(fed.placement('shared'),
                             {'compute': ('east', 'e1'), 'feed': ('west', 'w1')})
            self.assertEqual(fed.release('shared'), 2)
            self.assertEqual(east.placement('shared'), {'x': 'e2'})

    def test_release_returns_pool_capacity(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            fed.reserve('burst', BURST_WIDE)
            # w1 is full of the federated feed member.
            with self.assertRaises(NoPlacement):
                west.reserve('big', (Member('m', 2, ('w1',)),))
            fed.release('burst')
            self.assertEqual(west.reserve('big', (Member('m', 2, ('w1',)),)), {'m': 'w1'})

    def test_drain_conflicts_with_guard_and_federation(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            east.set_guard(SIGNAL_GUARD, spread=True)
            with self.assertRaises(DrainConflict):
                east.begin_drain('e2', {})
            east.set_guard(None)
            fed.reserve('burst', BURST_WIDE)
            with self.assertRaises(DrainConflict):
                east.begin_drain('e2', {})
            fed.release('burst')
            self.assertIsNone(east.begin_drain('e2', {}))

    def test_validation_and_limits(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            with self.assertRaises(ValueError):
                Federation(Path(temp) / 'coord.db', {'east': east})       # one pool
            with self.assertRaises(ValueError):
                fed.reserve('dup', (FederatedMember('a', 1), FederatedMember('a', 1)))
            with self.assertRaises(ValueError):
                fed.reserve('out', (FederatedMember('a', 1, (('nowhere', 'x'),)),))
            with self.assertRaises(ValueError):
                fed.reserve('out2', (FederatedMember('a', 1, (('east', 'zz'),)),))
            # Only east used -> not a cross-pool layout.
            with self.assertRaises(NoPlacement):
                fed.reserve('one', (FederatedMember('a', 1, (('east', 'e1'),)),
                                    FederatedMember('b', 1, (('east', 'e2'),))))

    def test_pool_belongs_to_one_federation(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            with self.assertRaises(ValueError):
                Federation(Path(temp) / 'other.db', {'east': east, 'west': west})
            with self.assertRaises(ValueError):
                Federation(Path(temp) / 'coord.db', {'east': east, 'west': east})


class FederationRecoveryTests(unittest.TestCase):
    def test_checkpoint_error_rolls_back_without_recovery(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            east.set_guard(SIGNAL_GUARD, spread=True)

            def boom():
                raise RuntimeError('injected')

            with self.assertRaises(RuntimeError):
                fed.reserve('burst', BURST_WIDE, checkpoint=boom)
            self.assertEqual(fed.placement('burst'), {})
            # The preparation rows are already gone: both pools accept local jobs.
            self.assertEqual(west.reserve('after-w', (Member('q', 1, ('w1',)),)),
                             {'q': 'w1'})
            # The untouched east keeps its guard claimable.
            self.assertEqual(set(east.claim_guard('em')), {'signal', 'router'})

    def test_process_exit_at_checkpoint_and_recover(self):
        with TemporaryDirectory() as temp:
            script = Path(temp) / 'child.py'
            script.write_text(
                'import os, sys\n'
                'sys.path.insert(0, %r)\n'
                'from pathlib import Path\n'
                'from gang import FederatedMember, Federation, Scheduler, Worker\n'
                'temp = sys.argv[1]\n'
                'east = Scheduler(Path(temp) / "east.db", '
                '(Worker("e1","r1",2), Worker("e2","r2",2)))\n'
                'west = Scheduler(Path(temp) / "west.db", (Worker("w1","r1",2),))\n'
                'fed = Federation(Path(temp) / "coord.db", {"east": east, "west": west})\n'
                'members = (FederatedMember("compute",1,((\"east\",\"e1\"), '
                '(\"east\",\"e2\"))), FederatedMember("feed",1,((\"west\",\"w1\"),)))\n'
                'def checkpoint():\n'
                '    os._exit(17)\n'
                'fed.reserve("burst", members, spread=True, checkpoint=checkpoint)\n'
                % str(Path(__file__).resolve().parent))
            east, west, fed = build_federation(temp)
            east.set_guard(SIGNAL_GUARD, spread=True)
            west.reserve('keep', (Member('k', 1, ('w1',)),))
            result = subprocess.run([sys.executable, '-B', str(script), temp],
                                    capture_output=True)
            self.assertEqual(result.returncode, 17, result.stderr)
            # Reopen after the crash: no half burst is visible.
            east2 = Scheduler(Path(temp) / 'east.db', EAST_WORKERS)
            west2 = Scheduler(Path(temp) / 'west.db', WEST_WORKERS)
            fed2 = Federation(Path(temp) / 'coord.db', {'east': east2, 'west': west2})
            self.assertEqual(fed2.placement('burst'), {})
            self.assertEqual(west2.placement('keep'), {'k': 'w1'})
            # The prepared slot on e1 is still counted: a 2-slot job there must fail.
            with self.assertRaises(NoPlacement):
                east2.reserve('probe', (Member('q', 2, ('e1',)),))
            self.assertIsNone(fed2.recover())
            # The prepared slot on e1 is reusable: an ordinary east job admitted
            # there would otherwise break the guard, so it must land on e2.
            self.assertEqual(east2.reserve('eprobe', (Member('q', 1, ('e1', 'e2')),)),
                             {'q': 'e2'})
            self.assertEqual(east2.release('eprobe'), 1)
            # The guard spec is still claimable after recovery.
            self.assertEqual(set(east2.claim_guard('em')), {'signal', 'router'})
            # West releases its pre-existing local job and takes a full-pool one.
            self.assertEqual(west2.release('keep'), 1)
            self.assertEqual(west2.reserve('probe', (Member('q', 2, ('w1',)),)),
                             {'q': 'w1'})
            self.assertEqual(west2.placement('keep'), {})
            # A full reserve/release cycle returns both pools' capacity.
            self.assertEqual(west2.release('probe'), 1)
            again = fed2.reserve('burst', BURST_WIDE, spread=True)
            self.assertEqual(fed2.release('burst'), len(again))
            self.assertIsNone(fed2.recover())      # idempotent


class DemoIntegrationTests(unittest.TestCase):
    def test_federation_demo_runs(self):
        import federation_demo
        with TemporaryDirectory() as temp:
            out = federation_demo.exercise(Path(temp) / 'coord.db')
        self.assertTrue(out['blocked'])
        self.assertEqual(out['half'], {})
        self.assertEqual(out['recovered'], {'compute': ('east', 'e2'), 'feed': ('west', 'w1')})


class FederationPendingTests(unittest.TestCase):
    def test_untouched_pool_takes_local_work_while_other_prepares(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)

            def stop():
                raise _Stop()

            with self.assertRaises(_Stop):
                fed.reserve('burst', BURST_WIDE, spread=True, checkpoint=stop)
            # The hook raised after east staged its slot; west has no
            # preparation, so a west-local reservation still works normally.
            self.assertEqual(west.reserve('wlocal', (Member('q', 2, ('w1',)),)),
                             {'q': 'w1'})
            self.assertEqual(fed.placement('burst'), {})

    def test_new_change_requires_recovery_only_after_a_real_crash(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            east.set_guard(SIGNAL_GUARD, spread=True)
            script = Path(temp) / 'crash.py'
            script.write_text(
                'import os, sys\n'
                'sys.path.insert(0, %r)\n'
                'from pathlib import Path\n'
                'from gang import FederatedMember, Federation, Scheduler, Worker\n'
                't = sys.argv[1]\n'
                'east = Scheduler(Path(t) / "east.db", '
                '(Worker("e1","r1",2), Worker("e2","r2",2)))\n'
                'west = Scheduler(Path(t) / "west.db", (Worker("w1","r1",2),))\n'
                'fed = Federation(Path(t) / "coord.db", {"east": east, "west": west})\n'
                'members = (FederatedMember("compute",1,((\"east\",\"e1\"), '
                '(\"east\",\"e2\"))), FederatedMember("feed",1,((\"west\",\"w1\"),)))\n'
                'def die():\n'
                '    os._exit(23)\n'
                'fed.reserve("burst", members, spread=True, checkpoint=die)\n'
                % str(Path(__file__).resolve().parent))
            result = subprocess.run([sys.executable, '-B', str(script), temp],
                                    capture_output=True)
            self.assertEqual(result.returncode, 23, result.stderr)
            east2 = Scheduler(Path(temp) / 'east.db', EAST_WORKERS)
            west2 = Scheduler(Path(temp) / 'west.db', WEST_WORKERS)
            fed2 = Federation(Path(temp) / 'coord.db', {'east': east2, 'west': west2})
            with self.assertRaises(FederationConflict):
                fed2.reserve('another', BURST_WIDE, spread=True)
            self.assertIsNone(fed2.recover())
            admitted = fed2.reserve('another', BURST_WIDE, spread=True)
            self.assertEqual(fed2.release('another'), len(admitted))

    def test_placement_matches_reserve_and_identity_reused(self):
        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            layout = fed.reserve('shared', BURST_WIDE)
            self.assertEqual(fed.placement('shared'), layout)
            self.assertTrue(all(isinstance(m, tuple) and len(m) == 2 for m in layout.values()))
            self.assertEqual(fed.release('shared'), 2)
            # Same identity may be reserved again once fully released.
            again = fed.reserve('shared', BURST_WIDE)
            self.assertEqual(again, layout)


class _Stop(Exception):
    pass


class BudgetReportingTests(unittest.TestCase):
    def test_budget_exhaustion_distinct_from_no_solution(self):
        import gang

        class TinyBudget(gang._Budget):
            def __init__(self, limit=1):
                super().__init__(limit)

        with TemporaryDirectory() as temp:
            scheduler = Scheduler(Path(temp) / 'fleet.db', FLEET)
            original = gang._Budget
            gang._Budget = TinyBudget
            try:
                with self.assertRaises(SearchBudgetExhausted):
                    scheduler.reserve('wide', (Member('a', 1), Member('b', 1), Member('c', 1)))
            finally:
                gang._Budget = original
            self.assertEqual(scheduler.placement('wide'), {})
            # A truly infeasible request reports plain NoPlacement, not exhaustion.
            with self.assertRaises(NoPlacement) as caught:
                scheduler.reserve('huge', (Member('x', 9),))
            self.assertNotIsInstance(caught.exception, SearchBudgetExhausted)

    def test_cross_pool_budget_covers_the_whole_call(self):
        import gang

        class TinyBudget(gang._Budget):
            def __init__(self, limit=1):
                super().__init__(limit)

        with TemporaryDirectory() as temp:
            east, west, fed = build_federation(temp)
            original = gang._Budget
            gang._Budget = TinyBudget
            try:
                with self.assertRaises(SearchBudgetExhausted):
                    fed.reserve('burst', BURST_WIDE, spread=True)
            finally:
                gang._Budget = original
            self.assertEqual(fed.placement('burst'), {})
            self.assertEqual(east.placement('burst'), {})
            self.assertEqual(west.placement('burst'), {})


class PreparingSlotAccountingTests(unittest.TestCase):
    def test_local_allocation_counts_preparing_slots_without_guard(self):
        with TemporaryDirectory() as temp:
            alpha = Scheduler(Path(temp) / 'alpha.db', (Worker('a1', 'r1', 3),))
            beta = Scheduler(Path(temp) / 'beta.db', (Worker('b1', 'r1', 3),))
            fed = Federation(Path(temp) / 'coord.db', {'alpha': alpha, 'beta': beta})
            script = Path(temp) / 'crash.py'
            script.write_text(
                'import os, sys\n'
                'sys.path.insert(0, %r)\n'
                'from pathlib import Path\n'
                'from gang import FederatedMember, Federation, Scheduler, Worker\n'
                't = sys.argv[1]\n'
                'alpha = Scheduler(Path(t) / "alpha.db", (Worker("a1","r1",3),))\n'
                'beta = Scheduler(Path(t) / "beta.db", (Worker("b1","r1",3),))\n'
                'fed = Federation(Path(t) / "coord.db", {"alpha": alpha, "beta": beta})\n'
                'members = (FederatedMember("x",1,(("alpha","a1"),)), '
                'FederatedMember("y",1,(("beta","b1"),)))\n'
                'def die():\n'
                '    os._exit(29)\n'
                'fed.reserve("span", members, checkpoint=die)\n'
                % str(Path(__file__).resolve().parent))
            result = subprocess.run([sys.executable, '-B', str(script), temp],
                                    capture_output=True)
            self.assertEqual(result.returncode, 29, result.stderr)
            reopened_alpha = Scheduler(Path(temp) / 'alpha.db', (Worker('a1', 'r1', 3),))
            # One preparing slot is held on a1, so only 2 of 3 slots remain.
            self.assertEqual(reopened_alpha.reserve('two', (Member('m', 2, ('a1',)),)),
                             {'m': 'a1'})
            with self.assertRaises(NoPlacement):
                reopened_alpha.reserve('one-more', (Member('n', 1, ('a1',)),))
            reopened_alpha.release('two')
            fed2 = Federation(Path(temp) / 'coord.db', {
                'alpha': reopened_alpha,
                'beta': Scheduler(Path(temp) / 'beta.db', (Worker('b1', 'r1', 3),))})
            self.assertIsNone(fed2.recover())
            self.assertEqual(reopened_alpha.reserve('three', (Member('m', 3, ('a1',)),)),
                             {'m': 'a1'})
