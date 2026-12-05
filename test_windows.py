import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import (Member, NoPlacement, Scheduler, SearchBudgetExhausted,
                  TimelineConflict, Worker)

TWO = (Worker('a', 'r1', 2), Worker('b', 'r2', 2))


class ClockTests(unittest.TestCase):
    def test_clock_starts_at_zero_and_persists(self):
        import sqlite3
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'pool.db'
            s = Scheduler(path, TWO)
            self.assertIsNone(s.advance_time(5))
            Scheduler(path, TWO)                      # reopen in another process view
            with sqlite3.connect(path) as db:
                self.assertEqual(db.execute('SELECT now FROM clock').fetchone()[0], 5)
            self.assertEqual(Scheduler(path, TWO).backfill_status('anything'), None)

    def test_repeat_same_tick_allowed_backwards_and_bounds_rejected(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            self.assertIsNone(s.advance_time(0))
            self.assertIsNone(s.advance_time(10))
            self.assertIsNone(s.advance_time(10))
            for bad in (-1, 1_000_000_001, 1.5, '7', True):
                with self.assertRaises(ValueError):
                    s.advance_time(bad)
            with self.assertRaises(ValueError):
                s.advance_time(9)

    def test_max_tick_accepted(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            self.assertIsNone(s.advance_time(1_000_000_000))


class WindowTests(unittest.TestCase):
    def test_window_placement_stable_until_end_then_empty(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            placement = s.reserve_window('cal', (Member('p', 2, ('a',)),),
                                         start=4, end=7)
            self.assertEqual(placement, {'p': 'a'})
            self.assertEqual(s.window_placement('cal'), {'p': 'a'})
            s.advance_time(6)
            self.assertEqual(s.window_placement('cal'), {'p': 'a'})
            s.advance_time(7)
            self.assertEqual(s.window_placement('cal'), {})
            # The name becomes reusable once expired.
            self.assertEqual(
                s.reserve_window('cal', (Member('p', 2, ('a',)),), start=7, end=9),
                {'p': 'a'})

    def test_window_validation(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.advance_time(3)
            with self.assertRaises(ValueError):
                s.reserve_window('w', (Member('m', 1),), start=2, end=5)   # past
            with self.assertRaises(ValueError):
                s.reserve_window('w', (Member('m', 1),), start=5, end=5)   # empty
            with self.assertRaises(ValueError):
                s.reserve_window('w', (Member('m', 1),), start=5, end=4)
            with self.assertRaises(ValueError):
                s.reserve_window('', (Member('m', 1),), start=5, end=6)
            with self.assertRaises(ValueError):
                s.reserve_window('w', (Member('m', 1, ('z',)),), start=5, end=6)
            self.assertEqual(s.window_placement('missing'), {})

    def test_overlapping_windows_split_capacity_but_share_nonexclusive_slots(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.reserve_window('w1', (Member('p', 1, ('a',)),), start=0, end=4)
            # One slot of a remains free: a 1-slot window fits alongside.
            self.assertEqual(
                s.reserve_window('w2', (Member('q', 1, ('a',)),), start=0, end=4),
                {'q': 'a'})
            with self.assertRaises(NoPlacement):
                s.reserve_window('w3', (Member('r', 1, ('a',)),), start=0, end=4)
            # Same layout requirement across the whole window even if capacity
            # frees up midway: worker b is blocked for the first half only.
            s.reserve_window('block-b', (Member('x', 2, ('b',)),), start=0, end=2)
            with self.assertRaises(NoPlacement):
                s.reserve_window('span', (Member('y', 2, ('b',)),), start=0, end=4)

    def test_spread_window_forbids_shared_rack(self):
        workers = (Worker('a', 'r1', 2), Worker('b', 'r1', 2), Worker('c', 'r2', 2))
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', workers)
            with self.assertRaises(NoPlacement):
                s.reserve_window('w',
                                 (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))),
                                 start=0, end=3, spread=True)
            placement = s.reserve_window(
                'w', (Member('m1', 1, ('a', 'c')), Member('m2', 1, ('b', 'c'))),
                start=0, end=3, spread=True)
            self.assertEqual(len(set(placement.values())), 2)

    def test_plain_reserve_avoids_received_future_windows(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.reserve_window('future', (Member('p', 2, ('a',)),), start=10, end=12)
            # The indefinite reservation must find a layout never colliding
            # with the received window: a is excluded, so the member lands on b.
            self.assertEqual(s.reserve('plain', (Member('m', 2, ('a', 'b')),)),
                             {'m': 'b'})
            with self.assertRaises(NoPlacement):
                s.reserve('stuck', (Member('m', 2, ('a',)),))
            # Once the window expires, a is available again.
            s.advance_time(12)
            self.assertEqual(s.reserve('after', (Member('m', 2, ('a',)),)),
                             {'m': 'a'})

    def test_plain_and_window_jobs_share_names(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.reserve_window('dup', (Member('p', 1, ('a',)),), start=2, end=4)
            self.assertEqual(s.reserve('dup', (Member('m', 1, ('b',)),)), {'m': 'b'})
            self.assertEqual(s.window_placement('dup'), {'p': 'a'})
            self.assertEqual(s.placement('dup'), {'m': 'b'})
            self.assertEqual(s.release('dup'), 1)
            with self.assertRaises(ValueError):
                s.reserve_window('dup', (Member('p', 1, ('a',)),), start=2, end=4)


class BackfillPlanningTests(unittest.TestCase):
    def test_continuous_plan_preferred_and_status_matches(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            status = s.plan_backfill('bf', (Member('m', 1, ('b',)),),
                                     earliest=0, deadline=8, work=5, checkpoint=None)
            self.assertEqual(set(status), {'state', 'attempt', 'remaining', 'segments'})
            self.assertEqual(status['state'], 'planned')
            self.assertEqual(status['attempt'], 1)
            self.assertEqual(status['remaining'], 5)
            self.assertEqual(len(status['segments']), 1)
            segment = status['segments'][0]
            self.assertEqual(segment['start'], 0)
            self.assertEqual(segment['end'], 5)
            self.assertEqual(segment['work'], 5)
            self.assertEqual(segment['placement'], {'m': 'b'})
            self.assertEqual(s.backfill_status('bf'), status)
            self.assertIsNone(s.backfill_status('unknown'))

    def test_checkpoint_split_bridges_occupied_window(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            s.reserve_window('cal', (Member('p', 2, ('a',)),), start=4, end=7)
            plan = s.plan_backfill('bf', (Member('m', 2, ('a',)),),
                                   earliest=0, deadline=9, work=5, checkpoint=1)
            self.assertEqual(len(plan['segments']), 2)
            first, second = plan['segments']
            self.assertGreaterEqual(first['work'], 1)
            self.assertGreaterEqual(second['work'], 1)
            self.assertEqual(first['work'] + second['work'], 5)
            self.assertEqual(first['end'], first['start'] + first['work'] + 1)
            self.assertLessEqual(first['end'], 4)
            self.assertGreaterEqual(second['start'], 7)
            self.assertLessEqual(second['end'], 9)
            # The checkpoint ticks do not count as work.
            self.assertEqual(sum(seg['end'] - seg['start'] for seg in plan['segments']), 6)

    def test_no_checkpoint_means_no_split(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            s.reserve_window('cal', (Member('p', 2, ('a',)),), start=4, end=7)
            # Post-window room covers at most 2 ticks inside the deadline.
            with self.assertRaises(NoPlacement):
                s.plan_backfill('bf', (Member('m', 2, ('a',)),),
                                earliest=0, deadline=9, work=5, checkpoint=None)
            self.assertIsNone(s.backfill_status('bf'))

    def test_validation_ranges(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            kwargs = dict(earliest=0, deadline=4, work=2, checkpoint=1)
            for bad_work in (0, 257):
                with self.assertRaises(ValueError):
                    s.plan_backfill('bf', (Member('m', 1),), work=bad_work,
                                    earliest=0, deadline=4, checkpoint=1)
            with self.assertRaises(ValueError):
                s.plan_backfill('bf', (Member('m', 1),), work=2,
                                earliest=0, deadline=4, checkpoint=0)
            with self.assertRaises(ValueError):
                s.plan_backfill('bf', (Member('m', 1),), work=2,
                                earliest=5, deadline=4, checkpoint=1)
            s.advance_time(3)
            with self.assertRaises(ValueError):
                s.plan_backfill('bf', (Member('m', 1),), work=2,
                                earliest=2, deadline=4, checkpoint=1)

    def test_received_backfill_segments_are_protected(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            s.reserve_window('cal', (Member('p', 2, ('a',)),), start=4, end=7)
            plan = s.plan_backfill('bf', (Member('m', 2, ('a',)),),
                                   earliest=0, deadline=16, work=5, checkpoint=1)
            # A second backfill cannot land on a tick the first one occupies.
            second = s.plan_backfill('other', (Member('n', 2, ('a',)),),
                                     earliest=0, deadline=16, work=1, checkpoint=None)
            occupied = {tick for seg in plan['segments']
                        for tick in range(seg['start'], seg['end'])}
            for seg in second['segments']:
                self.assertFalse(any(tick in occupied
                                     for tick in range(seg['start'], seg['end'])))

    def test_budget_exhaustion_is_distinct_from_infeasible(self):
        import gang
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db',
                          (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
            s.reserve_window('cal', (Member('p', 2, ('a',)),), start=4, end=7)
            original = gang._Budget

            class TinyBudget(gang._Budget):
                def __init__(self, limit=0):
                    super().__init__(limit)

            gang._Budget = TinyBudget          # only the backfill search is patched
            try:
                with self.assertRaises(SearchBudgetExhausted):
                    s.plan_backfill('bf', (Member('m', 2, ('a', 'b')),),
                                    earliest=0, deadline=16, work=5, checkpoint=1)
            finally:
                gang._Budget = original
            self.assertIsNone(s.backfill_status('bf'))


class BackfillAckTests(unittest.TestCase):
    def _split(self, s, job='bf'):
        s.reserve_window('cal', (Member('p', 2, ('a',)),), start=4, end=7)
        return s.plan_backfill(job, (Member('m', 2, ('a',)),),
                               earliest=0, deadline=9, work=5, checkpoint=1)

    def test_successful_acks_deduct_work_and_finish(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            plan = self._split(s)
            first, second = plan['segments']
            s.advance_time(first['end'])
            self.assertTrue(s.report_backfill('bf', 1, 0, ok=True))
            status = s.backfill_status('bf')
            self.assertEqual(status['remaining'], second['work'])
            self.assertEqual(status['state'], 'planned')
            # Duplicate ack inside the live attempt is idempotent.
            self.assertFalse(s.report_backfill('bf', 1, 0, ok=True))
            with self.assertRaises(TimelineConflict):
                s.report_backfill('bf', 1, 0, ok=False)
            # Out-of-order and premature acks are rejected.
            with self.assertRaises(TimelineConflict):
                s.report_backfill('bf', 1, 1, ok=True)
            s.advance_time(second['end'] - 1)
            with self.assertRaises(TimelineConflict):
                s.report_backfill('bf', 1, 1, ok=True)
            s.advance_time(second['end'])
            self.assertTrue(s.report_backfill('bf', 1, 1, ok=True))
            self.assertEqual(s.backfill_status('bf')['state'], 'done')
            self.assertEqual(s.backfill_status('bf')['remaining'], 0)

    def test_failure_keeps_progress_and_cancels_later_segments(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'pool.db'
            s = Scheduler(path, (Worker('a', 'r1', 2),))
            plan = self._split(s)
            first, second = plan['segments']
            s.advance_time(first['end'])
            s.report_backfill('bf', 1, 0, ok=True)
            # The fixed window is still intact while its end has not passed.
            self.assertEqual(s.window_placement('cal'), {'p': 'a'})
            s.advance_time(second['end'])
            self.assertTrue(s.report_backfill('bf', 1, 1, ok=False))
            status = s.backfill_status('bf')
            self.assertEqual(status['state'], 'failed')
            self.assertEqual(status['remaining'], second['work'])
            # Failed-segment replay with the same result is idempotent.
            self.assertFalse(s.report_backfill('bf', 1, 1, ok=False))
            # Other jobs keep their windows untouched (row still registered).
            import sqlite3
            with sqlite3.connect(path) as db:
                self.assertTrue(db.execute(
                    "SELECT 1 FROM windows WHERE job='cal'").fetchone())
            # Progress survives reopening the library.
            reopened = Scheduler(path, (Worker('a', 'r1', 2),))
            self.assertEqual(reopened.backfill_status('bf')['remaining'], second['work'])

    def test_retry_replans_remaining_with_higher_attempt(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            plan = self._split(s)
            first, second = plan['segments']
            s.advance_time(first['end'])
            s.report_backfill('bf', 1, 0, ok=True)
            s.advance_time(second['end'])
            s.report_backfill('bf', 1, 1, ok=False)
            remaining = s.backfill_status('bf')['remaining']
            retried = s.retry_backfill('bf', earliest=9, deadline=20)
            self.assertEqual(retried['attempt'], 2)
            self.assertEqual(retried['state'], 'planned')
            self.assertEqual(sum(seg['work'] for seg in retried['segments']), remaining)
            # Old attempt acks are rejected.
            with self.assertRaises(TimelineConflict):
                s.report_backfill('bf', 1, 0, ok=True)
            for seq, seg in enumerate(retried['segments']):
                s.advance_time(seg['end'])
                self.assertTrue(s.report_backfill('bf', 2, seq, ok=True))
            self.assertEqual(s.backfill_status('bf')['state'], 'done')

    def test_retry_without_solution_keeps_failure(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            plan = self._split(s)
            s.advance_time(plan['segments'][-1]['end'])
            s.report_backfill('bf', 1, 0, ok=False)
            before = s.backfill_status('bf')
            # Block the whole retry window with another fixed window.
            retained = s.retry_backfill('bf', earliest=9, deadline=11)
            self.assertEqual(retained, before)
            self.assertEqual(retained['state'], 'failed')

    def test_discard_rules(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
            plan = self._split(s)
            with self.assertRaises(TimelineConflict):
                s.discard_backfill('bf')            # still planned
            s.advance_time(plan['segments'][0]['end'])
            s.report_backfill('bf', 1, 0, ok=False)
            self.assertIsNone(s.discard_backfill('bf'))
            self.assertIsNone(s.backfill_status('bf'))
            with self.assertRaises(TimelineConflict):
                s.discard_backfill('bf')            # already gone
            with self.assertRaises(TimelineConflict):
                s.retry_backfill('bf', earliest=20, deadline=30)


class TimelineLimitTests(unittest.TestCase):
    def test_shared_sixteen_record_cap(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            for i in range(16):
                s.reserve_window(f'w{i}', (Member('m', 1, ('b',)),),
                                 start=10 + 2 * i, end=11 + 2 * i)
            with self.assertRaises(ValueError):
                s.reserve_window('one-more', (Member('m', 1, ('b',)),),
                                 start=100, end=101)
            with self.assertRaises(ValueError):
                s.plan_backfill('one-more', (Member('m', 1, ('b',)),),
                                earliest=100, deadline=101, work=1, checkpoint=None)
            # Expired records free capacity on the next timed admission.
            s.advance_time(100)
            self.assertEqual(
                s.plan_backfill('one-more', (Member('m', 1, ('b',)),),
                                earliest=100, deadline=101, work=1, checkpoint=None)
                ['remaining'], 1)

    def test_duplicate_timeline_names_rejected(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.reserve_window('name', (Member('m', 1, ('b',)),), start=2, end=4)
            with self.assertRaises(ValueError):
                s.reserve_window('name', (Member('m', 1, ('b',)),), start=5, end=6)
            with self.assertRaises(ValueError):
                s.plan_backfill('name', (Member('m', 1, ('b',)),),
                                earliest=5, deadline=6, work=1, checkpoint=None)
            s.plan_backfill('bf', (Member('m', 1, ('b',)),),
                            earliest=5, deadline=6, work=1, checkpoint=None)
            with self.assertRaises(ValueError):
                s.reserve_window('bf', (Member('m', 1, ('b',)),), start=6, end=7)


class CoexistenceTests(unittest.TestCase):
    def test_drain_guard_federation_block_new_timeline_usage(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            s.begin_drain('a', {})                      # empty worker drains immediately
            with self.assertRaises(TimelineConflict):
                s.reserve_window('w', (Member('m', 1, ('b',)),), start=2, end=4)
            with self.assertRaises(TimelineConflict):
                s.plan_backfill('bf', (Member('m', 1, ('b',)),),
                                earliest=2, deadline=4, work=1, checkpoint=None)
            # A failed job also cannot be replanned while the drain is registered.
            s2 = Scheduler(Path(temp) / 'other.db', TWO)
            s2.plan_backfill('bf', (Member('m', 1, ('b',)),),
                             earliest=0, deadline=2, work=1, checkpoint=None)
            s2.advance_time(2)
            s2.report_backfill('bf', 1, 0, ok=False)
            s2.begin_drain('a', {})
            with self.assertRaises(TimelineConflict):
                s2.retry_backfill('bf', earliest=2, deadline=4)

    def test_live_timeline_blocks_drain_guard_and_join(self):
        from gang import Federation
        with TemporaryDirectory() as temp:
            east = Scheduler(Path(temp) / 'east.db', TWO)
            west = Scheduler(Path(temp) / 'west.db',
                             (Worker('w1', 'r1', 2),))
            east.reserve_window('w', (Member('m', 1, ('a',)),), start=4, end=8)
            with self.assertRaises(TimelineConflict):
                east.begin_drain('b', {})
            with self.assertRaises(TimelineConflict):
                east.set_guard((Member('g', 1, ('b',)),))
            with self.assertRaises(TimelineConflict):
                Federation(Path(temp) / 'coord.db', {'east': east, 'west': west})
            # A planned backfill blocks the same operations until discarded/done.
            east.plan_backfill('bf', (Member('m', 1, ('a',)),),
                               earliest=8, deadline=10, work=1, checkpoint=None)
            with self.assertRaises(TimelineConflict):
                Federation(Path(temp) / 'coord.db', {'east': east, 'west': west})

    def test_legacy_usage_unaffected_without_timed_occupancy(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'pool.db', TWO)
            self.assertEqual(s.reserve('plain', (Member('m', 1, ('a',)),)),
                             {'m': 'a'})
            self.assertEqual(s.placement('plain'), {'m': 'a'})
            self.assertEqual(s.release('plain'), 1)
            self.assertIsNone(s.set_guard((Member('g', 1, ('b',)),)))
            self.assertEqual(set(s.claim_guard('em')), {'g'})
            self.assertEqual(s.release('em'), 1)


if __name__ == '__main__':
    unittest.main()
