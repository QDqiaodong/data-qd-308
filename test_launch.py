"""Acceptance walkthroughs for the launch-group protocol, driven via the public API."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import (LaunchConflict, Member, Scheduler, Worker)

WORKERS = (Worker('a', 'r1', 2), Worker('b', 'r2', 2))


def prepare(s, launch_id, worker, generation, member, handle):
    action = s.next_launch_action(launch_id, worker, generation)
    assert action is not None and action['kind'] == 'PREPARE' and action['member'] == member, action
    assert s.ack_launch_action(launch_id, worker, generation, action['id'],
                               ok=True, handle=handle) is True


class LaunchOpenTests(unittest.TestCase):
    def test_relaunch_acceptance(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            s = Scheduler(path, WORKERS)
            layout = s.reserve('training', (Member('encoder', 1, ('a',)),
                                            Member('reader', 1, ('a',)),
                                            Member('coordinator', 1, ('b',))))
            self.assertEqual(layout, {'encoder': 'a', 'reader': 'a', 'coordinator': 'b'})
            launch_id = s.begin_launch('training')
            self.assertTrue(isinstance(launch_id, str) and launch_id)

            # Worker a, generation 1: first two preparations.
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 1, {}))
            prepare(s, launch_id, 'a', 1, 'encoder', 'enc-1')
            second = s.next_launch_action(launch_id, 'a', 1)
            # The second prepare has left a resource but is NOT confirmed yet.
            self.assertEqual((second['kind'], second['member']), ('PREPARE', 'reader'))

            # Reopen and let worker a's generation 2 report both physical resources.
            reopened = Scheduler(path, WORKERS)
            self.assertTrue(reopened.connect_launch_worker(launch_id, 'a', 2,
                                                           {'encoder': 'enc-1', 'reader': 'read-1'}))
            # The late confirmation from generation 1 is rejected.
            with self.assertRaises(LaunchConflict):
                reopened.ack_launch_action(launch_id, 'a', 1, second['id'], ok=True, handle='read-1')

            # The confirmed encoder resource may be adopted; the unconfirmed reader
            # resource must be cleaned up before it is rebuilt.
            encoder_action = reopened.next_launch_action(launch_id, 'a', 2)
            self.assertEqual((encoder_action['kind'], encoder_action['member'], encoder_action['handle']),
                             ('DISCARD', 'reader', 'read-1'))
            self.assertTrue(reopened.ack_launch_action(launch_id, 'a', 2, encoder_action['id'],
                                                       ok=True) is True)
            prepare(reopened, launch_id, 'a', 2, 'reader', 'read-2')

            # Do not report b's first preparation by name: connect it, then prepare it.
            self.assertTrue(reopened.connect_launch_worker(launch_id, 'b', 1, {}))
            b_prepare = reopened.next_launch_action(launch_id, 'b', 1)
            self.assertEqual((b_prepare['kind'], b_prepare['member']), ('PREPARE', 'coordinator'))
            # a is fully ready but b is not: no partial start list.
            self.assertIsNone(reopened.open_launch(launch_id))
            self.assertTrue(reopened.ack_launch_action(launch_id, 'b', 1, b_prepare['id'],
                                                       ok=False) is True)
            self.assertIsNone(reopened.open_launch(launch_id))

            # b retries and succeeds; the coordinator then gets the whole group.
            prepare(reopened, launch_id, 'b', 1, 'coordinator', 'coord-1')
            plan = reopened.open_launch(launch_id)
            self.assertEqual(plan['job'], 'training')
            self.assertEqual(plan['launch_id'], launch_id)
            self.assertEqual(plan['members'], {
                'encoder': {'worker': 'a', 'generation': 2, 'handle': 'enc-1'},
                'reader': {'worker': 'a', 'generation': 2, 'handle': 'read-2'},
                'coordinator': {'worker': 'b', 'generation': 1, 'handle': 'coord-1'},
            })
            # Reopening the library returns the same frozen start list.
            again = Scheduler(path, WORKERS)
            self.assertEqual(again.open_launch(launch_id), plan)
            # The handoff point: agents that try to re-register or re-ack now conflict.
            with self.assertRaises(LaunchConflict):
                again.connect_launch_worker(launch_id, 'a', 3, {})
            with self.assertRaises(LaunchConflict):
                again.ack_launch_action(launch_id, 'a', 2, encoder_action['id'], ok=True)

    def test_no_start_identity_without_plain_reservation(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            with self.assertRaises(ValueError):
                s.begin_launch('missing')
            s.reserve('training', (Member('m', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            with self.assertRaises(ValueError):
                s.begin_launch('training')       # one record per reservation
            # Release is blocked while the record has an outstanding preparation,
            # but a cancelled record with no resources may release normally.
            s.cancel_launch(launch_id)
            self.assertEqual(s.release('training'), 1)
            with self.assertRaises(ValueError):
                s.begin_launch('training')       # no reservation now

    def test_four_record_cap_and_fresh_identity_on_reserve(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db',
                          (Worker('a', 'r1', 8), Worker('b', 'r2', 8)))
            ids = set()
            for index in range(4):
                s.reserve(f'j{index}', (Member(f'm{index}', 1, ('a',)),))
                ids.add(s.begin_launch(f'j{index}'))
            s.reserve('extra', (Member('m', 1, ('a',)),))
            with self.assertRaises(ValueError):
                s.begin_launch('extra')          # fifth live record exceeds the cap
            # Release a record after finishing a large launch; a slot opens up.
            launch0 = sorted(ids)[0]
            s.cancel_launch(launch0)             # no resource exists for it yet
            self.assertEqual(s.release('j0'), 1)
            fresh = s.begin_launch('extra')
            self.assertNotIn(fresh, ids)


class LaunchCancelTests(unittest.TestCase):
    def test_cancel_pending_prepare_then_cleanup_and_release(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            s = Scheduler(path, WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 1, {}))
            action = s.next_launch_action(launch_id, 'a', 1)
            self.assertEqual(action['kind'], 'PREPARE')
            # Cancel while the PREPARE is outstanding.
            self.assertIsNone(s.cancel_launch(launch_id))
            # No start list may be claimed while cancelling or afterwards.
            with self.assertRaises(LaunchConflict):
                s.open_launch(launch_id)
            # The outstanding preparation still succeeds, but its resource must be cleaned.
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 1, action['id'],
                                                ok=True, handle='enc-1'))
            self.assertIsNone(s.cancel_launch(launch_id))   # repeated cancel is a no-op
            discard = s.next_launch_action(launch_id, 'a', 1)
            self.assertEqual((discard['kind'], discard['handle']), ('DISCARD', 'enc-1'))
            # A failed cleanup cannot release the reservation.
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 1, discard['id'], ok=False))
            with self.assertRaises(LaunchConflict):
                s.release('training')
            retry = s.next_launch_action(launch_id, 'a', 1)
            self.assertEqual((retry['kind'], retry['handle']), ('DISCARD', 'enc-1'))
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 1, retry['id'], ok=True))
            # Cancellation is settled; the old release frees the slots.
            self.assertEqual(s.release('training'), 1)
            with self.assertRaises(LaunchConflict):
                s.open_launch(launch_id)                     # record is gone with release
            self.assertEqual(s.reserve('plain', (Member('m', 2, ('a',)),)), {'m': 'a'})

    def test_new_reservation_updates_identity_and_old_ack_conflicts(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            old_launch = s.begin_launch('training')
            self.assertTrue(s.connect_launch_worker(old_launch, 'a', 1, {}))
            old_action = s.next_launch_action(old_launch, 'a', 1)
            s.cancel_launch(old_launch)
            # Resolve the outstanding preparation: it never left a resource.
            self.assertTrue(s.ack_launch_action(old_launch, 'a', 1, old_action['id'], ok=False))
            self.assertEqual(s.release('training'), 1)
            # Recreate the same name; it gets a fresh launch identity.
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            new_launch = s.begin_launch('training')
            self.assertNotEqual(new_launch, old_launch)
            self.assertTrue(s.connect_launch_worker(new_launch, 'a', 1, {}))
            new_action = s.next_launch_action(new_launch, 'a', 1)
            self.assertNotEqual(new_action['id'], old_action['id'])
            # The old action ID has no effect on the new launch.
            with self.assertRaises(LaunchConflict):
                s.ack_launch_action(new_launch, 'a', 1, old_action['id'], ok=True, handle='enc-1')
            self.assertTrue(s.ack_launch_action(new_launch, 'a', 1, new_action['id'],
                                                ok=True, handle='enc-2'))
            plan = s.open_launch(new_launch)
            self.assertEqual(plan['members']['encoder']['handle'], 'enc-2')


class LaunchProtocolTests(unittest.TestCase):
    def test_action_dedup_same_generation_and_reopen(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / 'fleet.db'
            s = Scheduler(path, WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            s.connect_launch_worker(launch_id, 'a', 1, {})
            action = s.next_launch_action(launch_id, 'a', 1)
            reopened = Scheduler(path, WORKERS)
            # The same outstanding operation is returned after a reopen.
            self.assertEqual(reopened.next_launch_action(launch_id, 'a', 1), action)
            self.assertTrue(reopened.ack_launch_action(launch_id, 'a', 1, action['id'],
                                                       ok=True, handle='enc-1'))
            # Re-sending the same latest result is an idempotent duplicate.
            self.assertFalse(reopened.ack_launch_action(launch_id, 'a', 1, action['id'],
                                                        ok=True, handle='enc-1'))
            with self.assertRaises(LaunchConflict):
                reopened.ack_launch_action(launch_id, 'a', 1, action['id'], ok=False)
            with self.assertRaises(LaunchConflict):
                reopened.ack_launch_action(launch_id, 'a', 1, 'wrong-id', ok=True)

    def test_duplicate_handle_and_bad_input(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),
                                    Member('reader', 1, ('a',))))
            launch_id = s.begin_launch('training')
            s.connect_launch_worker(launch_id, 'a', 1, {})
            a1 = s.next_launch_action(launch_id, 'a', 1)
            s.ack_launch_action(launch_id, 'a', 1, a1['id'], ok=True, handle='h1')
            a2 = s.next_launch_action(launch_id, 'a', 1)
            with self.assertRaises(LaunchConflict):
                s.ack_launch_action(launch_id, 'a', 1, a2['id'], ok=True, handle='h1')
            for bad in (None, '', 'bad generation'):
                with self.assertRaises(ValueError):
                    s.connect_launch_worker(launch_id, 'a', bad, {})
            with self.assertRaises(ValueError):
                s.connect_launch_worker(launch_id, 'a', 1, {'encoder': ''})
            with self.assertRaises(ValueError):
                s.connect_launch_worker(launch_id, 'a', 1, {'encoder': 'x', 'reader': 'x'})

    def test_generation_must_strictly_increase(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 5, {}))
            # Re-registering the same generation with a different held map conflicts.
            with self.assertRaises(LaunchConflict):
                s.connect_launch_worker(launch_id, 'a', 5, {'encoder': 'h1'})
            self.assertFalse(s.connect_launch_worker(launch_id, 'a', 5, {}))
            with self.assertRaises(LaunchConflict):
                s.connect_launch_worker(launch_id, 'a', 4, {})

    def test_confirmed_resource_gone_or_changed_is_rebuilt(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),
                                    Member('reader', 1, ('a',))))
            launch_id = s.begin_launch('training')
            s.connect_launch_worker(launch_id, 'a', 1, {})
            prepare(s, launch_id, 'a', 1, 'encoder', 'enc-1')
            prepare(s, launch_id, 'a', 1, 'reader', 'read-1')
            # Generation 2 reports nothing: both resources are treated as gone.
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 2, {}))
            self.assertEqual(s.next_launch_action(launch_id, 'a', 2)['member'], 'encoder')
            prepare(s, launch_id, 'a', 2, 'encoder', 'enc-2')
            prepare(s, launch_id, 'a', 2, 'reader', 'read-2')
            # Generation 3 reports a changed handle for encoder: it must be removed.
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 3,
                                                    {'encoder': 'stale', 'reader': 'read-2'}))
            first = s.next_launch_action(launch_id, 'a', 3)
            self.assertEqual((first['kind'], first['member'], first['handle']),
                             ('DISCARD', 'encoder', 'stale'))
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 3, first['id'], ok=True))
            prepare(s, launch_id, 'a', 3, 'encoder', 'enc-3')
            # Reader's confirmed handle read-2 was reported unchanged and is adopted.
            plan = s.open_launch(launch_id)
            self.assertEqual(plan['members']['encoder']['handle'], 'enc-3')
            self.assertEqual(plan['members']['reader']['handle'], 'read-2')

    def test_confirmed_handle_may_also_be_discarded_and_rebuilt(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', WORKERS)
            s.reserve('training', (Member('encoder', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            s.connect_launch_worker(launch_id, 'a', 1, {})
            prepare(s, launch_id, 'a', 1, 'encoder', 'enc-1')
            # The new generation reports the same confirmed resource but the worker
            # decides to discard it; after a reconnect the old confirmation is still
            # adoptable, so a fresh generation with a different handle discards instead.
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 2, {'encoder': 'enc-x'}))
            action = s.next_launch_action(launch_id, 'a', 2)
            self.assertEqual((action['kind'], action['handle']), ('DISCARD', 'enc-x'))
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 2, action['id'], ok=True))
            prepare(s, launch_id, 'a', 2, 'encoder', 'enc-2')
            plan = s.open_launch(launch_id)
            self.assertEqual(plan['members']['encoder']['handle'], 'enc-2')
            self.assertEqual(plan['members']['encoder']['generation'], 2)

    def test_open_does_not_block_drain_but_preparing_does(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db',
                          (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
            s.reserve('training', (Member('m', 1, ('a',)),))
            launch_id = s.begin_launch('training')
            with self.assertRaises(Exception) as caught:
                s.begin_drain('b', {})           # preparing launch blocks a drain
            self.assertEqual(caught.exception.__class__.__name__, 'LaunchConflict')
            s.connect_launch_worker(launch_id, 'a', 1, {})
            prepare(s, launch_id, 'a', 1, 'm', 'm-1')
            self.assertIsNotNone(s.open_launch(launch_id))
            # Once opened, the original drain capability works again.
            self.assertIsNone(s.begin_drain('b', {}))


class LaunchCoexistenceTests(unittest.TestCase):
    def test_ordinary_job_cannot_use_slots_until_cancel_cleanup(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db', (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
            s.reserve('training', (Member('m', 2, ('a',)),))
            launch_id = s.begin_launch('training')
            self.assertTrue(s.connect_launch_worker(launch_id, 'a', 1, {}))
            prepare(s, launch_id, 'a', 1, 'm', 'm-1')
            s.cancel_launch(launch_id)
            # The cancelled job still holds its reserved slots (and the live resource).
            with self.assertRaises(Exception):
                s.reserve('intruder', (Member('x', 1, ('a',)),))
            discard = s.next_launch_action(launch_id, 'a', 1)
            self.assertEqual((discard['kind'], discard['handle']), ('DISCARD', 'm-1'))
            self.assertTrue(s.ack_launch_action(launch_id, 'a', 1, discard['id'], ok=True))
            # Cleanup complete: the old release frees the group and a plain job can fit.
            self.assertEqual(s.release('training'), 1)
            self.assertEqual(s.reserve('plain', (Member('m', 2, ('a',)),)), {'m': 'a'})

    def test_draining_blocks_new_launch(self):
        with TemporaryDirectory() as temp:
            s = Scheduler(Path(temp) / 'fleet.db',
                          (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
            s.reserve('training', (Member('m', 1, ('a', 'b')),))
            s.begin_drain('b', {})
            with self.assertRaises(LaunchConflict):
                s.begin_launch('training')


if __name__ == '__main__':
    unittest.main()
