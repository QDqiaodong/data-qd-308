"""Regression tests for pausable, resumable whole-group checkpoints."""
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import (CheckpointConflict, Member,
                  NoPlacement, Scheduler, Worker)

FLEET = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
ENCODER = Member('encoder', 2, ('a', 'c'))
READER = Member('reader', 2, ('b',))
GROUP = (ENCODER, READER)
IMAGE_BYTES = len(GROUP) * 4 * 4096
LIMIT_BYTES = IMAGE_BYTES + 8192


def block(seed, size=4096):
    return (bytes([seed % 256, (seed * 7) % 256, (seed * 13) % 256]) * (size // 3 + 1))[:size]


def step0_patches():
    return {member.name: {index: block(ord(member.name[0]) * 16 + index)
                          for index in range(4)}
            for member in GROUP}


def step1_patches():
    return {'encoder': {2: b'E' * 4096}, 'reader': {0: b'R' * 4096}}


def payload_bytes(data_dir):
    return sum(path.stat().st_size for path in Path(data_dir).rglob('*')
               if path.is_file())


def expected_image(patches_zero, patches_one):
    image = {}
    for member in (m.name for m in GROUP):
        image[member] = tuple(
            patches_one.get(member, {}).get(index, patches_zero[member][index])
            for index in range(4))
    return image


class CheckpointLifecycleTests(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.scheduler = Scheduler(self.temp / 'pool.db', FLEET)
        self.placement = self.scheduler.reserve('training', GROUP)
        self.data_dir = self.temp / 'data'
        self.data_dir.mkdir()
        self.run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)

    def tearDown(self):
        self._temp.cleanup()

    def test_enable_returns_fresh_identity_and_read_is_empty_before_publish(self):
        self.assertTrue(isinstance(self.run, str) and self.run)
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view, {'run': self.run, 'state': 'running', 'step': None,
                                'blocks': {'encoder': (), 'reader': ()}})

    def test_first_step_publishes_one_complete_image(self):
        patches = step0_patches()
        self.assertEqual(self.scheduler.save_checkpoint(
            'training', self.run, 0, patches), 0)
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['step'], 0)
        self.assertEqual(view['state'], 'running')
        self.assertEqual(set(view['blocks']), {'encoder', 'reader'})
        for member in (m.name for m in GROUP):
            self.assertEqual(view['blocks'][member],
                             tuple(patches[member][i] for i in range(4)))
        self.assertLessEqual(payload_bytes(self.data_dir), LIMIT_BYTES)

    def test_later_step_carries_unchanged_blocks_and_fires_both_faults(self):
        zero = step0_patches()
        self.scheduler.save_checkpoint('training', self.run, 0, zero)
        events = []
        one = step1_patches()
        self.assertEqual(self.scheduler.save_checkpoint(
            'training', self.run, 1, one, fault=events.append), 1)
        self.assertEqual(events, ['block_durable', 'published'])
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['blocks'], expected_image(zero, one))
        # Only one image's worth of payloads survives the stable publish.
        self.assertEqual(payload_bytes(self.data_dir), IMAGE_BYTES)

    def test_same_block_content_dedupes_payload_files(self):
        zero = step0_patches()
        self.scheduler.save_checkpoint('training', self.run, 0, zero)
        shared = b'Q' * 4096
        self.scheduler.save_checkpoint(
            'training', self.run, 2 - 1,
            {'encoder': {0: shared}, 'reader': {3: shared}})
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['blocks']['encoder'][0], shared)
        self.assertEqual(view['blocks']['reader'][3], shared)
        # Two pointers share one content-addressed payload file.
        obj_files = list((self.data_dir / 'obj').iterdir())
        self.assertEqual(len(obj_files), IMAGE_BYTES // 4096 - 1)
        self.assertEqual(payload_bytes(self.data_dir), IMAGE_BYTES - 4096)

    def test_save_validation_and_conflict_rules(self):
        zero = step0_patches()
        for bad in (
            {'encoder': {}},                                  # empty member map
            {'encoder': {0: b'x' * 10}},                      # wrong block size
            {'encoder': {4: block(1)}},                       # index out of range
            {'encoder': {-1: block(1)}},                      # negative index
            {123: {0: block(1)}},                             # malformed member key
            {'encoder': {0: 'not-bytes'}},                    # wrong value type
        ):
            with self.assertRaises(ValueError):
                self.scheduler.save_checkpoint('training', self.run, 0, bad)
        with self.assertRaises(CheckpointConflict):            # valid name, unknown member
            self.scheduler.save_checkpoint(
                'training', self.run, 0, {'stranger': {0: block(1)}})
        with self.assertRaises(CheckpointConflict):
            self.scheduler.save_checkpoint(                          # missing reader
                'training', self.run, 0, {'encoder': zero['encoder']})
        with self.assertRaises(CheckpointConflict):                  # skip step
            self.scheduler.save_checkpoint('training', self.run, 3, zero)
        with self.assertRaises(CheckpointConflict):                  # unknown job
            self.scheduler.save_checkpoint('other', self.run, 0, zero)
        with self.assertRaises(CheckpointConflict):                  # stale run
            self.scheduler.save_checkpoint('training', 'R999', 0, zero)
        self.scheduler.save_checkpoint('training', self.run, 0, zero)
        with self.assertRaises(CheckpointConflict):                  # step 0 once
            self.scheduler.save_checkpoint('training', self.run, 0, zero)
        with self.assertRaises(CheckpointConflict):                  # three blocks
            self.scheduler.save_checkpoint(
                'training', self.run, 1,
                {'encoder': {0: block(1)}, 'reader': {0: block(2), 1: block(3)}})
        with self.assertRaises(ValueError):                          # bad step type
            self.scheduler.save_checkpoint('training', self.run, '1', one_patch())
        self.assertEqual(self.scheduler.read_checkpoint('training')['step'], 0)

    def test_block_durable_exception_keeps_the_published_step(self):
        zero = step0_patches()
        self.scheduler.save_checkpoint('training', self.run, 0, zero)

        class Boom(Exception):
            pass

        def fault(event):
            if event == 'block_durable':
                raise Boom('injected')

        with self.assertRaises(Boom):
            self.scheduler.save_checkpoint(
                'training', self.run, 1, step1_patches(), fault=fault)
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['step'], 0)
        self.assertEqual(view['blocks'],
                         {m: tuple(zero[m][i] for i in range(4))
                          for m in (x.name for x in GROUP)})
        # The same update can simply be retried and still fits the space cap.
        events = []
        self.scheduler.save_checkpoint(
            'training', self.run, 1, step1_patches(), fault=events.append)
        self.assertEqual(events, ['block_durable', 'published'])
        self.assertLessEqual(payload_bytes(self.data_dir), LIMIT_BYTES)
        self.assertEqual(self.scheduler.read_checkpoint('training')['blocks'],
                         expected_image(zero, step1_patches()))

    def test_published_exception_keeps_the_new_step(self):
        zero = step0_patches()
        self.scheduler.save_checkpoint('training', self.run, 0, zero)

        class Boom(Exception):
            pass

        def fault(event):
            if event == 'published':
                raise Boom('injected')

        with self.assertRaises(Boom):
            self.scheduler.save_checkpoint(
                'training', self.run, 1, step1_patches(), fault=fault)
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['step'], 1)
        self.assertEqual(view['blocks'], expected_image(zero, step1_patches()))
        self.assertEqual(payload_bytes(self.data_dir), IMAGE_BYTES)
        self.assertIsNone(self.scheduler.recover_checkpoint())
        self.assertEqual(self.scheduler.read_checkpoint('training')['blocks'],
                         expected_image(zero, step1_patches()))


def one_patch():
    return {'encoder': {0: block(99)}}


class CheckpointPauseResumeTests(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.scheduler = Scheduler(self.temp / 'pool.db', FLEET)
        self.scheduler.reserve('training', GROUP)
        self.data_dir = self.temp / 'data'
        self.data_dir.mkdir()
        self.run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)
        self.zero = step0_patches()
        self.one = step1_patches()
        self.scheduler.save_checkpoint('training', self.run, 0, self.zero)
        self.scheduler.save_checkpoint('training', self.run, 1, self.one)

    def tearDown(self):
        self._temp.cleanup()

    def test_partial_stop_confirmation_returns_no_slots(self):
        with self.assertRaises(CheckpointConflict):
            self.scheduler.pause_checkpoint('training', self.run, 1, ['encoder'])
        self.assertEqual(self.scheduler.placement('training'),
                         {'encoder': 'a', 'reader': 'b'})
        with self.assertRaises(NoPlacement):
            self.scheduler.reserve('intruder', (Member('q', 2, ('a',)),))

    def test_unpublished_step_cannot_pause(self):
        with self.assertRaises(CheckpointConflict):
            self.scheduler.pause_checkpoint(
                'training', self.run, 2, ['encoder', 'reader'])
        self.assertEqual(self.scheduler.placement('training')['encoder'], 'a')

    def test_pause_releases_whole_group_and_keeps_checkpoint_readable(self):
        returned = self.scheduler.pause_checkpoint(
            'training', self.run, 1, {'encoder', 'reader'})
        self.assertEqual(returned, 2)
        self.assertEqual(self.scheduler.placement('training'), {})
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['state'], 'paused')
        self.assertEqual(view['step'], 1)
        self.assertEqual(view['blocks'], expected_image(self.zero, self.one))
        # Another job can now take the freed slots through the old reserve path.
        self.assertEqual(self.scheduler.reserve(
            'tenant', (Member('q', 2, ('a',)),)), {'q': 'a'})
        # A paused job name cannot be reused by an ordinary reservation.
        with self.assertRaises(CheckpointConflict):
            self.scheduler.reserve('training', (Member('x', 1, ('c',)),))
        # Saves and resumes reject stale run/state combinations.
        with self.assertRaises(CheckpointConflict):
            self.scheduler.save_checkpoint(
                'training', self.run, 2, one_patch())

    def test_resume_without_capacity_keeps_paused_state_without_partial_layout(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            scheduler = Scheduler(root / 'pool.db', FLEET)
            scheduler.reserve('training', GROUP)
            data_dir = root / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4, data_dir=data_dir)
            scheduler.save_checkpoint('training', run, 0, step0_patches())
            scheduler.save_checkpoint('training', run, 1, step1_patches())
            scheduler.pause_checkpoint('training', run, 1, {'encoder', 'reader'})
            scheduler.advance_time(10)
            # A future exclusive window keeps a blocked for the encoder.
            scheduler.reserve_window(
                'cal-a', (Member('p', 2, ('a',)),), start=20, end=30)
            # c is also occupied by an ordinary tenant for now; reader only fits b.
            scheduler.reserve('tenant', (Member('q', 2, ('c',)),))
            with self.assertRaises(NoPlacement):
                scheduler.resume_checkpoint('training', run, 1)
            view = scheduler.read_checkpoint('training')
            self.assertEqual(view['state'], 'paused')
            self.assertEqual(view['step'], 1)
            self.assertEqual(view['blocks'],
                             expected_image(step0_patches(), step1_patches()))
            self.assertEqual(scheduler.placement('training'), {})
            # Once c frees up, the same paused state resumes there.
            scheduler.release('tenant')
            result = scheduler.resume_checkpoint('training', run, 1)
            self.assertEqual(result['placement'], {'encoder': 'c', 'reader': 'b'})
            self.assertEqual(scheduler.read_checkpoint('training')['state'], 'running')

    def test_resume_moves_encoder_to_c_and_rotates_run_identity(self):
        self.scheduler.pause_checkpoint(
            'training', self.run, 1, ['encoder', 'reader'])
        self.scheduler.advance_time(10)
        self.scheduler.reserve_window(
            'cal-a', (Member('p', 2, ('a',)),), start=20, end=30)
        self.scheduler.reserve('tenant', (Member('q', 2, ('c',)),))
        with self.assertRaises(NoPlacement):
            self.scheduler.resume_checkpoint('training', self.run, 1)
        self.scheduler.release('tenant')
        result = self.scheduler.resume_checkpoint('training', self.run, 1)
        self.assertEqual(result['placement'], {'encoder': 'c', 'reader': 'b'})
        self.assertNotEqual(result['run'], self.run)
        view = self.scheduler.read_checkpoint('training')
        self.assertEqual(view['run'], result['run'])
        self.assertEqual(view['state'], 'running')
        self.assertEqual(view['blocks'], expected_image(self.zero, self.one))
        # The old run's late stop confirmation cannot touch the new run.
        with self.assertRaises(CheckpointConflict):
            self.scheduler.pause_checkpoint(
                'training', self.run, 1, ['encoder', 'reader'])
        # The new run continues from the same bytes.
        self.scheduler.save_checkpoint(
            'training', result['run'], 2, one_patch())
        self.assertEqual(self.scheduler.read_checkpoint('training')['step'], 2)

    def test_resume_wrong_step_or_state_conflicts(self):
        with self.assertRaises(CheckpointConflict):
            self.scheduler.resume_checkpoint('training', self.run, 1)
        self.scheduler.pause_checkpoint(
            'training', self.run, 1, ['encoder', 'reader'])
        with self.assertRaises(CheckpointConflict):
            self.scheduler.resume_checkpoint('training', self.run, 0)
        with self.assertRaises(CheckpointConflict):
            self.scheduler.resume_checkpoint('training', 'nope', 1)


class CheckpointTakeoverRulesTests(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.scheduler = Scheduler(self.temp / 'pool.db', FLEET)
        self.data_dir = self.temp / 'data'
        self.data_dir.mkdir()

    def tearDown(self):
        self._temp.cleanup()

    def test_enable_requires_matching_reservation(self):
        self.scheduler.reserve('training', GROUP)
        for bad in (
            (Member('encoder', 2, ('a', 'c')), Member('reader', 1, ('b',))),  # slots
            (Member('encoder', 2, ('a', 'c')), Member('reader', 2, ('c',))),  # host not eligible
            (Member('encoder', 2, ('c',)), Member('reader', 2, ('b',))),      # host not eligible
        ):
            with self.assertRaises(ValueError):
                self.scheduler.enable_checkpoint(
                    'training', bad, blocks_per_member=4, data_dir=self.data_dir)
        with self.assertRaises(ValueError):
            self.scheduler.enable_checkpoint(
                'missing', GROUP, blocks_per_member=4, data_dir=self.data_dir)

    def test_enable_validates_block_count_and_directory(self):
        self.scheduler.reserve('training', GROUP)
        for bad in (0, 17, '4', True):
            with self.assertRaises(ValueError):
                self.scheduler.enable_checkpoint(
                    'training', GROUP, blocks_per_member=bad, data_dir=self.data_dir)
        (self.data_dir / 'leftover').write_bytes(b'x')
        with self.assertRaises(ValueError):
            self.scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)
        (self.data_dir / 'leftover').unlink()
        with self.assertRaises(ValueError):
            self.scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4,
                data_dir=self.temp / 'missing-dir')

    def test_spread_must_match_the_reserved_layout(self):
        workers = (Worker('a', 'r1', 4), Worker('b', 'r1', 4))
        sched = Scheduler(self.temp / 'spread.db', workers)
        sched.reserve('job', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))))
        spread_dir = self.temp / 'spread-data'
        spread_dir.mkdir()
        with self.assertRaises(ValueError):
            sched.enable_checkpoint(
                'job',
                (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('a', 'b'))),
                spread=True, blocks_per_member=2, data_dir=spread_dir)

    def test_one_takeover_per_library_and_launch_and_drain_interlocks(self):
        self.scheduler.reserve('training', GROUP)
        run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=2, data_dir=self.data_dir)
        self.assertTrue(run)
        self.scheduler.reserve('other', (Member('q', 1, ('c',)),))
        other_dir = self.temp / 'other-data'
        other_dir.mkdir()
        with self.assertRaises(CheckpointConflict):
            self.scheduler.enable_checkpoint(
                'other', (Member('q', 1, ('c',)),),
                blocks_per_member=2, data_dir=other_dir)
        with self.assertRaises(CheckpointConflict):
            self.scheduler.begin_launch('training')
        with self.assertRaises(CheckpointConflict):
            self.scheduler.begin_drain('c', {})
        with self.assertRaises(CheckpointConflict):
            self.scheduler.release('training')
        with self.assertRaises((ValueError, CheckpointConflict)):
            self.scheduler.reserve('training', (Member('x', 1, ('c',)),))

    def test_draining_or_launched_pool_rejects_takeover(self):
        self.scheduler.reserve('training', GROUP)
        self.scheduler.begin_drain('c', {})
        with self.assertRaises(CheckpointConflict):
            self.scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=2, data_dir=self.data_dir)
        sched2 = Scheduler(self.temp / 'second.db', FLEET)
        sched2.reserve('launched', (Member('m', 1, ('a',)),))
        sched2.begin_launch('launched')
        launch_dir = self.temp / 'launch-data'
        launch_dir.mkdir()
        with self.assertRaises(CheckpointConflict):
            sched2.enable_checkpoint(
                'launched', (Member('m', 1, ('a',)),),
                blocks_per_member=2, data_dir=launch_dir)

    def test_forget_clears_payloads_and_allows_the_old_release(self):
        self.scheduler.reserve('training', GROUP)
        run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)
        self.scheduler.save_checkpoint('training', run, 0, step0_patches())
        with self.assertRaises(CheckpointConflict):
            self.scheduler.forget_checkpoint('training', 'stale')
        self.assertIsNone(self.scheduler.forget_checkpoint('training', run))
        with self.assertRaises(CheckpointConflict):
            self.scheduler.read_checkpoint('training')
        self.assertEqual(list(os.listdir(self.data_dir)), [])
        self.assertEqual(self.scheduler.release('training'), 2)
        # The same name can start a fresh takeover and gets a fresh run identity.
        self.scheduler.reserve('training', GROUP)
        new_run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)
        self.assertNotEqual(new_run, run)

    def test_unknown_checkpoint_reads_and_identities_conflict(self):
        with self.assertRaises(CheckpointConflict):
            self.scheduler.read_checkpoint('never')
        with self.assertRaises(CheckpointConflict):
            self.scheduler.pause_checkpoint('never', 'R1', 0, [])
        with self.assertRaises(CheckpointConflict):
            self.scheduler.resume_checkpoint('never', 'R1', 0)
        with self.assertRaises(CheckpointConflict):
            self.scheduler.forget_checkpoint('never', 'R1')


CHILD_TEMPLATE = """
import os, sys
sys.path.insert(0, {project!r})
from pathlib import Path
from gang import Member, Scheduler, Worker

def block(seed, size=4096):
    pattern = bytes([seed % 256, (seed * 7) % 256, (seed * 13) % 256])
    return (pattern * (size // len(pattern) + 1))[:size]

temp = Path(sys.argv[1])
phase = sys.argv[2]
workers = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
scheduler = Scheduler(temp / 'pool.db', workers)
data_dir = temp / 'data'
run = sys.argv[3]
zero = {{m: {{i: block(ord(m[0]) * 16 + i) for i in range(4)}}
        for m in ('encoder', 'reader')}}
if phase == 'zero':
    scheduler.save_checkpoint('training', run, 0, zero)
    sys.exit(0)
one = {{'encoder': {{2: b'E' * 4096}}, 'reader': {{0: b'R' * 4096}}}}

def fault(event):
    if event == phase:
        os._exit(17)

scheduler.save_checkpoint('training', run, 1, one, fault=fault)
"""


class CheckpointProcessCrashTests(unittest.TestCase):
    def _run_child(self, temp, phase, run, expected=17):
        scratch = Path(temp) / 'scratch'
        scratch.mkdir(exist_ok=True)
        script = scratch / 'child.py'
        script.write_text(CHILD_TEMPLATE.format(
            project=str(Path(__file__).resolve().parent)))
        result = subprocess.run(
            [sys.executable, '-I', '-B', str(script), temp, phase, run],
            capture_output=True)
        self.assertEqual(result.returncode, expected, result.stderr)

    def _open(self, temp):
        return Scheduler(Path(temp) / 'pool.db', FLEET)

    def test_crash_at_each_fault_point_recovers_the_right_complete_image(self):
        with TemporaryDirectory() as raw_temp:
            temp = Path(raw_temp)
            scheduler = self._open(temp)
            self.assertEqual(scheduler.reserve('training', GROUP),
                             {'encoder': 'a', 'reader': 'b'})
            data_dir = temp / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4, data_dir=data_dir)
            zero = step0_patches()
            # Step 0 is published by an independent process, then it exits cleanly.
            self._run_child(raw_temp, 'zero', run, expected=0)
            self.assertEqual(self._open(temp).read_checkpoint('training')['step'], 0)

            # ---- crash after the first new block is durable, pre-publish ----
            self._run_child(raw_temp, 'block_durable', run)
            self.assertLessEqual(payload_bytes(data_dir), LIMIT_BYTES)
            # A reopened process must call recover before using checkpoint entries.
            reopened = self._open(temp)
            self.assertIsNone(reopened.recover_checkpoint())
            self.assertIsNone(reopened.recover_checkpoint())      # idempotent
            view = reopened.read_checkpoint('training')
            self.assertEqual(view['step'], 0)
            self.assertEqual(view['state'], 'running')
            self.assertEqual(view['blocks'],
                             {m: tuple(zero[m][i] for i in range(4))
                              for m in ('encoder', 'reader')})
            # Even a whole-group stop cannot return slots against the unpublished step.
            with self.assertRaises(CheckpointConflict):
                reopened.pause_checkpoint(
                    'training', run, 1, ['encoder', 'reader'])
            self.assertEqual(reopened.placement('training'),
                             {'encoder': 'a', 'reader': 'b'})
            with self.assertRaises(NoPlacement):
                reopened.reserve('intruder', (Member('q', 2, ('a',)),))
            self.assertLessEqual(payload_bytes(data_dir), IMAGE_BYTES)

            # ---- the same update, now crashing after the whole step publishes ----
            self._run_child(raw_temp, 'published', run)
            self.assertLessEqual(payload_bytes(data_dir), LIMIT_BYTES)
            reopened = self._open(temp)
            self.assertIsNone(reopened.recover_checkpoint())
            view = reopened.read_checkpoint('training')
            self.assertEqual(view['step'], 1)
            self.assertEqual(view['blocks'], expected_image(zero, step1_patches()))
            # Unused payloads from the crashed attempt are gone.
            self.assertEqual(payload_bytes(data_dir), IMAGE_BYTES)
            # Other reservations and timeline state elsewhere are untouched.
            self.assertEqual(reopened.reserve('late', (Member('q', 1, ('c',)),)),
                             {'q': 'c'})
            self.assertEqual(reopened.placement('late'), {'q': 'c'})


class CheckpointCoexistenceTests(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.scheduler = Scheduler(self.temp / 'pool.db', FLEET)
        self.scheduler.reserve('training', GROUP)
        self.data_dir = self.temp / 'data'
        self.data_dir.mkdir()
        self.run = self.scheduler.enable_checkpoint(
            'training', GROUP, blocks_per_member=4, data_dir=self.data_dir)
        self.scheduler.save_checkpoint('training', self.run, 0, step0_patches())

    def tearDown(self):
        self._temp.cleanup()

    def test_unrelated_plain_reservations_and_windows_keep_working(self):
        self.assertEqual(
            self.scheduler.reserve('extra', (Member('q', 1, ('c',)),)),
            {'q': 'c'})
        self.scheduler.advance_time(5)
        window = self.scheduler.reserve_window(
            'cal', (Member('p', 1, ('c',)),), start=8, end=12)
        self.assertEqual(window, {'p': 'c'})
        self.assertEqual(self.scheduler.window_placement('cal'), {'p': 'c'})
        self.assertEqual(self.scheduler.placement('extra'), {'q': 'c'})
        self.assertEqual(self.scheduler.read_checkpoint('training')['step'], 0)

    def test_drain_cannot_start_while_takeover_runs_but_resumes_after_pause(self):
        with self.assertRaises(CheckpointConflict):
            self.scheduler.begin_drain('c', {})
        self.scheduler.pause_checkpoint(
            'training', self.run, 0, ['encoder', 'reader'])
        # While paused, no checkpoint is running: an unrelated worker can drain.
        self.assertIsNone(self.scheduler.begin_drain('c', {}))
        with self.assertRaises(CheckpointConflict):
            self.scheduler.resume_checkpoint('training', self.run, 0)
        self.assertEqual(self.scheduler.read_checkpoint('training')['state'],
                         'paused')

    def test_reopen_preserves_checkpoint_state_and_run_identity(self):
        path = self.temp / 'pool.db'
        reopened = Scheduler(path, FLEET)
        view = reopened.read_checkpoint('training')
        self.assertEqual(view['run'], self.run)
        self.assertEqual(view['step'], 0)
        self.assertEqual(view['state'], 'running')
        # Continuing under the same run identity after a benign reopen works.
        events = []
        reopened.save_checkpoint(
            'training', self.run, 1, step1_patches(), fault=events.append)
        self.assertEqual(events, ['block_durable', 'published'])
        self.assertEqual(reopened.read_checkpoint('training')['step'], 1)


class CheckpointBoundaryTests(unittest.TestCase):
    def test_sixteen_blocks_single_block_steps_and_bytearray_input(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            scheduler = Scheduler(root / 'pool.db', FLEET)
            member = Member('solo', 2, ('a',))
            scheduler.reserve('solo-job', (member,))
            data_dir = root / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'solo-job', (member,), blocks_per_member=16, data_dir=data_dir)
            zero = {'solo': {i: block(i + 3) for i in range(16)}}
            self.assertEqual(
                scheduler.save_checkpoint('solo-job', run, 0, zero), 0)
            image_bytes = 16 * 4096
            self.assertEqual(payload_bytes(data_dir), image_bytes)
            # A later step may change exactly one block; bytearray is accepted too.
            replacement = bytearray(b'Z' * 4096)
            scheduler.save_checkpoint('solo-job', run, 1,
                                      {'solo': {7: replacement}})
            view = scheduler.read_checkpoint('solo-job')
            self.assertEqual(view['blocks']['solo'][7], bytes(replacement))
            self.assertEqual(view['blocks']['solo'][0], zero['solo'][0])
            self.assertEqual(payload_bytes(data_dir), image_bytes)
            self.assertLessEqual(payload_bytes(data_dir), image_bytes + 8192)

    def test_step_bounds(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            scheduler = Scheduler(root / 'pool.db', FLEET)
            member = Member('solo', 1, ('c',))
            scheduler.reserve('solo-job', (member,))
            data_dir = root / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'solo-job', (member,), blocks_per_member=1, data_dir=data_dir)
            scheduler.save_checkpoint('solo-job', run, 0,
                                      {'solo': {0: block(1)}})
            for bad in (-1, 1_000_000_001, '1', 1.0):
                with self.assertRaises(ValueError):
                    scheduler.save_checkpoint('solo-job', run, bad,
                                              {'solo': {0: block(2)}})
            # The largest allowed step is accepted as an ordinary next step only
            # when the previous published step was exactly one less.
            with self.assertRaises(CheckpointConflict):
                scheduler.save_checkpoint('solo-job', run, 1_000_000_000,
                                          {'solo': {0: block(2)}})

    def test_save_after_recovered_crash_continues_from_published_step(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            scheduler = Scheduler(root / 'pool.db', FLEET)
            scheduler.reserve('training', GROUP)
            data_dir = root / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4, data_dir=data_dir)
            zero = step0_patches()
            scheduler.save_checkpoint('training', run, 0, zero)

            class Boom(Exception):
                pass

            def fault(event):
                if event == 'block_durable':
                    raise Boom()

            with self.assertRaises(Boom):
                scheduler.save_checkpoint(
                    'training', run, 1, step1_patches(), fault=fault)
            self.assertIsNone(scheduler.recover_checkpoint())
            # The same step can now be committed cleanly after recovery.
            scheduler.save_checkpoint('training', run, 1, step1_patches())
            self.assertEqual(scheduler.read_checkpoint('training')['blocks'],
                             expected_image(zero, step1_patches()))
            self.assertEqual(payload_bytes(data_dir), IMAGE_BYTES)


class CheckpointAcceptanceScenarioTests(unittest.TestCase):
    def test_full_handover_story_pause_resume_relocation_and_release(self):
        with TemporaryDirectory() as raw:
            root = Path(raw)
            scheduler = Scheduler(root / 'pool.db', FLEET)
            self.assertEqual(scheduler.reserve('training', GROUP),
                             {'encoder': 'a', 'reader': 'b'})
            data_dir = root / 'data'
            data_dir.mkdir()
            run = scheduler.enable_checkpoint(
                'training', GROUP, blocks_per_member=4, data_dir=data_dir)
            zero, one = step0_patches(), step1_patches()
            scheduler.save_checkpoint('training', run, 0, zero)
            scheduler.save_checkpoint('training', run, 1, one)
            self.assertLessEqual(payload_bytes(data_dir), LIMIT_BYTES)

            # Only encoder stopped: pause rejected, a's slots stay unavailable.
            with self.assertRaises(CheckpointConflict):
                scheduler.pause_checkpoint('training', run, 1, ['encoder'])
            with self.assertRaises(NoPlacement):
                scheduler.reserve('plain-a', (Member('q', 2, ('a',)),))

            # Whole-group confirmation pauses and returns both members' slots.
            self.assertEqual(
                scheduler.pause_checkpoint(
                    'training', run, 1, {'encoder', 'reader'}), 2)
            self.assertEqual(scheduler.placement('training'), {})
            self.assertEqual(scheduler.reserve(
                'plain-a', (Member('q', 2, ('a',)),)), {'q': 'a'})

            # Future exclusive window on a and a tenant holding c block the resume.
            scheduler.advance_time(10)
            scheduler.reserve_window(
                'future-a', (Member('p', 2, ('a',)),), start=40, end=50)
            scheduler.reserve('hold-c', (Member('h', 2, ('c',)),))
            with self.assertRaises(NoPlacement):
                scheduler.resume_checkpoint('training', run, 1)
            self.assertEqual(scheduler.placement('training'), {})
            self.assertEqual(scheduler.read_checkpoint('training')['blocks'],
                             expected_image(zero, one))

            # Free c: the encoder relocates there while the reader stays on b.
            scheduler.release('hold-c')
            result = scheduler.resume_checkpoint('training', run, 1)
            self.assertEqual(result['placement'],
                             {'encoder': 'c', 'reader': 'b'})
            self.assertEqual(scheduler.read_checkpoint('training')['blocks'],
                             expected_image(zero, one))
            # A late stop confirmation carrying the old run identity is rejected.
            with self.assertRaises(CheckpointConflict):
                scheduler.pause_checkpoint(
                    'training', run, 1, {'encoder', 'reader'})

            # End the takeover, then release through the original plain path.
            self.assertIsNone(
                scheduler.forget_checkpoint('training', result['run']))
            with self.assertRaises(CheckpointConflict):
                scheduler.read_checkpoint('training')
            self.assertEqual(scheduler.release('training'), 2)
            self.assertEqual(scheduler.placement('training'), {})
            self.assertEqual(list(os.walk(data_dir)),
                             [(str(data_dir), [], [])])


if __name__ == '__main__':
    unittest.main()
