"""Regression tests for admission and maintenance of rack-link flows."""
import json
import os
import signal
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import (DrainConflict, Fabric, FabricBlocked, FabricConflict,
                  GuardBlocked, Member, NoPlacement, Scheduler,
                  SearchBudgetExhausted, Worker)


class FakeSwitch:
    """A local switch fake.

    State lives in one JSON file so an independent process can pick the same
    device up again.  A path is a full installed rule; ``active`` is the only
    entrance that admits new packets.  ``drain`` delivers every packet still
    queued on that path exactly once, then forgets them.
    """

    def __init__(self, path):
        self.path = str(path)
        self.reload()

    def reload(self):
        if os.path.exists(self.path):
            with open(self.path) as handle:
                self.state = json.load(handle)
        else:
            self.state = {'jobs': {}, 'queue': {}, 'delivered': []}
        self.paths = {}
        for job, record in self.state['jobs'].items():
            self.paths[job] = {name: tuple(path) for name, path in record['paths'].items()}

    def save(self):
        tmp = self.path + '.tmp'
        with open(tmp, 'w') as handle:
            json.dump(self.state, handle)
        os.replace(tmp, self.path)
        self.reload()

    def _job(self, job, create=False):
        if create:
            return self.state['jobs'].setdefault(
                job, {'paths': {}, 'rates': {}, 'active': {}})
        return self.state['jobs'].get(job)

    def inspect(self, job, flow):
        record = self._job(job)
        paths = {tuple(path) for path in (record or {}).get('paths', {}).values()}
        active = (record or {}).get('active', {}).get(flow)
        return {'paths': [list(path) for path in paths],
                'active': None if active is None else list(active)}

    def install(self, job, flow, path, rate):
        record = self._job(job, create=True)
        record['paths'][f'{flow}\x00{len(record["paths"])}'] = list(path)
        record['rates'][flow] = rate
        self.save()

    def select(self, job, flow, path_or_none):
        record = self._job(job, create=path_or_none is not None)
        if record is None:
            raise KeyError('unknown flow')
        known = {tuple(path) for path in record['paths'].values()}
        if path_or_none is not None and tuple(path_or_none) not in known:
            raise KeyError('select of an uninstalled path')
        record['active'][flow] = None if path_or_none is None else list(path_or_none)
        if self.state.get('admit_before_exit'):
            self.state['admit_before_exit'] = False
            self.state['queue'].setdefault(job, []).append(
                {'flow': flow, 'path': list(path_or_none)})
        if self.state.get('fail_after_select'):
            self.state['fail_after_select'] = False
            self.save()
            if self.state.get('hard_exit'):
                os._exit(17)
            raise RuntimeError('the control process exits after select')
        self.save()

    def drain(self, job, flow, path):
        record = self._job(job)
        queued = self.state['queue'].get(job, [])
        keep = []
        for packet in queued:
            if packet['flow'] == flow and tuple(packet['path']) == tuple(path):
                self.state['delivered'].append(packet)
            else:
                keep.append(packet)
        self.state['queue'][job] = keep
        self.save()

    def remove(self, job, flow, path):
        record = self._job(job)
        if record:
            for key in [key for key, value in list(record['paths'].items())
                        if tuple(value) == tuple(path)]:
                del record['paths'][key]
        self.save()

    # test helpers -----------------------------------------------------
    def accept(self, job, flow):
        record = self._job(job)
        active = record['active'].get(flow)
        self.state['queue'].setdefault(job, []).append(
            {'flow': flow, 'path': list(active)})
        self.save()

    def installed(self, job, flow):
        record = self._job(job) or {'paths': {}}
        return {tuple(path) for key, path in record['paths'].items()
                if key.split('\x00')[0] == flow}

    def active(self, job, flow):
        record = self._job(job) or {'active': {}}
        value = record['active'].get(flow)
        return None if value is None else tuple(value)

    def delivered_paths(self, flow=None):
        return [tuple(packet['path']) for packet in self.state['delivered']
                if flow is None or packet['flow'] == flow]


FLEET = (Worker('a', 'ra', 2),
         Worker('b', 'rb', 3),
         Worker('b2', 'rb', 2),
         Worker('c', 'rc', 2),
         Worker('x', 'rx', 2),
         Worker('park', 'rp', 2))
LINKS = [('old', 'rb', 'rc', 1),
         ('bx', 'rb', 'rx', 1),
         ('xc', 'rx', 'rc', 1)]


class FabricTestCase(unittest.TestCase):
    def setUp(self):
        self._temp = TemporaryDirectory()
        self.temp = Path(self._temp.name)
        self.path = self.temp / 'fleet.db'
        self.switch_path = self.temp / 'switch.json'
        self.scheduler = Scheduler(self.path, FLEET)
        self.switch = FakeSwitch(self.switch_path)
        self.fabric = Fabric(self.scheduler, LINKS, self.switch)

    def tearDown(self):
        self._temp.cleanup()

    def park(self):
        return self.fabric.reserve(
            'park', (Member('ps', 1, ('b',)), Member('pd', 1, ('x',))),
            [('pf', 'ps', 'pd', 1)])

    def training(self):
        return self.fabric.reserve(
            'training', (Member('sender', 1, ('a', 'b')),
                         Member('receiver', 1, ('c',))),
            [('tf', 'sender', 'receiver', 1)])

    def steady(self):
        return self.fabric.reserve(
            'steady', (Member('s1', 1, ('b2',)), Member('s2', 1, ('b2',))),
            [('sf', 's1', 's2', 1)])


class FabricAdmissionTests(FabricTestCase):
    def test_paths_and_placement_are_public(self):
        self.assertEqual(self.park(), {'placement': {'ps': 'b', 'pd': 'x'},
                                       'paths': {'pf': ('bx',)}})
        result = self.training()
        self.assertEqual(result, {'placement': {'sender': 'b', 'receiver': 'c'},
                                  'paths': {'tf': ('old',)}})
        self.assertEqual(self.fabric.status('training'), result)
        self.assertEqual(self.scheduler.placement('training'),
                         {'sender': 'b', 'receiver': 'c'})
        self.assertIsNone(self.fabric.status('absent'))
        self.assertEqual(self.switch.active('training', 'tf'), ('old',))

    def test_capacity_is_shared_with_existing_flows(self):
        self.park()
        self.training()
        self.steady()
        # A different layout is not enough: every rb->rc path is saturated.
        with self.assertRaises(FabricBlocked):
            self.fabric.reserve(
                'extra', (Member('e1', 1, ('b',)), Member('e2', 1, ('c',))),
                [('ef', 'e1', 'e2', 1)])
        self.assertIsNone(self.fabric.status('extra'))
        self.assertFalse(self.switch.state['jobs'].get('extra'))

    def test_slot_layout_backtracks_for_the_flow_paths(self):
        # 'a' is the first eligible choice but its rack has no route to c.
        with TemporaryDirectory() as raw:
            temp = Path(raw)
            fleet = (Worker('a', 'ra', 2), Worker('b', 'rb', 2), Worker('c', 'rc', 2))
            scheduler = Scheduler(temp / 'fleet.db', fleet)
            switch = FakeSwitch(temp / 'switch.json')
            fabric = Fabric(scheduler, [('bc', 'rb', 'rc', 1)], switch)
            result = fabric.reserve(
                'job', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('c',))),
                [('f', 'm1', 'm2', 1)])
            self.assertEqual(result['placement']['m1'], 'b')

    def test_same_rack_flow_takes_the_empty_path(self):
        result = self.fabric.reserve(
            'same', (Member('one', 1, ('b',)), Member('two', 1, ('b',))),
            [('f', 'one', 'two', 1)])
        self.assertEqual(result['paths'], {'f': ()})
        self.assertEqual(self.switch.active('same', 'f'), ())

    def test_validation_limits_and_conflicts(self):
        with self.assertRaises(ValueError):
            self.fabric.reserve('', (Member('m', 1),), [('f', 'm', 'm', 1)])
        with self.assertRaises(ValueError):
            self.fabric.reserve('j', (Member('m', 1),), [])
        with self.assertRaises(ValueError):
            self.fabric.reserve('j', (Member('m', 1, ('a',)),),
                                [('f', 'm', 'm', 1)])
        with self.assertRaises(ValueError):
            self.fabric.reserve('j', (Member('m', 1, ('a',)),), [('f', 'm', 'n', 1)])
        with self.assertRaises(ValueError):
            Fabric(self.scheduler, [('l', 'ra', 'rb', 0)], self.switch)
        with self.assertRaises(ValueError):
            Fabric(self.scheduler, LINKS + LINKS, self.switch)

    def test_network_job_name_is_shared_with_plain_names(self):
        self.park()
        with self.assertRaises(ValueError):
            self.scheduler.reserve('park', (Member('other', 1),))
        with self.assertRaises(ValueError):
            self.fabric.reserve('park', (Member('other', 1),), [('f', 'o', 'o', 1)])


    def test_spread_and_guard_rules_apply_to_network_jobs(self):
        # With spread the two members cannot share rack rb; rb->rx then works.
        result = self.fabric.reserve(
            'wide', (Member('w1', 1, ('a', 'b')), Member('w2', 1, ('b2', 'x'))),
            [('wf', 'w1', 'w2', 1)], spread=True)
        self.assertEqual(result['placement'], {'w1': 'b', 'w2': 'x'})
        self.assertEqual(result['paths']['wf'], ('bx',))
        # A guard that needs both c slots blocks a job that would take one.
        self.scheduler.set_guard((Member('g', 2, ('c',)),))
        with self.assertRaises(GuardBlocked):
            self.fabric.reserve(
                'guarded', (Member('g1', 1, ('b',)), Member('g2', 1, ('c',))),
                [('gf', 'g1', 'g2', 1)])
        self.assertIsNone(self.fabric.status('guarded'))

    def test_search_budget_is_shared_and_reported_separately(self):
        import gang

        class TinyBudget(gang._Budget):
            def __init__(self, limit=1):
                super().__init__(limit)

        original = gang._Budget
        gang._Budget = TinyBudget
        try:
            with self.assertRaises(SearchBudgetExhausted):
                self.fabric.reserve(
                    'wide', (Member('m1', 1, ('a', 'b')), Member('m2', 1, ('c',))),
                    [('f', 'm1', 'm2', 1)])
        finally:
            gang._Budget = original
        self.assertIsNone(self.fabric.status('wide'))
        self.assertEqual(self.scheduler.placement('wide'), {})

    def test_reopen_accepts_reordered_topology_and_same_device(self):
        self.assertEqual(self.fabric.reserve(
            'net', (Member('n1', 1, ('b',)), Member('n2', 1, ('x',))),
            [('nf', 'n1', 'n2', 1)])['paths'], {'nf': ('bx',)})
        reopened = Fabric(Scheduler(self.path, FLEET),
                          list(reversed(LINKS)), FakeSwitch(self.switch_path))
        self.assertEqual(reopened.status('net')['paths'], {'nf': ('bx',)})
        with self.assertRaises(ValueError):
            Fabric(self.path and Scheduler(self.path, FLEET),
                   LINKS + [('other', 'rb', 'rc', 1)], self.switch)


class FabricMaintenanceTests(FabricTestCase):
    def test_failed_maintenance_changes_nothing(self):
        self.park()
        self.training()
        self.steady()
        with self.assertRaises(FabricBlocked):
            self.fabric.maintain('old')
        self.assertEqual(self.fabric.status('training')['paths'], {'tf': ('old',)})
        self.assertEqual(self.switch.active('training', 'tf'), ('old',))
        self.assertEqual(self.switch.active('steady', 'sf'), ())

    def test_successful_maintenance_reroutes_and_disables(self):
        self.park()
        self.training()
        self.steady()
        self.fabric.release('park')
        self.assertEqual(self.fabric.maintain('old'), None)
        self.assertEqual(self.fabric.status('training')['paths'], {'tf': ('bx', 'xc')})
        self.assertEqual(self.fabric.status('training')['placement'],
                         {'sender': 'b', 'receiver': 'c'})
        self.assertEqual(self.switch.active('training', 'tf'), ('bx', 'xc'))
        self.assertEqual(self.switch.installed('training', 'tf'), {('bx', 'xc')})
        self.assertEqual(self.switch.active('steady', 'sf'), ())
        # Admission now has to avoid the disabled link.
        with self.assertRaises(FabricBlocked):
            self.fabric.reserve(
                'new', (Member('n1', 1, ('b',)), Member('n2', 1, ('c',))),
                [('nf', 'n1', 'n2', 1)])
        # Idempotent, and unknown names are rejected.
        self.assertIsNone(self.fabric.maintain('old'))
        with self.assertRaises(ValueError):
            self.fabric.maintain('nope')

    def test_release_returns_members_and_rejects_plain_release(self):
        self.park()
        self.training()
        with self.assertRaises(FabricConflict):
            self.scheduler.release('training')
        self.assertEqual(self.fabric.release('training'), 2)
        self.assertEqual(self.fabric.release('training'), 0)
        self.assertIsNone(self.fabric.status('training'))
        self.assertEqual(self.scheduler.placement('training'), {})

    def test_plain_windows_still_limit_network_admission(self):
        # A fixed window already accepted on b2 protects a slot after 'now'.
        self.assertEqual(self.scheduler.reserve_window(
            'w', (Member('w1', 1, ('b2',)),), start=0, end=10), {'w1': 'b2'})
        # A network job that wants the same worker at full capacity must avoid it.
        result = self.fabric.reserve(
            'net', (Member('n1', 2, ('b2', 'b')), Member('n2', 1, ('c',))),
            [('nf', 'n1', 'n2', 1)])
        self.assertEqual(result['placement']['n1'], 'b')
        # No slot is left on b2 for a second 2-slot member while the window runs.
        with self.assertRaises(NoPlacement):
            self.scheduler.reserve(
                'plain', (Member('p1', 2, ('b2',)),))


CHILD = """
import os
import sys
sys.path.insert(0, {project!r})
from gang import Fabric, Member, Scheduler, Worker
from test_fabric import FakeSwitch

scheduler = Scheduler({db!r}, tuple(Worker(*row) for row in {fleet!r}))
switch = FakeSwitch({switch!r})
switch.state['fail_after_select'] = True
switch.state['hard_exit'] = True
switch.state['admit_before_exit'] = {admit!r}
fabric = Fabric(scheduler, [tuple(link) for link in {links!r}], switch)
{action}
"""


class FabricCrashRecoveryTests(FabricTestCase):
    def _child(self, admit, link='old', action=None, job=None, members=(), flows=()):
        script = self.temp / 'child.py'
        if action is None:
            action = ('fabric.maintain(%r)' % link if link
                      else 'fabric.reserve(%r, %r, %r)' % (job, members, flows))
        script.write_text(CHILD.format(
            project=str(Path(__file__).resolve().parent),
            db=str(self.path), switch=str(self.switch_path),
            fleet=[[w.name, w.rack, w.slots] for w in FLEET],
            links=[list(link) for link in LINKS], admit=admit, action=action))
        result = subprocess.run([sys.executable, '-I', '-B', str(script)],
                                capture_output=True, text=True)
        expected = 17 if link else 0
        self.assertEqual(result.returncode, expected, result.stderr)

    def _reopen(self):
        # A re-opened scheduler must use the same catalog and topology.
        return Scheduler(self.path, FLEET), Fabric(Scheduler(self.path, FLEET), LINKS,
                                                   FakeSwitch(self.switch_path))

    def _hold_lock(self):
        """Start a process that holds the fabric operation lock and stalls."""
        script = self.temp / 'holder.py'
        script.write_text(
            'import sys, time\n'
            'sys.path.insert(0, %r)\n'
            'from gang import Fabric, Scheduler, Worker\n'
            'from test_fabric import FakeSwitch\n'
            'f = Fabric(Scheduler(%r, tuple(Worker(*r) for r in %r)), %r, FakeSwitch(%r))\n'
            'lock = f._locked()\n'
            'lock.__enter__()\n'
            'print("ready", flush=True)\n'
            'time.sleep(30)\n' % (str(Path(__file__).resolve().parent), str(self.path),
                                   [[w.name, w.rack, w.slots] for w in FLEET],
                                   [list(link) for link in LINKS], str(self.switch_path)))
        return subprocess.Popen([sys.executable, '-I', '-B', str(script)],
                                stdout=subprocess.PIPE, text=True)


    def test_crash_after_new_entrance_is_chosen_rolls_back(self):
        self.park()
        self.training()
        self.steady()
        self.assertEqual(self.fabric.release('park'), 2)
        self._child(admit=True)                   # device admits one on the new path
        scheduler, fabric = self._reopen()
        # The public result is still the last complete one.
        self.assertEqual(fabric.status('training')['paths'], {'tf': ('old',)})
        # Nothing may go out while the rollback is pending.
        with self.assertRaises(FabricConflict):
            fabric.reserve('new', (Member('n1', 1, ('a',)), Member('n2', 1, ('c',))),
                           [('nf', 'n1', 'n2', 1)])
        with self.assertRaises(FabricConflict):
            fabric.release('training')
        with self.assertRaises(FabricConflict):
            fabric.maintain('bx')
        self.assertIsNone(fabric.recover())
        self.assertEqual(fabric.status('training')['paths'], {'tf': ('old',)})
        switch = fabric.driver
        self.assertEqual(switch.active('training', 'tf'), ('old',))
        self.assertEqual(switch.installed('training', 'tf'), {('old',)})
        self.assertEqual([path for path in switch.delivered_paths('tf')], [('bx', 'xc')])
        # With the affected flow empty and no other flow affected, maintenance
        # now disables the link without touching the device at all.
        self.assertFalse(any(packet['flow'] == 'tf'
                             for packet in switch.state['queue'].get('training', [])))
        self.assertIsNone(fabric.recover())       # repeatable
        # Bandwidth is not double-counted by the aborted attempt: one more rb->rc
        # flow still fits on the alternative, but only one.
        self.assertEqual(fabric.reserve('fresh', (Member('f1', 1, ('b',)),
                                                  Member('f2', 1, ('c',))),
                                        [('ff', 'f1', 'f2', 1)]),
                         {'placement': {'f1': 'b', 'f2': 'c'},
                          'paths': {'ff': ('bx', 'xc')}})
        # Free the alternative again, then the same maintenance succeeds and
        # every member stays where it was placed.
        self.assertEqual(fabric.release('fresh'), 2)
        self.assertEqual(fabric.maintain('old'), None)
        self.assertEqual(fabric.status('training'),
                         {'placement': {'sender': 'b', 'receiver': 'c'},
                          'paths': {'tf': ('bx', 'xc')}})
        self.assertEqual(self.scheduler.placement('training'),
                         {'sender': 'b', 'receiver': 'c'})
        self.assertEqual(switch.active('training', 'tf'), ('bx', 'xc'))
        self.assertEqual(switch.installed('training', 'tf'), {('bx', 'xc')})

    def test_plain_failure_before_a_device_step_keeps_old_state(self):
        self.park()
        self.training()
        self.steady()
        self.assertEqual(self.fabric.release('park'), 2)

        class Flaky(FakeSwitch):
            def install(self, job, flow, path, rate):
                raise RuntimeError('switch is unavailable')

        flaky = Flaky(self.switch_path)
        fabric = Fabric(Scheduler(self.path, FLEET), LINKS, flaky)
        with self.assertRaises(RuntimeError):
            fabric.maintain('old')
        self.assertEqual(fabric.status('training')['paths'], {'tf': ('old',)})
        self.assertEqual(flaky.active('training', 'tf'), ('old',))
        # The pending record survives the failed device call; a working device
        # can now finish the rollback and the next maintenance goes through.
        healthy = Fabric(Scheduler(self.path, FLEET), LINKS, FakeSwitch(self.switch_path))
        self.assertIsNone(healthy.recover())
        self.assertIsNone(healthy.maintain('old'))
        self.assertFalse(self.fabric.status('park'))
        self.assertEqual(fabric.status('training')['paths'], {'tf': ('bx', 'xc')})

    def test_rollback_failure_keeps_pending_then_recovers(self):
        self.park()
        self.training()
        self.steady()
        self.assertEqual(self.fabric.release('park'), 2)
        switch = self.switch

        class FailsMidway(FakeSwitch):
            def install(self, job, flow, path, rate):
                raise RuntimeError('switch rejects the candidate route')

        broken = FailsMidway(self.switch_path)
        fabric = Fabric(Scheduler(self.path, FLEET), LINKS, broken)
        with self.assertRaises(RuntimeError):
            fabric.maintain('old')
        # The forward failure could not be undone on the same broken device, so
        # the pending record stays and every mutating call is refused.
        with self.assertRaises(FabricConflict):
            fabric.reserve('new', (Member('n1', 1, ('b',)), Member('n2', 1, ('c',))),
                           [('nf', 'n1', 'n2', 1)])
        # Recover on a healthy device rolls the half-applied change back.
        healthy = Fabric(Scheduler(self.path, FLEET), LINKS, FakeSwitch(self.switch_path))
        self.assertIsNone(healthy.recover())
        self.assertEqual(healthy.status('training')['paths'], {'tf': ('old',)})
        self.assertEqual(healthy.driver.active('training', 'tf'), ('old',))
        self.assertIsNone(healthy.maintain('old'))
        self.assertEqual(healthy.status('training')['paths'], {'tf': ('bx', 'xc')})

    def test_recover_conflicts_with_another_live_maintenance_process(self):
        holder = self._hold_lock()
        try:
            self.assertEqual(holder.stdout.readline().strip(), 'ready')
            fabric = self._reopen()[1]
            with self.assertRaises(FabricConflict):
                fabric.recover()
            with self.assertRaises(FabricConflict):
                fabric.maintain('old')
        finally:
            holder.kill()
            holder.wait()



if __name__ == '__main__':
    unittest.main()
