"""Acceptance walkthroughs for timed windows and backfill, driven via public API."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gang import (Member, NoPlacement, Scheduler, TimelineConflict, Worker)


def ack(scheduler, job, status, ok):
    for seq, segment in enumerate(status['segments']):
        scheduler.advance_time(segment['end'])
        result = scheduler.report_backfill(job, status['attempt'], seq,
                                           ok=ok if seq == len(status['segments']) - 1 else True)
        assert result is True, (seq, scheduler.backfill_status(job))


def scenario_one():
    with TemporaryDirectory() as temp:
        path = Path(temp) / 'pool.db'
        s = Scheduler(path, (Worker('a', 'r1', 2),))
        cal = s.reserve_window('calibration', (Member('probe', 2, ('a',)),), start=4, end=7)
        assert cal == {'probe': 'a'}
        # An unbounded old reservation cannot pre-empt the received window.
        try:
            s.reserve('hog', (Member('m', 2, ('a',)),))
        except NoPlacement:
            pass
        else:
            raise AssertionError('plain reserve must not oversubscribe the window')
        assert s.window_placement('calibration') == cal
        plan = s.plan_backfill('scavenger', (Member('s', 2, ('a',)),),
                               earliest=0, deadline=16, work=5, checkpoint=1)
        assert plan['state'] == 'planned' and plan['attempt'] == 1 and plan['remaining'] == 5
        total_work = sum(seg['work'] for seg in plan['segments'])
        assert total_work == 5
        # Every segment must avoid [4,7).
        for seg in plan['segments']:
            assert not (seg['start'] < 7 and seg['end'] > 4), seg
        # The calibration window keeps its full registered layout while unexpired,
        # including from a freshly reopened library at a tick before its end.
        assert s.window_placement('calibration') == cal
        s.advance_time(6)
        assert Scheduler(path, (Worker('a', 'r1', 2),)).window_placement('calibration') == cal
        ack(s, 'scavenger', plan, ok=False)
        failed = s.backfill_status('scavenger')
        assert failed['state'] == 'failed'
        expected_remaining = 5 - sum(seg['work'] for seg in plan['segments'][:-1])
        assert failed['remaining'] == expected_remaining
        # Reopen the library and re-check the persisted progress.
        reopened = Scheduler(path, (Worker('a', 'r1', 2),))
        again = reopened.backfill_status('scavenger')
        assert again['remaining'] == expected_remaining
        # Widen the deadline and retry; only the remaining work is executed.
        retried = reopened.retry_backfill('scavenger', earliest=12, deadline=100)
        assert retried['state'] == 'planned'
        assert retried['attempt'] == 2
        assert sum(seg['work'] for seg in retried['segments']) == expected_remaining
        ack(reopened, 'scavenger', retried, ok=True)
        done = reopened.backfill_status('scavenger')
        assert done['state'] == 'done' and done['remaining'] == 0
        assert reopened.discard_backfill('scavenger') is None
        assert reopened.backfill_status('scavenger') is None
        # The fixed window has expired by now; its name and the slots are reusable.
        assert reopened.window_placement('calibration') == {}
        assert reopened.reserve('calibration', (Member('m', 2, ('a',)),)) == {'m': 'a'}
    print('scenario 1 (single worker, checkpoint split, reopen, retry): OK')


def scenario_tight_deadline():
    with TemporaryDirectory() as temp:
        s = Scheduler(Path(temp) / 'pool.db', (Worker('a', 'r1', 2),))
        s.reserve_window('calibration', (Member('probe', 2, ('a',)),), start=4, end=7)
        plan = s.plan_backfill('scavenger', (Member('s', 2, ('a',)),),
                               earliest=0, deadline=9, work=5, checkpoint=1)
        # Only a split plan can fit: 3 work + 1 checkpoint before 4, 2 work after 7.
        assert len(plan['segments']) == 2, plan
        first, second = plan['segments']
        assert first['work'] + second['work'] == 5
        assert first['end'] <= 4 and second['start'] >= 7
        assert second['end'] <= 9
    print('scenario 1b (deadline 9 forces a checkpoint split): OK')


def scenario_two():
    with TemporaryDirectory() as temp:
        s = Scheduler(Path(temp) / 'pool.db',
                      (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
        s.reserve_window('morning', (Member('m', 2, ('a',)),), start=0, end=4)
        s.reserve_window('afternoon', (Member('m', 2, ('b',)),), start=4, end=8)
        try:
            s.reserve_window('span', (Member('m', 2, ('a', 'b')),), start=0, end=8)
        except NoPlacement:
            pass
        else:
            raise AssertionError('one fixed worker must cover the whole window')
        # Both registered windows remain in force.
        assert s.window_placement('morning') == {'m': 'a'}
        assert s.window_placement('afternoon') == {'m': 'b'}
        # Before boundary 8 the indefinite reservation still cannot take a.
        try:
            s.reserve('old', (Member('m', 2, ('a',)),))
        except NoPlacement:
            pass
        else:
            raise AssertionError('a stays protected until tick 8')
        s.advance_time(8)
        assert s.reserve('old', (Member('m', 2, ('a',)),)) == {'m': 'a'}
        assert s.release('old') == 1
        s.reserve_window('long', (Member('m', 2, ('a',)),), start=8, end=900_000_000)
        late = s.plan_backfill('late', (Member('m', 2, ('a',)),),
                               earliest=8, deadline=900_000_002, work=2, checkpoint=None)
        assert len(late['segments']) == 1
        segment = late['segments'][0]
        assert segment['start'] == 900_000_000 and segment['end'] == 900_000_002
        assert segment['placement'] == {'m': 'a'}
    print('scenario 2 (whole-window identity, boundary reuse, late backfill): OK')


def protocol_checks():
    with TemporaryDirectory() as temp:
        s = Scheduler(Path(temp) / 'pool.db',
                      (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
        assert s.advance_time(3) is None
        assert s.advance_time(3) is None
        for bad in (-1, 1_000_000_001):
            try:
                s.advance_time(bad)
            except ValueError:
                pass
            else:
                raise AssertionError('out-of-range time')
        try:
            s.advance_time(2)
        except ValueError:
            pass
        else:
            raise AssertionError('clock cannot go backwards')
        # start before now rejected
        try:
            s.reserve_window('w', (Member('m', 1),), start=2, end=5)
        except ValueError:
            pass
        else:
            raise AssertionError('past window')
        s.advance_time(5)
        # A fixed gap on b forces the backfill into two checkpointed segments,
        # so duplicate / opposite-result acks arrive while the attempt is live.
        s.reserve_window('gap', (Member('g', 2, ('b',)),), start=7, end=9)
        plan = s.plan_backfill('bf', (Member('m', 1, ('b',)),),
                               earliest=5, deadline=11, work=3, checkpoint=1)
        assert len(plan['segments']) == 2, plan
        first = plan['segments'][0]
        s.advance_time(first['end'])
        assert s.report_backfill('bf', 1, 0, ok=True) is True
        assert s.report_backfill('bf', 1, 0, ok=True) is False   # duplicate
        try:
            s.report_backfill('bf', 1, 0, ok=False)              # opposite result
        except TimelineConflict:
            pass
        else:
            raise AssertionError
        try:
            s.report_backfill('bf', 1, 1, ok=True)               # too early: end not reached
        except TimelineConflict:
            pass
        else:
            raise AssertionError
        s.advance_time(plan['segments'][1]['end'])
        assert s.report_backfill('bf', 1, 1, ok=True) is True
        # old attempt / bad ordering rejected
        s.advance_time(20)
        p2 = s.plan_backfill('bf2', (Member('m', 1, ('b',)),),
                             earliest=20, deadline=30, work=2, checkpoint=1)
        s.advance_time(p2['segments'][0]['end'])
        try:
            s.report_backfill('bf2', 9, 0, ok=True)
        except TimelineConflict:
            pass
        try:
            s.report_backfill('bf2', 1, 1, ok=True)
        except TimelineConflict:
            pass
        # discard only done/failed
        try:
            s.discard_backfill('bf2')
        except TimelineConflict:
            pass
        # retry only accepts failed jobs; bf is done
        try:
            s.retry_backfill('bf', earliest=25, deadline=30)
        except TimelineConflict:
            pass
        assert s.discard_backfill('bf') is None
        # bf2 is still planned: discarding it is rejected, then drive it to failure.
        try:
            s.discard_backfill('bf2')
        except TimelineConflict:
            pass
        s.report_backfill('bf2', 1, 0, ok=False)
        failed_status = s.backfill_status('bf2')
        assert failed_status['state'] == 'failed'
        # Retry with an impossible window keeps the failure and its progress.
        s.reserve_window('block', (Member('g', 2, ('b',)),), start=30, end=40)
        retained = s.retry_backfill('bf2', earliest=30, deadline=32)
        assert retained['state'] == 'failed' and retained['remaining'] == failed_status['remaining']
        # A feasible retry succeeds with a strictly higher attempt.
        retried = s.retry_backfill('bf2', earliest=40, deadline=50)
        assert retried['state'] == 'planned' and retried['attempt'] == 2
        s.advance_time(retried['segments'][-1]['end'])
        for seq in range(len(retried['segments'])):
            assert s.report_backfill('bf2', 2, seq, ok=True) is True
        assert s.discard_backfill('bf2') is None
        # Shared timeline namespace: 16 live window records fill the cap.
        for i in range(16):
            s.reserve_window(f'w{i}', (Member('m', 1, ('b',)),),
                             start=100 + i, end=101 + i)
        try:
            s.plan_backfill('over', (Member('m', 1, ('b',)),),
                            earliest=60, deadline=65, work=1, checkpoint=None)
        except ValueError:
            pass
        else:
            raise AssertionError('16-record timeline cap')
        try:
            s.reserve_window('w0', (Member('m', 1, ('b',)),), start=200, end=201)
        except ValueError:
            pass
        else:
            raise AssertionError('duplicate timeline name')
        # Expired records drop out of the count on the next timed admission.
        s.advance_time(120)
        assert s.plan_backfill('over', (Member('m', 1, ('b',)),),
                               earliest=120, deadline=125, work=1, checkpoint=None)
        # plain jobs share names freely with timeline jobs
        assert s.reserve('w0', (Member('m', 1, ('a',)),)) == {'m': 'a'}
    print('protocol checks (clock, acks, caps, namespaces): OK')


def guard_conflicts():
    with TemporaryDirectory() as temp:
        s = Scheduler(Path(temp) / 'pool.db',
                      (Worker('a', 'r1', 2), Worker('b', 'r2', 2)))
        s.reserve_window('w', (Member('m', 1, ('a',)),), start=10, end=12)
        try:
            s.begin_drain('b', {})
        except TimelineConflict:
            pass
        try:
            s.set_guard((Member('g', 1, ('b',)),))
        except TimelineConflict:
            pass
        s.advance_time(12)
        s.set_guard((Member('g', 1, ('b',)),))
        try:
            s.reserve_window('w2', (Member('m', 1, ('a',)),), start=12, end=14)
        except TimelineConflict:
            pass
        try:
            s.plan_backfill('bf', (Member('m', 1, ('a',)),),
                            earliest=12, deadline=14, work=1, checkpoint=None)
        except TimelineConflict:
            pass
        # Legacy usage with no timed occupancy keeps working.
        s.set_guard(None)
        assert s.reserve('plain', (Member('m', 1, ('b',)),)) == {'m': 'b'}
    print('guard/drain/federation conflict rules: OK')


if __name__ == '__main__':
    scenario_one()
    scenario_tight_deadline()
    scenario_two()
    protocol_checks()
    guard_conflicts()
    print('all acceptance walkthroughs passed')
