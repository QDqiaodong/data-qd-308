"""Minimal end-to-end demonstration of worker draining.

Shows drain registration, action re-delivery, acknowledgement de-duplication and a
new job being rejected because it would block the drain. Run with ``python3 -B drain_demo.py``.
"""
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import DrainBlocked, Member, Scheduler, Worker


def exercise(path):
    workers = (Worker('a', 'r1', 2), Worker('b', 'r2', 2), Worker('c', 'r3', 2))
    scheduler = Scheduler(path, workers)
    scheduler.reserve('training',
                      (Member('compute', 2, ('a', 'b')), Member('coordinator', 1, ('c',))))

    # Register the drain of worker a; compute must move to b, coordinator stays on c.
    assert scheduler.begin_drain('a', {'training': {
        'members': (Member('compute', 2, ('a', 'b')), Member('coordinator', 1, ('c',))),
        'spread': False, 'min_running': 1}}) is None

    # A single-slot job that only fits b would consume the only space big enough for
    # compute(2): the scheduler rejects it instead of stranding the drain.
    try:
        scheduler.reserve('blocker', (Member('m', 1, ('b',)),))
    except DrainBlocked:
        assert scheduler.placement('blocker') == {}
    else:
        raise AssertionError('blocking reservation should have been rejected')

    # A job that can also land on c is admitted there, keeping the drain completable.
    assert scheduler.reserve('filler', (Member('m', 1, ('b', 'c')),)) == {'m': 'c'}

    executed = []
    while True:
        action = scheduler.next_action('a')
        if action is None:
            break
        # Another process (or a repeated poll) observes the identical pending action.
        assert Scheduler(path, workers).next_action('a') == action
        assert scheduler.ack_action('a', action['id'], ok=True) is True
        # Re-sending the latest confirmed action with the same result is a duplicate.
        assert scheduler.ack_action('a', action['id'], ok=True) is False
        executed.append((action['kind'], action['member'], action['worker']))

    assert scheduler.drain_status('a') == {'state': 'drained', 'pending': None, 'holds': []}
    final = scheduler.placement('training')
    assert final == {'compute': 'b', 'coordinator': 'c'}
    return executed, final


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        actions, final = exercise(Path(temp) / 'fleet.db')
    print('actions=' + ','.join(f'{kind}:{member}->{worker}' for kind, member, worker in actions))
    print('blocker=rejected partial_reservation=0 final=' +
          ','.join(f'{member}@{worker}' for member, worker in sorted(final.items())))
