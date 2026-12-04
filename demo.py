from pathlib import Path
from tempfile import TemporaryDirectory

from gang import Member, NoPlacement, Scheduler, Worker


WORKERS = (Worker('cpu-a', 'rack-a', 2), Worker('cpu-b', 'rack-b', 2))
MEMBERS = (Member('compute', 2, ('cpu-a',)), Member('coordinator', 1))
EXPECTED = {'compute': 'cpu-a', 'coordinator': 'cpu-b'}


def exercise(path):
    scheduler = Scheduler(path, WORKERS)
    original = scheduler.reserve('training', MEMBERS, spread=True)
    try:
        scheduler.reserve('incoming', MEMBERS, spread=True)
    except NoPlacement:
        assert scheduler.placement('incoming') == {}
    else:
        raise AssertionError('second gang was oversubscribed')
    scheduler = Scheduler(path, WORKERS)
    assert scheduler.placement('training') == original
    assert scheduler.release('training') == 2
    return original, scheduler.reserve('incoming', MEMBERS, spread=True)


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        assert exercise(Path(temp) / 'fleet.db') == (EXPECTED, EXPECTED)
        print('layout=cpu-a,cpu-b second_gang=rejected partial_slots=0 released_then_admitted=true')
