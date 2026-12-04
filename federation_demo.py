"""Minimal end-to-end demonstration of guard specs and cross-pool reservations.

Two independent pools (``east`` and ``west``) are coordinated by one SQLite
file.  A burst job spans both pools.  ``east`` also keeps an emergency layout
in reserve, so a later burst that would eat that layout is rejected until its
member is widened.  The demonstration then simulates a crash between the two
pool staging steps and shows ``Federation.recover()`` cleaning it up.

Run with ``python3 -B federation_demo.py``.
"""
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from gang import (FederatedMember, Federation, GuardBlocked, Member, Scheduler,
                  Worker)

EAST_WORKERS = (Worker('e1', 'r1', 2), Worker('e2', 'r2', 2))
WEST_WORKERS = (Worker('w1', 'r1', 2),)
GUARD = (Member('signal', 2, ('e1', 'e2')), Member('router', 1, ('e2',)))
NARROW = (FederatedMember('compute', 1, (('east', 'e1'),)),
          FederatedMember('feed', 1, (('west', 'w1'),)))
WIDE = (FederatedMember('compute', 1, (('east', 'e1'), ('east', 'e2'))),
        FederatedMember('feed', 1, (('west', 'w1'),)))


def exercise(path):
    temp = Path(path).parent
    east = Scheduler(Path(path).with_name('east.db'), EAST_WORKERS)
    west = Scheduler(Path(path).with_name('west.db'), WEST_WORKERS)
    fed = Federation(path, {'east': east, 'west': west})

    # 1. Before a guard exists the narrow burst fits.
    first = fed.reserve('burst', NARROW, spread=True)
    fed.release('burst')

    # 2. The emergency layout must survive: the same burst now breaks it in east.
    east.set_guard(GUARD, spread=True)
    try:
        fed.reserve('burst', NARROW, spread=True)
    except GuardBlocked:
        blocked = True
    else:
        blocked = False

    # 3. Widening compute to e2 leaves the guard room; admission succeeds.
    wide = fed.reserve('burst', WIDE, spread=True)

    # 4. The emergency job still starts as a whole.
    claim = east.claim_guard('emergency')

    # 5. Simulate a crash in a child process just after east staged its slot.
    script = temp / 'crash.py'
    script.write_text(
        "import os, sys\n"
        f"sys.path.insert(0, {str(Path(__file__).resolve().parent)!r})\n"
        "from pathlib import Path\n"
        "from gang import FederatedMember, Federation, Scheduler, Worker\n"
        "t = sys.argv[1]\n"
        "east = Scheduler(Path(t) / 'east.db', "
        "(Worker('e1','r1',2), Worker('e2','r2',2)))\n"
        "west = Scheduler(Path(t) / 'west.db', (Worker('w1','r1',2),))\n"
        "fed = Federation(Path(t) / 'coord.db', {'east': east, 'west': west})\n"
        "fed.release('burst')\n"
        "members = (FederatedMember('compute',1,(('east','e1'),('east','e2'))),"
        " FederatedMember('feed',1,(('west','w1'),)))\n"
        "def die():\n"
        "    os._exit(17)\n"
        "fed.reserve('burst', members, spread=True, checkpoint=die)\n")
    subprocess.run([sys.executable, '-B', str(script), str(temp)], check=False)

    # 6. Reopen: no half burst is visible, recovery frees the staged slot.
    east = Scheduler(Path(path).with_name('east.db'), EAST_WORKERS)
    west = Scheduler(Path(path).with_name('west.db'), WEST_WORKERS)
    fed = Federation(path, {'east': east, 'west': west})
    half = fed.placement('burst')
    fed.recover()
    recovered = fed.reserve('burst', WIDE, spread=True)
    fed.release('burst')
    return {'first': first, 'blocked': blocked, 'wide': wide, 'claim': claim,
            'half': half, 'recovered': recovered}


if __name__ == '__main__':
    with TemporaryDirectory() as temp:
        out = exercise(Path(temp) / 'coord.db')
    print('first=' + ','.join(f'{m}@{p}/{w}' for m, (p, w) in sorted(out['first'].items())))
    print('guard_changed_layout=' + str(out['blocked']))
    print('wide=' + ','.join(f'{m}@{p}/{w}' for m, (p, w) in sorted(out['wide'].items())))
    print('claim=' + ','.join(f'{m}@{w}' for m, w in sorted(out['claim'].items())))
    print('half_burst_visible=' + str(out['half']))
    print('recovered=' + ','.join(f'{m}@{p}/{w}' for m, (p, w) in sorted(out['recovered'].items())))
