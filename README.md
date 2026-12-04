# Atomic gang placement

`Scheduler.reserve(job, members, spread=...)` places every member of a multi-worker workload against current capacity. Each member declares a slot count and can restrict its eligible workers. Rack spread uses at most one member per rack. The solver retries earlier choices if a later member cannot fit. The selected assignments and reserved capacity become visible in a single SQLite transaction. Failed searches and reservation writes leave no partial placement. `release(job)` frees the whole layout.

The fixed worker catalog supports up to 16 workers and 12 members per request. Search takes up to 50,000 candidate visits and reports exhaustion separately in its error message. A reservation is an allocation decision for the caller to use. The scheduler does not launch or monitor jobs. Coordinate job IDs with the caller and release capacity after termination.

## Run locally

Python 3.9+ and its standard-library SQLite module. The demo uses synthetic workers and a temporary reservation database.

```sh
python3 -m venv .venv
.venv/bin/python -m pip check
.venv/bin/python -B -m unittest -v
.venv/bin/python -B demo.py
```

Expected demonstration output

```text
layout=cpu-a,cpu-b second_gang=rejected partial_slots=0 released_then_admitted=true
```
