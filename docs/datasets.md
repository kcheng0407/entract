# Datasets and how the sampler sees them

No data is stored in this repository. Both benchmarks are public.

## TransXion

Anti-money-laundering benchmark whose laundering transactions are synthesized to look ordinary
on their own and are placed among accounts whose profiles fit. Repository:
https://github.com/chaos-max/TransXion (Git LFS).

```bash
git lfs install
git clone https://github.com/chaos-max/TransXion.git      # inside this repository's root
ls TransXion/data/{person.csv,merchant.csv,tx.csv}
```

`relgt/transxion/transxion_relbench.py` turns the three files into a RelBench database and task
(rel-transxion, [rel-transxion.md](rel-transxion.md)). The split is 60/20/20 by row in time
order: 1,817,502 / 605,834 / 605,834 transactions, 902 positives in test.

## RelBench

The `relbench` package downloads each database on first use into `~/.cache/relbench/`
(rel-avito about 0.9 GB, rel-event about 0.4 GB, rel-f1 a few MB). The official splits and
labels are used unchanged.

| task | seed | parent 1 | parent 2 | profile rows |
|---|---|---|---|---|
| rel-avito / searchstream-click | one impression | user (joined through `SearchInfo`) | ad | the party's earlier impressions |
| rel-f1 / driver-position | a driver at a time | driver | nationality (stand-in) | the driver's results |
| rel-event / user-attendance | a user at a time | user | locale (stand-in) | the user's attendances |

On rel-avito the training split has about 2.2 million rows and the test split about 925
thousand. Checkpoints are selected on a 300,000-row sample of the 1,177,377 official validation
rows, drawn evenly over time (`RELBENCH_MAX_SEEDS_VAL=300000` in `scripts/avito.sh`); the test
split is always used in full.

## The adapter

The sampler in `relgt/utils.py` expects a seed row with two parents and, for the profile
branch, a table of history rows. `relgt/transxion/relbench_shim.py` maps each RelBench task
onto this form; `TASK_SPECS` in that file is the full definition.

- **rel-avito.** The official chain is `SearchStream` → `SearchInfo` → `UserInfo`. `SearchInfo`
  is joined onto the seed row, so the user is a direct parent, and four of its columns
  (`LocationID`, `CategoryID`, `IsUserLoggedOn`, `SearchParams`) become seed features. The second
  parent is the ad (`AdsInfo`). The profile branch reads the earlier impressions of each party.
  `VisitStream`, `PhoneRequestsStream`, `Location` and `Category` are not part of the graph. A
  seed whose user or ad key is missing has no row in the graph and is dropped; the loader stops
  if more than 0.1% of a split is affected.
- **rel-f1 and rel-event.** The seed is an entity at a time, with one real parent, the driver
  or the user. The second parent is a stand-in: one featureless node per nationality or per
  locale, which links the entity to the others that share the value. The history rows are the
  driver's `results` with the year, round and circuit of the race, and the user's
  `event_attendees` with the city, state and country of the event. The other tables are not
  part of the graph (on rel-f1 qualifying, standings, constructors and circuits; on rel-event
  `user_friends` and `event_interest`). With one real parent the profile branch reads 2M = 100
  rows of that parent.
- **Database rule.** The graph is built from the full database, not from the one RelBench cuts
  at the test timestamp. A seed still sees only rows that are not later than its own time,
  which the sampler enforces at every hop.
- **Timestamps on rel-event.** Node times are rounded up to the second before sampling
  ([relbench-pitfalls.md](relbench-pitfalls.md)).

## Loader issues

Three properties of the public loaders silently attach labels or tokens to the wrong rows on
these tasks. [relbench-pitfalls.md](relbench-pitfalls.md) describes them and how the adapter
guards against each.
