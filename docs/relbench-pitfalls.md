# Loader pitfalls on the RelBench tasks

Three properties of the public code silently attach labels or tokens to the wrong rows on the
tasks used here. None of them raises an error. This page describes each one and what the code
in this repository does about it.

1. [Row keys of the RelBench v2 autocomplete tables](#1-row-keys-of-the-relbench-v2-autocomplete-tables) (rel-avito)
2. [Tokens stored per entity instead of per seed row](#2-tokens-stored-per-entity-instead-of-per-seed-row) (rel-f1, rel-event)
3. [Sub-second timestamps](#3-sub-second-timestamps) (rel-event)

## 1. Row keys of the RelBench v2 autocomplete tables

The seed of `rel-avito / searchstream-click` is a row of `SearchStream`, and the task tables
name that row by a key (`primary_key`). Three things go wrong if a loader takes the key at face
value. The numbers are measured with relbench 2.1.2.

**The splits use two different key bases.** Train and validation keys are positions in the
table truncated at the test timestamp; test keys are row labels of the full table.

| split | rows | key read as a row label of the full table | key read as a position in the truncated table |
|---|---|---|---|
| train | 2,212,750 | 0% of rows have the timestamp of their task row | 100% |
| validation | 1,177,380 | 0% | 100% |
| test | 924,990 | 100% | 0% |

A loader that joins all three splits against one table gives the training rows, or the test
rows, the features of unrelated rows.

**The default database has no test rows.** `Dataset.get_db()` defaults to
`upto_test_timestamp=True` and drops every row at or after the test timestamp. The test seeds
are such rows, so none of the 924,990 test keys exists in the default database. The graph has
to be built from `get_db(upto_test_timestamp=False)`, with leakage controlled by the sampler,
which admits only rows that are not later than the seed.

**Sorting on tied timestamps reorders rows.** When a database is built, RelBench sorts every
table with a time column by that column and renumbers its primary key
(`Database.reindex_pkeys_and_fkeys`). The sort is not a stable one, and 99.6% of the 9,254,702
`SearchStream` rows share their timestamp with another row (1,343,285 distinct timestamps). A
mapping from original rows to graph nodes that is built before this step does not survive it.

What `relgt/transxion/relbench_shim.py` does:

- It builds the graph from the full database.
- It determines the key basis of each split from the data: the basis under which the seed
  times of the task table equal those of the seed table is used, and the loader raises if
  neither basis matches on at least 99% of the sampled rows (`RelBenchShimTask._resolve_basis`).
- It carries the original row id through the database build in a helper column and reads the
  mapping from original rows to graph nodes after `get_db` returns (`pk_to_dense`). Its own
  sorts are stable and break ties by row id.
- It raises if more than 0.1% of the seeds of a split have no row in the graph.
- It takes the dataset object from the task (`task.dataset`), whose `get_db` removes the
  target column from the seed table, and it does not turn the seed table's primary key into a
  feature.

## 2. Tokens stored per entity instead of per seed row

In an entity task the same entity is a seed at many timestamps: the 7,453 training rows of
`rel-f1 / driver-position` belong to 771 drivers. The released RelGT code (commit `19e423c`)
samples the context of every seed row, but returns the samples in a dictionary keyed by node
type and node id, and `RelGTTokens` fills the token cache by looking up each row's node id. All
rows of one driver within a chunk therefore receive the tokens of a single one of its seeds,
with relative times computed against that seed's time. The papers report that on rel-f1 this
gives 79% of the training rows the tokens of another seed, some of them later than the row's
own time.

In this repository every (entity, time) label is its own seed row. `local_nodes_hetero` in
`relgt/utils.py` returns the samples as a list in seed order, the cache is written row by row,
and each cache file records the number of seed rows it was written for and is refused if that
number does not match.

## 3. Sub-second timestamps

The seed times of `rel-event / user-attendance` fall on midnight, while the time columns of the
database carry fractions of a second (94% of the `event_attendees` rows, 80% of the `events`
rows). RelBench's graph builder stores node times as whole seconds, rounded down, so a row
stamped a fraction of a second after a seed time is stored at the seed time and passes the
sampler's time filter, although it lies inside the label window of that seed.
`ceil_graph_times_to_seconds` in `relgt/utils.py` rounds node times up to the next second before
sampling, which places such a row after the seed. `relgt/transxion/main_transxion_ddp.py`
applies it to every RelBench task and prints how many rows of each table moved.
