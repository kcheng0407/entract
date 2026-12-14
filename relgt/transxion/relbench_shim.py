"""RelBench tasks in the form the sampler in relgt/utils.py reads: a seed with two parents.

The sampler expects three tables,

  transaction   one row per seed, with a timestamp and the two foreign keys
                ``from_profile_id`` and ``to_merchant_id``
  profile       the first parent of the seed
  merchant      the second parent of the seed

and optionally ``profile_history``, the first parent's own event rows, which the profile
branch reads. This module builds these tables from a RelBench dataset and maps the official
task tables (splits and labels unchanged) onto the seed rows. ``TASK_SPECS`` holds the three
RelBench tasks used in the papers:

  rel-avito / searchstream-click   binary      seed: an ad impression    parents: user, ad
  rel-f1    / driver-position      regression  seed: (driver, time)      parents: driver, nationality
  rel-event / user-attendance      regression  seed: (user, time)        parents: user, locale

Three properties of the public loaders matter for these tasks (docs/relbench-pitfalls.md):

  * In the RelBench v2 autocomplete task tables (rel-avito), train and val keys index the
    database truncated at the test timestamp, while test keys index the full database. The
    graph is built from the full database and the basis of each split is detected from the
    data (RelBenchShimTask._resolve_basis).
  * An entity task (rel-f1, rel-event) has many seeds per entity, one per timestamp. Each
    (entity, timestamp) label is its own seed row here, so tokens are computed and stored
    per seed row, never per entity node.
  * rel-event has sub-second timestamps while seed times are whole seconds. Node times are
    rounded up to the second before sampling (ceil_graph_times_to_seconds in relgt/utils.py).

Usage:
    from relbench_shim import RelBenchShimDataset, RelBenchShimTask
    dataset = RelBenchShimDataset("rel-avito", "searchstream-click")
    task = RelBenchShimTask(dataset)
"""

from __future__ import annotations

import os

from typing import Optional

import numpy as np
import pandas as pd
from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relbench.metrics import (
    accuracy,
    auprc,
    average_precision,
    f1,
    mae,
    r2,
    rmse,
    roc_auc,
)
from relbench.tasks import get_task

# Helper column that carries the original seed row id through RelBench's post-processing.
ORIG_ROW_COL = "__orig_row_id"

# How each task is mapped onto transaction / profile / merchant (/ profile_history).
#
# seed_table       RelBench table the seed refers to: the event table of an autocomplete
#                  task, the entity table of an entity task
# entity_task      True when a seed is an (entity, timestamp) row of the official task table
#                  rather than a row of an event table
# target, time_col label column and seed time column
# profile_side     first parent: its table and the column that identifies it on the seed row
# merchant_side    second parent, same fields. With table=None the parent is a stand-in:
#                  one featureless node per value of an attribute of the entity (`derive`)
# via              intermediate table through which the first parent is reached when it is
#                  not a direct foreign key of the seed; it is joined onto the seed row
# denormalize      columns of the intermediate table kept as features of the seed row
# profile_history  the first parent's own event rows for the profile branch: table, key and
#                  time column, a one-to-one `join` of columns from another table, and the
#                  columns to drop
TASK_SPECS = {
    # One impression of an ad in a search. The official chain is SearchStream -> SearchInfo
    # -> UserInfo; SearchInfo is joined onto the seed row so that the user is a direct parent.
    ("rel-avito", "searchstream-click"): dict(
        seed_table="SearchStream",
        target="IsClick",
        time_col="SearchDate",
        task_type=TaskType.BINARY_CLASSIFICATION,
        profile_side=dict(table="UserInfo", key="UserID"),
        merchant_side=dict(table="AdsInfo", key="AdID"),
        via=dict(table="SearchInfo", seed_fkey="SearchID", entity_fkey="UserID"),
        denormalize=["LocationID", "CategoryID", "IsUserLoggedOn", "SearchParams"],
    ),
    # A driver's average finishing position over the next 60 days. History: the driver's
    # results rows with the race's year, round and circuit. Stand-in parent: nationality.
    ("rel-f1", "driver-position"): dict(
        entity_task=True,
        seed_table="drivers",
        target="position",
        time_col="date",
        task_type=TaskType.REGRESSION,
        profile_side=dict(table="drivers", key="driverId"),
        merchant_side=dict(table=None, key="nationality", derive=dict(table="drivers", on="driverId")),
        via=None,
        denormalize=[],
        profile_history=dict(
            table="results", key="driverId", time_col="date",
            join=dict(table="races", on="raceId", cols=["year", "round", "circuitId"]),
            drop_cols=["raceId"],
        ),
    ),
    # The number of events a user attends in the next 7 days. History: the user's
    # event_attendees rows with the event's city, state and country. Stand-in parent: locale.
    ("rel-event", "user-attendance"): dict(
        entity_task=True,
        seed_table="users",
        target="target",
        time_col="timestamp",
        task_type=TaskType.REGRESSION,
        profile_side=dict(table="users", key="user_id"),
        merchant_side=dict(table=None, key="locale", derive=dict(table="users", on="user_id")),
        via=None,
        denormalize=[],
        profile_history=dict(
            table="event_attendees", key="user_id", time_col="start_time",
            # event_attendees.event references events.event_id (different column names).
            join=dict(table="events", on="event", right_on="event_id",
                      cols=["city", "state", "country"]),
            drop_cols=["Unnamed: 0", "event"],
        ),
    ),
}


def _cap_rows(df: pd.DataFrame, split: str) -> pd.DataFrame:
    """Optional subsample of a split's seeds, evenly spaced over its time-ordered rows.

    RELBENCH_MAX_SEEDS_TRAIN / RELBENCH_MAX_SEEDS_VAL give the number of rows to keep; unset,
    empty or 0 keeps every row. The test split is always kept in full, except for smoke
    tests that set RELBENCH_UNSAFE_CAP_TEST=1 together with RELBENCH_MAX_SEEDS_TEST.
    """
    cap = os.environ.get(f"RELBENCH_MAX_SEEDS_{split.upper()}")
    allow_test_cap = os.environ.get("RELBENCH_UNSAFE_CAP_TEST") == "1"
    cap_n = int(cap) if (cap and cap.strip().isdigit()) else 0
    if cap_n > 0 and (split != "test" or allow_test_cap) and len(df) > cap_n:
        idx = np.linspace(0, len(df) - 1, cap_n, dtype=np.int64)
        df = df.iloc[idx].reset_index(drop=True)
    return df


class RelBenchShimDataset(Dataset):
    """A RelBench dataset rebuilt as transaction / profile / merchant (/ profile_history)."""

    # Order in which the splits of an entity task are concatenated into the seed table.
    ENTITY_SPLITS = ("train", "val", "test")

    def __init__(
        self,
        dataset_name: str,
        task_name: str,
        cache_dir: Optional[str] = None,
        max_transactions: Optional[int] = None,
    ) -> None:
        super().__init__(cache_dir=cache_dir)
        key = (dataset_name, task_name)
        if key not in TASK_SPECS:
            raise ValueError(f"No adapter is defined for {key}; available: {list(TASK_SPECS)}")
        self.dataset_name = dataset_name
        self.task_name = task_name
        self.spec = TASK_SPECS[key]
        if max_transactions is not None:
            # Every seed of the official task tables must exist in the graph, so the seed
            # table cannot be subsampled.
            raise ValueError(
                "max_transactions is not supported for RelBench tasks; subsample seeds with "
                "RELBENCH_MAX_SEEDS_TRAIN / RELBENCH_MAX_SEEDS_VAL instead."
            )
        self.max_transactions = max_transactions
        self.target_col = self.spec["target"]
        self.entity_table = "transaction"
        # The splits come from the official task tables, so the database is never truncated.
        self.val_timestamp = pd.Timestamp("1970-01-01")
        self.test_timestamp = pd.Timestamp.max.floor("s")
        self._pk_to_dense: dict[int, int] | None = None
        self._db_cache: dict[bool, "Database | None"] = {}
        self._trunc_labels: "np.ndarray | None" = None
        self._pk_basis: dict[str, str] = {}
        self._native_task = None

    @property
    def native_task(self):
        """The official RelBench task. All source data is read through this one object.

        Constructing a RelBench task configures its dataset (target column, columns removed
        because they leak the target) and clears the dataset's database cache. A dataset
        obtained separately through get_dataset() does not carry that configuration, and its
        database can still contain the target column.
        """
        if self._native_task is None:
            self._native_task = get_task(
                self.dataset_name, self.task_name, download=True
            )
        return self._native_task

    @property
    def src_dataset(self) -> Dataset:
        """The official dataset, as configured by the task."""
        return self.native_task.dataset

    def get_db(self, upto_test_timestamp: bool = True) -> Database:
        """The database after RelBench's post-processing, with the seed-row mapping recovered.

        RelBench re-sorts every temporal table by its time column and renumbers the primary
        keys. That sort is not stable, and rel-avito's timestamps have one-second resolution
        with many ties, so a mapping taken before it would point at other rows of the same
        second. make_db therefore carries the original row id through post-processing in a
        helper column; it is read back here into ``pk_to_dense`` and then dropped, so that it
        is never used as a feature.
        """
        key = bool(upto_test_timestamp)
        if self._db_cache.get(key) is not None:
            return self._db_cache[key]

        db = super().get_db(upto_test_timestamp=upto_test_timestamp)

        # Fix the table order. The order of the node types defines the type codes stored in
        # the token cache and enters the cache fingerprint, and a database built in memory
        # and one loaded from disk list their tables in different orders.
        canonical = ["transaction", "merchant", "profile"]
        if "profile_history" in db.table_dict:
            canonical = canonical + ["profile_history"]
        if set(canonical) == set(db.table_dict):
            db.table_dict = {k: db.table_dict[k] for k in canonical}

        tx = db.table_dict["transaction"].df
        if ORIG_ROW_COL in tx.columns:
            self._pk_to_dense = dict(
                zip(
                    tx[ORIG_ROW_COL].to_numpy().tolist(),
                    tx["tx_id"].to_numpy().tolist(),
                )
            )
            db.table_dict["transaction"].df = tx.drop(columns=[ORIG_ROW_COL])
        self._db_cache[key] = db
        return db

    @property
    def trunc_labels(self) -> "np.ndarray":
        """Row label in the full seed table of each row of the truncated seed table.

        Used to translate task-table keys that index the database truncated at the test
        timestamp (see RelBenchShimTask._resolve_basis). Computed on demand rather than in
        make_db, which is skipped when the database is loaded from the disk cache.
        """
        if self._trunc_labels is None:
            self._trunc_labels = (
                self.src_dataset
                .get_db(upto_test_timestamp=True)
                .table_dict[self.spec["seed_table"]]
                .df.index.to_numpy()
            )
        return self._trunc_labels

    @property
    def pk_to_dense(self) -> dict[int, int]:
        """Original seed row id -> primary key in the built database (built on first use)."""
        if self._pk_to_dense is None:
            self.get_db(upto_test_timestamp=False)
        return self._pk_to_dense

    def _entity_seed_frame(self) -> pd.DataFrame:
        """Seed table of an entity task: the official train, val and test task tables in that
        order, one row per (entity, timestamp) label. tx_id is the row number."""
        spec = self.spec
        nat = self.native_task
        parts = []
        for split in self.ENTITY_SPLITS:
            t = nat.get_table(split, mask_input_cols=False).df
            parts.append(t[[nat.entity_col, nat.time_col, spec["target"]]].copy())
        seed = pd.concat(parts, ignore_index=True)
        seed = seed.rename(columns={nat.entity_col: spec["profile_side"]["key"]})
        if nat.time_col != spec["time_col"]:
            seed = seed.rename(columns={nat.time_col: spec["time_col"]})
        seed.insert(0, "tx_id", np.arange(len(seed), dtype=np.int64))
        return seed

    def make_db(self) -> Database:
        spec = self.spec
        # The full database, not the one truncated at the test timestamp: the truncated one
        # has no test-period rows, so the test seeds would refer to rows that do not exist.
        # Nothing leaks, because the sampler only admits rows that are not later than the seed.
        src_db = self.src_dataset.get_db(upto_test_timestamp=False)

        if spec.get("entity_task"):
            # The row order defines tx_id and must match RelBenchShimTask._entity_get_table,
            # so rows are neither reordered nor dropped here.
            seed = self._entity_seed_frame()
        else:
            # The seed key is the row label of the source table, the key RelBench's task
            # tables refer to.
            seed = src_db.table_dict[spec["seed_table"]].df.copy()
            seed = seed.reset_index(drop=False).rename(columns={"index": "tx_id"})

        # The official task has already moved the target column out of the source table (into
        # removed_cols). Put it back on the seed row: this dataset's own get_db removes it
        # again through RelBench's mechanism, which fails if the column is missing instead of
        # silently keeping the label as a feature.
        if spec["target"] not in seed.columns and not spec.get("entity_task"):
            removed = getattr(
                src_db.table_dict[spec["seed_table"]], "removed_cols", None
            )
            if removed is None or spec["target"] not in removed.columns:
                raise RuntimeError(
                    f"{spec['seed_table']} has no column {spec['target']} and it is not in "
                    f"removed_cols either; the official task definition may have changed."
                )
            ekey = self.native_task.entity_col
            seed = seed.merge(
                removed[[ekey, spec["target"]]].rename(columns={ekey: "tx_id"}),
                on="tx_id", how="left",
            )
            n_missing = int(seed[spec["target"]].isna().sum())
            if n_missing == len(seed):
                raise RuntimeError(
                    f"{spec['target']} is empty on every row after re-attaching it: the seed "
                    f"key and removed_cols do not use the same row labels."
                )
            if n_missing:
                # Labels can be defined on part of the seed table only (on rel-avito only
                # context ads carry IsClick). Training labels always come from the task
                # tables; the column re-attached here only exists so that RelBench can
                # remove it.
                print(f"[shim] {spec['target']} is undefined on {n_missing:,} of {len(seed):,} rows of "
                      f"{spec['seed_table']} (expected for rel-avito)", flush=True)

        prof_key = spec["profile_side"]["key"]
        merch_key = spec["merchant_side"]["key"]

        # Stand-in second parent of an entity task: its key is an attribute column of the
        # entity table, joined onto the seed row and then treated like a foreign key.
        derive = spec["merchant_side"].get("derive")
        if derive is not None and merch_key not in seed.columns:
            src_ent = src_db.table_dict[derive["table"]].df[[derive["on"], merch_key]]
            assert src_ent[derive["on"]].is_unique, f"{derive['table']}.{derive['on']} is not unique"
            n_before = len(seed)
            seed = seed.merge(src_ent, on=derive["on"], how="left")
            assert len(seed) == n_before
        # String-valued keys (nationality, locale) are coded as integers; the codes only group
        # seeds that share a value.
        if seed[merch_key].dtype == object or str(seed[merch_key].dtype).startswith("str"):
            seed[merch_key] = pd.Categorical(seed[merch_key]).codes.astype(np.int64)

        # Join the intermediate table onto the seed row: its entity key gives the first
        # parent and the listed columns become features of the seed.
        via = spec["via"]
        if via is not None:
            mid = src_db.table_dict[via["table"]].df
            keep = [via["entity_fkey"]] + [
                c for c in spec["denormalize"] if c in mid.columns
            ]
            mid_small = mid[keep].reset_index(drop=False).rename(
                columns={"index": via["seed_fkey"]}
            )
            seed = seed.merge(mid_small, on=via["seed_fkey"], how="left")

        seed["from_profile_id"] = pd.to_numeric(seed[prof_key], errors="coerce")
        seed["to_merchant_id"] = pd.to_numeric(seed[merch_key], errors="coerce")
        seed = seed.dropna(subset=["from_profile_id", "to_merchant_id"])
        seed["from_profile_id"] = seed["from_profile_id"].astype(np.int64)
        seed["to_merchant_id"] = seed["to_merchant_id"].astype(np.int64)

        # Seed times in datetime64[ns], the unit of the node times.
        seed["timestamp"] = pd.to_datetime(
            seed[spec["time_col"]], errors="coerce"
        ).astype("datetime64[ns]")
        seed = seed.dropna(subset=["timestamp"])
        # A total, stable order (timestamp, tx_id). With tied timestamps an unstable sort
        # can order the rows differently in two calls, and the seed mapping would then no
        # longer match the rows of the graph.
        seed = seed.sort_values(["timestamp", "tx_id"], kind="stable").reset_index(
            drop=True
        )

        # Keys, the seed time and the source table's own primary key are identifiers, not
        # features.
        drop = {
            prof_key, merch_key, spec["time_col"],
            *( [via["seed_fkey"]] if via else [] ),
        }
        src_seed_pkey = src_db.table_dict[spec["seed_table"]].pkey_col
        if src_seed_pkey:
            drop.add(src_seed_pkey)
        feat_cols = [
            c for c in seed.columns
            if c not in drop
            and c not in {"tx_id", "from_profile_id", "to_merchant_id", "timestamp"}
        ]
        # The target column stays in for now; Dataset.get_db removes it (see above).
        tx = seed[["tx_id", "timestamp", "from_profile_id", "to_merchant_id"] + feat_cols]

        # Parent tables keep the native key values as primary keys, because the foreign keys
        # on the seed rows hold those values; RelBench renumbers both sides consistently
        # afterwards.
        def _load_side(side: dict, out_pkey: str) -> pd.DataFrame:
            if side.get("table") is None:
                # Stand-in parent: one featureless node per distinct value on the seed rows.
                vals = pd.to_numeric(seed[side["key"]], errors="coerce").dropna().astype(np.int64)
                return pd.DataFrame({out_pkey: np.sort(vals.unique())})
            df = src_db.table_dict[side["table"]].df.copy()
            df = df.rename(columns={side["key"]: out_pkey})
            df[out_pkey] = pd.to_numeric(df[out_pkey], errors="coerce").astype(np.int64)
            return df

        profile = _load_side(spec["profile_side"], "profile_account_id")
        merchant = _load_side(spec["merchant_side"], "merchant_account_id")

        # Keep only the parents that some seed refers to.
        profile = profile[
            profile["profile_account_id"].isin(set(seed["from_profile_id"]))
        ].reset_index(drop=True)
        merchant = merchant[
            merchant["merchant_account_id"].isin(set(seed["to_merchant_id"]))
        ].reset_index(drop=True)

        # History rows for the profile branch: every row of the history table that belongs
        # to a first parent of some seed. The key keeps its native values, like the parent's
        # primary key above.
        profile_history_table = None
        hist_spec = spec.get("profile_history")
        if hist_spec is not None:
            hist_df = src_db.table_dict[hist_spec["table"]].df.copy()
            hist_key = hist_spec["key"]
            hist_df[hist_key] = pd.to_numeric(hist_df[hist_key], errors="coerce")
            hist_df = hist_df.dropna(subset=[hist_key])
            hist_df[hist_key] = hist_df[hist_key].astype(np.int64)
            hist_df = hist_df[
                hist_df[hist_key].isin(set(seed["from_profile_id"]))
            ].reset_index(drop=True)
            # Optional one-to-one join that adds attributes of the other end of the event
            # (the race of a result, the event of an attendance) to each history row.
            hj = hist_spec.get("join")
            if hj is not None:
                right_key = hj.get("right_on", hj["on"])
                other = src_db.table_dict[hj["table"]].df[[right_key] + list(hj["cols"])]
                assert other[right_key].is_unique, f"{hj['table']}.{right_key} is not unique"
                n_before = len(hist_df)
                if right_key == hj["on"]:
                    hist_df = hist_df.merge(other, on=hj["on"], how="left")
                else:
                    hist_df = hist_df.merge(
                        other, left_on=hj["on"], right_on=right_key, how="left"
                    ).drop(columns=[right_key])
                assert len(hist_df) == n_before
            hist_df = hist_df.drop(columns=[c for c in hist_spec.get("drop_cols", []) if c in hist_df.columns])
            hist_pkey = src_db.table_dict[hist_spec["table"]].pkey_col
            if hist_pkey is None:
                # The history table has no primary key: number its rows. A primary key only
                # identifies nodes and is not turned into a feature.
                hist_pkey = f"{hist_spec['table']}_row_id"
                hist_df[hist_pkey] = np.arange(len(hist_df), dtype=np.int64)
            assert hist_df[hist_pkey].is_unique, (
                f"{hist_spec['table']}.{hist_pkey} is not unique and cannot be the primary key"
            )
            profile_history_table = Table(
                df=hist_df,
                fkey_col_to_pkey_table={hist_key: "profile"},
                pkey_col=hist_pkey,
                time_col=hist_spec.get("time_col") or src_db.table_dict[hist_spec["table"]].time_col,
            )

        # Seed primary keys are 0..N-1 in time order, while the task tables refer to the
        # original row ids. Keep the original id in a helper column; get_db turns it into
        # the explicit mapping pk_to_dense.
        tx = tx.copy()
        tx[ORIG_ROW_COL] = tx["tx_id"].to_numpy()
        tx["tx_id"] = np.arange(len(tx), dtype=np.int64)

        # Columns that the official task removes because they leak the target must not be on
        # the seed row.
        leakers = {c for _t, c in getattr(self.native_task, "remove_columns", [])}
        survived = sorted(leakers & set(tx.columns))
        assert not survived, (
            f"columns removed by the official task are still on the seed table: {survived}"
        )
        assert spec["target"] in tx.columns, (
            f"target column {spec['target']} is missing from the seed table; it must stay "
            f"until Dataset.get_db removes it into removed_cols"
        )

        table_dict = {
            "profile": Table(
                df=profile,
                fkey_col_to_pkey_table={},
                pkey_col="profile_account_id",
                time_col=None,
            ),
            "merchant": Table(
                df=merchant,
                fkey_col_to_pkey_table={},
                pkey_col="merchant_account_id",
                time_col=None,
            ),
            "transaction": Table(
                df=tx,
                fkey_col_to_pkey_table={
                    "from_profile_id": "profile",
                    "to_merchant_id": "merchant",
                },
                pkey_col="tx_id",
                time_col="timestamp",
            ),
        }
        if profile_history_table is not None:
            table_dict["profile_history"] = profile_history_table
        db = Database(table_dict)
        return db


class RelBenchShimTask(EntityTask):
    """The official RelBench splits and labels, with the seed key mapped onto tx_id."""

    entity_col = "tx_id"
    entity_table = "transaction"
    time_col = "timestamp"
    timedelta = pd.Timedelta(days=1)
    num_eval_timestamps = 1

    def __init__(
        self,
        dataset: RelBenchShimDataset,
        cache_dir: Optional[str] = None,
    ) -> None:
        self.dataset = dataset
        self.cache_dir = cache_dir
        spec = dataset.spec
        self.target_col = spec["target"]
        self.task_type = spec["task_type"]
        # The dataset's own task object, so that dataset and task share one configuration.
        self._native = dataset.native_task
        # Name of the seed-key column in the official task table.
        self.entity_key_col = self._native.entity_col
        if spec["task_type"] == TaskType.BINARY_CLASSIFICATION:
            self.metrics = [average_precision, auprc, roc_auc, f1, accuracy]
            self.num_classes = 2
        else:
            self.metrics = [r2, mae, rmse]
            self.num_classes = None

    def _to_full_label(self, split: str, pk: np.ndarray) -> np.ndarray:
        """Translate a split's seed keys into row labels of the full seed table.

        In the RelBench v2 autocomplete tables of rel-avito the splits do not share one key
        basis: train and val keys are positions in the table truncated at the test timestamp,
        test keys are row labels of the full table. The basis of each split is determined
        from the data (see _resolve_basis), not assumed.
        """
        basis = self.dataset._pk_basis.get(split)
        if basis is None:
            basis = self._resolve_basis(split, pk)
            self.dataset._pk_basis[split] = basis
            print(f"[shim] {split}: seed keys use the basis {basis}", flush=True)
        if basis == "trunc_positional":
            return self.dataset.trunc_labels[pk]
        return pk

    def _resolve_basis(self, split: str, pk_unused: np.ndarray) -> str:
        """Pick the key basis under which the seed times of the task table match the seed
        table. The check pairs the official task table's own keys with its own time column
        (the caller's keys are already re-sorted)."""
        spec = self.dataset.spec
        time_col = spec["time_col"]
        native = self._native.get_table(split, mask_input_cols=False).df
        if time_col not in native.columns:
            raise RuntimeError(f"the task table has no column {time_col}; cannot check the seed-key basis")
        want = pd.to_datetime(native[time_col], errors="coerce").to_numpy()
        pk = native[self.entity_key_col].to_numpy()

        full_df = (
            self.dataset.src_dataset
            .get_db(upto_test_timestamp=False)
            .table_dict[spec["seed_table"]]
            .df
        )
        n = min(20000, len(pk))
        sel = np.linspace(0, len(pk) - 1, n, dtype=np.int64)

        scores = {}
        trunc_labels = self.dataset.trunc_labels
        for name in ("full_label", "trunc_positional"):
            idx = pk[sel]
            if name == "trunc_positional":
                if idx.max() >= len(trunc_labels):
                    scores[name] = -1.0
                    continue
                idx = trunc_labels[idx]
            if idx.max() >= len(full_df):
                scores[name] = -1.0
                continue
            got = pd.to_datetime(
                full_df[time_col].to_numpy()[idx], errors="coerce"
            ).to_numpy()
            scores[name] = float((got == want[sel]).mean())

        best = max(scores, key=scores.get)
        if scores[best] < 0.99:
            raise RuntimeError(
                f"{split}: no key basis matches the seed times of the task table ({scores}); "
                f"labels would be attached to the wrong rows."
            )
        return best

    def _map_to_graph(self, df: pd.DataFrame, split: str) -> pd.DataFrame:
        """Replace original seed row ids by the primary keys of the built graph.

        Seeds whose row was dropped when the graph was built (a missing parent key) have no
        counterpart; more than 0.1% of them means the mapping is wrong, and is an error.
        """
        df["tx_id"] = pd.Series(df["tx_id"]).map(self.dataset.pk_to_dense)
        n_before = len(df)
        df = df.dropna(subset=["tx_id"]).reset_index(drop=True)
        lost = n_before - len(df)
        if lost:
            frac = lost / max(n_before, 1)
            if frac > 1e-3:
                raise RuntimeError(
                    f"{split}: {lost} seeds ({100*frac:.3f}%) have no row in the graph; "
                    f"the seed mapping is inconsistent."
                )
            print(f"[shim] {split}: dropped {lost} seeds whose row has a missing parent key", flush=True)
        df["tx_id"] = df["tx_id"].astype(np.int64)
        return df

    def _entity_get_table(self, split: str, mask_input_cols: bool) -> Table:
        """Task table of an entity task. A split's seeds are a block of consecutive rows of
        the seed table, in the order used by RelBenchShimDataset._entity_seed_frame."""
        nat = self._native
        ds = self.dataset
        offset = 0
        for s in ds.ENTITY_SPLITS:
            if s == split:
                break
            offset += len(nat.get_table(s, mask_input_cols=False).df)
        native = nat.get_table(split, mask_input_cols=mask_input_cols).df
        df = pd.DataFrame({
            "tx_id": offset + np.arange(len(native), dtype=np.int64),
            "timestamp": pd.to_datetime(native[nat.time_col], errors="coerce").astype("datetime64[ns]"),
        })
        if self.target_col in native.columns:
            df[self.target_col] = native[self.target_col].to_numpy()

        df = _cap_rows(df, split)
        df = self._map_to_graph(df, split)
        df = df.sort_values(["timestamp", "tx_id"], kind="stable").reset_index(drop=True)
        return Table(
            df=df,
            fkey_col_to_pkey_table={"tx_id": "transaction"},
            pkey_col=None,
            time_col="timestamp",
        )

    def get_table(self, split: str, mask_input_cols=None) -> Table:
        if mask_input_cols is None:
            mask_input_cols = split == "test"
        if self.dataset.spec.get("entity_task"):
            return self._entity_get_table(split, mask_input_cols)
        # mask_input_cols is passed through: the official task masks the test labels by
        # default, and evaluation asks for them explicitly with mask_input_cols=False.
        native = self._native.get_table(split, mask_input_cols=mask_input_cols)
        df = native.df.copy()

        df = df.rename(columns={self.entity_key_col: "tx_id"})
        time_src = self.dataset.spec["time_col"]
        if time_src in df.columns:
            df["timestamp"] = pd.to_datetime(
                df[time_src], errors="coerce"
            ).astype("datetime64[ns]")
            df = df.drop(columns=[time_src])

        df = df.sort_values(["timestamp", "tx_id"], kind="stable").reset_index(drop=True)
        df = _cap_rows(df, split)

        keep = ["tx_id", "timestamp"]
        if self.target_col in df.columns:
            keep.append(self.target_col)
        df = df[keep].sort_values(["timestamp", "tx_id"], kind="stable").reset_index(drop=True)

        # Task-table key -> row label of the full seed table -> primary key in the graph.
        df["tx_id"] = self._to_full_label(split, df["tx_id"].to_numpy())
        df = self._map_to_graph(df, split)

        return Table(
            df=df,
            fkey_col_to_pkey_table={"tx_id": "transaction"},
            pkey_col=None,
            time_col="timestamp",
        )
