"""rel-transxion: TransXion as a RelBench database and task.

TransXionDataset reads the three TransXion files (person.csv, merchant.csv, tx.csv) and builds
a RelBench Database with the tables profile, merchant and transaction. TransXionFraudTask is
the binary laundering task on the transaction table, split by row in time order.
The schema is documented in docs/rel-transxion.md.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import os
import pandas as pd

from relbench.base import Database, Dataset, EntityTask, Table, TaskType
from relbench.metrics import accuracy, average_precision, auprc, f1, roc_auc


def _read_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")
    text = path.read_text(errors="ignore", encoding="utf-8")[:128]
    if text.startswith("version https://git-lfs.github.com/spec"):
        raise RuntimeError(
            f"{path} is a Git LFS pointer, not the real CSV. Run `git lfs pull` "
            "from the TransXion repository first."
        )
    return pd.read_csv(path)


def _build_account_id(bank: pd.Series, account: pd.Series) -> pd.Series:
    return bank.astype(str).str.strip() + "|" + account.astype(str).str.strip()


def ensure_timestamp_ns(series: pd.Series) -> pd.Series:
    """Normalize timestamps to ns resolution for RelBench's Unix conversion."""
    return pd.to_datetime(series, errors="coerce").astype("datetime64[ns]")


def _split_from_env():
    """Train and validation fractions of the split by row in time order; test is the rest.

    The default is the paper's 60/20/20. TRANSXION_SPLIT="train,val,test" overrides it.
    """
    v = os.environ.get("TRANSXION_SPLIT")
    if not v:
        return 0.60, 0.20
    tr, va, te = (float(x) for x in v.split(","))
    assert abs(tr + va + te - 1.0) < 1e-6, f"TRANSXION_SPLIT must sum to 1, got {v}"
    return tr, va


@dataclass(frozen=True)
class SplitConfig:
    train_frac: float = _split_from_env()[0]
    val_frac: float = _split_from_env()[1]

    @property
    def val_start_frac(self) -> float:
        return self.train_frac

    @property
    def test_start_frac(self) -> float:
        return self.train_frac + self.val_frac


class TransXionDataset(Dataset):
    """TransXion as a RelBench dataset.

    Three tables: profile (person accounts), merchant (merchant accounts) and transaction
    (one row per transfer, with one sender and one receiver reference). The label is removed
    from the transaction features by Dataset.get_db().
    """

    target_col = "is_laundering"
    entity_table = "transaction"

    def __init__(
        self,
        data_dir: str | Path,
        cache_dir: Optional[str] = None,
        split_config: SplitConfig = SplitConfig(),
        max_transactions: Optional[int] = None,
    ) -> None:
        super().__init__(cache_dir=cache_dir)
        self.data_dir = Path(data_dir)
        self.split_config = split_config
        self.max_transactions = max_transactions
        self.target_col = "is_laundering"
        self.entity_table = "transaction"
        # The split is by row (TransXionFraudTask), so the database is never truncated in time.
        self.val_timestamp = pd.Timestamp("1970-01-01")
        self.test_timestamp = pd.Timestamp.max.floor("s")

    def make_db(self) -> Database:
        person = _read_csv(self.data_dir / "person.csv")
        merchant = _read_csv(self.data_dir / "merchant.csv")
        tx = _read_csv(self.data_dir / "tx.csv")

        person = person.copy()
        merchant = merchant.copy()
        tx = tx.copy()

        person["profile_account_id"] = _build_account_id(
            person["bank"], person["bank_account_number"]
        )
        merchant["merchant_account_id"] = _build_account_id(
            merchant["bank"], merchant["bank_account_number"]
        )

        tx["timestamp"] = ensure_timestamp_ns(tx["Timestamp"])
        tx = tx.dropna(subset=["timestamp"]).reset_index(drop=True)
        tx = tx.sort_values("timestamp").reset_index(drop=True)
        if self.max_transactions is not None and len(tx) > self.max_transactions:
            row_idx = np.linspace(0, len(tx) - 1, self.max_transactions, dtype=np.int64)
            tx = tx.iloc[row_idx].sort_values("timestamp").reset_index(drop=True)
        tx["tx_id"] = np.arange(len(tx), dtype=np.int64)
        tx["from_account_id"] = _build_account_id(tx["From Bank"], tx["From Account"])
        tx["to_account_id"] = _build_account_id(tx["To Bank"], tx["To Account"])
        tx["is_laundering"] = tx["Is Laundering"].fillna(0).astype(int)

        profile_accounts = set(person["profile_account_id"])
        merchant_accounts = set(merchant["merchant_account_id"])
        # The person behind a merchant account, as a reference into the profile table.
        rep_map = person.set_index("person_id")["profile_account_id"]
        merchant["legal_representative_profile_id"] = merchant[
            "legal_representative_id"
        ].map(rep_map)

        # Each transfer fills two of the four references: the sender is a person or a
        # merchant account, and so is the receiver.
        tx["from_profile_id"] = tx["from_account_id"].where(
            tx["from_account_id"].isin(profile_accounts), None
        )
        tx["to_profile_id"] = tx["to_account_id"].where(
            tx["to_account_id"].isin(profile_accounts), None
        )
        tx["from_merchant_id"] = tx["from_account_id"].where(
            tx["from_account_id"].isin(merchant_accounts), None
        )
        tx["to_merchant_id"] = tx["to_account_id"].where(
            tx["to_account_id"].isin(merchant_accounts), None
        )

        # Account identifiers, the raw timestamp string and the raw label column are not
        # features. is_laundering stays until Dataset.get_db moves it into removed_cols.
        tx = tx.drop(columns=[
            "Timestamp", "From Bank", "From Account", "To Bank", "To Account",
            "Is Laundering", "from_account_id", "to_account_id",
        ])

        return Database(
            {
                "profile": Table(
                    df=person,
                    fkey_col_to_pkey_table={},
                    pkey_col="profile_account_id",
                    time_col=None,
                ),
                "merchant": Table(
                    df=merchant,
                    fkey_col_to_pkey_table={"legal_representative_profile_id": "profile"},
                    pkey_col="merchant_account_id",
                    time_col=None,
                ),
                "transaction": Table(
                    df=tx,
                    fkey_col_to_pkey_table={
                        "from_profile_id": "profile",
                        "to_profile_id": "profile",
                        "from_merchant_id": "merchant",
                        "to_merchant_id": "merchant",
                    },
                    pkey_col="tx_id",
                    time_col="timestamp",
                ),
            }
        )


class TransXionFraudTask(EntityTask):
    """Binary laundering detection on the transaction table.

    Train, validation and test are consecutive blocks of the time-sorted transactions
    (SplitConfig). The test table masks its labels unless mask_input_cols=False.
    """

    entity_col = "tx_id"
    entity_table = "transaction"
    time_col = "timestamp"
    target_col = "is_laundering"
    task_type = TaskType.BINARY_CLASSIFICATION
    timedelta = pd.Timedelta(days=1)
    num_eval_timestamps = 1
    metrics = [average_precision, auprc, roc_auc, f1, accuracy]

    def __init__(
        self,
        dataset: TransXionDataset,
        cache_dir: Optional[str] = None,
        split_config: SplitConfig = SplitConfig(),
    ) -> None:
        self.dataset = dataset
        self.cache_dir = cache_dir
        self.split_config = split_config

    def _full_task_df(self) -> pd.DataFrame:
        db = self.dataset.get_db(upto_test_timestamp=False)
        tx_table = db.table_dict["transaction"]
        labels = tx_table.removed_cols[["tx_id", "is_laundering"]]
        tx_df = tx_table.df[["tx_id", "timestamp"]].copy()
        tx_df["timestamp"] = ensure_timestamp_ns(tx_df["timestamp"])
        df = tx_df.merge(labels, on="tx_id", how="left")
        return df.sort_values("timestamp").reset_index(drop=True)

    def get_table(self, split: str, mask_input_cols=None) -> Table:
        if mask_input_cols is None:
            mask_input_cols = split == "test"
        df = self._full_task_df()
        n = len(df)
        val_start = int(n * self.split_config.val_start_frac)
        test_start = int(n * self.split_config.test_start_frac)

        if split == "train":
            out = df.iloc[:val_start].copy()
        elif split == "val":
            out = df.iloc[val_start:test_start].copy()
        elif split == "test":
            out = df.iloc[test_start:].copy()
        else:
            raise ValueError("split must be one of: train, val, test")

        table = Table(
            df=out,
            fkey_col_to_pkey_table={"tx_id": "transaction"},
            pkey_col=None,
            time_col="timestamp",
        )
        if mask_input_cols:
            table = self._mask_input_cols(table)
        return table
