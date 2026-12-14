# rel-transxion: TransXion as a RelBench database and task

TransXion ([chaos-max/TransXion](https://github.com/chaos-max/TransXion)) is released as a
transaction multigraph: accounts are nodes, every transfer is a directed edge, and two accounts
can be joined by many transfers. `relgt/transxion/transxion_relbench.py` reads its three CSV
files and builds a `relbench.base.Database` and `EntityTask`, so that TransXion loads through the
same interface as every RelBench dataset.

## Input

```
TransXion/data/person.csv     person_id, bank_account_number, bank, person_age, person_education,
                              person_gender, person_marital_status, person_occupation
TransXion/data/merchant.csv   merchant_id, bank_account_number, bank, description, type,
                              registered_capital, industry, operating_status, establishment_date,
                              legal_representative_id
TransXion/data/tx.csv         Timestamp, From Bank, From Account, To Bank, To Account,
                              Amount Received, Receiving Currency, Amount Paid, Payment Currency,
                              Payment Format, Is Laundering
```

`tx.csv` is stored with Git LFS. The loader refuses an LFS pointer file and tells you to run
`git lfs pull`.

## The relational entity graph

Three linked tables, one node per row, one edge per reference. Nothing is merged: every transfer
stays its own row, so two transfers between the same accounts stay two rows.

| table | one row per | primary key | time column | references |
|---|---|---|---|---|
| `profile` | person account | `profile_account_id` = `bank|bank_account_number` | none | |
| `merchant` | merchant account | `merchant_account_id` = `bank|bank_account_number` | none | `legal_representative_profile_id` → `profile` |
| `transaction` | transfer | `tx_id` (position in time order) | `timestamp` | `from_profile_id`, `to_profile_id` → `profile`; `from_merchant_id`, `to_merchant_id` → `merchant` |

A transfer fills exactly two of its four references: the sender is either a person or a
merchant, and so is the receiver. These two rows are the seed's **parents**, the sender and
the receiver. The person behind a merchant account is reachable from
the merchant row through `legal_representative_profile_id`.

Columns that would leak the label or identify the account outside the graph are dropped from
the transaction table: the raw timestamp string, the bank and account numbers, and
`Is Laundering`. The label itself is moved out of the features by `Dataset.get_db()` into
`removed_cols` and returned only through the task table, as for every RelBench task.

| | rows |
|---|---|
| transactions | 3,029,170 (4,641 laundering, 0.153%) |
| accounts that appear in a transaction | 47,526 (46,400 person and 1,330 merchant rows in the files) |
| train / validation / test (60/20/20) | 1,817,502 / 605,834 / 605,834 |
| test positives | 902 |

## The task

`TransXionFraudTask` is a binary `EntityTask` on the `transaction` table: entity column `tx_id`,
time column `timestamp`, target `is_laundering`, metrics AP, AUPRC, AUROC, F1 and accuracy.
Each split is a contiguous block of transactions in time order, 60/20/20 by default. Another
ratio can be set through the environment:

```bash
TRANSXION_SPLIT="0.7,0.15,0.15"
```

Validation and test start at `int(n * train_frac)` and `int(n * (train_frac + val_frac))` of the
time-sorted transaction table. The test table masks its labels, as RelBench does.

## Loading it

```python
from relgt.transxion.transxion_relbench import TransXionDataset, TransXionFraudTask

dataset = TransXionDataset("TransXion/data", cache_dir="runs/cache/rel-transxion/relbench_db")
task = TransXionFraudTask(dataset)
db = dataset.get_db(upto_test_timestamp=False)      # relbench.base.Database with three tables
train, val, test = (task.get_table(s) for s in ("train", "val", "test"))
```

From here any RelBench pipeline applies: `make_pkey_fkey_graph` builds the heterogeneous graph,
and the task tables drive the loaders.

`max_transactions=N` keeps an evenly spaced subset of the time-ordered table, which is what
`scripts/smoke.sh` uses for a short check.
