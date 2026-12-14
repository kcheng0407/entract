# Table rows to scripts and run folders

Every RelGT row of the result tables is one `ARM` of one script. A finished run is
`runs/<task>/<run>/metrics.json`; the runs shipped with the repository are
`results/<task>/<arm>-seed<k>/metrics.json`. `python scripts/summarize.py` reads both.

The two papers name the rows slightly differently:

- **Workshop paper**: *Task-Aligned Temporal Context for Relational Graph Transformers*, Table 1
  (per-run values in its appendix).
- **ENTRACT paper**: *ENTRACT: Interaction Context for Relational Graph Transformers*, Tables 2
  and 3.

## TransXion, 60/20/20 by row in time order

Script: `scripts/transxion.sh`. Configuration shared by every arm: 4 layers, 128 channels,
4 heads, 4096 centroids, batch 64, lr 1e-4, weight decay 1e-5, dropout 0.1, profile length M=50,
K=100, at most 50,000 steps per epoch, 50 epochs with early stopping at patience 10 on validation
AP, sampling seed 0, `TRANSXION_SPLIT=0.6,0.2,0.2`. The configuration was selected on validation
for the full model; [transxion-search.md](transxion-search.md) lists the search.

| Workshop paper, Table 1 | ENTRACT paper, Table 2 | `ARM=` | `SAMPLE_STRATEGY` | `AGG_LEVEL` / `USE_PROFILE` | Test AP | `results/transxion/` |
|---|---|---|---|---|---|---|
| RelGT, uniform 2-hop | RelGT, uniform 2-hop | `uniform` | `random_2hop` | none / 0 | 0.236 ± 0.004 | `uniform-seed{0,1,2}` |
| + recency | + recency ranking | `recency` | `recent_2hop` | none / 0 | 0.315 ± 0.008 | `recency-seed{0,1,2}` |
| + sided | | `recency-sided` | `recent+sided_2hop` | none / 0 | 0.317 ± 0.024 | `recency-sided-seed{0,1,2}` |
| + bounded | + sided split and bound | `sided-bounded` | `edge_agg_full_sided_2hop` | two / 0 | 0.342 ± 0.002 | `sided-bounded-seed{0,1,2}` |
| + profile branch (full) | + profile branch (ENTRACT) | `entract` | `edge_agg_full_sided_2hop` | two / 1 | 0.374 ± 0.008 | `entract-seed{0,1,2}` |
| | ablation: uniform + profile branch | `uniform-profile` | `random_2hop_profile` | none / 1 | 0.284 ± 0.002 | `uniform-profile-seed{0,1,2}` |

The three seeds of an arm share the token cache that the script builds on its first run;
`sided-bounded` and `entract` share one cache. F1 of the RelGT rows is taken at threshold 0.5;
`relgt/transxion/tune_f1_threshold.py` computes the validation-tuned threshold from saved
predictions.

## RelBench

### rel-avito / searchstream-click (interaction-level)

Script: `scripts/avito.sh`. 2 layers, 128 channels, 4 heads, 512 centroids, batch 64, lr 1e-4,
35,000 steps per epoch, 25 epochs with early stopping at patience 5 on validation AP, official
RelBench v2 task tables, 300,000-row validation subset for checkpoint selection.

| Workshop paper, Table 1 | ENTRACT paper, Table 3 | `ARM=` | `SAMPLE_STRATEGY` | Test AUROC | `results/rel-avito/` |
|---|---|---|---|---|---|
| RelGT, uniform 2-hop | RelGT, uniform 2-hop | `uniform` | `random_2hop` | 71.6 ± 0.2 | `uniform-seed*` |
| + tokenization only | + context construction | `recency-sided` | `recent+sided_2hop` | 75.8 ± 1.2 | `recency-sided-seed*` |
| + profile only | + profile branch | `uniform-profile` | `random_2hop_profile` | 73.6 ± 0.4 | `uniform-profile-seed*` |
| + both | + both (ENTRACT) | `entract` | `recent+sided_2hop_profile` | 77.1 ± 0.2 | `entract-seed*` |

On this task validation selects recency ranking with side balancing, without the counterparty
bound. The bounded construction is `ARM=recency-sided-bounded`
(`results/rel-avito/recency-sided-bounded-seed*`); `python scripts/summarize.py --task rel-avito
--split val` prints the validation comparison.

### rel-f1 / driver-position and rel-event / user-attendance (entity-level)

Script: `scripts/relbench_entity.sh` with `TASK=rel-f1` or `TASK=rel-event`. 2 layers, 128
channels, 4 heads, 512 centroids, batch 64, lr 1e-4, L1 loss, 50 epochs with early stopping at
patience 10 on validation MAE, full database, profile length 2M = 100. Test predictions are
clipped to the 2nd to 98th percentile of the training labels, as in the RelBench code.

| Workshop paper, Table 1 | ENTRACT paper, Table 3 | `ARM=` | `SAMPLE_STRATEGY` | rel-f1 MAE | rel-event MAE | `results/rel-f1/`, `results/rel-event/` |
|---|---|---|---|---|---|---|
| RelGT, uniform 2-hop | RelGT, uniform 2-hop | `uniform` | `random_2hop` | 3.18 ± 0.04 | 0.259 ± 0.001 | `uniform-seed*` |
| + tokenization only | + context construction | `recency` | `recent_2hop` | 3.19 ± 0.67 | 0.264 ± 0.000 | `recency-seed*` |
| + profile only | + profile branch | `uniform-profile` | `random_2hop_profile` | 2.74 ± 0.04 | 0.240 ± 0.002 | `uniform-profile-seed*` |
| + both | + both (ENTRACT) | `entract` | `recent_2hop_profile` | 2.67 ± 0.09 | 0.241 ± 0.002 | `entract-seed*` |

## Sampler names

| name | what it draws into the K-1 context slots |
|---|---|
| `random_2hop` | uniform sample of the two-hop time-respecting neighborhood (RelGT) |
| `recent_2hop` | the most recent rows of that neighborhood; rows without a timestamp rank first |
| `recent+sided_2hop` | recency ranking on each parent's side, half of the budget each, unused slots to the other side |
| `edge_agg_full_sided_2hop` (`AGG_LEVEL=two`) | sided and ranked, then per counterparty its row and its most recent event with the parent, pooled into one token by the model |
| `*_profile` | the tokens of the base sampler, plus each parent's M most recent earlier rows for the profile branch (`USE_PROFILE=1`) |
| `sided_3hop`, `recent+sided_3hop` | side-balanced three-hop variants, used only to measure what the context holds without the bound |

`relgt/utils.py` holds every sampler. A short context is padded with random rows of tables
without a time column. `python tests/test_sampler.py` checks the side quotas, the pairing and
the budget of the sided and bounded samplers on synthetic data.
