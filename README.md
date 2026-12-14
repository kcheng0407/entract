# Temporal context for relational graph transformers

This repository is the codebase for both of the following papers:

- **Task-Aligned Temporal Context for Relational Graph Transformers.** He-Kai Cheng, Ting-Wei Chi,
  Shih-Wei Liao, Vijay Prakash Dwivedi. NeurIPS 2026 Workshop on Foundation Models for Temporal
  Systems.
- **ENTRACT: Interaction Context for Relational Graph Transformers.** Under review.

Both papers build on [RelGT](https://arxiv.org/abs/2505.10960) and share one implementation,
which adds three things to it:

- **Context construction.** Samplers that rank a seed's candidate rows by recency, give each of
  the seed's two parents half of the token budget, and keep one event per counterparty together
  with that counterparty's row.
- **Profile branch.** A third attention branch in which the seed representation attends to the
  most recent earlier rows of its parents.
- **rel-transxion.** The TransXion anti-money-laundering benchmark as a RelBench database and
  task ([docs/rel-transxion.md](docs/rel-transxion.md)).

## Setup

```bash
git clone https://github.com/kcheng0407/entract.git && cd entract
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # Python 3.12, torch 2.11, torch-geometric 2.8, relbench 2.1.2

# TransXion (Git LFS). RelBench databases download on first use.
git lfs install && git clone https://github.com/chaos-max/TransXion.git

bash scripts/smoke.sh                    # short end-to-end check on a 20k-transaction subset
python tests/test_sampler.py             # unit test of the sided and bounded samplers
```

## Running the experiments

There is one script per task family. `ARM` selects the model variant, and each call trains three
seeds.

```bash
ARM=entract bash scripts/transxion.sh                     # uniform | recency | recency-sided | sided-bounded | entract | uniform-profile
ARM=entract bash scripts/avito.sh                         # uniform | recency-sided | uniform-profile | entract | recency-sided-bounded
TASK=rel-f1 ARM=entract bash scripts/relbench_entity.sh   # TASK: rel-f1 | rel-event; ARM: uniform | recency | uniform-profile | entract
python scripts/summarize.py                               # result tables from results/ and runs/
```

A run writes `runs/<task>/<run>/metrics.json` and is skipped when that file exists. Token caches
go to `runs/cache/`; for the full TransXion and rel-avito tasks they take tens of GB. `results/`
holds the `metrics.json` of the RelGT runs behind the main result tables, and
[docs/reproduction.md](docs/reproduction.md) maps the table rows to arms and run folders.

## Layout

```
relgt/                 RelGT with the additions of the two papers
  model.py             transformer and profile cross-attention
  utils.py             samplers, profile lists, token caches
  transxion/           rel-transxion, RelBench adapter, training entry point and launcher
scripts/               transxion.sh, avito.sh, relbench_entity.sh, summarize.py, smoke.sh
results/               metrics.json of the RelGT runs behind the main result tables
docs/                  reproduction, datasets, rel-transxion, RelBench loader notes, hyperparameter search
tests/                 unit test of the samplers on synthetic data
```

## License

MIT. The model code derives from RelGT (Dwivedi et al., 2025), whose copyright notice is
preserved in [LICENSE](LICENSE).
