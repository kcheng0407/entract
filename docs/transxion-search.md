# Hyperparameter search on TransXion

The configuration of `scripts/transxion.sh` was selected for the full model (sided and bounded
context with the profile branch, `ARM=entract`) on the 60/20/20 split. The search ran in three
stages at model seed 0. Each stage fixes the winner of the previous one by validation AP, and
the selected configuration was then run with two more seeds: 8 + 24 + 6 + 2 = 40 runs, each on
one H100 GPU. Every run is listed below.

Fixed in every run: K = 100, sampling seed 0, 50 epochs with early stopping at patience 10 on
validation AP, at most 50,000 steps per epoch, no text embedder. Values of the settings a stage
does not vary: 2 layers, 128 channels, 4 heads, lr 1e-4, batch 64, weight decay 1e-5,
dropout 0.1, M = 50, 512 centroids, until an earlier stage has replaced them.

Tables are sorted by validation AP; the first row is the winner of the stage. `epochs` is the
number of epochs run before early stopping.

## Stage 1: architecture (8 runs)

Layers {2, 4} x channels {128, 256} x heads {4, 8}.

| layers | channels | heads | epochs | val AP | test AP | test AUROC |
|---|---|---|---|---|---|---|
| 4 | 128 | 4 | 50 | **0.3971** | 0.3902 | 0.9940 |
| 2 | 256 | 8 | 33 | 0.3959 | 0.3757 | 0.9934 |
| 2 | 128 | 8 | 35 | 0.3958 | 0.3798 | 0.9936 |
| 4 | 256 | 4 | 46 | 0.3957 | 0.3806 | 0.9942 |
| 2 | 128 | 4 | 35 | 0.3928 | 0.3605 | 0.9951 |
| 4 | 256 | 8 | 35 | 0.3878 | 0.3615 | 0.9945 |
| 2 | 256 | 4 | 41 | 0.3807 | 0.3580 | 0.9944 |
| 4 | 128 | 8 | 15 | 0.3754 | 0.3682 | 0.9917 |

All eight runs fall within 0.375 to 0.397 validation AP.

## Stage 2: optimizer (24 runs)

At 4 layers, 128 channels, 4 heads: learning rate {1e-4, 3e-4, 1e-3} x weight decay
{1e-5, 1e-4}, crossed with batch size {64, 128} and dropout {0.1, 0.3}.

| lr | batch | weight decay | dropout | epochs | val AP | test AP | test AUROC |
|---|---|---|---|---|---|---|---|
| 1e-4 | 64 | 1e-5 | 0.1 | 32 | **0.3842** | 0.3535 | 0.9917 |
| 1e-4 | 128 | 1e-5 | 0.3 | 27 | 0.3766 | 0.3428 | 0.9914 |
| 1e-4 | 64 | 1e-5 | 0.3 | 50 | 0.3744 | 0.3504 | 0.9927 |
| 1e-4 | 128 | 1e-5 | 0.1 | 21 | 0.3735 | 0.3501 | 0.9902 |
| 3e-4 | 128 | 1e-5 | 0.1 | 17 | 0.3695 | 0.3438 | 0.9884 |
| 1e-4 | 128 | 1e-4 | 0.1 | 35 | 0.3681 | 0.3482 | 0.9930 |
| 3e-4 | 64 | 1e-5 | 0.1 | 42 | 0.3663 | 0.3413 | 0.9904 |
| 3e-4 | 64 | 1e-5 | 0.3 | 22 | 0.3581 | 0.3305 | 0.9883 |
| 3e-4 | 128 | 1e-4 | 0.1 | 26 | 0.3557 | 0.3340 | 0.9919 |
| 1e-3 | 64 | 1e-5 | 0.1 | 35 | 0.3533 | 0.3284 | 0.9900 |
| 3e-4 | 128 | 1e-5 | 0.3 | 17 | 0.3504 | 0.3186 | 0.9808 |
| 1e-4 | 64 | 1e-4 | 0.3 | 30 | 0.3499 | 0.3254 | 0.9909 |
| 1e-4 | 64 | 1e-4 | 0.1 | 27 | 0.3470 | 0.3317 | 0.9892 |
| 3e-4 | 128 | 1e-4 | 0.3 | 27 | 0.3458 | 0.3281 | 0.9911 |
| 1e-3 | 128 | 1e-5 | 0.1 | 26 | 0.3455 | 0.3296 | 0.9868 |
| 1e-3 | 128 | 1e-5 | 0.3 | 17 | 0.3449 | 0.3215 | 0.9864 |
| 1e-4 | 128 | 1e-4 | 0.3 | 15 | 0.3447 | 0.3286 | 0.9920 |
| 1e-3 | 128 | 1e-4 | 0.1 | 17 | 0.3424 | 0.3236 | 0.9870 |
| 1e-3 | 64 | 1e-5 | 0.3 | 15 | 0.3420 | 0.3359 | 0.9896 |
| 3e-4 | 64 | 1e-4 | 0.1 | 27 | 0.3380 | 0.3327 | 0.9875 |
| 1e-3 | 64 | 1e-4 | 0.1 | 33 | 0.3264 | 0.3155 | 0.9843 |
| 1e-3 | 64 | 1e-4 | 0.3 | 18 | 0.3210 | 0.3110 | 0.9796 |
| 1e-3 | 128 | 1e-4 | 0.3 | 14 | 0.3115 | 0.2949 | 0.9884 |
| 3e-4 | 64 | 1e-4 | 0.3 | 27 | 0.2950 | 0.2852 | 0.9671 |

The four runs with lr 1e-4 and weight decay 1e-5 take the first four places. Batch size and
dropout stay at 64 and 0.1.

## Stage 3: profile length and global centroids (6 runs)

At the stage-2 winner: profile length M {25, 50, 100} x centroids {512, 4096}. Each M has its
own token cache.

| M | centroids | epochs | val AP | test AP | test AUROC |
|---|---|---|---|---|---|
| 50 | 4096 | 50 | **0.4070** | 0.3799 | 0.9937 |
| 25 | 4096 | 35 | 0.4010 | 0.3703 | 0.9938 |
| 25 | 512 | 35 | 0.3979 | 0.3730 | 0.9926 |
| 50 | 512 | 26 | 0.3950 | 0.3559 | 0.9938 |
| 100 | 4096 | 35 | 0.3944 | 0.3653 | 0.9929 |
| 100 | 512 | 23 | 0.3833 | 0.3531 | 0.9928 |

4096 centroids beat 512 at every M, and M = 100 is worse than 25 and 50 at both centroid counts.

## Selected configuration, three seeds (2 more runs)

4 layers, 128 channels, 4 heads, lr 1e-4, batch 64, weight decay 1e-5, dropout 0.1, M = 50,
4096 centroids. Seed 0 is the stage-3 winner. These three runs are
`results/transxion/entract-seed{0,1,2}`.

| seed | epochs | val AP | test AP | test AUROC |
|---|---|---|---|---|
| 0 | 50 | 0.4070 | 0.3799 | 0.9937 |
| 1 | 25 | 0.3864 | 0.3656 | 0.9930 |
| 2 | 33 | 0.3945 | 0.3775 | 0.9941 |
| mean ± sd | | 0.396 ± 0.010 | 0.374 ± 0.008 | 0.994 ± 0.001 |

## Run-to-run variation

One configuration appears three times in the search: 4 layers, 128 channels, 4 heads, lr 1e-4,
batch 64, weight decay 1e-5, dropout 0.1, M = 50, 512 centroids is the winner of stage 1, the
winner of stage 2 and the `M = 50, 512 centroids` run of stage 3. The three runs share the model
seed and the token cache and differ only through non-deterministic data loading and GPU kernels.
They reach validation AP 0.397, 0.384 and 0.395 and test AP 0.390, 0.354 and 0.356. A difference
of 0.01 between two configurations therefore does not separate them, and the reported number is
the three-seed mean of the selected configuration.

## Running a configuration

`scripts/transxion.sh` holds the selected configuration. The settings are environment variables
of `relgt/transxion/run_transxion.sh` (`NUM_LAYERS`, `CHANNELS`, `NUM_HEADS`, `LR`, `BATCH_SIZE`,
`WEIGHT_DECAY`, `FF_DROPOUT`, `ATTN_DROPOUT`, `NUM_CENTROIDS`); the profile length is `PROFILE_M`
in `relgt/utils.py` and is part of the token cache.
