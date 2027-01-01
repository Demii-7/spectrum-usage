# TSS-LCD

We use the TSS-LCD authors' model code, unmodified except for one small patch. Their repository is a git submodule at `third_party/TSS-LCD`.

```bash
git submodule update --init
git -C third_party/TSS-LCD apply ../tss-lcd-patch/n_locations.patch
```

`n_locations.patch` changes `Context2CondNew.py`. The original has three receivers built in. The patch makes the number a parameter, because we have four. With three receivers, the model is the same as the original.

We wrote our own data preparation, training loop, and scoring in `benchmark/tsslcd.py`, because the original scripts:

- smooth the full series with a centered filter before splitting it into windows, so inputs contain information from the future
- scale each data file by its own minimum and maximum
- apply a moving average to forecasts and measurements before scoring
- mask 10% of the input values, also at test time

`benchmark/tsslcd.py` can turn the two smoothing steps on, to reproduce the original results.
