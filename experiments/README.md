# Experiments

Commands for the experiments in the paper. Run them from the top folder of the repository.

## Setup

1. Install `requirements/ray.txt`, plus `requirements/pretrained.txt` for the pretrained models. For MOMENT and TimeRAN, also run `pip install --no-deps -r requirements/moment.txt`. TSS-LCD needs the submodule and patch described in `third_party/tss-lcd-patch/`.
2. Unpack the data as described in `data/README.md`.
3. Start Ray. On one machine, `ray start --head` is enough. On a cluster, every node needs the repository and data at the same path. Without a running Ray, each program starts its own and closes it at the end.

Results and weights go to `work/storage/`. To use another folder, set `SPECTRUM_STORAGE_DIR`; with more than one node, it must be a folder that all nodes share. To use an S3 bucket instead, set `SPECTRUM_S3_ENDPOINT_URL`, `SPECTRUM_AWS_ACCESS_KEY_ID`, `SPECTRUM_AWS_SECRET_ACCESS_KEY`, and `SPECTRUM_S3_BUCKET`. Set these variables on every node before you start Ray.

If a run stops, start it again with the same command. The searches skip finished jobs; the other programs do so with `--skip-done`. Most programs accept `--gpu-fraction` and `--max-parallel` to fit the jobs to your GPUs, and all of them describe their options with `--help`.

The later sections use the models that the searches train, so run the searches first. The programs do not read the released weights; to load those, use `benchmark/checkpoints.py`.

## 15-minute benchmark

Each search tries 16 configurations, picks the one with the lowest validation error, and trains it with seeds 40 to 44.

```bash
# recursive models, one receiver at a time (1D: each bin alone, 2D: all bins)
python -m benchmark.tune_fixed --source powder15 --models linearar1d:1d residuallinearar1d:1d vanillalstm1d:1d residualvanillalstm:1d linearar2d:2d residuallinearar2d:2d vanillalstm:2d residualvanillalstm:2d lstmattn:2d temporalconvnet:2d autoformer_csa:2d
# recursive models on maps (4D)
python -m benchmark.tune_fixed --source powder15_4d --models linearar4d:4d residuallinearar4d:4d residualconvlstm:4d stsprednet:4d
# direct models, one per horizon
python -m benchmark.tune_direct --resolution 15min --models revinmlp revinmlp_mix patchtst patchtst_joint patchtst_noinorm patchtst_nopatch linearar2d residuallinearar2d deepspred2d
python -m benchmark.tune_direct --resolution 15min --models revinmlp_nbr --seeds 40 41 42
# pretrained models; the first line caches the MOMENT and TimeRAN weights on each node
python -m benchmark.tune_direct --setup-timeran
python -m benchmark.tune_direct --resolution 15min --models ofa ofa_rand ofa_scratch timellm moment_lp timeran_lp
# TSS-LCD
python -m benchmark.tune_tsslcd --resolution 15min --band 600_800
python -m benchmark.tune_tsslcd --resolution 15min --band 2400_2600
# DSwinLSTM-I uses the configuration selected at 1 minute
python -m benchmark.tune_fixed --source powder15_4d --models dswinlstm_i:4d --fixed-config configs/selected/dswinlstm_i_inherited_1min_r2.json --fixed-seeds 40 41 42 43 44
# persistence, mean, median, and the other simple baselines
python -m experiments.src.median_study
```

## 1-minute benchmark

`benchmark.campaign` runs the search and the five seeds for one model at 600-800 MHz. Repeat it for each model listed under `training: models:` in the files in `configs/search_spaces/`. `benchmark.fixed_train` then trains the selected configurations at 2400-2600 MHz.

```bash
python -m benchmark.campaign --config configs/search_spaces/ray_tuning_2d.yaml --model vanillalstm --prefix search-1min --output-dir work/runs/vanillalstm
python -m benchmark.fixed_train --band 2400_2600 --seeds 40 41 42 43 44
python -m benchmark.tune_direct --resolution 1min --models revinmlp patchtst residuallinearar2d deepspred2d ofa timellm timeran_lp
python -m benchmark.tune_tsslcd --resolution 1min --band 600_800
```

## Scores on the test week

```bash
python -m benchmark.rescore --sources p15tuned direct --resolution 15min --skip-done
python -m benchmark.rescore --sources oct band direct --resolution 1min --skip-done
python -m experiments.src.origin_errors --res 15min --baselines --skip-done
```

## Use of other frequencies

```bash
# shift the input of the other bins in time (frozen models)
python -m experiments.src.frequency_ablation --skip-done
python -m experiments.src.frequency_ablation_classes --skip-done
python -m experiments.src.frequency_ablation_deepspred --seeds 40 41 42 43 44 --skip-done
# train with and without the other bins
python -m experiments.src.spectral_context_fixed --resolution 15min --hyperparameters tuned15 --output-prefix oct2026-spectral-context-15min-tuned --seeds 40 41 42 43 44 --skip-done
python -m experiments.src.spectral_context_direct --models revinmlp patchtst_joint --seeds 40 41 42
python -m experiments.src.tsslcd_spectral_ablation --seeds 42
```

## Use of other receivers

```bash
python -m experiments.src.fit_variogram --out work/kriging_variograms.json
# s2: map construction, s3: held-out receivers, s5: number of receivers
python -m experiments.src.spatial15 --tuned --experiments s2 s3 s5 --band 600_800 --models lookbackmean4d linearar4d residuallinearar4d stsprednet --seeds 40 41 42 43 44 --prefix spatial15-tuned-oct2026 --skip-done
python -m experiments.src.spatial15_origins --bands 600_800 2400_2600 --models linearar4d residuallinearar4d lookbackmean4d --skip-done
# shift the input of the neighboring receivers in time
python -m experiments.src.neighbor_ablation --models linearar4d residuallinearar4d lookbackmean4d stsprednet residualconvlstm dswinlstm_i --seeds 40 41 42 43 44 --skip-done
python -m experiments.src.neighbor_origin_errors --seeds 40 41 42 --skip-done
```

## Response to a change in level

```bash
python -m experiments.src.offset_response --bands 600_800 2400_2600 --seeds 40 41 42 --skip-done
python -m experiments.src.offset_response_sts --bands 600_800 2400_2600 --seeds 40 41 42 --skip-done
python -m experiments.src.offset_response_1min --bands 600_800 2400_2600 --skip-done
```

## Transfer to other times, places, and frequencies

The intervals are fixed in `paper/results/transfer_*_intervals.csv`.

```bash
python -m experiments.src.transfer_prepare convert --output-key transfer/checks/conversions.json
python -m experiments.src.transfer_baselines run --skip-done
python -m experiments.src.transfer_score_cells --stage core --skip-done
python -m experiments.src.transfer_score_cells --stage gpu-full --skip-done
python -m experiments.src.transfer_crossband run --prefix transfer/new-frequency --regime-c --save-arrays --skip-done
python -m experiments.src.transfer_tsslcd run
python -m experiments.src.transfer_spatial run --skip-done
python -m experiments.src.transfer_neighbors run --skip-done
# RevIN-MLP trained at each new site, for comparison
python -m experiments.src.transfer_external_target_trained run --skip-done
python -m experiments.src.transfer_score_target_trained --skip-done
```

## Training length

`--train-start` moves the start of the training data; here, the last three days of the training week.

```bash
python -m benchmark.tune_direct --resolution 15min --models revinmlp --winners-prefix direct-tuning --train-start 2026-10-19T20:00:00Z --output-prefix trainlen-2026-11/d3
python -m benchmark.tune_fixed --source powder15 --models residuallinearar2d:2d --trials-prefix tuning --train-start 2026-10-19T20:00:00Z --output-prefix trainlen-2026-11/d3
```

## Reproduction of published results

These use data that other authors published. Get it from them and put it in storage under `datasets/`.

```bash
# ElectroSense: Time-LLM and OFA, the Time-Series-Library baselines, and our models
python -m experiments.src.tune_llm_es --datasets 4 25 --arms ofa timellm
python -m experiments.src.tsl_runs setup
python -m experiments.src.tune_tsl --models PatchTST DLinear --output-prefix electrosense-results/tuned-tsl
python -m benchmark.tune_fixed --source electrosense
# TSS-LCD on its authors' data, with and without smoothing
python -m experiments.src.tsslcd_firstcommit train --savgol off on --seeds 0 1 2
# DeepSPred: which rendering of the I/Q data matches the published errors
python -m experiments.src.deepspred.ray_campaign --train gray32-tukey224d
```

## Inference time

```bash
python -m experiments.src.inference_benchmark --output-prefix inference-benchmark/run
```

## Tables and figures

The scripts in `paper/tables/` and `paper/figures/` read the results from storage and write to `paper/results/`, which already has the values used in the paper. For example, this draws the entropy figure from those values:

```bash
python paper/figures/plot_entropy_tercile_bars_october.py
```
