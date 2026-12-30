# Live forecasting demo

This demo receives live spectrum (600 to 800 MHz) on a POWDER fixed endpoint and forecasts it with the models of the paper. The **Task** menu switches between two tasks:

| Task | Forecasts | First forecast | New forecast |
|---|---|---|---|
| 1-minute steps | the next 15 minutes | after 1 hour of data | every minute |
| 15-minute steps | the next 3 hours | after 24 hours of data | every 15 minutes |

The page shows a waterfall of the received power. Drag across it to select a band, and the plot below compares the measured power in that band with the forecasts. You can also choose which forecasts to show, and how much history. For a band wider than 1 MHz, the plot shows the average of its 1 MHz bins, in dB.

The forecasts come from the lookback median (the median of the most recent measurements at each frequency, over the length that did best on the validation data, as in the paper) and from the models of the paper. The 1D models see one frequency at a time, and the 2D models take in the whole band. Some 2D models, such as RevIN-MLP and PatchTST, still forecast each frequency from its own history:

| Models | What they are |
|---|---|
| RevIN-MLP, Linear AR, Residual linear AR | small baselines |
| LSTM, Residual LSTM, LSTM + attention | recurrent networks |
| TCN | a convolutional network |
| PatchTST, 3D-SwinSTB, Autoformer-CSA | transformers |
| OFA, Time-LLM | built on a pretrained language model (GPT-2) |
| TimeRAN | built on a pretrained time series model (MOMENT) |

The demo does not include TSS-LCD, a diffusion model, because we have not tested it on the endpoint's CPU.

Everything runs on the endpoint itself, on its CPU. TimeRAN and Time-LLM are slow there, so they can skip minutes. We trained the models on data from four POWDER receivers in October 2026, and the demo does not train them further.

## Run it

For the 1-minute task, **start at least two hours before you want to show the demo**. For the 15-minute task, start more than a day before, and make sure that your POWDER experiment lasts that long.

1. Reserve and start a fixed endpoint, as in the [POWDER instructions](../collection/README.md#powder). It needs Ubuntu 22.04 or newer. The models saw `humanities`, `madsen`, `moran` and `sagepoint` in training; any other endpoint shows how they do at a new location.
2. On the endpoint, get the code and the weights, then start the demo with the name of the location. `get_weights.sh` downloads 26 GB, but keeps only 0.6 GB.

   ```bash
   git clone https://github.com/Demii-7/spectrum-usage
   spectrum-usage/demo/get_weights.sh
   spectrum-usage/demo/start.sh moran
   ```

3. On your own computer, open a tunnel to the endpoint, then go to http://localhost:8000.

   ```bash
   ssh -L 8000:localhost:8000 USERNAME@ENDPOINT
   ```

The demo keeps running after you log out. After a reboot, run `start.sh` again.

## If something looks wrong

`start.sh` starts two services. `demo-radio` runs [`collect_spectrum.py`](../collection/collect_spectrum.py) with the radio settings of the training data, and saves one row per minute in `/local/demo/recordings/`. `demo-forecast` follows that file and serves the page.

```bash
sudo journalctl -u demo-radio -f        # what the radio is doing
sudo journalctl -u demo-forecast -f     # what the forecasts are doing
sudo systemctl stop demo-radio demo-forecast
```

## What to expect

The methods should be close, and over a short demo any of them can come out on top. The table beside the plot gives the error of each method you select, for the selected band and the time shown. TimeRAN and Time-LLM are scored only on the minutes they did not skip.

The weights are from the paper's data and model release ([doi.org/10.5281/zenodo.25733692](https://doi.org/10.5281/zenodo.25733692)), under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The demo leaves out any model whose file is missing from `weights/`. TimeRAN also needs `TimeRAN_small.pth` from its authors ([arXiv:2604.04271](https://arxiv.org/abs/2604.04271)): put it in `weights/` before you start the demo.
