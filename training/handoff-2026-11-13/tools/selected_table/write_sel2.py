import sys
from pathlib import Path
S=sys.argv[1]
rows=Path(S+"/sel_rows.tex").read_text()
head=r'''% Selected hyperparameters, 15-minute task, with training and inference time (2026-11-13; replaces the four-column version with the 1-minute settings and
% model-configurations-table.tex, which held the search spaces and the 1-minute timings; that file is kept in the repository but is no longer \input).
% Settings: tuning/{powder15,powder15_4d}/<band>/<rep>/<model>/final/seed-42.json, direct-tuning/15min/<band>/<model>/winners.json, evaluation/results/tsslcd_search_winners.csv.
% Train: direct models (2D-D) = median training duration of the finals at t+4/12/24, both bands, seeds 40-44 (cost_training_duration_sec; as in Table pretraining);
%   TCN, DSwinLSTM: training duration from the weights' sidecar; TSS-LCD: evaluation/results/tsslcd_config_timings.csv (three stages);
%   \wall rows: wall time of the final run (training plus test evaluation; no separate training duration was recorded), median over both bands and seeds.
% Infer: evaluation/results/inference_timing_h100.csv, batch 1, median over the two bands (and horizons for 2D-D), seed 42; newest run that timed the model
%   (h100three, else final-h100). \cpu: the timed forecast ran on the CPU (peak GPU memory 0). STS-PredNet: its own one-window-at-a-time rollout (48 forward passes), run final-h100 of 2026-11-13.
% Removed at the user's request: DLinear, NLinear, Residual LinearAR + MLP, the direct Residual LinearAR (2D-D) (not used in the paper); ConvLSTM (no 15-minute run).
% DSwinLSTM: the configuration of the reported runs (candidate 2 of the 15-minute search of 2026-11-13: the search winner at 2400-2600; at 600-800 candidate 12 had the better validation error
%   (1.041 against 1.143) but the same test error at the receivers (1.106 against 1.122, within the seed spread), and the reported runs were kept).
\begingroup
\providecommand{\nil}{--}
\newcommand{\cpu}[1]{#1\rlap{\smash{\textsuperscript{*}}}}
\newcommand{\wall}[1]{#1\rlap{\smash{\textsuperscript{\dag}}}}
\setlength{\tabcolsep}{3pt}
\renewcommand{\arraystretch}{0.96}
% Rotated box, not a float, so that it stays on the page of the appendix heading (a sidewaystable float takes a page of its own).
% No blank lines or \par inside the \rotatebox argument (use \endgraf).
\vspace{8pt}
\noindent\rotatebox{90}{\begin{minipage}{\dimexpr\textheight-2.0cm\relax}
\raggedright
\expandafter\def\csname @captype\endcsname{table}% (inside a box argument, so no \makeatletter)
\caption{Selected hyperparameters, training time, and inference time on the 15-minute task.}
\label{tab:selected-hyperparameters}
\vspace{1pt}
\fontsize{FONT}{LEAD}\selectfont
\begin{tabular}{@{}L{2.45cm}L{0.8cm}L{CWcm}L{CWcm}rr@{}}
\toprule
Model & Var. & 600--800\,MHz & 2400--2600\,MHz & \multicolumn{1}{c}{\begin{tabular}[b]{@{}c@{}}Train\\(min)\end{tabular}} & \multicolumn{1}{c}{\begin{tabular}[b]{@{}c@{}}Infer\\(ms)\end{tabular}} \\
\midrule
'''
tail=r'''\bottomrule
\end{tabular}\endgraf
\vspace{2pt}
{\fontsize{5.9}{6.7}\selectfont
Var.: input variant (1D/2D/4D); 2D-D: one model per horizon. $\eta$/$B$/$\lambda$: learning rate/batch size/weight decay (omitted when 0); $\alpha$: ridge penalty; $h$/$\ell$/$d$/$a$: hidden width/depth/dropout/attention width ($h{=}n{\times}6$: six layers of width $n$); $w$/$f$/$e$/$n$: embedding width/feed-forward width/encoder depth/heads; $m$/$k$/$p$/$s$/$T$: window/kernel/patch/stride/frames; $L$: backbone depth; $c_d$/$h_d$: decoder channels/decoder LSTM width; $q$: Swin depths; $z$/$r$: latent width/mask ratio. Train: median time of one training run on shared hardware ($^\dag$: includes the test evaluation). Infer: time per forecast window, one window at a time, on an idle NVIDIA H100 (rolled-out models produce all horizons in one forecast; $^*$: on the CPU). \nil: unavailable.\endgraf}
\end{minipage}}
\endgroup
'''
Path("latex/selected-hyperparameters-table.tex").write_text((head+rows+tail).replace("FONT",sys.argv[2]).replace("LEAD",sys.argv[3]).replace("CW",sys.argv[4]))
