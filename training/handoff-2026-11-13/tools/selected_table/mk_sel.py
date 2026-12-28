import pandas as pd, re, sys
from pathlib import Path
S=Path(sys.argv[1])
old=(S/"selected-hyperparameters-table.old.tex").read_text().splitlines()
rows=[]; cur=None
for l in old:
    if l.count(" & ")==5 and l.rstrip().endswith("\\\\") and not l.startswith("Model"):
        c=[x.strip() for x in l.rstrip()[:-2].split(" & ")]
        if c[0]: cur=c[0]
        if cur=="DSwin LSTM-I": cur="DSwinLSTM"
        rows.append([cur,c[1],c[3],c[5]])
drop={"DLinear","NLinear","Residual LinearAR + MLP","ConvLSTM"}
rows=[r for r in rows if r[0] not in drop]
rows=[r for r in rows if not (r[0]=="Residual LinearAR" and r[1]=="2D-D")]   # the direct variant is not in the per-horizon tables
A="\\,\\allowbreak "
def setrow(name,var,a,b):
    for r in rows:
        if r[0]==name and r[1]==var: r[2],r[3]=a,b; return
    rows.append([name,var,a,b])
setrow("Residual ConvLSTM","4D", f"$h{{=}}[16,32],{A}c_d{{=}}16,{A}h_d{{=}}64,{A}d{{=}}.1$; $\\eta{{=}}1.5\\mathrm{{e}}{{-}}4,{A}B{{=}}1,{A}\\lambda{{=}}1\\mathrm{{e}}{{-}}4$",
       f"$h{{=}}16,{A}c_d{{=}}16,{A}h_d{{=}}64,{A}d{{=}}.1$; $\\eta{{=}}1.2\\mathrm{{e}}{{-}}5,{A}B{{=}}1,{A}\\lambda{{=}}1\\mathrm{{e}}{{-}}4$")
setrow("DSwinLSTM","4D", f"$w{{=}}32,{A}q{{=}}1221$; $\\eta{{=}}1\\mathrm{{e}}{{-}}4,{A}B{{=}}2$", f"$w{{=}}32,{A}q{{=}}1221$; $\\eta{{=}}1.5\\mathrm{{e}}{{-}}4,{A}B{{=}}1$")
tl=f"$z{{=}}32,{A}r{{=}}.2$; $\\eta{{=}}2.2\\mathrm{{e}}{{-}}4,{A}B{{=}}64$"
# order: insert TSS-LCD after STS-PredNet
out=[]
for r in rows:
    out.append(r)
    if r[0]=="STS-PredNet": out.append(["TSS-LCD","4D",tl,tl])
rows=out
key={("LinearAR","1D"):("1d","linearar1d"),("LinearAR","2D"):("2d","linearar2d"),("LinearAR","4D"):("4d","linearar4d"),
("Residual LinearAR","1D"):("1d","residuallinearar1d"),("Residual LinearAR","2D"):("2d","residuallinearar2d"),("Residual LinearAR","4D"):("4d","residuallinearar4d"),("Residual LinearAR","2D-D"):("2d-d","residuallinearar2d"),
("LSTM","1D"):("1d","vanillalstm1d"),("LSTM","2D"):("2d","vanillalstm"),("Residual LSTM","1D"):("1d","residualvanillalstm"),("Residual LSTM","2D"):("2d","residualvanillalstm"),
("TCN","2D"):("2d","temporalconvnet"),("LSTMAttn","2D"):("2d","lstmattn"),("Autoformer-CSA","2D"):("2d","autoformer_csa"),("Residual ConvLSTM","4D"):("4d","residualconvlstm"),
("DSwinLSTM","4D"):("4d","dswinlstm_i"),("3D-SwinSTB","2D-D"):("2d-d","deepspred2d"),("STS-PredNet","4D"):("4d","stsprednet"),("TSS-LCD","4D"):("4d","tsslcd_tuned"),
("TimeRAN","2D-D"):("2d-d","timeran_lp"),("MOMENT","2D-D"):("2d-d","moment_lp"),("OFA","2D-D"):("2d-d","ofa"),("Time-LLM","2D-D"):("2d-d","timellm"),("PatchTST","2D-D"):("2d-d","patchtst"),("RevIN-MLP","2D-D"):("2d-d","revinmlp")}
fin=pd.read_csv(S/"finals15.csv"); fin=fin[(fin.rep=="2d-d")&fin.horizon.isin([4,12,24])]; rol=pd.read_csv(S/"rolled15.csv"); rol["train_s"]=pd.to_numeric(rol.train_s,errors="coerce")
tim=pd.read_csv("evaluation/results/inference_timing_h100.csv"); tim=tim[tim.ok.astype(bool)&(tim.requested_batch==1)]
tss=pd.read_csv("evaluation/results/tsslcd_config_timings.csv")
def fmt(x):
    if x is None or pd.isna(x): return "\\nil"
    return f"{x:.2f}" if x<1 else (f"{x:.1f}" if x<100 else f"{x:.0f}")
log=[]
def train(rep,m):
    if m=="tsslcd_tuned":
        t=tss[(tss.resolution=="15min")&(tss.setting=="tuned winner")].training_seconds_total.median()/60; return fmt(t)
    if rep=="2d-d":
        return fmt(fin[fin.model==m].train_s.median()/60)
    r=rol[(rol.rep==rep)&(rol.model==m)]
    if r.train_s.notna().any(): return fmt(r.train_s.median()/60)
    return "\\wall{"+fmt(r.wall.median()/60)+"}"
def infer(rep,m):
    if m=="tsslcd_tuned": t=tim[tim.model==m]
    elif rep=="2d-d": t=tim[(tim.source=="direct")&(tim.resolution=="15min")&(tim.model==m)]
    elif rep=="4d": t=tim[(tim.source=="p15tuned4d")&(tim.model==m)]
    else: t=tim[(tim.source=="p15tuned")&(tim.rep==rep)&(tim.model==m)]
    t=t[t.ms_per_window.notna()]
    if not len(t): log.append(("noinfer",rep,m)); return "\\nil"
    run=[r for r in ("h100three","final-h100","h100") if (t.run==r).any()][0]; t=t[t.run==run]
    v=fmt(t.ms_per_window.median()); log.append((rep,m,run,len(t),v,t.peak_gpu_mb.max()))
    return "\\cpu{"+v+"}" if (t.peak_gpu_mb.fillna(0).max()==0) else v
lines=[]; prev=None
for name,var,a,b in rows:
    rep,m=key[(name,var)]
    lines.append(f"{name if name!=prev else ''} & {var} & {a} & {b} & {train(rep,m)} & {infer(rep,m)} \\\\"); prev=name
(S/"sel_rows.tex").write_text("\n".join(lines)+"\n")
for l in log: print(l)
print(len(lines))
for l in lines: print(l[:40].ljust(42), l.split(" & ")[-2], "|", l.split(" & ")[-1])
