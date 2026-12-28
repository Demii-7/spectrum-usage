import sys, os, json, re, csv
sys.path.insert(0, "/workspace/spectrum-usage"); os.chdir("/workspace/spectrum-usage")
from training.ray.storage import spectrum_s3_client
from concurrent.futures import ThreadPoolExecutor
c = spectrum_s3_client()
def ls(p):
    out=[]
    for page in c.get_paginator("list_objects_v2").paginate(Bucket="spectrum", Prefix=p):
        out += [o["Key"] for o in page.get("Contents", [])]
    return out
keys=[]
for band in ("600_800","2400_2600"):
    for p in (f"tuning/powder15/{band}/", f"tuning/powder15_4d/{band}/"):
        keys += [k for k in ls(p) if re.search(r"/final/seed-\d+\.json$", k)]
def flat(d, pre=""):
    for k,v in d.items():
        if isinstance(v, dict): yield from flat(v, pre+k+".")
        else: yield pre+k, v
first=[True]
def one(k):
    r=json.loads(c.get_object(Bucket="spectrum", Key=k)["Body"].read())
    row={"band":k.split("/")[2],"rep":k.split("/")[3],"model":k.split("/")[4],"seed":r.get("seed"),"wall":r.get("wall_seconds"),"hyper":r.get("hyperparameters"),
         "params":json.dumps(r.get("parameters")) if isinstance(r.get("parameters"),dict) else ""}
    try:
        m=json.loads(c.get_object(Bucket="spectrum", Key=r["meta_key"])["Body"].read()); f=dict(flat(m))
        g=lambda pat: next((v for kk,v in f.items() if re.search(pat, kk)), None)
        row.update(train_s=g(r"training_duration_sec$|train_seconds$|training_seconds$|duration"), epochs=g(r"epochs_completed$|epochs_run$"), gpu=g(r"gpu_name$"), ptotal=g(r"parameters_total$"))
        if first[0]: first[0]=False; row["metakeys"]=";".join(k for k in sorted(f) if not k.startswith("config."))[:1200]
    except Exception as e: row["train_s"]="ERR "+str(e)[:60]
    return row
with ThreadPoolExecutor(32) as ex: rows=list(ex.map(one, keys))
w=csv.DictWriter(sys.stdout, fieldnames=["band","rep","model","seed","wall","hyper","params","train_s","epochs","gpu","ptotal","metakeys"]); w.writeheader(); [w.writerow(r) for r in rows]
