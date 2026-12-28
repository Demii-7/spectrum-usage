import sys, os, json, io, csv, re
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
    keys += [k for k in ls(f"direct-tuning/15min/{band}/") if re.search(r"/finals/h\d+/seed-\d+\.json$", k)]
def flat(d, pre=""):
    for k,v in d.items():
        if isinstance(v, dict): yield from flat(v, pre+k+".")
        else: yield pre+k, v
def one(k):
    r=json.loads(c.get_object(Bucket="spectrum", Key=k)["Body"].read())
    f=dict(flat(r))
    g=lambda pat: next((v for kk,v in f.items() if re.search(pat, kk)), None)
    parts=k.split("/")
    direct = parts[0]=="direct-tuning"
    row={"key":k,"band":parts[2],"rep":("2d-d" if direct else parts[3]),"model":(parts[3] if direct else parts[4]),"horizon":(parts[5][1:] if direct else ""),
         "seed":r.get("seed"),"ok":r.get("ok"),"train_s":g(r"training_duration_sec$|train_seconds$|training_seconds$"),"epochs":g(r"epochs_completed$"),
         "gpu":g(r"gpu_name$"),"shared":g(r"gpu_shared$"),"infer_ms":g(r"inference_ms_per_sample$"),"wall":r.get("wall_seconds"),
         "params_total":g(r"parameters_total$"),"hyper":r.get("hyperparameters"),"cand":r.get("candidate_id"),
         "model_cfg":g(r"model_config_json$"),"train_cfg":g(r"train_config_json$"),"p":json.dumps(r.get("params")) if isinstance(r.get("params"),dict) else ""}
    if r.get("seed")==42 and not direct: row["allkeys"]=";".join(sorted(f))[:1500]
    return row
with ThreadPoolExecutor(32) as ex: rows=list(ex.map(one, keys))
w=csv.DictWriter(sys.stdout, fieldnames=["key","band","rep","model","horizon","seed","ok","train_s","epochs","gpu","shared","infer_ms","wall","params_total","hyper","cand","model_cfg","train_cfg","p","allkeys"])
w.writeheader(); [w.writerow(r) for r in rows]
