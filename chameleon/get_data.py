"""Get the measurements and checkpoints from Zenodo, through the cluster's MinIO. Runs in the Ray containers.

    get_data.py download FILE ...    on the first node: download, check, and put the files in MinIO
    get_data.py unpack FILE ...      on every node: unpack the files from MinIO into the repository
"""
import hashlib, json, os, socket, subprocess, sys, tarfile, time, urllib.request
from pathlib import Path

import boto3

RECORD = os.environ.get("ZENODO_RECORD", "25733692")
BUCKET = "archives"
REPO = Path(__file__).resolve().parents[1]
s3 = boto3.client("s3")


def download(name):
    if any(item["Key"] == name for item in s3.list_objects_v2(Bucket=BUCKET).get("Contents", [])):
        return
    record = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{RECORD}", timeout=60))
    info = next(f for f in record["files"] if f["key"] == name)
    path = REPO / "work" / name
    path.parent.mkdir(exist_ok=True)
    for _ in range(20):                                          # continue where it stopped
        start = path.stat().st_size if path.exists() else 0
        if start >= info["size"]:
            break
        try:
            request = urllib.request.Request(f"https://zenodo.org/records/{RECORD}/files/{name}?download=1", headers={"Range": f"bytes={start}-"})
            with urllib.request.urlopen(request, timeout=60) as source, open(path, "ab" if source.status == 206 else "wb") as out:
                while chunk := source.read(1 << 20):
                    out.write(chunk)
        except OSError as error:
            print(f"{name}: {error}, trying again", flush=True)
            time.sleep(15)
    with open(path, "rb") as f:
        checksum = hashlib.file_digest(f, "md5").hexdigest()
    if info["checksum"] != f"md5:{checksum}":
        path.unlink()
        sys.exit(f"{name} is incomplete or damaged. Run this again.")
    s3.upload_file(str(path), BUCKET, name)
    path.unlink()


def unpack(name):
    done = REPO / "work" / f".unpacked-{name}"
    if not done.exists():
        with tarfile.open(fileobj=s3.get_object(Bucket=BUCKET, Key=name)["Body"], mode="r|*") as archive:
            archive.extractall(REPO, filter="data")
        done.parent.mkdir(exist_ok=True)
        done.touch()


action = {"download": download, "unpack": unpack}[sys.argv[1]]
for name in sys.argv[2:]:
    action(name)
if action is unpack:
    subprocess.run([sys.executable, REPO / "data" / "link_files.py"], check=True, stdout=subprocess.DEVNULL)
print(f"{socket.gethostname()}: {sys.argv[1]} finished")
