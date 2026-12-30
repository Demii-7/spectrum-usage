#!/usr/bin/env bash
# Start Ray on one node, from the spectrum-ray image (see the Dockerfile). Running it again restarts Ray, which stops any running jobs. MinIO keeps running.
#   start_ray.sh head HEAD_IP PASSWORD            on the first node, before the others; starts MinIO with this password too
#   start_ray.sh worker HEAD_IP PASSWORD TOKEN    on every node, including the first; TOKEN: docker swarm join-token -q worker
#
# Ray has no password, so its ports stay inside a private, encrypted Docker network between the nodes. Only the Ray dashboard (8265)
# and the MinIO console (9001) are available outside it, and only on the first node itself (127.0.0.1).
set -euo pipefail
role=$1 head=$2 password=$3 token=${4:-}
repo=$(cd "$(dirname "$0")/.." && pwd)
docker="sudo docker"

if [[ $($docker info -f '{{.Swarm.LocalNodeState}}') != active ]]; then
  if [[ $role == head ]]; then
    $docker swarm init --advertise-addr "$head" >/dev/null
  else
    $docker swarm join --token "$token" "$head:2377" >/dev/null
  fi
fi
if [[ $role == head ]] && ! $docker network inspect ray >/dev/null 2>&1; then
  $docker network create -d overlay --attachable --opt encrypted --subnet 10.242.0.0/16 ray >/dev/null
fi

if [[ $role == head ]] && ! $docker inspect minio >/dev/null 2>&1; then
  mkdir -p "$repo/work/results"
  $docker run -d --restart unless-stopped --network ray --name minio --user 0:0 --entrypoint minio -p 127.0.0.1:9001:9001 -v minio_data:/data -v "$repo/work/results:/results" \
    -e MINIO_ROOT_USER=spectrum -e MINIO_ROOT_PASSWORD="$password" \
    bitnamilegacy/minio:2025.4.22-debian-12-r0 server /data --console-address :9001 >/dev/null
  until $docker exec minio mc alias set local http://127.0.0.1:9000 spectrum "$password" >/dev/null 2>&1; do sleep 2; done
  $docker exec minio mc mb --quiet --ignore-existing local/spectrum local/archives >/dev/null
fi

common=(-d --restart unless-stopped --network ray --shm-size "$(awk '/MemTotal/ {print int($2 * 0.35)}' /proc/meminfo)k"
        -v "$repo:$repo" -w "$repo" -v "$HOME/.cache/huggingface:/root/.cache/huggingface"
        -e SPECTRUM_S3_ENDPOINT_URL=http://minio:9000 -e SPECTRUM_AWS_ACCESS_KEY_ID=spectrum -e SPECTRUM_AWS_SECRET_ACCESS_KEY="$password"
        -e AWS_ENDPOINT_URL=http://minio:9000 -e AWS_ACCESS_KEY_ID=spectrum -e AWS_SECRET_ACCESS_KEY="$password" -e AWS_DEFAULT_REGION=us-east-1
        -e PYTHONPATH="$repo" -e RAY_API_SERVER_ADDRESS=http://127.0.0.1:8265)
address='$(hostname -I | tr " " "\n" | grep "^10\.242\.")'      # this container's address on the private network
$docker rm -f "ray-$role" >/dev/null 2>&1 || true
if [[ $role == head ]]; then
  $docker run "${common[@]}" --name ray-head --hostname ray-head -p 127.0.0.1:8265:8265 spectrum-ray bash -c \
    "exec ray start --head --node-ip-address=$address --dashboard-host=0.0.0.0 --num-cpus=0 --num-gpus=0 --object-store-memory=1000000000 --block" >/dev/null
else
  gpus=$(nvidia-smi -L 2>/dev/null | wc -l || true)
  [[ $gpus -gt 0 ]] && common+=(--gpus all)
  $docker run "${common[@]}" --name ray-worker --hostname "$(hostname)" spectrum-ray bash -c \
    "until ray health-check --address ray-head:6379 2>/dev/null; do sleep 3; done
     exec ray start --address=ray-head:6379 --node-ip-address=$address --num-gpus=${NUM_GPUS:-$gpus} --block" >/dev/null
fi
echo "$(hostname): ray $role started"
