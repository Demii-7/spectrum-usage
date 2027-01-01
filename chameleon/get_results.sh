#!/usr/bin/env bash
# Copy results from MinIO to work/results/ on the first node. For example: get_results.sh my-comparison
set -euo pipefail
sudo docker exec minio mc mirror --quiet --overwrite "local/spectrum/$1" "/results/$1"
echo "copied to $(cd "$(dirname "$0")/.." && pwd)/work/results/$1"
