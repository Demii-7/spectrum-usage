#!/bin/bash
# Get the weights that the demo uses from the paper's Zenodo record. It downloads 26 GB, but keeps only 0.6 GB.
#   demo/get_weights.sh
set -euo pipefail

FILES=${1:-https://zenodo.org/records/25733692/files}
cd "$(dirname "$0")"

for task in 1min 15min; do
  [ $task = 1min ] && horizon=15min || horizon=3h      # the direct models have one checkpoint per horizon
  mkdir -p weights/$task
  echo "getting the $task models"
  # DIMENSIONS/MODEL/seed-42.pt becomes weights/TASK/DIMENSIONS/MODEL.pt
  curl -fL "$FILES/checkpoints-$task.tar" | tar -x -C weights/$task --wildcards --no-wildcards-match-slash \
    --transform "s,^checkpoints/$task/600_800/,," --transform "s,/$horizon/seed-42.pt$,.pt," --transform 's,/seed-42.pt$,.pt,' \
    "checkpoints/$task/600_800/[12]d/*/seed-42.pt" "checkpoints/$task/600_800/2d-direct/*/$horizon/seed-42.pt"
done
echo "done"
