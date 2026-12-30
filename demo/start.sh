#!/bin/bash
# Install and start the demo on a POWDER fixed endpoint. It is safe to run again; that starts a new recording.
#   demo/start.sh SITE      for example: demo/start.sh moran
set -euo pipefail

SITE=${1:-$(hostname -s)}
REPO=$(cd "$(dirname "$0")/.." && pwd)
WORK=/local/demo                       # packages, recordings and the setup log
sudo mkdir -p $WORK
sudo chown "$(id -u)" $WORK
exec > >(tee -a $WORK/setup.log) 2>&1
echo "$(date -u +%FT%TZ) setting up"

if [ ! -e $WORK/radio-installed ]; then
  export DEBIAN_FRONTEND=noninteractive
  sudo apt-get -o DPkg::Lock::Timeout=300 update
  sudo -E apt-get -o DPkg::Lock::Timeout=300 -y install python3-numpy python3-scipy python3-uhd python3-venv uhd-host
  # the folder of this program depends on the Ubuntu version
  sudo python3 "$(dpkg -L uhd-host | grep -m1 'uhd_images_downloader\.py$')" --types b2xx
  touch $WORK/radio-installed
fi

# one service for the radio, one for the forecasts; stop the ones from an earlier start
for unit in demo-radio demo-forecast; do
  sudo systemctl stop $unit 2>/dev/null || true
  sudo systemctl reset-failed $unit 2>/dev/null || true
done

OUT=$WORK/recordings/$(date -u +%Y%m%dT%H%M%SZ)
# the radio settings of the training data; --overwrite lets a restarted radio add to the same recording
sudo systemd-run --unit=demo-radio --working-directory="$REPO" -p Restart=on-failure -p RestartSec=30 -E PYTHONUNBUFFERED=1 -E HOME=/root \
  python3 collection/collect_spectrum.py --site POWDER \
    --gain 25 --sample-rate 30.72e6 --bandwidth 30.72e6 --sample-seconds 0.2 \
    --tune-step-mhz 10 --center-notch-mhz 0.5 --dc-offset-mhz 0 \
    --bands 600:800 --duration-minutes 44640 --output-dir "$OUT" --overwrite
echo "$(date -u +%FT%TZ) started the radio: the first forecast needs 60 minutes of data"

# the models need more packages: install them while the radio records
if [ ! -e $WORK/models-installed ]; then
  python3 -m venv $WORK/env
  $WORK/env/bin/pip install -r "$REPO/demo/requirements.txt"
  $WORK/env/bin/pip install --no-deps momentfm==0.1.4   # for TimeRAN; it pins older versions of packages that work in newer ones too
  touch $WORK/models-installed
fi
sudo systemd-run --unit=demo-forecast --working-directory="$REPO" -p Restart=on-failure -p RestartSec=30 -p Nice=10 -E HOME=/root -E HF_HOME=$WORK/huggingface \
  $WORK/env/bin/python demo/forecast.py --csv "$OUT/600_800/power_1mhz_avg_per_minute.csv" --site "$SITE"
echo "$(date -u +%FT%TZ) started the forecasts"
