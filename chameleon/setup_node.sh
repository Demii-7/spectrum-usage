#!/usr/bin/env bash
# Prepare one node: Docker with GPU support.
#   setup_node.sh NODE_IP ...      private addresses of all the nodes
set -euo pipefail
export DEBIAN_FRONTEND=noninteractive NEEDRESTART_SUSPEND=1
apt="sudo -E apt-get -o DPkg::Lock::Timeout=300 -qq"

$apt update
$apt install -y curl gnupg jq >/dev/null
# Pin the version: encrypted networks fail between nodes with different Docker versions.
command -v docker >/dev/null || curl -fsSL https://get.docker.com/ | sudo -E VERSION=29.1.3 sh >/dev/null 2>&1
if command -v nvidia-smi >/dev/null && ! command -v nvidia-ctk >/dev/null; then
  repo=https://nvidia.github.io/libnvidia-container
  key=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
  curl -fsSL $repo/gpgkey | sudo gpg --dearmor --yes -o $key
  curl -fsSL $repo/stable/deb/nvidia-container-toolkit.list | sed "s#deb https://#deb [signed-by=$key] https://#" |
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list >/dev/null
  $apt update
  $apt install -y nvidia-container-toolkit >/dev/null
  sudo nvidia-ctk runtime configure --runtime=docker >/dev/null 2>&1
  # keep containers from losing their GPUs: https://github.com/NVIDIA/nvidia-container-toolkit/issues/48
  sudo jq '. + {"exec-opts": ["native.cgroupdriver=cgroupfs"]}' /etc/docker/daemon.json | sudo tee /etc/docker/daemon.json.tmp >/dev/null
  sudo mv /etc/docker/daemon.json.tmp /etc/docker/daemon.json
  sudo systemctl restart docker
fi

# If the image has a firewall, let the nodes of this cluster (and nobody else) through.
if sudo firewall-cmd --state >/dev/null 2>&1; then
  for ip in "$@"; do sudo firewall-cmd -q --zone=trusted --add-source="$ip"; done
fi
echo "$(hostname): ready"
