#!/usr/bin/env bash
# Run a ray command on the cluster, from the first node. For example: ray.sh status, ray.sh job list
exec sudo docker exec ray-head ray "$@"
