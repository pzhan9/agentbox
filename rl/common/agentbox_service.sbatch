#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# A standalone AgentBox container pool for the RL examples (mode A).
#
# Runs `python -m agentbox.applications.container_pool serve` on a small node:
# it submits a Slurm array
# of AgentBox workers (with SLURM_CGROUP_DELEGATE=1, for per-box cgroups), sets up
# every worker with rl.common.task_provisioner (prebuilt SIFs, overlays, cgroup caps,
# private networks), serves its REST API, and writes the service's URL and token to
# SERVICE_FILE. RL jobs lease containers through it
# (AGENTBOX_CONTAINER_POOL_FILE for the TitanRL recipes).
#
# Usage (override any variable on the command line):
#   sbatch --account=<acct> --qos=<qos> \
#     --export=ALL,SERVICE_FILE=/shared/run1.service.json,VENV=/shared/venv-x86,SIF_DIR=/shared/sif,NUM_WORKERS=8 \
#     rl/common/agentbox_service.sbatch
#
# Start it together with the RL job, one service per run. It stops on `scancel`, or
# after IDLE_TIMEOUT seconds without requests (keep it above the RL job's longest phase
# without sandbox calls); it then stops every box, cancels the workers, and removes
# SERVICE_FILE. Submit from the repo root (or set REPO). The venv must match the workers' architecture; RL jobs only speak HTTP to the
# service, so their environment is independent of it.

#SBATCH --job-name=agentbox-service
#SBATCH --partition=cpu_x86
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=2-00:00:00
#SBATCH --signal=B:TERM@120
#SBATCH --output=agentbox-service-%j.log

set -euo pipefail

: "${SERVICE_FILE:?set SERVICE_FILE to the service file path (shared storage)}"
: "${VENV:?set VENV to a worker-architecture venv with agentbox installed}"
: "${SIF_DIR:?set SIF_DIR to the SIFs built by rl/common/build_images.py}"
# sbatch runs a copy of this script, so locate the repo from the submit directory.
REPO="${REPO:-${SLURM_SUBMIT_DIR:-$PWD}}"
NUM_WORKERS="${NUM_WORKERS:-8}"
BOXES_PER_WORKER="${BOXES_PER_WORKER:-64}"
WORKER_PARTITION="${WORKER_PARTITION:-cpu_x86}"
WORKER_CPUS="${WORKER_CPUS:-192}"
WORKER_MEM="${WORKER_MEM:-0}"
WHOLE_NODE="${WHOLE_NODE:-1}"
# Keep workers within this job's lifetime.
WORKER_TIME="${WORKER_TIME:-2-00:00:00}"
WORKER_ACCOUNT="${WORKER_ACCOUNT:-${SLURM_JOB_ACCOUNT:-}}"
WORKER_QOS="${WORKER_QOS:-${SLURM_JOB_QOS:-}}"
IDLE_TIMEOUT="${IDLE_TIMEOUT:-3600}"
STARTUP_TIMEOUT="${STARTUP_TIMEOUT:-21600}"
# Keyword arguments of rl.common.task_provisioner.TaskProvisioner, as JSON.
PROVISIONER_KWARGS="${PROVISIONER_KWARGS:-$(python3 -c 'import json, sys; print(json.dumps({"sif_dir": sys.argv[1]}))' "$SIF_DIR")}"

# Interactive shells often export a forward proxy (and UCX settings) that compute
# nodes cannot use; the workers inherit this environment.
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY no_proxy NO_PROXY
unset UCX_TLS UCX_NET_DEVICES UCX_VFS_ENABLE
# The service imports rl.common.task_provisioner (and the workers unpickle it).
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
# A file left by an earlier run would point clients at a dead service.
rm -f -- "$SERVICE_FILE"

args=(
  serve --manager slurm
  --num-workers "$NUM_WORKERS"
  --partition "$WORKER_PARTITION"
  --cpus-per-task "$WORKER_CPUS"
  --mem "$WORKER_MEM"
  --time "$WORKER_TIME"
  --python-exe "$VENV/bin/python"
  --provision-hooks rl.common.task_provisioner:TaskProvisioner
  --provision-hooks-kwargs "$PROVISIONER_KWARGS"
  --max-containers-per-host "$BOXES_PER_WORKER"
  --service-file "$SERVICE_FILE"
  --idle-timeout "$IDLE_TIMEOUT"
  --startup-timeout "$STARTUP_TIMEOUT"
)
[ "$WHOLE_NODE" = 1 ] && args+=(--whole-node)
[ -n "$WORKER_ACCOUNT" ] && args+=(--account "$WORKER_ACCOUNT")
[ -n "$WORKER_QOS" ] && args+=(--qos "$WORKER_QOS")

exec "$VENV/bin/python" -m agentbox.applications.container_pool "${args[@]}"
