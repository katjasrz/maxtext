#!/usr/bin/env bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=32
#SBATCH --exclusive
#SBATCH --time=00:25:00
#SBATCH --job-name=kda-gb200-smoke

set -euo pipefail

if [[ $# -ne 1 || ${SLURM_JOB_NUM_NODES:-0} != 2 ]]; then
  echo "Submit from the MaxText root with: sbatch --account=ACCOUNT --partition=gb200 $0 SHARED_DIR" >&2
  exit 2
fi

maxtext_dir=$(realpath "$SLURM_SUBMIT_DIR")
shared_dir=$(realpath "$1")
example_dir=docs/guides/examples
printf "%s  %s\n" "8f4c2fa88f2776cbf2224def199dc76ccb87c7254b324136523e757c7f473c2e" \
  "$shared_dir/cudnn-frontend/python/cudnn/linear_attention/jax_api.py" | sha256sum -c -
job_name="job-$SLURM_JOB_ID"
run_dir="/workspace/kda/$job_name"
mkdir "$shared_dir/$job_name"

JAX_COORDINATOR_IP=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | sed -n '1p')
JAX_COORDINATOR_PORT=$((40000 + SLURM_JOB_ID % 10000))
NNODES=$SLURM_JOB_NUM_NODES
export JAX_COORDINATOR_IP JAX_COORDINATOR_PORT NNODES

container_options=(
  --mpi=none
  --kill-on-bad-exit=1
  --container-image='nvcr.io#nvidia/jax@sha256:e370a80f0b5cfa0e0b157ac8ac7554b7daff6473aabe946e0c386e09d5c75c8a'
  --container-mounts="$maxtext_dir:/workspace/maxtext:ro,$shared_dir:/workspace/kda"
  --container-workdir=/workspace/maxtext
  --no-container-entrypoint
)

# Build the exact unmodified v1.34.0 release into the shared job directory.
srun "${container_options[@]}" --nodes=1 --ntasks=1 --nodelist="$JAX_COORDINATOR_IP" \
  --output="$shared_dir/$job_name/frontend-install.log" bash -c '
set -euo pipefail
run_dir=$1
frontend_source="$run_dir/frontend-source"
mkdir "$frontend_source"
tar -C /workspace/kda/cudnn-frontend --exclude=.git -cf - . | tar -C "$frontend_source" -xf -
CMAKE_BUILD_PARALLEL_LEVEL=8 python3 -m pip install --target "$run_dir/frontend" \
  "nvidia-cutlass-dsl[cu13]==4.8.1" \
  "nvidia-cutlass-dsl-libs-base==4.8.1" "nvidia-cutlass-dsl-libs-core==4.8.1" \
  "nvidia-cutlass-dsl-libs-cu12==4.8.1" "nvidia-cutlass-dsl-libs-cu13==4.8.1" \
  "apache-tvm-ffi==0.1.16" "cuda-bindings==13.5.0" "cuda-pathfinder==1.9.1" \
  "protobuf==7.36.2" "typing-extensions==4.16.0" "$frontend_source"
cmp "$frontend_source/python/cudnn/linear_attention/jax_api.py" \
  "$run_dir/frontend/cudnn/linear_attention/jax_api.py"
' bash "$run_dir"

srun "${container_options[@]}" --nodes=2 --ntasks=2 --ntasks-per-node=1 \
  --container-env=JAX_COORDINATOR_IP,JAX_COORDINATOR_PORT,NNODES \
  --output="$shared_dir/$job_name/train-%t.log" bash -c '
set -euo pipefail
run_dir=$1
config=$2
export NODE_RANK=$SLURM_PROCID CUDA_VISIBLE_DEVICES=0,1,2,3
export PYTHONPATH="$run_dir/frontend:/workspace/maxtext/src:/workspace/maxtext"
export JAX_PLATFORMS=cuda XLA_PYTHON_CLIENT_PREALLOCATE=false DECOUPLE_GCLOUD=TRUE
export JAX_DEFAULT_MATMUL_PRECISION=highest NVTE_FUSED_ATTN=0 NCCL_DEBUG=INFO
export XDG_CACHE_HOME="$run_dir/cache" PYTHONDONTWRITEBYTECODE=1
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
python3 -B - "$run_dir" "$config" <<"PY"
import hashlib
from importlib import metadata
import inspect
import json
import os
from pathlib import Path
import runpy
import sys

import jax

run_dir, config_path = map(Path, sys.argv[1:])
rank = int(os.environ["NODE_RANK"])
coordinator = ":".join((os.environ["JAX_COORDINATOR_IP"], os.environ["JAX_COORDINATOR_PORT"]))
jax.distributed.initialize(
    coordinator_address=coordinator,
    num_processes=int(os.environ["NNODES"]),
    process_id=rank,
    local_device_ids=[0, 1, 2, 3],
)
topology = (jax.process_count(), jax.local_device_count(), jax.device_count())
if topology != (2, 4, 8):
    raise RuntimeError(f"Expected 2 processes, 4 local GPUs, and 8 global GPUs. Got {topology}")

from cudnn.linear_attention import jax_api

expected_bridge = run_dir / "frontend/cudnn/linear_attention/jax_api.py"
if Path(jax_api.__file__).resolve() != expected_bridge.resolve():
    raise RuntimeError(f"Unexpected cuDNN Frontend bridge: {jax_api.__file__}")
bridge_sha = hashlib.sha256(expected_bridge.read_bytes()).hexdigest()
version = metadata.version("nvidia-cudnn-frontend")
if bridge_sha != "8f4c2fa88f2776cbf2224def199dc76ccb87c7254b324136523e757c7f473c2e" or version != "1.34.0":
    raise RuntimeError(f"Expected pristine nvidia-cudnn-frontend 1.34.0, got {version} / {bridge_sha}")
inspect.signature(jax_api.kimi_delta_attention).bind(
    *([None] * 6), initial_state=None, output_final_state=True, scale=1.0,
    use_qk_l2norm_in_kernel=False, use_beta_sigmoid_in_kernel=False, safe_gate=False, gate_domain="log",
)
print(f"Rank {rank}: JAX topology {topology}, Frontend {jax_api.__file__}", flush=True)
print(f"Rank {rank}: unpatched Frontend {version}, bridge sha256={bridge_sha}", flush=True)

config = json.loads(config_path.read_text())
config.update(
    run_name="cudnn-kda-v134-release-smoke",
    base_output_directory=str(run_dir / "output"),
    jax_cache_dir=str(run_dir / "jax-cache"),
    metrics_file=str(run_dir / f"metrics-{rank}.jsonl"),
)
sys.argv = [
    "maxtext.trainers.pre_train.train",
    "/workspace/maxtext/src/maxtext/configs/base.yml",
    *[f"{key}={json.dumps(value)}" for key, value in config.items()],
]
runpy.run_module("maxtext.trainers.pre_train.train", run_name="__main__")
PY
' bash "$run_dir" "/workspace/maxtext/$example_dir/cudnn_kda_gb200.json"
