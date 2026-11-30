# cuDNN Kimi Delta Attention

Kimi-K3 uses native JAX Kimi Delta Attention (KDA) by default. On supported
Blackwell GPUs, set `kda_backend=cudnn kda_compute_dtype=bfloat16` to use cuDNN
Frontend for training and prefill. The KDA layer keeps its native JAX
single-token autoregressive path. Full-model autoregressive decoding on
this branch still requires recurrent and convolution state caching.

Use a CUDA environment with cuDNN Frontend exposing
`cudnn.linear_attention.jax_api.kimi_delta_attention`. The GPU integration was
qualified on GB200 with cuDNN Frontend 1.34.0 at commit
[`eabae08`](https://github.com/NVIDIA/cudnn-frontend/tree/eabae08429514410be495b13ced65ec174f8b5e8),
CuTe DSL 4.8.1, and the CUDA JAX image pinned in the two-node example below.
Install the optional dependencies in the GPU runtime. The native backend loads
without cuDNN Frontend.

The adapter accepts BF16 KDA compute, with key and value head dimensions of 64 or
128. MaxText computes Q/K normalization, decay, and beta before calling cuDNN.
Optimized kernels consume one sequence per batch row. Trailing padding is
supported. Use `packing=false`. `kda_chunk_size` controls the native JAX core.

For multiple GPUs, use a named mesh with `tensor` size 1, 2, or 4 and optional
`data` parallelism. The local KDA custom call receives independent heads split
across the tensor axis and batch rows split across the data axis. Every shard
holds its complete sequence and head channels. The corresponding backward call
operates on the same local shard. Other mesh axes must have size 1. Head count
and batch size must divide evenly across their respective axes.

For multiple nodes, keep tensor groups within a homogeneous GPU node and use the
`data` axis across nodes. Multi-process execution requires a Frontend JAX bridge
that supports process-local traced calls under `shard_map`. Each Frontend
invocation takes tensors from one GPU. The GB200 qualification used the bundled
bridge patch with Frontend `eabae08`.
[Download the Frontend bridge patch](patches/cudnn-fe-multinode.patch).

## Two-node GB200 smoke test

This example uses Slurm with Pyxis, two GB200 nodes with four GPUs each, and a
shared filesystem. It runs five optimizer steps on the 53M-parameter synthetic
Kimi-K3 proxy with a sequence length of 1,024 and a global batch of eight.
[Slurm script](examples/cudnn_kda_gb200.sbatch) · [Model config](examples/cudnn_kda_gb200.json)

### Prepare the patched Frontend

From the MaxText root, choose a work directory that both nodes can mount. Clone
Frontend into it, check out the qualified revision and apply the bundled patch.

```sh
KDA_WORK_DIR=/absolute/path/on/shared/storage/kda-gb200
mkdir -p "$KDA_WORK_DIR"
git clone https://github.com/NVIDIA/cudnn-frontend.git "$KDA_WORK_DIR/cudnn-frontend"
git -C "$KDA_WORK_DIR/cudnn-frontend" switch --detach eabae08429514410be495b13ced65ec174f8b5e8
git -C "$KDA_WORK_DIR/cudnn-frontend" apply "$PWD/docs/guides/patches/cudnn-fe-multinode.patch"
```

The batch job builds Frontend on the first node inside the pinned NVIDIA JAX
image. It uses `CMAKE_BUILD_PARALLEL_LEVEL=8` and
`python3 -m pip install --target` to install the patched source and its pinned
Python dependencies into `job-<id>/frontend` on shared storage. Both ranks put
that directory first on `PYTHONPATH` and use JAX and CUDA from the image. The
build node needs access to the pip package index and CMake source dependencies.

### Launch and verify

Submit from the MaxText root with your Slurm account and GB200 partition.

```sh
sbatch --account=YOUR_ACCOUNT --partition=gb200 \
  docs/guides/examples/cudnn_kda_gb200.sbatch "$KDA_WORK_DIR"
```

The script starts one JAX process per node. The first allocated host serves as
the coordinator, and each rank exposes its four local GPUs. The config uses
`num_slices=1`, `ici_tensor_parallelism=4`, `ici_data_parallelism=2`,
`ici_fsdp_parallelism=1`, and `dcn_data_parallelism=1`. Each tensor group stays
within a node. Data parallelism spans the two nodes.

In `$KDA_WORK_DIR/job-<id>/`, `frontend-install.log` records the build. Each
`train-<rank>.log` should report JAX topology `(2, 4, 8)` and the imported
`jax_api.py` path under `job-<id>/frontend`. Check that both
`metrics-<rank>.jsonl` files contain finite losses for steps 0 through 4.
