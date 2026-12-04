# cuDNN Kimi Delta Attention

Kimi-K3 uses native JAX Kimi Delta Attention (KDA) by default. On supported
Blackwell GPUs, set `kda_backend=cudnn kda_compute_dtype=bfloat16` to use cuDNN
Frontend for training and prefill. The KDA layer keeps its native JAX
single-token autoregressive path. Full-model autoregressive decoding on
this branch still requires recurrent and convolution state caching.

Use a CUDA environment with cuDNN Frontend exposing
`cudnn.linear_attention.jax_api.kimi_delta_attention`. The two-node GB200 smoke
test used the published cuDNN Frontend v1.34.0 release at commit `a2e1aec`,
CuTe DSL 4.8.1, and the CUDA JAX image pinned in the example below.
[cuDNN Frontend v1.34.0 release](https://github.com/NVIDIA/cudnn-frontend/releases/tag/v1.34.0).
Install the optional dependencies in the GPU runtime. The native backend loads
without cuDNN Frontend.

The adapter accepts BF16 KDA compute, with key and value head dimensions of 64 or
128. MaxText computes Q/K normalization, decay, and beta before calling cuDNN.
Optimized kernels consume one sequence per batch row. Trailing padding is
supported. Use `packing=false`. `kda_chunk_size` controls the native JAX core.

For multiple GPUs, use a named mesh covering all JAX devices. The `tensor` axis
partitions attention heads. The head count must be divisible by the tensor axis
size. Kimi-K3's 96 heads give 12 heads per shard with `tensor=8`. KDA partitions
batch rows across `data`, `fsdp`, `fsdp_transpose`, and `expert`, following
MaxText's default attention batch layout. The batch size must be divisible by
the product of those axes' sizes. Each local forward and backward call receives
complete sequences and head channels. Other mesh axes must have size 1.

For multiple nodes, keep tensor groups within a homogeneous GPU node and use the
`data` axis across nodes. Each Frontend invocation under `shard_map` takes
tensors from one GPU. The example below uses the unmodified v1.34.0 release for
this multi-process configuration.

## Two-node GB200 smoke test

This example uses Slurm with Pyxis, two GB200 nodes with four GPUs each, and a
shared filesystem. It runs five optimizer steps on the 53M-parameter synthetic
Kimi-K3 proxy with a sequence length of 1,024 and a global batch of eight.
[Slurm script](examples/cudnn_kda_gb200.sbatch) · [Model config](examples/cudnn_kda_gb200.json)

### Prepare cuDNN Frontend

From the MaxText root, choose a work directory that both nodes can mount and
clone the `v1.34.0` release into it.

```sh
KDA_WORK_DIR=/absolute/path/on/shared/storage/kda-gb200
mkdir -p "$KDA_WORK_DIR"
git clone --depth=1 --branch v1.34.0 https://github.com/NVIDIA/cudnn-frontend.git \
  "$KDA_WORK_DIR/cudnn-frontend"
```

The batch job builds Frontend on the first node inside the pinned NVIDIA JAX
image. It uses `CMAKE_BUILD_PARALLEL_LEVEL=8` and
`python3 -m pip install --target` to install the release source and its pinned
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
`train-<rank>.log` should report JAX topology `(2, 4, 8)` and Frontend `1.34.0`.
The script verifies that each rank imports `jax_api.py` from the shared
installation and that its checksum matches the release. Check that both
`metrics-<rank>.jsonl` files contain finite loss and gradient norms for steps 0
through 4.
