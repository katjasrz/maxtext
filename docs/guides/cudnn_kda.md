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
CuTe DSL 4.8.1, and CUDA JAX 0.11.2.dev20260904 with jaxlib 0.11.2.dev20261013.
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

Run the following command from the MaxText root to apply the patch to a separate
cuDNN Frontend checkout at `eabae08`. Then install the patched Frontend Python
package in the GPU runtime on each node.

```sh
git -C /path/to/cudnn-frontend apply "$PWD/docs/guides/patches/cudnn-fe-multinode.patch"
```
