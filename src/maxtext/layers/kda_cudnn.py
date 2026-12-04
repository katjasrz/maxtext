# Copyright 2026 Google LLC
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

"""Head- and batch-sharded cuDNN FE KDA adapter for MaxText's already normalized inputs.

The optional FE dependency is imported only when this backend is selected.
cuDNN owns the JAX custom call and reverse-mode derivative. No host callbacks
or tensor framework conversions are used. Autoregressive decoding stays in JAX.
"""

import math

import jax
import jax.numpy as jnp


# Match MaxText's default activation_batch_attn axis order.
_BATCH_MESH_AXES = ("data", "fsdp", "fsdp_transpose", "expert")


def _local_cudnn_chunk(query, key, value, g, beta, initial_state, compute_dtype, output_final_state):
  """Return BTHV outputs and FP32 BHKV state from the FE packed-THD API.

  q is already scaled by 1/sqrt(K); gates are natural-log decays and beta is
  already sigmoid-transformed. Each batch row is a separate sequence, including
  trailing padding with zero decay and beta. Sequence packing is unsupported,
  matching the native MaxText KDA layer.
  """
  if jnp.dtype(compute_dtype) != jnp.bfloat16:
    raise ValueError("cuDNN KDA requires kda_compute_dtype=bfloat16; no implicit precision change")
  b, t, h, d = query.shape
  dv = value.shape[-1]
  if d not in (64, 128) or dv not in (64, 128):
    raise ValueError("cuDNN KDA requires key/value head dimensions 64 or 128")
  if key.shape != query.shape or value.shape != (b, t, h, dv) or g.shape != query.shape or beta.shape != (b, t, h):
    raise ValueError("cuDNN KDA requires matching BTHD q/k/g, BTHV value and BTH beta")
  if initial_state is not None and initial_state.shape != (b, h, d, dv):
    raise ValueError("initial_state must have shape BHKV")
  try:
    from cudnn.linear_attention.jax_api import kimi_delta_attention
  except ImportError as exc:
    raise ImportError(
        "kda_backend=cudnn requires cuDNN Frontend with the JAX KDA API and its CUDA/CuTe DSL dependencies. "
        "See docs/guides/cudnn_kda.md."
    ) from exc

  q, k, v = (x.astype(compute_dtype).reshape(b * t, h, x.shape[-1]) for x in (query, key, value))
  cu = jnp.arange(b + 1, dtype=jnp.int32) * t
  state = None if initial_state is None else jnp.swapaxes(initial_state.astype(jnp.float32), -1, -2)
  o, final = kimi_delta_attention(
      q,
      k,
      v,
      g.astype(jnp.float32).reshape(b * t, h, d),
      beta.astype(jnp.float32).reshape(b * t, h),
      cu,
      initial_state=state,
      output_final_state=output_final_state,
      scale=1.0,
      use_qk_l2norm_in_kernel=False,
      use_beta_sigmoid_in_kernel=False,
      safe_gate=False,
      gate_domain="log",
  )
  final = None if final is None else jnp.swapaxes(final, -1, -2).astype(jnp.float32)
  return o.reshape(b, t, h, dv).astype(query.dtype), final


def cudnn_chunk_kimi_delta_rule(
    query, key, value, g, beta, *, initial_state=None, compute_dtype=jnp.bfloat16, output_final_state=True
):
  """Run cuDNN locally, or partition independent heads and batch rows across GPUs.

  output_final_state is static under jit; False returns (output, None) without
  materializing a final-state output. Internal recurrence is always computed.

  The sequence and head-channel dimensions remain local and complete. An explicit
  shard_map keeps the opaque FE custom call from gathering the global tensors on
  every GPU. Its reverse-mode transform also runs the FE backward per local head.
  Tensor parallelism partitions heads. Data, FSDP, and expert mesh axes
  partition batch rows.
  Sequence/channel parallelism remains unsupported.
  """
  if jax.device_count() == 1:
    return _local_cudnn_chunk(query, key, value, g, beta, initial_state, compute_dtype, output_final_state)
  mesh = jax.sharding.get_abstract_mesh()
  if mesh.empty or "tensor" not in mesh.shape:
    raise NotImplementedError("Multi-GPU cuDNN KDA requires an active named tensor mesh")
  unsupported_axes = tuple(
      axis for axis, size in mesh.shape.items() if size != 1 and axis not in ("tensor", *_BATCH_MESH_AXES)
  )
  if unsupported_axes:
    raise NotImplementedError(f"cuDNN KDA does not support sharding over mesh axes {unsupported_axes}")
  if mesh.size != jax.device_count():
    raise NotImplementedError("cuDNN KDA requires a mesh covering all GPUs")
  if query.shape[2] % mesh.shape["tensor"]:
    raise ValueError("KDA heads must divide evenly across the tensor mesh")
  batch_axes = tuple(axis for axis in _BATCH_MESH_AXES if axis in mesh.shape)
  batch_shards = math.prod(mesh.shape[axis] for axis in batch_axes)
  if query.shape[0] % batch_shards:
    raise ValueError(f"KDA batch must divide evenly across mesh axes {batch_axes} ({batch_shards} shards)")
  batch_partition = batch_axes or None
  P = jax.sharding.PartitionSpec
  q_spec = P(batch_partition, None, "tensor", None)
  beta_spec = P(batch_partition, None, "tensor")
  state_spec = P(batch_partition, "tensor", None, None)
  # The FE custom call does not propagate JAX manual-axis metadata. All varying
  # tensor axes occur in both output specs, so no output replication is asserted.
  local = jax.shard_map(
      lambda q, k, v, decay, step, state: _local_cudnn_chunk(
          q, k, v, decay, step, state, compute_dtype, output_final_state
      ),
      mesh=mesh,
      in_specs=(q_spec, q_spec, q_spec, q_spec, beta_spec, None if initial_state is None else state_spec),
      out_specs=(q_spec, state_spec if output_final_state else None),
      check_vma=False,
  )
  return local(query, key, value, g, beta, initial_state)
