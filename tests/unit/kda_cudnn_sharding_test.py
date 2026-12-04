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

"""Tests for cuDNN KDA's shard_map on eight CPU devices."""

import os
import subprocess
import sys
import types
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import pytest

from maxtext.layers.kda_cudnn import cudnn_chunk_kimi_delta_rule


@pytest.mark.cpu_only
def test_cudnn_kda_sharding_on_cpu_mesh():
  """Start a fresh JAX process with eight logical CPU devices."""
  env = os.environ.copy()
  env["JAX_PLATFORMS"] = "cpu"
  env["XLA_FLAGS"] = env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
  result = subprocess.run([sys.executable, __file__], env=env, capture_output=True, text=True, check=False)
  assert result.returncode == 0, f"{result.stdout}\n{result.stderr}"


class CuDNNKDAShardingTest(unittest.TestCase):
  __test__ = False

  def test_forward_state_and_backward_follow_the_mesh(self):
    cases = (
        (("data", "tensor"), (2, 4), "data", 4),
        (("expert", "tensor", "fsdp"), (2, 2, 2), ("fsdp", "expert"), 2),
        (("data", "fsdp_transpose", "tensor"), (2, 2, 2), ("data", "fsdp_transpose"), 2),
        (("tensor",), (8,), None, 8),
    )
    for names, sizes, batch_axes, tp_size in cases:
      with self.subTest(mesh=dict(zip(names, sizes))):
        mesh = Mesh(np.array(jax.devices()).reshape(sizes), names)
        self._check_sharded_call(mesh, batch_axes, tp_size)

  def _check_sharded_call(self, mesh, batch_axes, tp_size):
    batch, length, heads, dim = 8, 3, 8, 64
    local_batch = batch * tp_size // mesh.size
    local_heads = heads // tp_size
    q_spec = P(batch_axes, None, "tensor", None)
    beta_spec = P(batch_axes, None, "tensor")
    state_spec = P(batch_axes, "tensor", None, None)
    codes = np.arange(batch * length * heads, dtype=np.float32).reshape(batch, length, heads)
    query = np.broadcast_to((codes % 7)[..., None], (batch, length, heads, dim))
    beta = (codes % 5) / 4
    state = np.broadcast_to(codes[:, 0, :, None, None] % 17, (batch, heads, dim, dim))
    query_sharded = jax.device_put(query, NamedSharding(mesh, q_spec))
    beta_sharded = jax.device_put(beta, NamedSharding(mesh, beta_spec))
    state_sharded = jax.device_put(state, NamedSharding(mesh, state_spec))

    # Substitute only the FE call so JAX still traces the adapter, packing and shard_map.
    def fake_frontend(q, k, v, g, step, cu_seqlens, *, initial_state, output_final_state, **_):
      packed_shape = (local_batch * length, local_heads, dim)
      self.assertEqual((q.shape, k.shape, v.shape, g.shape), (packed_shape,) * 4)
      self.assertEqual(step.shape, packed_shape[:2])
      self.assertEqual(cu_seqlens.shape, (local_batch + 1,))
      y = q * step[..., None]
      if initial_state is not None:
        self.assertEqual(initial_state.shape, (local_batch, local_heads, dim, dim))
        y += jnp.repeat(initial_state[..., 0], length, axis=0)
      return y.astype(q.dtype), initial_state if output_final_state else None

    frontend = types.ModuleType("cudnn.linear_attention.jax_api")
    frontend.kimi_delta_attention = fake_frontend

    def prefill(q, step, initial_state):
      return cudnn_chunk_kimi_delta_rule(q, q, q, q, step, initial_state=initial_state)

    def loss(q, step):
      y, final_state = cudnn_chunk_kimi_delta_rule(q, q, q, q, step, output_final_state=False)
      self.assertIsNone(final_state)
      return y.sum()

    module = {frontend.__name__: frontend}
    with mock.patch.dict(sys.modules, module), jax.set_mesh(mesh):
      output, final_state = jax.jit(prefill)(query_sharded, beta_sharded, state_sharded)
      loss_value, grad = jax.jit(jax.value_and_grad(loss))(query_sharded, beta_sharded)

    np.testing.assert_array_equal(output, query * beta[..., None] + state[:, None, :, :, 0])
    np.testing.assert_array_equal(final_state, state)
    self.assertEqual(final_state.dtype, jnp.float32)
    np.testing.assert_array_equal(loss_value, (query * beta[..., None]).sum())
    np.testing.assert_array_equal(grad, np.broadcast_to(beta[..., None], query.shape))
    self.assertTrue(output.sharding.is_equivalent_to(NamedSharding(mesh, q_spec), output.ndim))
    self.assertTrue(final_state.sharding.is_equivalent_to(NamedSharding(mesh, state_spec), final_state.ndim))

  def test_mesh_divisibility_and_unsupported_axes(self):
    cases = (
        (("fsdp", "expert", "tensor"), (2, 2, 2), (6, 3, 8, 64), ValueError, "batch must divide"),
        (("tensor",), (8,), (8, 3, 10, 64), ValueError, "heads must divide"),
        (("context", "tensor"), (2, 4), (8, 3, 8, 64), NotImplementedError, "context"),
    )
    for names, sizes, shape, error, message in cases:
      with self.subTest(mesh=dict(zip(names, sizes)), shape=shape):
        mesh = Mesh(np.array(jax.devices()).reshape(sizes), names)
        q = jnp.zeros(shape)
        with jax.set_mesh(mesh), self.assertRaisesRegex(error, message):
          cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])

  def test_requires_named_mesh_covering_all_devices(self):
    q = jnp.zeros((2, 3, 8, 64))
    with self.assertRaisesRegex(NotImplementedError, "active named tensor mesh"):
      cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])

    devices = np.array(jax.devices())
    with jax.set_mesh(Mesh(devices, ("data",))), self.assertRaisesRegex(NotImplementedError, "active named tensor mesh"):
      cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])
    with (
        jax.set_mesh(Mesh(devices[:4], ("tensor",))),
        self.assertRaisesRegex(NotImplementedError, "mesh covering all GPUs"),
    ):
      cudnn_chunk_kimi_delta_rule(q, q, q, q, q[..., 0])


if __name__ == "__main__":
  unittest.main()
