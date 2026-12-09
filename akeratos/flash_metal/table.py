"""Fused Metal shaders for sparse n-gram table row-Adam + `sr_bf16` and CSR gradient accumulation."""

TABLE_HEADER = """
#include <metal_simdgroup>
using namespace metal;
"""

# 1 simdgroup (32 threads) per row; 4 simdgroups (128 threads) per threadgroup.
# Template: W (row width, static across the entire run; U is passed in iparams[2] so no recompile!).
TABLE_ADAM_SR_SRC = """
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int U = iparams[2];
  const int row = int(threadgroup_position_in_grid.x) * 4 + sg;
  if (row >= U) {
    return;
  }

  const int e = iparams[0];
  const bool per_row = iparams[1] != 0;
  const float beta2 = fparams[0];
  const float one_minus_beta2 = fparams[1];
  const float eps = fparams[2];
  const float step_size = fparams[3];
  const float rate = fparams[4];
  const float decay = fparams[5];

  const size_t base = (size_t)row * W;
  float sq = 0.0f;
  for (int j = int(lane); j < W; j += 32) {
    const float gj = g[base + j];
    sq += gj * gj;
  }
  const float mean_sq = simd_sum(sq) / float(W);
  const float missed = float(e - 1 - stamp_in[row]);
  const float v_new = v_in[row] * metal::pow(beta2, missed) * beta2 + one_minus_beta2 * mean_sq;
  const int n_new = per_row ? (count_in[row] + 1) : 0;
  const float size =
      per_row ? (rate * metal::sqrt(1.0f - metal::pow(beta2, float(n_new)))) : step_size;
  const float scale_g = size / (metal::sqrt(v_new) + eps);

  if (lane == 0) {
    v_out[row] = v_new;
    stamp_out[row] = e;
    if (per_row) {
      count_out[row] = n_new;
    }
    mean_sq_out[row] = mean_sq;
  }

  for (int j = int(lane); j < W; j += 32) {
    const size_t idx = base + j;
    const float rj = float(r_in[idx]);
    float uj = g[idx] * scale_g;
    if (decay != 0.0f && (uj * rj > 0.0f)) {
      uj += rj * decay;
    }
    const float r_next = rj - uj;
    const uint bits = (as_type<uint>(r_next) + rand[idx]) & 0xFFFF0000u;
    r_out[idx] = static_cast<bfloat16_t>(as_type<float>(bits));
  }
"""

# Deterministic CSR row gather-sum: sums `all_g[order[p], col]` for p in offsets[u]..offsets[u+1]-1
# in exact sequential micro-batch order. 1 simdgroup (32 threads) per output row u, 4 per TG.
# Template: W (row width, static across the entire run; U is passed in n_rows[0] so no recompile!).
CSR_SUM_SRC = """
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int U = n_rows[0];
  const int u = int(threadgroup_position_in_grid.x) * 4 + sg;
  if (u >= U) {
    return;
  }

  const int p0 = offsets[u];
  const int p1 = offsets[u + 1];
  device float* dst = out + (size_t)u * W;
  constexpr int W4_END = (W / 4) * 4;

  for (int c = int(lane) * 4; c < W4_END; c += 32 * 4) {
    float4 acc = float4(0.0f);
    for (int p = p0; p < p1; ++p) {
      const size_t src = (size_t)order[p] * W + c;
      acc += *(const device float4*)(all_g + src);
    }
    *(device float4*)(dst + c) = acc;
  }
  for (int c = W4_END + int(lane); c < W; c += 32) {
    float acc = 0.0f;
    for (int p = p0; p < p1; ++p) {
      acc += all_g[(size_t)order[p] * W + c];
    }
    dst[c] = acc;
  }
"""
