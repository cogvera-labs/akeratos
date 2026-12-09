"""Fused Metal shaders for LM-head softcap, masked IDs, and cross-entropy + z-loss.

Streams `z_bf16 [N, V]` directly without materializing `[N, V]` FP32 logits or logit gradients.
Template parameters: V (vocabulary size), NT (threads per threadgroup, 256 = 8 simdgroups).
"""

CE_HEADER = """
#include <metal_simdgroup>
using namespace metal;
inline float cap_val(float raw, float m_logit, float cap, float inv_cap, bool has_cap) {
  float x = raw * m_logit;
  return has_cap ? (cap * precise::tanh(x * inv_cap)) : x;
}
"""

CE_FWD_SRC = """
  const int r = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_position_in_threadgroup.x);
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  constexpr int NSG = NT / 32;

  const float w = weights[r];
  if (w == 0.0f) {
    if (tid == 0) {
      loss_row[r] = 0.0f;
      lse[r] = 0.0f;
    }
    return;
  }

  const float m_logit = fparams[0];
  const float cap = fparams[1];
  const float z_loss = fparams[2];
  const bool has_cap = cap > 0.0f;
  const float inv_cap = has_cap ? (1.0f / cap) : 0.0f;
  const device bfloat16_t* zr = z + (size_t)r * V;

  float m_loc = -INFINITY;
  float s_loc = 0.0f;
  constexpr int V4_END = (V / 4) * 4;
  for (int v = tid * 4; v < V4_END; v += NT * 4) {
    const uint2 raw = *(const device uint2*)(zr + v);
    const bfloat16_t vals[4] = {
        as_type<bfloat16_t>(ushort(raw.x)),
        as_type<bfloat16_t>(ushort(raw.x >> 16)),
        as_type<bfloat16_t>(ushort(raw.y)),
        as_type<bfloat16_t>(ushort(raw.y >> 16)),
    };
    for (int k = 0; k < 4; ++k) {
      if (!masked[v + k]) {
        const float x = cap_val(float(vals[k]), m_logit, cap, inv_cap, has_cap);
        if (x > m_loc) {
          s_loc = s_loc * metal::exp(m_loc - x) + 1.0f;
          m_loc = x;
        } else {
          s_loc += metal::exp(x - m_loc);
        }
      }
    }
  }
  for (int v = V4_END + tid; v < V; v += NT) {
    if (!masked[v]) {
      const float x = cap_val(float(zr[v]), m_logit, cap, inv_cap, has_cap);
      if (x > m_loc) {
        s_loc = s_loc * metal::exp(m_loc - x) + 1.0f;
        m_loc = x;
      } else {
        s_loc += metal::exp(x - m_loc);
      }
    }
  }

  const float sg_m = simd_max(m_loc);
  const float sg_s = simd_sum((sg_m == -INFINITY) ? 0.0f : (s_loc * metal::exp(m_loc - sg_m)));
  threadgroup float sm[NSG];
  threadgroup float ss[NSG];
  if (lane == 0) {
    sm[sg] = sg_m;
    ss[sg] = sg_s;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);

  if (tid == 0) {
    float m_tot = -INFINITY;
    for (int i = 0; i < NSG; ++i) {
      m_tot = max(m_tot, sm[i]);
    }
    float s_tot = 0.0f;
    if (m_tot != -INFINITY) {
      for (int i = 0; i < NSG; ++i) {
        s_tot += ss[i] * metal::exp(sm[i] - m_tot);
      }
    }
    const float lse_r = (m_tot == -INFINITY) ? -INFINITY : (m_tot + metal::log(s_tot));
    const int y = targets[r];
    const float zy = masked[y] ? -INFINITY : cap_val(float(zr[y]), m_logit, cap, inv_cap, has_cap);
    const float nll = lse_r - zy;
    loss_row[r] = w * (nll + z_loss * lse_r * lse_r);
    lse[r] = lse_r;
  }
"""

CE_BWD_SRC = """
  const int r = int(threadgroup_position_in_grid.x);
  const int tid = int(thread_position_in_threadgroup.x);
  constexpr int V4_END = (V / 4) * 4;
  device bfloat16_t* dzr = dz + (size_t)r * V;

  const float w = weights[r];
  const float c_up = cot[0];
  if (w == 0.0f && isfinite(c_up)) {
    for (int v = tid * 4; v < V4_END; v += NT * 4) {
      *(device uint2*)(dzr + v) = uint2(0u, 0u);
    }
    for (int v = V4_END + tid; v < V; v += NT) {
      dzr[v] = bfloat16_t(0.0f);
    }
    return;
  }

  const float g_r = c_up * w;
  const float m_logit = fparams[0];
  const float cap = fparams[1];
  const float z_loss = fparams[2];
  const bool has_cap = cap > 0.0f;
  const float inv_cap = has_cap ? (1.0f / cap) : 0.0f;
  const float lse_r = lse[r];
  const int y = targets[r];
  const float alpha = 1.0f + 2.0f * z_loss * lse_r;
  const device bfloat16_t* zr = z + (size_t)r * V;

  for (int v = tid * 4; v < V4_END; v += NT * 4) {
    const uint2 raw = *(const device uint2*)(zr + v);
    const bfloat16_t vals[4] = {
        as_type<bfloat16_t>(ushort(raw.x)),
        as_type<bfloat16_t>(ushort(raw.x >> 16)),
        as_type<bfloat16_t>(ushort(raw.y)),
        as_type<bfloat16_t>(ushort(raw.y >> 16)),
    };
    ushort outs[4];
    for (int k = 0; k < 4; ++k) {
      const int idx = v + k;
      if (masked[idx]) {
        outs[k] = 0u;
      } else {
        float x = float(vals[k]) * m_logit;
        float deriv = m_logit;
        if (has_cap) {
          const float t = precise::tanh(x * inv_cap);
          x = cap * t;
          deriv = m_logit * (1.0f - t * t);
        }
        const float p = metal::exp(x - lse_r);
        const float dcap = g_r * (p * alpha - ((idx == y) ? 1.0f : 0.0f));
        outs[k] = as_type<ushort>(static_cast<bfloat16_t>(dcap * deriv));
      }
    }
    *(device uint2*)(dzr + v) =
        uint2(uint(outs[0]) | (uint(outs[1]) << 16), uint(outs[2]) | (uint(outs[3]) << 16));
  }
  for (int v = V4_END + tid; v < V; v += NT) {
    if (masked[v]) {
      dzr[v] = bfloat16_t(0.0f);
    } else {
      float x = float(zr[v]) * m_logit;
      float deriv = m_logit;
      if (has_cap) {
        const float t = precise::tanh(x * inv_cap);
        x = cap * t;
        deriv = m_logit * (1.0f - t * t);
      }
      const float p = metal::exp(x - lse_r);
      const float dcap = g_r * (p * alpha - ((v == y) ? 1.0f : 0.0f));
      dzr[v] = static_cast<bfloat16_t>(dcap * deriv);
    }
  }
"""
