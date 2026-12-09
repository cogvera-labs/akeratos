"""Fused FlashAttention Metal shaders using hardware `simdgroup_matrix<bfloat16_t, 8, 8>` MMA.

Template parameters:
  BQ, BK : query and key tile rows (multiples of 8)
  HD     : head dimension (multiple of 8, up to 128)
  H, KV  : query heads and key-value heads (H % KV == 0)
  T      : sequence length (multiple of BQ and BK)
  VN     : 1 when `v` (and `dv`) has native `[B, T, KV, HD]` layout, 0 when `[B, KV, T, HD]`
"""

HEADER = """
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;
typedef simdgroup_matrix<float, 8, 8> F8;
typedef simdgroup_matrix<bfloat16_t, 8, 8> B8;
// Element coordinates held by `lane` in an 8x8 simdgroup_matrix fragment: row fm, cols fn..fn+1.
inline short frag_row(ushort lane) { return ((lane / 4) & 4) + ((lane / 2) % 4); }
inline short frag_col(ushort lane) { return ((lane / 4) & 2) * 2 + (lane % 2) * 2; }
inline float row_max(float x) {
  x = max(x, simd_shuffle_xor(x, ushort(1)));
  return max(x, simd_shuffle_xor(x, ushort(8)));
}
inline float row_sum(float x) {
  x += simd_shuffle_xor(x, ushort(1));
  return x + simd_shuffle_xor(x, ushort(8));
}
"""

FWD_SRC = """
  const float scale = rsqrt(float(HD));
  const float cs = scale * 1.4426950408889634f;
  const int qt = int(threadgroup_position_in_grid.x);
  const int h = int(threadgroup_position_in_grid.y);
  const int b = int(threadgroup_position_in_grid.z);
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int tid = int(thread_position_in_threadgroup.x);
  constexpr int NT = (BQ / 8) * 32;
  constexpr int NJ = HD / 8;
  constexpr int NKB = BK / 8;
  constexpr int HD_PAD = HD + 8;
  constexpr int HD4 = HD / 4;
  constexpr int R = H / KV;
  const int g = h / R;
  const short fm = frag_row(lane), fn = frag_col(lane);

  alignas(8) threadgroup bfloat16_t Ks[BK * HD_PAD];
  alignas(8) threadgroup bfloat16_t Vs[BK * HD_PAD];

  const int pfirst = qt * BQ;
  const int plast = pfirst + BQ - 1;
  const int sfirst = pfirst + sg * 8;
  const int p = sfirst + fm;
  const int lo_p = lo[b * T + p];
  const int lo_s = lo[b * T + sfirst];
  const int kt0 = lo[b * T + pfirst] / BK;
  const int kt1 = plast / BK;

  const device bfloat16_t* qrow = q + ((size_t)(b * H + h) * T + p) * HD;
  B8 Qf[NJ];
  F8 Of[NJ];
  for (int j = 0; j < NJ; ++j) {
    Qf[j].thread_elements()[0] = qrow[j * 8 + fn];
    Qf[j].thread_elements()[1] = qrow[j * 8 + fn + 1];
    Of[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  float m = -INFINITY;
  float l = 0.0f;
  const device bfloat16_t* kbase = k + (size_t)(b * KV + g) * T * HD;
  const device bfloat16_t* vbase = v + (size_t)(b * KV + g) * T * HD;

  for (int kt = kt0; kt <= kt1; ++kt) {
    const int k0 = kt * BK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint2* k4 = (const device uint2*)(kbase + (size_t)k0 * HD);
    for (int i = tid; i < BK * HD4; i += NT) {
      const int r = i / HD4;
      const int c4 = i - r * HD4;
      const int dst = r * HD_PAD + c4 * 4;
      *(threadgroup uint2*)(Ks + dst) = k4[i];
      if (VN) {
        const device uint2* v4 =
            (const device uint2*)(v + ((size_t)(b * T + k0 + r) * KV + g) * HD);
        *(threadgroup uint2*)(Vs + dst) = v4[c4];
      } else {
        *(threadgroup uint2*)(Vs + dst) = ((const device uint2*)(vbase + (size_t)k0 * HD))[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 > sfirst + 7 || k0 + BK - 1 < lo_s) {
      continue;
    }
    F8 Sf[NKB];
    for (int kb = 0; kb < NKB; ++kb) {
      Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      for (int j = 0; j < NJ; ++j) {
        B8 Kt;
        Kt.thread_elements()[0] = Ks[(kb * 8 + fn) * HD_PAD + j * 8 + fm];
        Kt.thread_elements()[1] = Ks[(kb * 8 + fn + 1) * HD_PAD + j * 8 + fm];
        simdgroup_multiply_accumulate(Sf[kb], Qf[j], Kt, Sf[kb]);
      }
    }
    float tmax = -INFINITY;
    for (int kb = 0; kb < NKB; ++kb) {
      for (int e = 0; e < 2; ++e) {
        const int c = k0 + kb * 8 + fn + e;
        float s = Sf[kb].thread_elements()[e] * cs;
        s = (c >= lo_p && c <= p) ? s : -INFINITY;
        Sf[kb].thread_elements()[e] = s;
        tmax = max(tmax, s);
      }
    }
    tmax = row_max(tmax);
    const float mnew = max(m, tmax);
    const float muse = (mnew == -INFINITY) ? 0.0f : mnew;
    const float fac = exp2(m - muse);
    float tsum = 0.0f;
    B8 Pf[NKB];
    for (int kb = 0; kb < NKB; ++kb) {
      for (int e = 0; e < 2; ++e) {
        const float pv = exp2(Sf[kb].thread_elements()[e] - muse);
        Pf[kb].thread_elements()[e] = static_cast<bfloat16_t>(pv);
        tsum += pv;
      }
    }
    tsum = row_sum(tsum);
    l = l * fac + tsum;
    m = mnew;
    for (int j = 0; j < NJ; ++j) {
      Of[j].thread_elements()[0] *= fac;
      Of[j].thread_elements()[1] *= fac;
      for (int kb = 0; kb < NKB; ++kb) {
        B8 Vf;
        Vf.thread_elements()[0] = Vs[(kb * 8 + fm) * HD_PAD + j * 8 + fn];
        Vf.thread_elements()[1] = Vs[(kb * 8 + fm) * HD_PAD + j * 8 + fn + 1];
        simdgroup_multiply_accumulate(Of[j], Pf[kb], Vf, Of[j]);
      }
    }
  }
  const float inv = 1.0f / l;
  device bfloat16_t* orow = o + ((size_t)(b * T + p) * H + h) * HD;
  for (int j = 0; j < NJ; ++j) {
    orow[j * 8 + fn] = static_cast<bfloat16_t>(Of[j].thread_elements()[0] * inv);
    orow[j * 8 + fn + 1] = static_cast<bfloat16_t>(Of[j].thread_elements()[1] * inv);
  }
  if (fn == 0) {
    lse[(size_t)(b * H + h) * T + p] = (m + log2(l)) * 0.6931471805599453f;
  }
"""

DQ_SRC = """
  const float scale = rsqrt(float(HD));
  const float cs = scale * 1.4426950408889634f;
  const int qt = int(threadgroup_position_in_grid.x);
  const int h = int(threadgroup_position_in_grid.y);
  const int b = int(threadgroup_position_in_grid.z);
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int tid = int(thread_position_in_threadgroup.x);
  constexpr int NT = (BQ / 8) * 32;
  constexpr int NJ = HD / 8;
  constexpr int NKB = BK / 8;
  constexpr int HD_PAD = HD + 8;
  constexpr int HD4 = HD / 4;
  constexpr int R = H / KV;
  const int g = h / R;
  const short fm = frag_row(lane), fn = frag_col(lane);

  alignas(8) threadgroup bfloat16_t Ks[BK * HD_PAD];
  alignas(8) threadgroup bfloat16_t Vs[BK * HD_PAD];

  const int pfirst = qt * BQ;
  const int plast = pfirst + BQ - 1;
  const int sfirst = pfirst + sg * 8;
  const int p = sfirst + fm;
  const int lo_p = lo[b * T + p];
  const int lo_s = lo[b * T + sfirst];
  const int kt0 = lo[b * T + pfirst] / BK;
  const int kt1 = plast / BK;
  const size_t row = (size_t)(b * H + h) * T + p;
  const float lse2 = lse[row] * 1.4426950408889634f;
  const float dvp = dvec[(size_t)(b * T + p) * H + h];

  const device bfloat16_t* qrow = q + row * HD;
  const device bfloat16_t* dorow = dout + ((size_t)(b * T + p) * H + h) * HD;
  bfloat16_t Qb[2 * NJ];
  bfloat16_t dOb[2 * NJ];
  F8 dQf[NJ];
  for (int j = 0; j < NJ; ++j) {
    Qb[2 * j] = qrow[j * 8 + fn];
    Qb[2 * j + 1] = qrow[j * 8 + fn + 1];
    dOb[2 * j] = dorow[j * 8 + fn];
    dOb[2 * j + 1] = dorow[j * 8 + fn + 1];
    dQf[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }
  const device bfloat16_t* kbase = k + (size_t)(b * KV + g) * T * HD;
  const device bfloat16_t* vbase = v + (size_t)(b * KV + g) * T * HD;

  for (int kt = kt0; kt <= kt1; ++kt) {
    const int k0 = kt * BK;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device uint2* k4 = (const device uint2*)(kbase + (size_t)k0 * HD);
    for (int i = tid; i < BK * HD4; i += NT) {
      const int r = i / HD4;
      const int c4 = i - r * HD4;
      const int dst = r * HD_PAD + c4 * 4;
      *(threadgroup uint2*)(Ks + dst) = k4[i];
      if (VN) {
        const device uint2* v4 =
            (const device uint2*)(v + ((size_t)(b * T + k0 + r) * KV + g) * HD);
        *(threadgroup uint2*)(Vs + dst) = v4[c4];
      } else {
        *(threadgroup uint2*)(Vs + dst) = ((const device uint2*)(vbase + (size_t)k0 * HD))[i];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (k0 > sfirst + 7 || k0 + BK - 1 < lo_s) {
      continue;
    }
    F8 Sf[NKB];
    F8 dPf[NKB];
    for (int kb = 0; kb < NKB; ++kb) {
      Sf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      dPf[kb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
    for (int j = 0; j < NJ; ++j) {
      B8 Qf;
      Qf.thread_elements()[0] = Qb[2 * j];
      Qf.thread_elements()[1] = Qb[2 * j + 1];
      B8 dOf;
      dOf.thread_elements()[0] = dOb[2 * j];
      dOf.thread_elements()[1] = dOb[2 * j + 1];
      for (int kb = 0; kb < NKB; ++kb) {
        B8 Kt;
        Kt.thread_elements()[0] = Ks[(kb * 8 + fn) * HD_PAD + j * 8 + fm];
        Kt.thread_elements()[1] = Ks[(kb * 8 + fn + 1) * HD_PAD + j * 8 + fm];
        simdgroup_multiply_accumulate(Sf[kb], Qf, Kt, Sf[kb]);
        B8 Vt;
        Vt.thread_elements()[0] = Vs[(kb * 8 + fn) * HD_PAD + j * 8 + fm];
        Vt.thread_elements()[1] = Vs[(kb * 8 + fn + 1) * HD_PAD + j * 8 + fm];
        simdgroup_multiply_accumulate(dPf[kb], dOf, Vt, dPf[kb]);
      }
    }
    B8 dSf[NKB];
    for (int kb = 0; kb < NKB; ++kb) {
      for (int e = 0; e < 2; ++e) {
        const int c = k0 + kb * 8 + fn + e;
        const bool keep = c >= lo_p && c <= p;
        const float pv = keep ? exp2(Sf[kb].thread_elements()[e] * cs - lse2) : 0.0f;
        dSf[kb].thread_elements()[e] =
            static_cast<bfloat16_t>(pv * (dPf[kb].thread_elements()[e] - dvp));
      }
    }
    for (int j = 0; j < NJ; ++j) {
      for (int kb = 0; kb < NKB; ++kb) {
        B8 Kf;
        Kf.thread_elements()[0] = Ks[(kb * 8 + fm) * HD_PAD + j * 8 + fn];
        Kf.thread_elements()[1] = Ks[(kb * 8 + fm) * HD_PAD + j * 8 + fn + 1];
        simdgroup_multiply_accumulate(dQf[j], dSf[kb], Kf, dQf[j]);
      }
    }
  }
  device bfloat16_t* dqrow = dq + row * HD;
  for (int j = 0; j < NJ; ++j) {
    dqrow[j * 8 + fn] = static_cast<bfloat16_t>(dQf[j].thread_elements()[0] * scale);
    dqrow[j * 8 + fn + 1] = static_cast<bfloat16_t>(dQf[j].thread_elements()[1] * scale);
  }
"""

DKDV_SRC = """
  const float scale = rsqrt(float(HD));
  const float cs = scale * 1.4426950408889634f;
  const int kt = int(threadgroup_position_in_grid.x);
  const int g = int(threadgroup_position_in_grid.y);
  const int b = int(threadgroup_position_in_grid.z);
  const int sg = int(simdgroup_index_in_threadgroup);
  const ushort lane = ushort(thread_index_in_simdgroup);
  const int tid = int(thread_position_in_threadgroup.x);
  constexpr int NT = (BK / 8) * 32;
  constexpr int NJ = HD / 8;
  constexpr int NQB = BQ / 8;
  constexpr int HD_PAD = HD + 8;
  constexpr int HD4 = HD / 4;
  constexpr int R = H / KV;
  const short fm = frag_row(lane), fn = frag_col(lane);

  alignas(8) threadgroup bfloat16_t Ks[BK * HD_PAD];
  alignas(8) threadgroup bfloat16_t Vs[BK * HD_PAD];
  alignas(8) threadgroup bfloat16_t Qs[BQ * HD_PAD];
  alignas(8) threadgroup bfloat16_t dOs[BQ * HD_PAD];
  threadgroup float Ls[BQ];
  threadgroup float Ds[BQ];
  threadgroup int Lo[BQ];

  const int k0 = kt * BK;
  const int klast = k0 + BK - 1;
  const int cfirst = k0 + sg * 8;
  const int c = cfirst + fm;
  const device uint2* k4 = (const device uint2*)(k + ((size_t)(b * KV + g) * T + k0) * HD);
  const device uint2* v4_bktd = (const device uint2*)(v + ((size_t)(b * KV + g) * T + k0) * HD);
  for (int i = tid; i < BK * HD4; i += NT) {
    const int r = i / HD4;
    const int c4 = i - r * HD4;
    const int dst = r * HD_PAD + c4 * 4;
    *(threadgroup uint2*)(Ks + dst) = k4[i];
    if (VN) {
      const device uint2* v4 =
          (const device uint2*)(v + ((size_t)(b * T + k0 + r) * KV + g) * HD);
      *(threadgroup uint2*)(Vs + dst) = v4[c4];
    } else {
      *(threadgroup uint2*)(Vs + dst) = v4_bktd[i];
    }
  }
  const int qt0 = k0 / BQ;
  const int qt1 = qend[b * T + klast] / BQ;
  const int kr = (sg * 8 + fm) * HD_PAD;

  F8 dKf[NJ];
  F8 dVf[NJ];
  for (int j = 0; j < NJ; ++j) {
    dKf[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    dVf[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
  }

  for (int r = 0; r < R; ++r) {
    const int h = g * R + r;
    for (int qt = qt0; qt <= qt1; ++qt) {
      const int q0 = qt * BQ;
      if (q0 + BQ - 1 < k0 || lo[b * T + q0] > klast) {
        continue;
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      const device uint2* q4 = (const device uint2*)(q + ((size_t)(b * H + h) * T + q0) * HD);
      for (int i = tid; i < BQ * HD4; i += NT) {
        const int rr = i / HD4;
        const int c4 = i - rr * HD4;
        const int dst = rr * HD_PAD + c4 * 4;
        *(threadgroup uint2*)(Qs + dst) = q4[i];
        const device uint2* do4 =
            (const device uint2*)(dout + ((size_t)(b * T + q0 + rr) * H + h) * HD);
        *(threadgroup uint2*)(dOs + dst) = do4[c4];
      }
      for (int i = tid; i < BQ; i += NT) {
        const size_t row = (size_t)(b * H + h) * T + q0 + i;
        Ls[i] = lse[row] * 1.4426950408889634f;
        Ds[i] = dvec[(size_t)(b * T + q0 + i) * H + h];
        Lo[i] = lo[b * T + q0 + i];
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (q0 + BQ - 1 < cfirst || Lo[0] > cfirst + 7) {
        continue;
      }
      F8 STf[NQB];
      F8 dPTf[NQB];
      for (int qb = 0; qb < NQB; ++qb) {
        STf[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        dPTf[qb] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
      }
      for (int j = 0; j < NJ; ++j) {
        B8 Kf;
        Kf.thread_elements()[0] = Ks[kr + j * 8 + fn];
        Kf.thread_elements()[1] = Ks[kr + j * 8 + fn + 1];
        B8 Vf;
        Vf.thread_elements()[0] = Vs[kr + j * 8 + fn];
        Vf.thread_elements()[1] = Vs[kr + j * 8 + fn + 1];
        for (int qb = 0; qb < NQB; ++qb) {
          B8 Qt;
          Qt.thread_elements()[0] = Qs[(qb * 8 + fn) * HD_PAD + j * 8 + fm];
          Qt.thread_elements()[1] = Qs[(qb * 8 + fn + 1) * HD_PAD + j * 8 + fm];
          simdgroup_multiply_accumulate(STf[qb], Kf, Qt, STf[qb]);
          B8 dOt;
          dOt.thread_elements()[0] = dOs[(qb * 8 + fn) * HD_PAD + j * 8 + fm];
          dOt.thread_elements()[1] = dOs[(qb * 8 + fn + 1) * HD_PAD + j * 8 + fm];
          simdgroup_multiply_accumulate(dPTf[qb], Vf, dOt, dPTf[qb]);
        }
      }
      B8 PTf[NQB];
      B8 dSTf[NQB];
      for (int qb = 0; qb < NQB; ++qb) {
        for (int e = 0; e < 2; ++e) {
          const int qi = qb * 8 + fn + e;
          const int pq = q0 + qi;
          const bool keep = c >= Lo[qi] && c <= pq;
          const float pv = keep ? exp2(STf[qb].thread_elements()[e] * cs - Ls[qi]) : 0.0f;
          PTf[qb].thread_elements()[e] = static_cast<bfloat16_t>(pv);
          dSTf[qb].thread_elements()[e] =
              static_cast<bfloat16_t>(pv * (dPTf[qb].thread_elements()[e] - Ds[qi]));
        }
      }
      for (int j = 0; j < NJ; ++j) {
        for (int qb = 0; qb < NQB; ++qb) {
          B8 dOf;
          dOf.thread_elements()[0] = dOs[(qb * 8 + fm) * HD_PAD + j * 8 + fn];
          dOf.thread_elements()[1] = dOs[(qb * 8 + fm) * HD_PAD + j * 8 + fn + 1];
          simdgroup_multiply_accumulate(dVf[j], PTf[qb], dOf, dVf[j]);
          B8 Qf;
          Qf.thread_elements()[0] = Qs[(qb * 8 + fm) * HD_PAD + j * 8 + fn];
          Qf.thread_elements()[1] = Qs[(qb * 8 + fm) * HD_PAD + j * 8 + fn + 1];
          simdgroup_multiply_accumulate(dKf[j], dSTf[qb], Qf, dKf[j]);
        }
      }
    }
  }
  device bfloat16_t* dkrow = dk + ((size_t)(b * KV + g) * T + c) * HD;
  device bfloat16_t* dvrow = VN
      ? (dv + ((size_t)(b * T + c) * KV + g) * HD)
      : (dv + ((size_t)(b * KV + g) * T + c) * HD);
  for (int j = 0; j < NJ; ++j) {
    dkrow[j * 8 + fn] = static_cast<bfloat16_t>(dKf[j].thread_elements()[0] * scale);
    dkrow[j * 8 + fn + 1] = static_cast<bfloat16_t>(dKf[j].thread_elements()[1] * scale);
    dvrow[j * 8 + fn] = static_cast<bfloat16_t>(dVf[j].thread_elements()[0]);
    dvrow[j * 8 + fn + 1] = static_cast<bfloat16_t>(dVf[j].thread_elements()[1]);
  }
"""
