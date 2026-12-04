// Chunked-prefill attention with staged key / value tiles.
//
// `smalltide_attn_prefill_wmma_vt` gives a block 16 query rows and lets each of its 4 warps walk a
// quarter of the key tiles: every 16 query rows stream all their keys and values from global
// memory on their own, so at long contexts the kernel is bound by memory traffic (a global layer
// at 20K context re-reads ~24 GB per 4096-row chunk), not by the tensor cores.
//
// Here a block has AS_WARPS row groups of 16 query rows EACH and they share the key tiles: a
// tile's 16 keys (K and V as f16 in the order the tensor cores take them, and their scales) are
// copied once into shared memory, ahead of use with cp.async, and every row group multiplies its
// own rows against it. Keys and values cross from global memory once per 16 * AS_WARPS query rows.
//
// The tiles are decoded once per pass (`smalltide_kv_tiles_frag`: FP8 keys and 4-bit / FP8 values
// to f16, 8320 bytes per 16 keys and KV head) in fragment order: the 16 bytes a lane needs for
// one chunk of 16 head dims are one unit, so a warp reads a tile with 8 loads (plus one for the
// scales) and converts nothing, and a block's 512 threads copy a tile with one cp.async each.
// Reading the FP8 keys per warp was 16 loads and 32 conversions a tile for every score warp.
//
// A row group is two warps. The score warp holds the rows' Q (and bias coefficients) and does
// S = Q K^T, the bias and the softmax of a tile; it leaves the tile's probabilities (as the f16
// fragments of P V) and the rows' rescale factors in shared memory. The output warp holds
// O (16 rows x 128 dims of accumulators) and does O = O * rescale + P V one tile behind. One warp
// doing both needs 165 registers a thread, which lets an SM run a single block of 8 warps (its
// register file is 65536): the tensor cores then wait on that warp's chain of score mma and on
// its softmax. Split, each role fits 128 registers and an SM runs 16 warps, the score of tile
// t and the output of tile t - 1 side by side. The numbers are the same as with one warp.
//
// Per row the arithmetic is the one of the kernel above (S = Q K^T on f16 tensor cores with the
// keys' FP8 scales, relative bias, online softmax in the log2 domain, O += P V), except that a
// row's key tiles are folded in ascending order by one warp instead of being merged from 4
// per-warp partial softmaxes, and except for the relative bias (below). A row's result depends
// only on its own keys (tiles are aligned to absolute positions; tiles outside a row's range
// leave its state untouched), so it does not depend on how the prompt was cut into chunks or
// blocks.
//
// Relative bias. bias(row, key) = r[row] . rel_proj[distance] (16 coefficients, distance =
// row position - key position < rel_extent, 0 beyond). The other kernels read it from a table
// [row-head][distance] built per pass: 4096 rows x 24 heads x 1024 distances x 4 bytes = 403 MB
// per chunk and layer, written once and read once, both at the speed of memory (about 90 + 110 ms
// of a 20K-token prefill that took 1.9 s). Here a warp computes the biases of a key tile itself,
// on the tensor cores: A = its 16 rows' coefficients (f16, kept in registers), B = `rel16`
// (rel_proj as f16) at the distances the tile's keys have for the warp's first row. The rows of a
// warp are up to `sh_max` positions apart (5 with 3 query heads per KV head), so the product
// covers 16 + sh_max distance columns (3 mma of 8) and each row reads its 16 from its own
// offset, through a warp-private scratch in shared memory. A bias depends only on the row's
// coefficients and the distance, so it is the same wherever the row and key fall in a tile.

#pragma once

#define AS_WARPS 8u                         // row groups (16 query rows each) per block
#define AS_THREADS (2u * AS_WARPS * 32u)    // a score warp and an output warp per row group
#define AS_DEPTH 4u                         // staged tiles: t - 1 (outputs), t (scores), 2 arriving

// A key tile (16 keys of one KV head) as staged and as `smalltide_kv_tiles_frag` writes it: 520
// units of 16 bytes. With c a chunk of 16 head dims, g = lane / 4 and t = lane % 4:
//   k[(c * 8 + g) * 4 + t]  f16 pairs K[key g][dims 16 c + 4 t ..], [.. + 2 ..], K[key g + 8][same]
//   v[(c * 8 + g) * 4 + t]  f16 pairs V[dim 16 c + g][keys 2 t, 2 t + 1], [keys 8 + 2 t, 9 + 2 t],
//                           V[dim 16 c + g + 8][same keys]
//   ks[t], vs[t]            scales of keys 2 t, 2 t + 1, 8 + 2 t, 9 + 2 t (vs is 1 for 4-bit values,
//                           which are stored scaled)
// Keys past the pass's last position are zeros.
struct AttnStage {
    uint4 k[256];
    uint4 v[256];
    uint4 ks[4];
    uint4 vs[4];
};
#define AS_TILE_UNITS 520u

struct KvTileSrc {
    const uint8_t* k_cache;
    const float* k_scales;
    const uint8_t* v_cache;
    const float* v_scales;
    const uint32_t* page_table;
    uint32_t n_kv_heads, max_seq, window, key_hi, v_q4, kvh;
};

// Unit `u` of the tile whose first key is position `k0`.
__device__ __forceinline__ uint4 kv_tile_unit(uint32_t u, uint32_t k0, const KvTileSrc& x) {
    const uint32_t ring0 = (x.window != 0u) ? (k0 % x.max_seq) : k0;
    auto slot_of = [&](uint32_t r) {
        uint32_t ks = ring0 + r;
        if (x.window != 0u && ks >= x.max_seq) ks -= x.max_seq;
        return kv_phys(x.page_table, ks);
    };
    const size_t kv_stride = static_cast<size_t>(x.n_kv_heads) * 128u;
    if (u < 256u) {
        const uint32_t c = u >> 5, g = (u >> 2) & 7u, t = u & 3u;
        const uint8_t* kb = x.k_cache + static_cast<size_t>(x.kvh) * 128u + c * 16u + t * 4u;
        uint32_t wlo = 0u, whi = 0u;
        if (k0 + g <= x.key_hi) wlo = *reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot_of(g)) * kv_stride);
        if (k0 + g + 8u <= x.key_hi) whi = *reinterpret_cast<const uint32_t*>(kb + static_cast<size_t>(slot_of(g + 8u)) * kv_stride);
        return make_uint4(decode_fp8x2_half2_bits(static_cast<uint16_t>(wlo & 0xFFFFu)), decode_fp8x2_half2_bits(static_cast<uint16_t>(wlo >> 16)),
                          decode_fp8x2_half2_bits(static_cast<uint16_t>(whi & 0xFFFFu)), decode_fp8x2_half2_bits(static_cast<uint16_t>(whi >> 16)));
    }
    if (u < 512u) {
        const uint32_t v = u - 256u;
        const uint32_t c = v >> 5, g = (v >> 2) & 7u, t = v & 3u;
        const uint8_t* vb = x.v_cache + static_cast<size_t>(x.kvh) * 128u;
        // The numbers kv_v_tiles_f16 writes: a value as f32, rounded to f16.
        auto half_of = [&](uint32_t d, uint32_t r) -> uint32_t {
            float val = 0.0f;
            if (k0 + r <= x.key_hi) {
                const uint32_t vslot = slot_of(r);
                const size_t sl = static_cast<size_t>(vslot) * x.n_kv_heads + x.kvh;
                float4 vv = (x.v_q4 != 0u)
                    ? kv_load_v_q4(x.v_cache, x.v_scales, sl, d >> 2)
                    : decode_fp8x4(reinterpret_cast<const uint32_t*>(vb + static_cast<size_t>(vslot) * kv_stride)[d >> 2]);
                const uint32_t ci = d & 3u;
                val = (ci == 0u) ? vv.x : (ci == 1u) ? vv.y : (ci == 2u) ? vv.z : vv.w;
                // Fold FP8 V scale into the f16 V tile (keeping V in ~[-4, 4] and P in [0, 1]) so
                // small long-context attention weights never underflow FP16 subnormals when multiplied by v_scale (~5e-3).
                if (x.v_q4 == 0u) val *= x.v_scales[sl];
            }
            return static_cast<uint32_t>(__half_as_ushort(__float2half_rn(val)));
        };
        const uint32_t d_lo = c * 16u + g, d_hi = d_lo + 8u;
        const uint32_t r0 = 2u * t, r1 = 8u + 2u * t;
        return make_uint4(half_of(d_lo, r0) | (half_of(d_lo, r0 + 1u) << 16), half_of(d_lo, r1) | (half_of(d_lo, r1 + 1u) << 16),
                          half_of(d_hi, r0) | (half_of(d_hi, r0 + 1u) << 16), half_of(d_hi, r1) | (half_of(d_hi, r1 + 1u) << 16));
    }
    const bool is_vs = u >= 516u;
    const uint32_t t = (u - 512u) & 3u;
    const uint32_t rr[4] = {2u * t, 2u * t + 1u, 8u + 2u * t, 9u + 2u * t};
    float sc[4];
    #pragma unroll
    for (uint32_t j = 0u; j < 4u; ++j) {
        sc[j] = 0.0f;
        if (k0 + rr[j] <= x.key_hi) {
            const size_t sl = static_cast<size_t>(slot_of(rr[j])) * x.n_kv_heads + x.kvh;
            sc[j] = is_vs ? 1.0f : x.k_scales[sl];
        }
    }
    return make_uint4(__float_as_uint(sc[0]), __float_as_uint(sc[1]), __float_as_uint(sc[2]), __float_as_uint(sc[3]));
}

// The key tiles of a pass: tiles `key_lo / 16 ..` up to position `key_hi`, written at
// `kvt[(ring slot / 16 * n_kv_heads + head) * AS_TILE_UNITS]`.
// Grid (n_kv_heads, tiles), block 544 (AS_TILE_UNITS rounded up to warps).
extern "C" __global__ void smalltide_kv_tiles_frag(
    uint4* __restrict__ kvt, const uint8_t* __restrict__ k_cache, const float* __restrict__ k_scales,
    const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    uint32_t n_kv_heads, uint32_t max_seq, uint32_t window, uint32_t key_lo, uint32_t key_hi,
    const uint32_t* __restrict__ page_table, uint32_t v_q4
) {
    const uint32_t u = threadIdx.x;
    if (u >= AS_TILE_UNITS) return;
    const uint32_t k0 = key_lo + blockIdx.y * 16u;
    const uint32_t ring0 = (window != 0u) ? (k0 % max_seq) : k0;
    const KvTileSrc src = {k_cache, k_scales, v_cache, v_scales, page_table, n_kv_heads, max_seq, window, key_hi, v_q4, blockIdx.x};
    kvt[(static_cast<size_t>(ring0 >> 4) * n_kv_heads + blockIdx.x) * AS_TILE_UNITS + u] = kv_tile_unit(u, k0, src);
}
#define AS_REL_COLS 32u  // distance columns of the bias scratch per row (16 + sh_max <= 31)

// What a score warp's lane hands its output warp's lane for one tile.
struct AttnLink {
    uint4 pa;    // P fragments (x V scale) of rows g / g + 8: the A operand of O += P V
    float2 al;   // rescale factors of rows g and g + 8 (1 when the row's maximum did not move)
    float2 pad;
};

// VT: the tiles come from the pass's pre-decoded ones (`kvt`, copied asynchronously); otherwise
// each tile is decoded from the KV cache into the stage (small chunks, where decoding a whole
// context's tiles first would cost more than the pass). Both give a row the same numbers in the
// same order, so a prompt reads the same whichever one its chunks used.
template <bool VT>
__device__ __forceinline__ void attn_staged_impl(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_r, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    const uint32_t* __restrict__ page_table, uint32_t v_q4, const uint4* __restrict__ kvt, const uint2* __restrict__ rel16
) {
    const float LOG2E = 1.4426950408889634f;
    const uint32_t D = AS_DEPTH;
    // Stage buffer lives in dynamic shared memory (`AS_DEPTH * sizeof(AttnStage)` = 33,280 B) so
    // static shared stays at 34,816 B (< 48 KB limit on sm_80/sm_86/sm_89/sm_90 as well as sm_120).
    extern __shared__ __align__(16) uint4 sm_dyn[];
    AttnStage* sm = reinterpret_cast<AttnStage*>(sm_dyn);
    __shared__ __align__(16) float rel_scr[AS_WARPS][16u * AS_REL_COLS];
    __shared__ __align__(16) AttnLink link[2][AS_WARPS][32];
    __shared__ __align__(16) float2 fin[AS_WARPS][32];

    const uint32_t kvh = blockIdx.x;
    const uint32_t gqa = n_q_heads / n_kv_heads;
    const uint32_t qh0 = kvh * gqa;
    const uint32_t nq = rows * gqa;
    // Blocks start in grid order and the last row groups of a global layer have the most keys:
    // they go first, so the short blocks fill the SMs as the long ones finish.
    const uint32_t q_base = (gridDim.y - 1u - blockIdx.y) * (16u * AS_WARPS);
    const uint32_t warp = threadIdx.x >> 5, l = threadIdx.x & 31u;
    const uint32_t rg = warp % AS_WARPS;         // row group
    const bool out_role = warp >= AS_WARPS;      // output warp (else score warp)
    const uint32_t g = l >> 2, tid = l & 3u;

    auto lo_of = [&](uint32_t p) { return (window != 0u && p + 1u > window) ? (p + 1u - window) : 0u; };
    // Block key range: from the window start of its first row to its last row's position.
    const uint32_t p_blk_first = pos0 + q_base / gqa;
    const uint32_t p_blk_last = pos0 + min(q_base + 16u * AS_WARPS - 1u, nq - 1u) / gqa;
    const uint32_t key_lo = lo_of(p_blk_first) & ~15u;
    const uint32_t key_hi = p_blk_last;
    const uint32_t n_tiles = (key_hi - key_lo) / 16u + 1u;

    // This row group's rows and the tiles they can see.
    const uint32_t w_base = q_base + rg * 16u;
    const bool warp_on = w_base < nq;
    const uint32_t p_w_first = pos0 + min(w_base, nq - 1u) / gqa;
    const uint32_t p_w_last = pos0 + min(w_base + 15u, nq - 1u) / gqa;
    const uint32_t tile_w0 = ((lo_of(p_w_first) & ~15u) - key_lo) / 16u;
    const uint32_t tile_w1 = (p_w_last - key_lo) / 16u + 1u;

    // Rows g and g + 8 of the group.
    const uint32_t qiA0 = min(w_base + g, nq - 1u), qiA1 = min(w_base + g + 8u, nq - 1u);
    const uint32_t tA0 = qiA0 / gqa, qhA0 = qh0 + qiA0 % gqa;
    const uint32_t tA1 = qiA1 / gqa, qhA1 = qh0 + qiA1 % gqa;
    const bool validA0 = (w_base + g) < nq, validA1 = (w_base + g + 8u) < nq;

    // Copies tile `tile` into its stage: a unit per thread, the 8 scale units from the first 8.
    const KvTileSrc tile_src = {k_cache, k_scales, v_cache, v_scales, page_table, n_kv_heads, max_seq, window, key_hi, v_q4, kvh};
    auto stage = [&](uint32_t tile) {
        uint4* dst = reinterpret_cast<uint4*>(&sm[tile % D]);
        const uint32_t k0 = key_lo + tile * 16u;
        if constexpr (VT) {
            const uint32_t ring0 = (window != 0u) ? (k0 % max_seq) : k0;
            const uint4* src = kvt + (static_cast<size_t>(ring0 >> 4) * n_kv_heads + kvh) * AS_TILE_UNITS;
            st_cp_async16(dst + threadIdx.x, src + threadIdx.x);
            if (threadIdx.x < 8u) st_cp_async16(dst + 512u + threadIdx.x, src + 512u + threadIdx.x);
        } else {
            dst[threadIdx.x] = kv_tile_unit(threadIdx.x, k0, tile_src);
            if (threadIdx.x < 8u) dst[512u + threadIdx.x] = kv_tile_unit(512u + threadIdx.x, k0, tile_src);
        }
        st_cp_async_commit();
    };
    // Step `it` of the block (0 .. n_tiles): the score warps take tile `it`, the output warps tile
    // `it - 1`. Tile `it` has arrived, both roles are done with tile `it - 2`, and its stage takes
    // tile `it + D - 2`. (A group of several tiles per barrier measured slower.)
    auto step = [&](uint32_t it) {
        st_cp_async_wait((it < n_tiles) ? min(D - 3u, n_tiles - 1u - it) : 0u);
        __syncthreads();
        if (it + D - 2u < n_tiles) stage(it + D - 2u);
    };
    for (uint32_t tile = 0u; tile < min(D - 2u, n_tiles); ++tile) stage(tile);

    if (!out_role) {
        // ---- score warp ----
        const uint32_t pi0 = pos0 + tA0, pi1 = pos0 + tA1;
        const uint32_t loi0 = lo_of(pi0), loi1 = lo_of(pi1);
        // Q rows as packed f16x2 fragments, pre-scaled to the log2 domain.
        const float* qrow0 = q + (static_cast<size_t>(tA0) * n_q_heads + qhA0) * 128u;
        const float* qrow1 = q + (static_cast<size_t>(tA1) * n_q_heads + qhA1) * 128u;
        const float qs = inv_sqrt_d * LOG2E;
        uint32_t qa0[8], qa1[8], qa2[8], qa3[8];
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) {
            float4 u0 = validA0 ? *reinterpret_cast<const float4*>(qrow0 + c * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
            float4 u1 = validA1 ? *reinterpret_cast<const float4*>(qrow1 + c * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
            qa0[c] = pack_f16x2_rn(u0.x * qs, u0.y * qs);
            qa2[c] = pack_f16x2_rn(u0.z * qs, u0.w * qs);
            qa1[c] = pack_f16x2_rn(u1.x * qs, u1.y * qs);
            qa3[c] = pack_f16x2_rn(u1.z * qs, u1.w * qs);
        }
        // Relative-bias coefficients of rows g and g + 8 (lane t holds coefficients 4 t .. 4 t + 3,
        // the slots `rel16` is read in), and where each row's distances start in the scratch.
        const bool rel_on = rel_r != nullptr && rel16 != nullptr;
        uint32_t ra0 = 0u, ra1 = 0u, ra2 = 0u, ra3 = 0u;
        if (rel_on) {
            float4 u0 = validA0 ? *reinterpret_cast<const float4*>(rel_r + (static_cast<size_t>(tA0) * n_q_heads + qhA0) * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
            float4 u1 = validA1 ? *reinterpret_cast<const float4*>(rel_r + (static_cast<size_t>(tA1) * n_q_heads + qhA1) * 16u + tid * 4u) : make_float4(0, 0, 0, 0);
            ra0 = pack_f16x2_rn(u0.x, u0.y);
            ra2 = pack_f16x2_rn(u0.z, u0.w);
            ra1 = pack_f16x2_rn(u1.x, u1.y);
            ra3 = pack_f16x2_rn(u1.z, u1.w);
        }
        const uint32_t sh_max = min(15u, (gqa + 14u) / gqa);  // positions between a group's first and last row
        const uint32_t n_rel = (16u + sh_max + 7u) >> 3;      // bias mma per tile, 8 distance columns each
        const uint32_t t_first = min(w_base, nq - 1u) / gqa;
        const uint32_t rsh0 = sh_max - (tA0 - t_first), rsh1 = sh_max - (tA1 - t_first);

        float m_run0 = -1e30f, l_run0 = 0.0f;
        float m_run1 = -1e30f, l_run1 = 0.0f;
        for (uint32_t it = 0u; it <= n_tiles; ++it) {
            step(it);
            const uint32_t tile = it;
            if (!warp_on || tile >= n_tiles || tile < tile_w0 || tile >= tile_w1) continue;
            const AttnStage& s = sm[tile % D];
            const uint32_t k0 = key_lo + tile * 16u;

            // Relative bias of this lane's 4 keys x 2 rows. Column n of the product is distance
            // dtop - n: the tile's first key seen from the group's first row is column sh_max, a
            // row `d` positions later reads `d` columns earlier. Columns outside [0, rel_extent)
            // are 0.
            float rbc0[4] = {0.0f, 0.0f, 0.0f, 0.0f}, rbc1[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int32_t dtop = static_cast<int32_t>(pos0 + t_first + sh_max) - static_cast<int32_t>(k0);
            if (rel_on && dtop >= 0 && dtop - static_cast<int32_t>(8u * n_rel - 1u) < static_cast<int32_t>(rel_extent)) {
                float* scr = rel_scr[rg];
                #pragma unroll
                for (uint32_t qd = 0u; qd < 4u; ++qd) {
                    if (qd < n_rel) {
                        const uint32_t d = static_cast<uint32_t>(dtop - static_cast<int32_t>(8u * qd + g));
                        uint2 bb = make_uint2(0u, 0u);
                        if (d < rel_extent) bb = rel16[static_cast<size_t>(d) * 4u + tid];
                        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                        st_mma_m16n8k16_f16(c0, c1, c2, c3, ra0, ra1, ra2, ra3, bb.x, bb.y, c0, c1, c2, c3);
                        *reinterpret_cast<float2*>(&scr[g * AS_REL_COLS + 8u * qd + 2u * tid]) = make_float2(c0, c1);
                        *reinterpret_cast<float2*>(&scr[(g + 8u) * AS_REL_COLS + 8u * qd + 2u * tid]) = make_float2(c2, c3);
                    }
                }
                __syncwarp();
                #pragma unroll
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t ko = ((j >> 1) << 3) + tid * 2u + (j & 1u);
                    rbc0[j] = scr[g * AS_REL_COLS + ko + rsh0];
                    rbc1[j] = scr[(g + 8u) * AS_REL_COLS + ko + rsh1];
                }
            }

            // S = Q K^T: keys k0 + g (lo) and k0 + 8 + g (hi).
            MmaTile16x16 sacc = mma_zero();
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint4 kk = s.k[(c * 8u + g) * 4u + tid];
                st_mma_16x16x16_f16(sacc, qa0[c], qa1[c], qa2[c], qa3[c], kk.x, kk.y, kk.z, kk.w);
            }

            // The 4 keys this lane holds in `sacc` (for row g and row g + 8) and their scales.
            // V scales are already folded into the pre-scaled f16 V tiles (`s.v`).
            const uint32_t k_off[4] = {tid * 2u, tid * 2u + 1u, 8u + tid * 2u, 8u + tid * 2u + 1u};
            const float4 ks4 = *reinterpret_cast<const float4*>(&s.ks[tid]);
            const float ksc4[4] = {ks4.x, ks4.y, ks4.z, ks4.w};
            uint32_t kp4[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) kp4[j] = k0 + k_off[j];

            // Online softmax of row g.
            float sc0[4];
            bool ok_0[4];
            const float raw0[4] = {sacc.v[0], sacc.v[1], sacc.v[4], sacc.v[5]};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                ok_0[j] = validA0 && (kp4[j] <= pi0) && (kp4[j] >= loi0);
                sc0[j] = -1e30f;
                if (ok_0[j]) {
                    sc0[j] = raw0[j] * ksc4[j] + rbc0[j] * LOG2E;
                }
            }
            float mx0 = fmaxf(fmaxf(sc0[0], sc0[1]), fmaxf(sc0[2], sc0[3]));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 2));
            mx0 = fmaxf(mx0, __shfl_xor_sync(0xFFFFFFFFu, mx0, 1));
            float mn0 = fmaxf(m_run0, mx0);
            // A maximum that did not move rescales by exactly 1 (and the output warp skips it).
            float al0 = (mn0 == m_run0) ? 1.0f : exp2f(m_run0 - mn0);
            float pv0[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) pv0[j] = ok_0[j] ? exp2f(sc0[j] - mn0) : 0.0f;
            l_run0 = l_run0 * al0 + (pv0[0] + pv0[1] + pv0[2] + pv0[3]);
            m_run0 = mn0;

            // Online softmax of row g + 8.
            float sc1[4];
            bool ok_1[4];
            const float raw1[4] = {sacc.v[2], sacc.v[3], sacc.v[6], sacc.v[7]};
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) {
                ok_1[j] = validA1 && (kp4[j] <= pi1) && (kp4[j] >= loi1);
                sc1[j] = -1e30f;
                if (ok_1[j]) {
                    sc1[j] = raw1[j] * ksc4[j] + rbc1[j] * LOG2E;
                }
            }
            float mx1 = fmaxf(fmaxf(sc1[0], sc1[1]), fmaxf(sc1[2], sc1[3]));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 2));
            mx1 = fmaxf(mx1, __shfl_xor_sync(0xFFFFFFFFu, mx1, 1));
            float mn1 = fmaxf(m_run1, mx1);
            float al1 = (mn1 == m_run1) ? 1.0f : exp2f(m_run1 - mn1);
            float pv1[4];
            #pragma unroll
            for (uint32_t j = 0u; j < 4u; ++j) pv1[j] = ok_1[j] ? exp2f(sc1[j] - mn1) : 0.0f;
            l_run1 = l_run1 * al1 + (pv1[0] + pv1[1] + pv1[2] + pv1[3]);
            m_run1 = mn1;

            AttnLink lk;
            lk.pa = make_uint4(pack_f16x2_rn(pv0[0], pv0[1]), pack_f16x2_rn(pv1[0], pv1[1]),
                               pack_f16x2_rn(pv0[2], pv0[3]), pack_f16x2_rn(pv1[2], pv1[3]));
            lk.al = make_float2(al0, al1);
            lk.pad = make_float2(0.0f, 0.0f);
            link[tile & 1u][rg][l] = lk;
        }

        // Row sums across the 4 lanes of a row, the sink, and the rows' normalizers.
        if (warp_on) {
            l_run0 += __shfl_xor_sync(0xFFFFFFFFu, l_run0, 2);
            l_run0 += __shfl_xor_sync(0xFFFFFFFFu, l_run0, 1);
            l_run1 += __shfl_xor_sync(0xFFFFFFFFu, l_run1, 2);
            l_run1 += __shfl_xor_sync(0xFFFFFFFFu, l_run1, 1);
            auto finish = [&](float m_run, float l_run, uint32_t t, uint32_t qh) {
                float sink = (sinks != nullptr) ? sinks[static_cast<size_t>(t) * n_q_heads + qh] * LOG2E : -1e30f;
                float mb = sink;
                if (l_run > 0.0f) mb = fmaxf(mb, m_run);
                float f = (l_run > 0.0f) ? exp2f(m_run - mb) : 0.0f;
                float lb = ((sinks != nullptr) ? exp2f(sink - mb) : 0.0f) + l_run * f;
                return (lb > 1e-30f) ? f / lb : 0.0f;
            };
            fin[rg][l] = make_float2(validA0 ? finish(m_run0, l_run0, tA0, qhA0) : 0.0f, validA1 ? finish(m_run1, l_run1, tA1, qhA1) : 0.0f);
        }
        __syncthreads();
    } else {
        // ---- output warp ----
        MmaTile16x16 o[8];
        #pragma unroll
        for (uint32_t c = 0u; c < 8u; ++c) o[c] = mma_zero();
        for (uint32_t it = 0u; it <= n_tiles; ++it) {
            step(it);
            if (!warp_on || it == 0u || it - 1u < tile_w0 || it - 1u >= tile_w1) continue;
            const uint32_t tile = it - 1u;
            const AttnStage& s = sm[tile % D];
            const AttnLink lk = link[tile & 1u][rg][l];
            if (lk.al.x != 1.0f) {
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    o[c].v[0] *= lk.al.x; o[c].v[1] *= lk.al.x; o[c].v[4] *= lk.al.x; o[c].v[5] *= lk.al.x;
                }
            }
            if (lk.al.y != 1.0f) {
                #pragma unroll
                for (uint32_t c = 0u; c < 8u; ++c) {
                    o[c].v[2] *= lk.al.y; o[c].v[3] *= lk.al.y; o[c].v[6] *= lk.al.y; o[c].v[7] *= lk.al.y;
                }
            }
            // O += P V (8 chunks of 16 head dims).
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                const uint4 vv = s.v[(c * 8u + g) * 4u + tid];
                st_mma_16x16x16_f16(o[c], lk.pa.x, lk.pa.y, lk.pa.z, lk.pa.w, vv.x, vv.y, vv.z, vv.w);
            }
        }
        __syncthreads(); // the score warps' normalizers
        if (!warp_on) return;
        const float2 sc = fin[rg][l];
        if (validA0) {
            float* dst = out + (static_cast<size_t>(tA0) * n_q_heads + qhA0) * 128u;
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                *reinterpret_cast<float2*>(dst + c * 16u + tid * 2u) = make_float2(o[c].v[0] * sc.x, o[c].v[1] * sc.x);
                *reinterpret_cast<float2*>(dst + c * 16u + 8u + tid * 2u) = make_float2(o[c].v[4] * sc.x, o[c].v[5] * sc.x);
            }
        }
        if (validA1) {
            float* dst = out + (static_cast<size_t>(tA1) * n_q_heads + qhA1) * 128u;
            #pragma unroll
            for (uint32_t c = 0u; c < 8u; ++c) {
                *reinterpret_cast<float2*>(dst + c * 16u + tid * 2u) = make_float2(o[c].v[2] * sc.y, o[c].v[3] * sc.y);
                *reinterpret_cast<float2*>(dst + c * 16u + 8u + tid * 2u) = make_float2(o[c].v[6] * sc.y, o[c].v[7] * sc.y);
            }
        }
    }
}

// `rel_r`: the rows' bias coefficients [row][head][16] (null: no bias); `rel16`: rel_proj as f16,
// [rel_extent][16]; `kvt`: the pass's key tiles (smalltide_kv_tiles_frag).
// Grid (n_kv_heads, ceil(rows * gqa / (16 * AS_WARPS))), block AS_THREADS.
// `__launch_bounds__` is required, not an optimization hint: the host launches AS_THREADS (512)
// threads, so without it nvcc budgets registers for a smaller block (144/thread on sm_120/sm_121)
// and 512 * 144 overruns the 64K registers a block gets, failing the launch with CUresult=701.
extern "C" __global__ __launch_bounds__(AS_THREADS) void smalltide_attn_prefill_staged(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_r, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    const uint32_t* __restrict__ page_table, uint32_t v_q4, const uint4* __restrict__ kvt, const uint2* __restrict__ rel16
) {
    attn_staged_impl<true>(out, q, k_cache, k_scales, v_cache, v_scales, rel_r, sinks, n_q_heads, n_kv_heads,
                           max_seq, window, pos0, rel_extent, inv_sqrt_d, rows, page_table, v_q4, kvt, rel16);
}

// The same without pre-decoded tiles (`kvt` unused).
extern "C" __global__ __launch_bounds__(AS_THREADS) void smalltide_attn_prefill_staged_nv(
    float* __restrict__ out, const float* __restrict__ q, const uint8_t* __restrict__ k_cache,
    const float* __restrict__ k_scales, const uint8_t* __restrict__ v_cache, const float* __restrict__ v_scales,
    const float* __restrict__ rel_r, const float* __restrict__ sinks, uint32_t n_q_heads, uint32_t n_kv_heads,
    uint32_t max_seq, uint32_t window, uint32_t pos0, uint32_t rel_extent, float inv_sqrt_d, uint32_t rows,
    const uint32_t* __restrict__ page_table, uint32_t v_q4, const uint4* __restrict__ kvt, const uint2* __restrict__ rel16
) {
    attn_staged_impl<false>(out, q, k_cache, k_scales, v_cache, v_scales, rel_r, sinks, n_q_heads, n_kv_heads,
                            max_seq, window, pos0, rel_extent, inv_sqrt_d, rows, page_table, v_q4, kvt, rel16);
}
