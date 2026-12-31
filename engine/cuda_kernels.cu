/* Hand-written CUDA C kernels for Qwen2.5-0.5B-Instruct (FP32, INT8, INT4, Flash-GQA).
 * Compiled at runtime via NVRTC with zero external header dependencies.
 */

__device__ __forceinline__ float neg_inf_f32() {
    return __int_as_float((int)0xff800000u);
}

extern "C" __global__ void embed_lookup_f32_kernel(
    const float* embed,
    const int* ids,
    float* out,
    int T,
    int H
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * H;
    if (idx < total) {
        int t = idx / H;
        int d = idx - t * H;
        long long row = (long long)ids[t];
        out[idx] = embed[row * H + d];
    }
}

extern "C" __global__ void embed_lookup_int8_kernel(
    const signed char* q,
    const float* scales,
    const int* ids,
    float* out,
    int T,
    int H
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int total = T * H;
    if (idx < total) {
        int t = idx / H;
        int d = idx - t * H;
        int row = ids[t];
        out[idx] = ((float)q[(long long)row * H + d]) * scales[row];
    }
}

extern "C" __global__ void rms_norm_kernel(
    const float* x,
    const float* weight,
    float* out,
    int T,
    int H,
    float eps
) {
    int row = (int)blockIdx.x;
    if (row >= T) return;
    int tid = (int)threadIdx.x;

    const float* x_row = x + (long long)row * H;
    float* out_row = out + (long long)row * H;

    float sum_sq = 0.0f;
    for (int d = tid; d < H; d += (int)blockDim.x) {
        float v = x_row[d];
        sum_sq += v * v;
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum_sq += __shfl_down_sync(0xFFFFFFFFu, sum_sq, offset);
    }

    __shared__ float warp_sums[32];
    __shared__ float s_inv_rms;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        warp_sums[warp_id] = sum_sq;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = ((int)blockDim.x + 31) >> 5;
        float total = (lane < num_warps) ? warp_sums[lane] : 0.0f;
        for (int offset = 16; offset > 0; offset >>= 1) {
            total += __shfl_down_sync(0xFFFFFFFFu, total, offset);
        }
        if (lane == 0) {
            s_inv_rms = rsqrtf(total / (float)H + eps);
        }
    }
    __syncthreads();

    float inv_rms = s_inv_rms;
    for (int d = tid; d < H; d += (int)blockDim.x) {
        out_row[d] = x_row[d] * inv_rms * weight[d];
    }
}

extern "C" __global__ void gemv_f32_kernel(
    const float* x,
    const float* w,
    const float* bias,
    float* y,
    int N,
    int K
) {
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const float* w_row = w + (long long)row * K;
    float acc = 0.0f;

    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w_row);
        for (int i = lane; i < k4; i += 32) {
            float4 xv = x4[i];
            float4 wv = w4[i];
            acc += xv.x * wv.x + xv.y * wv.y + xv.z * wv.z + xv.w * wv.w;
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc += x[i] * w_row[i];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (lane == 0) {
        y[row] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void gemv_int8_kernel(
    const float* x,
    const signed char* q,
    const float* scales,
    const float* bias,
    float* y,
    int N,
    int K
) {
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    const signed char* q_row = q + (long long)row * K;
    float acc = 0.0f;

    if ((K & 3) == 0) {
        int k4 = K >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const char4* q4 = reinterpret_cast<const char4*>(q_row);
        for (int i = lane; i < k4; i += 32) {
            float4 xv = x4[i];
            char4 qv = q4[i];
            acc += xv.x * (float)qv.x
                 + xv.y * (float)qv.y
                 + xv.z * (float)qv.z
                 + xv.w * (float)qv.w;
        }
    } else {
        for (int i = lane; i < K; i += 32) {
            acc += x[i] * (float)q_row[i];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (lane == 0) {
        y[row] = acc * scales[row] + (bias != nullptr ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void gemv_int4_kernel(
    const float* x,
    const unsigned char* packed,
    const float* scales,
    const float* bias,
    float* y,
    int N,
    int K,
    int group_size
) {
    int warp_id = (int)threadIdx.x >> 5;
    int lane = (int)threadIdx.x & 31;
    int row = (int)blockIdx.x * 8 + warp_id;
    if (row >= N) return;

    int half_k = K >> 1;
    int num_groups = K / group_size;
    const unsigned char* packed_row = packed + (long long)row * half_k;
    const float* scales_row = scales + (long long)row * num_groups;

    float acc = 0.0f;
    if (group_size == 64 && (K & 63) == 0) {
        int u32_count = K >> 3;
        const unsigned int* packed_u32 = reinterpret_cast<const unsigned int*>(packed_row);
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int u = lane; u < u32_count; u += 32) {
            unsigned int p4 = packed_u32[u];
            float s = scales_row[u >> 3];
            float4 xv0 = x4[u << 1];
            float4 xv1 = x4[(u << 1) + 1];
            float dot8 =
                (float)((int)(p4 & 0x0Fu) - 8) * xv0.x +
                (float)((int)((p4 >> 4) & 0x0Fu) - 8) * xv0.y +
                (float)((int)((p4 >> 8) & 0x0Fu) - 8) * xv0.z +
                (float)((int)((p4 >> 12) & 0x0Fu) - 8) * xv0.w +
                (float)((int)((p4 >> 16) & 0x0Fu) - 8) * xv1.x +
                (float)((int)((p4 >> 20) & 0x0Fu) - 8) * xv1.y +
                (float)((int)((p4 >> 24) & 0x0Fu) - 8) * xv1.z +
                (float)((int)((p4 >> 28) & 0x0Fu) - 8) * xv1.w;
            acc += dot8 * s;
        }
    } else {
        for (int i = lane; i < half_k; i += 32) {
            unsigned char p = packed_row[i];
            int k0 = i << 1;
            int k1 = k0 + 1;
            float s0 = scales_row[k0 / group_size];
            float s1 = scales_row[k1 / group_size];
            float w0 = (float)((int)(p & 0x0Fu) - 8) * s0;
            float w1 = (float)((int)(p >> 4) - 8) * s1;
            acc += w0 * x[k0] + w1 * x[k1];
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        acc += __shfl_down_sync(0xFFFFFFFFu, acc, offset);
    }

    if (lane == 0) {
        y[row] = acc + (bias != nullptr ? bias[row] : 0.0f);
    }
}

extern "C" __global__ void gemm_f32_kernel(
    const float* X,
    const float* W,
    const float* bias,
    float* Y,
    int M,
    int N,
    int K
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int col = (int)blockIdx.x * 16 + tx;
    int row = (int)blockIdx.y * 16 + ty;

    float sum = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int xk = t + tx;
        int wk = t + ty;
        As[ty][tx] = (row < M && xk < K) ? X[(long long)row * K + xk] : 0.0f;
        Bs[ty][tx] = (col < N && wk < K) ? W[(long long)col * K + wk] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        Y[(long long)row * N + col] = sum + (bias != nullptr ? bias[col] : 0.0f);
    }
}

extern "C" __global__ void gemm_int8_kernel(
    const float* X,
    const signed char* Q,
    const float* scales,
    const float* bias,
    float* Y,
    int M,
    int N,
    int K
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int col = (int)blockIdx.x * 16 + tx;
    int row = (int)blockIdx.y * 16 + ty;

    float sum = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int xk = t + tx;
        int wk = t + ty;
        As[ty][tx] = (row < M && xk < K) ? X[(long long)row * K + xk] : 0.0f;
        Bs[ty][tx] = (col < N && wk < K) ? (float)Q[(long long)col * K + wk] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        Y[(long long)row * N + col] = sum * scales[col] + (bias != nullptr ? bias[col] : 0.0f);
    }
}

extern "C" __global__ void gemm_int4_kernel(
    const float* X,
    const unsigned char* packed,
    const float* scales,
    const float* bias,
    float* Y,
    int M,
    int N,
    int K,
    int group_size
) {
    __shared__ float As[16][16];
    __shared__ float Bs[16][16];

    int tx = (int)threadIdx.x;
    int ty = (int)threadIdx.y;
    int col = (int)blockIdx.x * 16 + tx;
    int row = (int)blockIdx.y * 16 + ty;

    int half_k = K >> 1;
    int num_groups = K / group_size;

    float sum = 0.0f;
    for (int t = 0; t < K; t += 16) {
        int xk = t + tx;
        int wk = t + ty;
        As[ty][tx] = (row < M && xk < K) ? X[(long long)row * K + xk] : 0.0f;
        if (col < N && wk < K) {
            unsigned char p = packed[(long long)col * half_k + (wk >> 1)];
            int nib = (wk & 1) ? (int)(p >> 4) : (int)(p & 0x0Fu);
            float s = scales[(long long)col * num_groups + (wk / group_size)];
            Bs[ty][tx] = (float)(nib - 8) * s;
        } else {
            Bs[ty][tx] = 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < 16; ++k) {
            sum += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        Y[(long long)row * N + col] = sum + (bias != nullptr ? bias[col] : 0.0f);
    }
}

extern "C" __global__ void rope_and_kv_write_kernel(
    float* q,
    const float* k_in,
    const float* v_in,
    float* k_cache,
    float* v_cache,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int head_dim,
    int start_pos,
    int max_seq_len,
    int layer_idx,
    float theta,
    const int* d_start_pos
) {
    int total_heads = num_q_heads + num_kv_heads;
    int blk = (int)blockIdx.x;
    int t = blk / total_heads;
    if (t >= T) return;
    int h_idx = blk - t * total_heads;

    int half = head_dim >> 1;
    int i = (int)threadIdx.x;
    if (i >= half) return;

    int eff_start_pos = (d_start_pos != nullptr) ? (*d_start_pos) : start_pos;
    float pos = (float)(eff_start_pos + t);
    float inv_freq = 1.0f / powf(theta, ((float)(2 * i)) / (float)head_dim);
    float angle = pos * inv_freq;
    float c = cosf(angle);
    float s = sinf(angle);

    if (h_idx < num_q_heads) {
        long long q_base = ((long long)t * num_q_heads + h_idx) * head_dim;
        float x0 = q[q_base + i];
        float x1 = q[q_base + i + half];
        q[q_base + i] = x0 * c - x1 * s;
        q[q_base + i + half] = x1 * c + x0 * s;
    } else {
        int kv_h = h_idx - num_q_heads;
        long long in_base = ((long long)t * num_kv_heads + kv_h) * head_dim;
        long long cache_base =
            (((long long)layer_idx * num_kv_heads + kv_h) * max_seq_len + (eff_start_pos + t))
            * head_dim;
        float k0 = k_in[in_base + i];
        float k1 = k_in[in_base + i + half];
        k_cache[cache_base + i] = k0 * c - k1 * s;
        k_cache[cache_base + i + half] = k1 * c + k0 * s;
        v_cache[cache_base + i] = v_in[in_base + i];
        v_cache[cache_base + i + half] = v_in[in_base + i + half];
    }
}

extern "C" __global__ void gqa_attention_kernel(
    const float* q,
    const float* k_cache,
    const float* v_cache,
    float* out,
    int T,
    int num_q_heads,
    int num_kv_heads,
    int gqa_group_size,
    int head_dim,
    int start_pos,
    int max_seq_len,
    int layer_idx,
    float attn_scale,
    const int* d_start_pos
) {
    int blk = (int)blockIdx.x;
    int q_pos = blk / num_q_heads;
    if (q_pos >= T) return;
    int q_head = blk - q_pos * num_q_heads;
    int kv_head = q_head / gqa_group_size;
    int d = (int)threadIdx.x;
    if (d >= head_dim) return;

    long long q_off = ((long long)q_pos * num_q_heads + q_head) * head_dim + d;
    float q_val = q[q_off];

    long long kv_stride = ((long long)layer_idx * num_kv_heads + kv_head) * max_seq_len * head_dim;
    const float* k_base = k_cache + kv_stride;
    const float* v_base = v_cache + kv_stride;

    __shared__ float warp_sums[32];
    __shared__ float s_score;
    int warp_id = d >> 5;
    int lane = d & 31;
    int num_warps = (head_dim + 31) >> 5;

    const float neg_inf = neg_inf_f32();
    float m_i = neg_inf;
    float l_i = 0.0f;
    float o_val = 0.0f;

    int eff_start_pos = (d_start_pos != nullptr) ? (*d_start_pos) : start_pos;
    int max_key_pos = eff_start_pos + q_pos;
    for (int k_pos = 0; k_pos <= max_key_pos; ++k_pos) {
        long long kv_idx = (long long)k_pos * head_dim + d;
        float prod = q_val * k_base[kv_idx];

        for (int offset = 16; offset > 0; offset >>= 1) {
            prod += __shfl_down_sync(0xFFFFFFFFu, prod, offset);
        }
        if (lane == 0) {
            warp_sums[warp_id] = prod;
        }
        __syncthreads();

        if (d == 0) {
            float total = 0.0f;
            for (int w = 0; w < num_warps; ++w) {
                total += warp_sums[w];
            }
            s_score = total * attn_scale;
        }
        __syncthreads();

        float score = s_score;
        float m_new = fmaxf(m_i, score);
        float alpha = (k_pos == 0 || m_i == neg_inf) ? 0.0f : expf(m_i - m_new);
        float beta = expf(score - m_new);
        l_i = l_i * alpha + beta;
        o_val = o_val * alpha + beta * v_base[kv_idx];
        m_i = m_new;
    }

    out[q_off] = o_val / l_i;
}

extern "C" __global__ void swiglu_kernel(
    const float* gate,
    const float* up,
    float* out,
    int total
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total) {
        float g = gate[idx];
        out[idx] = (g / (1.0f + expf(-g))) * up[idx];
    }
}

extern "C" __global__ void residual_add_kernel(
    float* h,
    const float* delta,
    int total
) {
    int idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx < total) {
        h[idx] += delta[idx];
    }
}

extern "C" __global__ void argmax_f32_kernel(
    const float* logits,
    int* out_id,
    int vocab_size
) {
    int tid = (int)threadIdx.x;
    const float neg_inf = neg_inf_f32();
    float best_val = neg_inf;
    int best_idx = 0;
    bool has_val = false;

    for (int i = tid; i < vocab_size; i += (int)blockDim.x) {
        float v = logits[i];
        if (!has_val || v > best_val || (v == best_val && i < best_idx)) {
            best_val = v;
            best_idx = i;
            has_val = true;
        }
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        float other_val = __shfl_down_sync(0xFFFFFFFFu, best_val, offset);
        int other_idx = __shfl_down_sync(0xFFFFFFFFu, best_idx, offset);
        if (other_val > best_val || (other_val == best_val && other_idx < best_idx)) {
            best_val = other_val;
            best_idx = other_idx;
        }
    }

    __shared__ float s_vals[32];
    __shared__ int s_idxs[32];
    int warp_id = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) {
        s_vals[warp_id] = best_val;
        s_idxs[warp_id] = best_idx;
    }
    __syncthreads();

    if (warp_id == 0) {
        int num_warps = ((int)blockDim.x + 31) >> 5;
        float v = (lane < num_warps) ? s_vals[lane] : neg_inf;
        int idx = (lane < num_warps) ? s_idxs[lane] : 0;
        for (int offset = 16; offset > 0; offset >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, v, offset);
            int oidx = __shfl_down_sync(0xFFFFFFFFu, idx, offset);
            if (ov > v || (ov == v && oidx < idx)) {
                v = ov;
                idx = oidx;
            }
        }
        if (lane == 0) {
            *out_id = idx;
        }
    }
}
