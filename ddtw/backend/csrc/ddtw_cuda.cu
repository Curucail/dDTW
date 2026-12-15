#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#define CHECK_CUDA(x) TORCH_CHECK(x.is_cuda(), #x " must be a CUDA tensor")
#define CHECK_FLOAT(x) TORCH_CHECK(x.scalar_type() == at::kFloat, #x " must be float32")
#define CHECK_INT32(x) TORCH_CHECK(x.scalar_type() == at::kInt, #x " must be int32")
#define CHECK_INT16(x) TORCH_CHECK(x.scalar_type() == at::kShort, #x " must be int16")

namespace {

constexpr int THREADS_PER_BLOCK = 256;
constexpr int TILE_THREADS = 128;  // max threads per block of the dDTW tile kernels
constexpr size_t MAX_SHARED_BYTES = 48 * 1024;  // default limit of dynamic shared memory per block
constexpr int MAX_STEPS = 32;
constexpr int MINFUNC_SOFTMIN = 1;
constexpr int MINFUNC_SPARSEMIN = 2;
constexpr int MINFUNC_SMOOTHMIN = 3;
constexpr int MINFUNC_HARDMIN = 4;

inline int ceil_div(int64_t a, int64_t b) {
    return static_cast<int>((a + b - 1) / b);
}

// Index of element (b, n, m) of a contiguous [B, N, M] tensor (64 bit: B * N * M may exceed 2^31).
__device__ __forceinline__ int64_t idx3(int b, int n, int m, int N, int M) {
    return (static_cast<int64_t>(b) * N + n) * M + m;
}

__device__ void softmin_device(const float* d_dir, int n_steps, float gamma, float* val, float* grads) {
    bool all_inf = true;
    for (int i = 0; i < n_steps; ++i) {
        all_inf = all_inf && isinf(d_dir[i]);
    }

    if (all_inf) {
        *val = INFINITY;
        float g = 1.0f / static_cast<float>(n_steps);
        for (int i = 0; i < n_steps; ++i) {
            grads[i] = g;
        }
        return;
    }

    float min_d = INFINITY;
    for (int i = 0; i < n_steps; ++i) {
        min_d = fminf(min_d, d_dir[i]);
    }

    float sum_exp = 0.0f;
    for (int i = 0; i < n_steps; ++i) {
        sum_exp += expf(-(d_dir[i] - min_d) / gamma);
    }

    *val = -gamma * (-min_d / gamma + logf(sum_exp));
    for (int i = 0; i < n_steps; ++i) {
        grads[i] = expf(-(d_dir[i] - min_d) / gamma) / sum_exp;
    }
}

__device__ void hardmin_device(const float* d_dir, int n_steps, float* val, float* grads) {
    bool all_inf = true;
    for (int i = 0; i < n_steps; ++i) {
        all_inf = all_inf && isinf(d_dir[i]);
        grads[i] = 0.0f;
    }

    if (all_inf) {
        *val = INFINITY;
        float g = 1.0f / static_cast<float>(n_steps);
        for (int i = 0; i < n_steps; ++i) {
            grads[i] = g;
        }
        return;
    }

    int min_index = 0;
    float min_val = d_dir[0];
    for (int i = 0; i < n_steps; ++i) {
        if (d_dir[i] < min_val) {
            min_val = d_dir[i];
            min_index = i;
        }
    }
    *val = min_val;
    grads[min_index] = 1.0f;
}

__device__ void sparsemin_device(const float* r, int n_features, float gamma, float* val, float* grads) {
    float local_x[MAX_STEPS];
    float local_u[MAX_STEPS];
    float local_cssv[MAX_STEPS];

    bool all_inf = true;
    for (int i = 0; i < n_features; ++i) {
        all_inf = all_inf && (r[i] > 1e10f);
    }
    if (all_inf) {
        *val = INFINITY;
        float g = 1.0f / static_cast<float>(n_features);
        for (int i = 0; i < n_features; ++i) {
            grads[i] = g;
        }
        return;
    }

    // Shift by the minimum: sparsemin(r) = min(r) + sparsemin(r - min(r)) with the same gradients. Without the
    // shift, x = -r / gamma is large (r grows along the alignment path) while the projection threshold is of
    // order 1, and float32 cancellation makes values and gradients inaccurate for long sequences.
    float min_r = INFINITY;
    for (int i = 0; i < n_features; ++i) {
        min_r = fminf(min_r, r[i]);
    }
    if (!isfinite(min_r)) min_r = 0.0f;
    for (int i = 0; i < n_features; ++i) {
        local_x[i] = (r[i] > 1e20f ? 1e20f : r[i]) - min_r;
        local_x[i] = -local_x[i] / gamma;
        local_u[i] = local_x[i];
    }

    for (int i = 1; i < n_features; ++i) {
        float key = local_u[i];
        int j = i - 1;
        while (j >= 0 && local_u[j] < key) {
            local_u[j + 1] = local_u[j];
            --j;
        }
        local_u[j + 1] = key;
    }

    local_cssv[0] = local_u[0] - 1.0f;
    for (int i = 1; i < n_features; ++i) {
        local_cssv[i] = local_cssv[i - 1] + local_u[i];
    }

    float c_max = local_cssv[0];
    int rho = 1;
    for (int i = 1; i < n_features; ++i) {
        if (local_u[i] - local_cssv[i] / static_cast<float>(i + 1) > 0.0f) {
            rho = i + 1;
            c_max = local_cssv[i];
        } else {
            break;
        }
    }

    float theta = c_max / static_cast<float>(rho);
    *val = -gamma / 2.0f;
    for (int i = 0; i < n_features; ++i) {
        grads[i] = fmaxf(local_x[i] - theta, 0.0f);
        *val -= grads[i] * (local_x[i] - 0.5f * grads[i]) * gamma;
    }
    *val += min_r;
}

__device__ void smoothmin_device(float* d_dir, int n_steps, float gamma, float* val, float* grads) {
    float soft_val = 0.0f;
    float soft_grad[MAX_STEPS];
    for (int i = 0; i < n_steps; ++i) {
        d_dir[i] = fminf(d_dir[i], 1e20f);
    }
    softmin_device(d_dir, n_steps, gamma, &soft_val, soft_grad);

    // weighted mean relative to the minimum: d_i - val would cancel for large d (see sparsemin_device)
    float min_d = INFINITY;
    for (int i = 0; i < n_steps; ++i) {
        min_d = fminf(min_d, d_dir[i]);
    }
    if (!isfinite(min_d)) min_d = 0.0f;
    float rel = 0.0f;
    for (int i = 0; i < n_steps; ++i) {
        rel += (d_dir[i] - min_d) * soft_grad[i];
    }
    *val = min_d + rel;
    for (int i = 0; i < n_steps; ++i) {
        grads[i] = soft_grad[i] * (1.0f - ((d_dir[i] - min_d) - rel) / gamma);
    }
}

__device__ void min_dispatch_device(float* d_dir, int n_steps, float gamma, int min_func, float* val, float* grads) {
    if (min_func == MINFUNC_SOFTMIN) {
        softmin_device(d_dir, n_steps, gamma, val, grads);
    } else if (min_func == MINFUNC_HARDMIN) {
        hardmin_device(d_dir, n_steps, val, grads);
    } else if (min_func == MINFUNC_SMOOTHMIN) {
        smoothmin_device(d_dir, n_steps, gamma, val, grads);
    } else {
        sparsemin_device(d_dir, n_steps, gamma, val, grads);
    }
}

// Minimum of the first n of d[NS] (n <= NS) with the minimum function MF fixed at compile time; with GRADS also
// the gradients. The loops are fully unrolled, so d and grads stay in registers (the generic functions above
// index their arrays at run time, which puts them in local memory). The arithmetic and its order are those of
// the generic functions, so the results are bit-identical. MF == 0: the generic functions, dispatched on
// min_func at run time (sparsemin, and more than 8 arguments).
template <int MF, int NS, bool GRADS>
__device__ __forceinline__ float local_min_t(float (&d)[NS], int n, float gamma, int min_func, float (&grads)[NS]) {
    if constexpr (MF == 0) {
        float val = 0.0f;
        min_dispatch_device(d, n, gamma, min_func, &val, grads);
        return val;
    } else if constexpr (MF == MINFUNC_HARDMIN) {
        bool all_inf = true;
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (i < n) all_inf = all_inf && isinf(d[i]);
        }
        if (all_inf) {
            if constexpr (GRADS) {
                float g = 1.0f / static_cast<float>(n);
#pragma unroll
                for (int i = 0; i < NS; ++i) grads[i] = g;
            }
            return INFINITY;
        }
        int min_index = 0;
        float min_val = d[0];
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (i < n && d[i] < min_val) {
                min_val = d[i];
                min_index = i;
            }
        }
        if constexpr (GRADS) {
#pragma unroll
            for (int i = 0; i < NS; ++i) grads[i] = i == min_index ? 1.0f : 0.0f;
        }
        return min_val;
    } else {
        static_assert(MF == MINFUNC_SOFTMIN || MF == MINFUNC_SMOOTHMIN, "no register implementation of sparsemin");
        constexpr bool SMOOTH = MF == MINFUNC_SMOOTHMIN;
        if constexpr (SMOOTH) {
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (i < n) d[i] = fminf(d[i], 1e20f);
            }
        }
        // softmin
        bool all_inf = true;
#pragma unroll
        for (int i = 0; i < NS; ++i) {
            if (i < n) all_inf = all_inf && isinf(d[i]);
        }
        float soft_grad[NS];
        float soft_val;
        if (all_inf) {
            soft_val = INFINITY;
#pragma unroll
            for (int i = 0; i < NS; ++i) soft_grad[i] = 1.0f / static_cast<float>(n);
        } else {
            float min_d = INFINITY;
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (i < n) min_d = fminf(min_d, d[i]);
            }
            float sum_exp = 0.0f;
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (i < n) sum_exp += expf(-(d[i] - min_d) / gamma);
            }
            soft_val = -gamma * (-min_d / gamma + logf(sum_exp));
            if (GRADS || SMOOTH) {
#pragma unroll
                for (int i = 0; i < NS; ++i) {
                    if (i < n) soft_grad[i] = expf(-(d[i] - min_d) / gamma) / sum_exp;
                }
            }
        }
        if constexpr (!SMOOTH) {
            if constexpr (GRADS) {
#pragma unroll
                for (int i = 0; i < NS; ++i) grads[i] = soft_grad[i];
            }
            return soft_val;
        } else {
            // weighted mean relative to the minimum, as in smoothmin_device
            float min_d = INFINITY;
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (i < n) min_d = fminf(min_d, d[i]);
            }
            if (!isfinite(min_d)) min_d = 0.0f;
            float rel = 0.0f;
#pragma unroll
            for (int i = 0; i < NS; ++i) {
                if (i < n) rel += (d[i] - min_d) * soft_grad[i];
            }
            if constexpr (GRADS) {
#pragma unroll
                for (int i = 0; i < NS; ++i) {
                    if (i < n) grads[i] = soft_grad[i] * (1.0f - ((d[i] - min_d) - rel) / gamma);
                }
            }
            return min_d + rel;
        }
    }
}

__global__ void mse_cost_forward_kernel(const float* __restrict__ X, const float* __restrict__ Y,
                                        float* __restrict__ C, int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx % M;
    int tmp = idx / M;
    int n = tmp % N;
    int b = tmp / N;
    float cost = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int q = 0; q < Q; ++q) {
            int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
            int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
            float diff = X[xidx] - Y[yidx];
            cost += diff * diff;
        }
    }
    C[idx] = cost;
}

__global__ void bce_cost_forward_kernel(const float* __restrict__ logX, const float* __restrict__ log1minusX,
                                        const float* __restrict__ Y, float* __restrict__ C,
                                        int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx % M;
    int tmp = idx / M;
    int n = tmp % N;
    int b = tmp / N;
    float cost = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int q = 0; q < Q; ++q) {
            int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
            int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
            float y = Y[yidx];
            cost -= y * logX[xidx] + (1.0f - y) * log1minusX[xidx];
        }
    }
    C[idx] = cost;
}

__global__ void ctc_cost_forward_kernel(const float* __restrict__ X, const float* __restrict__ Y,
                                        float* __restrict__ C, int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int m = idx % M;
    int tmp = idx / M;
    int n = tmp % N;
    int b = tmp / N;
    float cost = 0.0f;
    for (int d = 0; d < D; ++d) {
        for (int q = 0; q < Q; ++q) {
            int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
            int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
            cost -= X[xidx] * Y[yidx];
        }
    }
    C[idx] = cost;
}

__global__ void ctc_step_weights_kernel(const int64_t* __restrict__ targets,
                                        const int64_t* __restrict__ list_M,
                                        const float* __restrict__ global_step_weights,
                                        float blank_penalty,
                                        float* __restrict__ W,
                                        int64_t total,
                                        int N,
                                        int M,
                                        int M_e) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int s = static_cast<int>(idx % 3);
    int64_t tmp = idx / 3;
    int m = static_cast<int>(tmp % M_e);
    tmp /= M_e;
    tmp /= N;
    int b = static_cast<int>(tmp);

    int target_length = static_cast<int>(list_M[b]);
    bool is_blank = (m % 2) == 0;
    float weight = is_blank ? blank_penalty : global_step_weights[s];

    if (s == 2 && m <= 2 * target_length) {
        if (is_blank) {
            weight = 1e20f;
        } else {
            int target_idx = m / 2;
            if (target_idx > 0 && target_idx < target_length &&
                targets[b * M + target_idx] == targets[b * M + target_idx - 1]) {
                weight = 1e20f;
            }
        }
    }

    if (s == 1 && is_blank) {
        int target_idx = m / 2;
        if (target_idx > 0 && target_idx < target_length &&
            targets[b * M + target_idx] == targets[b * M + target_idx - 1]) {
            weight = global_step_weights[1];
        }
    }

    W[idx] = weight;
}

__global__ void ctc_structure_kernel(const int64_t* __restrict__ targets,
                                     const int64_t* __restrict__ list_N,
                                     const int64_t* __restrict__ list_M,
                                     float* __restrict__ Y_e,
                                     int16_t* __restrict__ list_M_e,
                                     int16_t* __restrict__ B_start,
                                     int16_t* __restrict__ B_end,
                                     int64_t total,
                                     int M,
                                     int M_e,
                                     int D,
                                     int blank_index) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = static_cast<int>(idx / M_e);
    int m_e = static_cast<int>(idx % M_e);
    int target_length = static_cast<int>(list_M[b]);

    if (m_e <= 2 * target_length) {
        int label = (m_e % 2 == 0)
            ? blank_index
            : static_cast<int>(targets[b * M + m_e / 2]);
        Y_e[(idx * D) + label] = 1.0f;
    }

    if (m_e == 0) {
        int16_t last_n = static_cast<int16_t>(list_N[b] - 1);
        int16_t last_blank = static_cast<int16_t>(2 * target_length);

        list_M_e[b] = static_cast<int16_t>(2 * target_length + 1);

        int boundary_offset = b * 4;
        B_start[boundary_offset] = 0;
        B_start[boundary_offset + 1] = 0;
        B_start[boundary_offset + 2] = 0;
        B_start[boundary_offset + 3] = 1;

        B_end[boundary_offset] = last_n;
        B_end[boundary_offset + 1] = last_blank;
        B_end[boundary_offset + 2] = last_n;
        B_end[boundary_offset + 3] = static_cast<int16_t>(last_blank - 1);
    }
}

__global__ void subseq_initialize_kernel(const int64_t* __restrict__ list_N,
                                         const int64_t* __restrict__ list_M,
                                         const float* __restrict__ global_step_weights,
                                         int16_t* __restrict__ B_start,
                                         int16_t* __restrict__ B_end,
                                         float* __restrict__ start_penalty,
                                         float* __restrict__ end_penalty,
                                         int32_t* __restrict__ num_conditions,
                                         int64_t total,
                                         int max_conditions,
                                         bool sub_X,
                                         bool sub_Y,
                                         bool compensate_subseq) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;

    int b = static_cast<int>(idx / max_conditions);
    int i = static_cast<int>(idx % max_conditions);
    int N = static_cast<int>(list_N[b]);
    int M = static_cast<int>(list_M[b]);
    int x_conditions = sub_X && N > 2 ? N - 2 : 0;
    int y_conditions = sub_Y && M > 2 ? M - 2 : 0;
    int count = 1 + x_conditions + y_conditions;

    if (i == 0) {
        num_conditions[b] = count;
    }
    if (i >= count) return;

    int n_start;
    int m_start;
    int n_end;
    int m_end;
    float start_weight;
    float end_weight;

    if (i == 0) {
        n_start = 0;
        m_start = 0;
        n_end = N - 1;
        m_end = M - 1;
        start_weight = 1.0f;
        end_weight = 0.0f;
    } else if (i <= x_conditions) {
        int n = i;
        n_start = n;
        m_start = 0;
        n_end = n;
        m_end = M - 1;
        start_weight = compensate_subseq ? 1.0f + n * global_step_weights[0] : 1.0f;
        end_weight = compensate_subseq ? (N - 1 - n) * global_step_weights[0] : 0.0f;
    } else {
        int m = i - x_conditions;
        n_start = 0;
        m_start = m;
        n_end = N - 1;
        m_end = m;
        start_weight = compensate_subseq ? 1.0f + m * global_step_weights[1] : 1.0f;
        end_weight = compensate_subseq ? (M - 1 - m) * global_step_weights[1] : 0.0f;
    }

    int64_t boundary_offset = idx * 2;
    B_start[boundary_offset] = static_cast<int16_t>(n_start);
    B_start[boundary_offset + 1] = static_cast<int16_t>(m_start);
    B_end[boundary_offset] = static_cast<int16_t>(n_end);
    B_end[boundary_offset + 1] = static_cast<int16_t>(m_end);
    start_penalty[idx] = start_weight;
    end_penalty[idx] = end_weight;
}

__global__ void mse_grad_x_kernel(const float* __restrict__ X, const float* __restrict__ Y,
                                  const float* __restrict__ grad_C, float* __restrict__ grad_X,
                                  int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int n = tmp % N;
    int b = tmp / N;
    int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
    float x = X[xidx];
    float grad = 0.0f;
    for (int m = 0; m < M; ++m) {
        int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
        grad += 2.0f * (x - Y[yidx]) * grad_C[idx3(b, n, m, N, M)];
    }
    grad_X[xidx] = grad;
}

__global__ void mse_grad_y_kernel(const float* __restrict__ X, const float* __restrict__ Y,
                                  const float* __restrict__ grad_C, float* __restrict__ grad_Y,
                                  int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int m = tmp % M;
    int b = tmp / M;
    int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
    float y = Y[yidx];
    float grad = 0.0f;
    for (int n = 0; n < N; ++n) {
        int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
        grad += 2.0f * (y - X[xidx]) * grad_C[idx3(b, n, m, N, M)];
    }
    grad_Y[yidx] = grad;
}

__global__ void bce_grad_x_kernel(const float* __restrict__ X, const float* __restrict__ Y,
                                  const float* __restrict__ grad_C, float* __restrict__ grad_X,
                                  int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int n = tmp % N;
    int b = tmp / N;
    int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
    float x = X[xidx];
    float grad = 0.0f;
    for (int m = 0; m < M; ++m) {
        int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
        float y = Y[yidx];
        grad += (-(y / x) + (1.0f - y) / (1.0f - x)) * grad_C[idx3(b, n, m, N, M)];
    }
    grad_X[xidx] = grad;
}

__global__ void bce_grad_y_kernel(const float* __restrict__ logX, const float* __restrict__ log1minusX,
                                  const float* __restrict__ grad_C, float* __restrict__ grad_Y,
                                  int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int m = tmp % M;
    int b = tmp / M;
    int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
    float grad = 0.0f;
    for (int n = 0; n < N; ++n) {
        int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
        grad += (-logX[xidx] + log1minusX[xidx]) * grad_C[idx3(b, n, m, N, M)];
    }
    grad_Y[yidx] = grad;
}

__global__ void ctc_grad_x_kernel(const float* __restrict__ Y, const float* __restrict__ grad_C,
                                  float* __restrict__ grad_X, int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int n = tmp % N;
    int b = tmp / N;
    int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
    float grad = 0.0f;
    for (int m = 0; m < M; ++m) {
        int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
        grad -= Y[yidx] * grad_C[idx3(b, n, m, N, M)];
    }
    grad_X[xidx] = grad;
}

__global__ void ctc_grad_y_kernel(const float* __restrict__ X, const float* __restrict__ grad_C,
                                  float* __restrict__ grad_Y, int64_t total, int N, int M, int D, int Q) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int q = idx % Q;
    int tmp = idx / Q;
    int d = tmp % D;
    tmp /= D;
    int m = tmp % M;
    int b = tmp / M;
    int64_t yidx = ((static_cast<int64_t>(b) * M + m) * D + d) * Q + q;
    float grad = 0.0f;
    for (int n = 0; n < N; ++n) {
        int64_t xidx = ((static_cast<int64_t>(b) * N + n) * D + d) * Q + q;
        grad -= X[xidx] * grad_C[idx3(b, n, m, N, M)];
    }
    grad_Y[yidx] = grad;
}

// ---------------------------------------------------------------------------------------------------------
// dDTW recursion
//
// Forward:  D[n, m] = min_s( W[n, m, s] * C[n, m] + D[n - a_s, m - b_s] , C_start[n, m] )
// Backward: E[n, m] = sum_s E[n + a_s, m + b_s] * K[n + a_s, m + b_s, s] + GE[n, m],  grad_C = grad_out * E * G
// with K the gradients of the minimum function of a cell, G = dD/dC of a cell and GE the gradients of the
// end conditions. K and G are not stored: they depend only on C, D and W and are recomputed from them with
// ddtw_local_min, which gives exactly the values of the forward pass.
//
// Both recursions run as a tiled wavefront: the matrix is split into tile x tile tiles, and the tiles on one
// anti-diagonal of tiles are independent (with steps a_s, b_s >= 0 the predecessors of a cell lie in tiles
// with a smaller tile index sum). One launch computes one anti-diagonal of tiles, one block per tile and batch
// item. Within a tile, the cells are computed in shared memory by a wavefront over the local anti-diagonals.
// ---------------------------------------------------------------------------------------------------------

// Step sizes (a_s, b_s): cell (n, m) has the predecessor (n - a_s, m - b_s) for step s. Passed to the kernels
// by value as __grid_constant__, so the loops over the steps read them from the constant bank.
struct Steps {
    int S;             // number of steps
    int max_a, max_b;  // largest step components: rows and columns of the halo of a tile
    int a[MAX_STEPS];
    int b[MAX_STEPS];
};

// Step weights W[b, n, m, s], indexed with their strides: global weights are an expanded view (strides 0)
// and need no memory, per-cell weights are a full tensor.
struct StepWeights {
    const float* __restrict__ ptr;
    int64_t sb, sn, sm, ss;
    __device__ __forceinline__ float operator()(int b, int n, int m, int s) const {
        return ptr[b * sb + n * sn + m * sm + s * ss];
    }
};

// Boundary conditions are stored sparsely: per batch item, the keys n * M + m of its conditions, sorted
// ascending (unused conditions have key INT64_MAX). Returns the index of the last condition at the key in
// sorted order (the sort is stable: the last one given), or -1.
__device__ __forceinline__ int find_condition(const int64_t* __restrict__ keys, int count, int64_t key) {
    int lo = 0;
    int hi = count;
    while (lo < hi) {
        int mid = (lo + hi) / 2;
        if (keys[mid] <= key) {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    return (lo > 0 && keys[lo - 1] == key) ? lo - 1 : -1;
}

// Keys of the boundary conditions [B, K, 2], one thread per condition. Unused conditions (i >= num_conditions[b])
// and, with check_range, conditions outside the active lengths get key INT64_MAX: they sort to the end and
// match no cell.
__global__ void condition_keys_kernel(const int16_t* __restrict__ conditions, const int32_t* __restrict__ num_conditions,
                                      const int16_t* __restrict__ list_N, const int16_t* __restrict__ list_M,
                                      int64_t* __restrict__ keys, int B, int K, int M, bool check_range) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(B) * K) return;
    int b = static_cast<int>(idx / K);
    int i = static_cast<int>(idx % K);
    int n = conditions[idx * 2];
    int m = conditions[idx * 2 + 1];
    bool valid = i < num_conditions[b];
    if (check_range) {
        valid = valid && n >= 0 && m >= 0 && n < list_N[b] && m < list_M[b];
    }
    keys[idx] = valid ? static_cast<int64_t>(n) * M + m : std::numeric_limits<int64_t>::max();
}

// Loops over the NS argument slots of a cell's minimum are fully unrolled for the register paths of local_min_t
// (NS <= 8); the generic path (NS == MAX_STEPS) keeps them as loops.
template <int NS>
constexpr int slot_unroll() { return NS <= 8 ? NS : 1; }
// Number of slots to loop over with S steps: all NS (a constant trip count) for the unrolled paths, S + 1 for
// the generic one.
template <int NS>
__device__ __forceinline__ int slot_count(int S) { return NS <= 8 ? NS : S + 1; }

// Local minimum of cell (n, m), read from global memory: returns D[n, m] and the gradients of the minimum
// function with respect to its arguments (one per step, then the start condition).
template <int MF, int NS>
__device__ __forceinline__ float ddtw_local_min(int b, int n, int m, const float* __restrict__ C, const float* __restrict__ D,
        StepWeights W, const Steps& steps, const int64_t* __restrict__ start_keys, const float* __restrict__ start_weights,
        int max_start, float gamma, int min_func, int N, int M, float (&grads)[NS]) {
    float d_dir[NS];
    const int S = steps.S;
    float c = C[idx3(b, n, m, N, M)];
    int i_start = find_condition(start_keys + b * max_start, max_start, static_cast<int64_t>(n) * M + m);
#pragma unroll slot_unroll<NS>()
    for (int s = 0; s < slot_count<NS>(S); ++s) {
        if (s < S) {
            int n_prev = n - steps.a[s];
            int m_prev = m - steps.b[s];
            d_dir[s] = (n_prev >= 0 && m_prev >= 0) ? W(b, n, m, s) * c + D[idx3(b, n_prev, m_prev, N, M)] : INFINITY;
        } else if (s == S) {
            d_dir[s] = i_start >= 0 ? c * start_weights[b * max_start + i_start] : INFINITY;
        }
    }
    return local_min_t<MF, NS, true>(d_dir, S + 1, gamma, min_func, grads);
}

// Derivative of D[n, m] with respect to C[n, m], from the local gradients.
template <int NS>
__device__ __forceinline__ float ddtw_local_G(int b, int n, int m, StepWeights W, const float (&grads)[NS], int S) {
    float g = 0.0f;
#pragma unroll slot_unroll<NS>()
    for (int s = 0; s < slot_count<NS>(S); ++s) {
        if (s == S) g = grads[s];
    }
#pragma unroll slot_unroll<NS>()
    for (int s = 0; s < slot_count<NS>(S); ++s) {
        if (s < S) g += grads[s] * W(b, n, m, s);
    }
    return g;
}

// Programmatic dependent launch (compute capability >= 9.0): the tile kernels of consecutive anti-diagonals
// are launched so that a kernel can start while the previous one is still running. Each kernel first does the
// work that does not depend on the previous anti-diagonal (loading C, W and the boundary conditions, computing
// the gradients K), then waits for the previous kernel to complete and its writes to be visible
// (wait_for_previous_grid), and allows the next kernel to start (allow_next_grid). Without programmatic launch
// (the first anti-diagonal, older GPUs, or code compiled for compute capability < 9.0, where both are compiled
// out: see supports_programmatic_launch), the previous kernel has completed at kernel start.
__device__ __forceinline__ void wait_for_previous_grid() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;" ::: "memory");
#endif
}

__device__ __forceinline__ void allow_next_grid() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;");
#endif
}

// Position of the block's tile: tile row first_tile_row + blockIdx.y on anti-diagonal tile_diag, batch item
// blockIdx.x (gridDim.x has no practical limit, gridDim.y at most 65535 tiles per anti-diagonal).
struct TilePosition {
    int b, n0, m0;
    __device__ TilePosition(int tile, int tile_diag, int first_tile_row) {
        b = blockIdx.x;
        int tile_row = first_tile_row + blockIdx.y;
        n0 = tile_row * tile;
        m0 = (tile_diag - tile_row) * tile;
    }
};

// E of the cells that later backward tiles read as their halo, for the fused backward (whose buffer E holds
// grad_C instead of E). The halo of a tile consists of the first max_a rows (rows strip) and the first max_b
// columns (columns strip) of the tiles above and to the right of it: a halo cell in a row n >= n0 + tile lies in
// the first max_a rows of its own tile, any other halo cell in the first max_b columns of its own tile.
// rows: [B][tiles_N][max_a][M], cols: [B][tiles_M][max_b][N].
struct EdgeStrips {
    bool enabled;
    float* rows;
    float* cols;
    int tile, tiles_N, tiles_M, max_a, max_b, N, M;

    __device__ __forceinline__ bool fused() const { return enabled; }
    __device__ __forceinline__ int64_t row_index(int b, int n, int m) const {
        return ((static_cast<int64_t>(b) * tiles_N + n / tile) * max_a + n % tile) * M + m;
    }
    __device__ __forceinline__ int64_t col_index(int b, int n, int m) const {
        return ((static_cast<int64_t>(b) * tiles_M + m / tile) * max_b + m % tile) * N + n;
    }
    __device__ __forceinline__ float load(int b, int n, int m, bool in_rows) const {
        return in_rows ? rows[row_index(b, n, m)] : cols[col_index(b, n, m)];
    }
};

// Forward pass over one anti-diagonal of tiles.
// Phase 1 loads, in parallel, C, W and the start value of the tile's cells and then, after the previous
// anti-diagonal has completed, D of the halo cells above and to the left (max_a rows, max_b columns) into shared
// memory. Phase 2 runs the
// wavefront over the tile's local anti-diagonals (thread r computes row r of the tile), with the arithmetic of
// ddtw_local_min. Phase 3 writes D of the tile to global memory.
// Shared memory: (tile + max_a) * (tile + max_b) + tile * tile * (S + 2) floats.
template <int MF, int NS>
__global__ void ddtw_forward_tile_kernel(const float* __restrict__ C, float* __restrict__ D, StepWeights W,
        const __grid_constant__ Steps steps, const int64_t* __restrict__ start_keys,
        const float* __restrict__ start_weights, int max_start, float gamma, int min_func,
        const int16_t* __restrict__ list_N, const int16_t* __restrict__ list_M, int N, int M,
        int tile, int tile_diag, int first_tile_row) {
    extern __shared__ float shared[];
    const TilePosition pos(tile, tile_diag, first_tile_row);
    const int b = pos.b, n0 = pos.n0, m0 = pos.m0;
    const int len_N = list_N[b];
    const int len_M = list_M[b];
    if (n0 >= len_N || m0 >= len_M) return;  // uniform for the whole block

    const int S = steps.S;
    const int max_a = steps.max_a;
    const int max_b = steps.max_b;
    const int cols = tile + max_b;            // region: rows n0 - max_a ... n0 + tile - 1,
    const int rows = tile + max_a;            //         columns m0 - max_b ... m0 + tile - 1
    const int T2 = tile * tile;
    float* D_sh = shared;                     // [rows][cols]
    float* C_sh = D_sh + rows * cols;         // [tile][tile]
    float* start_sh = C_sh + T2;              // [tile][tile]
    float* W_sh = start_sh + T2;              // [tile][tile][S]

    // phase 1
    for (int i = threadIdx.x; i < T2; i += blockDim.x) {
        int n = n0 + i / tile;
        int m = m0 + i % tile;
        if (n < len_N && m < len_M) {
            C_sh[i] = C[idx3(b, n, m, N, M)];
            int i_start = find_condition(start_keys + b * max_start, max_start, static_cast<int64_t>(n) * M + m);
            start_sh[i] = i_start >= 0 ? C_sh[i] * start_weights[b * max_start + i_start] : INFINITY;
            for (int s = 0; s < S; ++s) {
                W_sh[i * S + s] = W(b, n, m, s);
            }
        }
    }
    wait_for_previous_grid();  // D of the halo is written by the previous anti-diagonals
    allow_next_grid();
    for (int i = threadIdx.x; i < rows * cols; i += blockDim.x) {
        int r = i / cols - max_a;
        int c = i % cols - max_b;
        int n = n0 + r;
        int m = m0 + c;
        if ((r < 0 || c < 0) && n >= 0 && m >= 0 && n < len_N && m < len_M) {
            D_sh[i] = D[idx3(b, n, m, N, M)];
        }
    }
    __syncthreads();

    // phase 2
    const int r = threadIdx.x;
    const int n = n0 + r;
    for (int q = 0; q < 2 * tile - 1; ++q) {
        int c = q - r;
        int m = m0 + c;
        if (r < tile && c >= 0 && c < tile && n < len_N && m < len_M) {
            int i = r * tile + c;
            float* d_cell = &D_sh[(r + max_a) * cols + (c + max_b)];
            float d_dir[NS];
            float grads[NS];  // unused by the register paths (value only)
#pragma unroll slot_unroll<NS>()
            for (int s = 0; s < slot_count<NS>(S); ++s) {
                if (s < S) {
                    int a_s = steps.a[s];
                    int b_s = steps.b[s];
                    d_dir[s] = (n >= a_s && m >= b_s) ? W_sh[i * S + s] * C_sh[i] + d_cell[-(a_s * cols + b_s)] : INFINITY;
                } else if (s == S) {
                    d_dir[s] = start_sh[i];
                }
            }
            *d_cell = local_min_t<MF, NS, false>(d_dir, S + 1, gamma, min_func, grads);
        }
        __syncthreads();
    }

    // phase 3
    for (int i = threadIdx.x; i < T2; i += blockDim.x) {
        int r_i = i / tile;
        int c_i = i % tile;
        if (n0 + r_i < len_N && m0 + c_i < len_M) {
            D[idx3(b, n0 + r_i, m0 + c_i, N, M)] = D_sh[(r_i + max_a) * cols + (c_i + max_b)];
        }
    }
}

// Backward pass over one anti-diagonal of tiles (in reverse order of the forward pass).
// Phase 1 computes, fully in parallel, the gradients K of the tile's cells and of the halo cells below and to
// the right that are successors of the tile's cells (max_a rows, max_b columns), and initializes E: the end
// gradient for the tile's cells and, after the previous anti-diagonal has completed, E from global memory for
// the halo cells.
// Phase 2 runs the wavefront over the local anti-diagonals in reverse order (thread r computes row r of the
// tile); it only combines E and K in shared memory. Phase 3 writes E of the tile to global memory.
// Shared memory: R * (S + 1) floats with R = (tile + max_a) * (tile + max_b).
//
// Fused variant (strips.fused(), see EdgeStrips): phase 1 also keeps G of the tile cells (R * (S + 1) + tile^2
// floats of shared memory), and phase 3 writes grad_C = grad_output * E * G to the buffer E (0 for cells
// outside the active lengths) and E of the tile's edge strips to strips, from which later tiles load their halo.
// This saves the separate pass of ddtw_backward_finalize_kernel over the whole matrix.
template <int MF, int NS>
__global__ void ddtw_backward_tile_kernel(float* __restrict__ E, EdgeStrips strips,
        const float* __restrict__ grad_output, const int64_t* __restrict__ end_keys,
        const float* __restrict__ end_grads, int max_end, const float* __restrict__ C, const float* __restrict__ D,
        StepWeights W, const __grid_constant__ Steps steps, const int64_t* __restrict__ start_keys,
        const float* __restrict__ start_weights, int max_start, float gamma, int min_func,
        const int16_t* __restrict__ list_N, const int16_t* __restrict__ list_M, int N, int M,
        int tile, int tile_diag, int first_tile_row) {
    extern __shared__ float shared[];
    const TilePosition pos(tile, tile_diag, first_tile_row);
    const int b = pos.b, n0 = pos.n0, m0 = pos.m0;
    const int len_N = list_N[b];
    const int len_M = list_M[b];
    const bool fused = strips.fused();
    if (n0 >= len_N || m0 >= len_M) {  // uniform for the whole block
        if (fused) {  // no recursion here: grad_C = 0
            for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
                int n = n0 + i / tile;
                int m = m0 + i % tile;
                if (n < N && m < M) E[idx3(b, n, m, N, M)] = 0.0f;
            }
        }
        return;
    }

    const int S = steps.S;
    const int cols = tile + steps.max_b;
    const int R = (tile + steps.max_a) * cols;
    float* E_sh = shared;                    // [rows][cols]
    float* K_sh = shared + R;                // [rows][cols][S]
    float* G_sh = shared + R * (S + 1);      // [tile][tile], fused only

    // phase 1
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        int r = i / cols;
        int c = i % cols;
        int n = n0 + r;
        int m = m0 + c;
        if (n < len_N && m < len_M) {
            float grads[NS];
            ddtw_local_min<MF, NS>(b, n, m, C, D, W, steps, start_keys, start_weights, max_start, gamma, min_func, N, M, grads);
#pragma unroll slot_unroll<NS>()
            for (int s = 0; s < slot_count<NS>(S); ++s) {
                if (s < S) K_sh[i * S + s] = grads[s];
            }
            if (r < tile && c < tile) {
                int i_end = find_condition(end_keys + b * max_end, max_end, static_cast<int64_t>(n) * M + m);
                E_sh[i] = i_end >= 0 ? end_grads[b * max_end + i_end] : 0.0f;
                if (fused) G_sh[r * tile + c] = ddtw_local_G(b, n, m, W, grads, S);
            }
        }
    }
    wait_for_previous_grid();  // E of the halo is written by the previous anti-diagonals
    allow_next_grid();
    for (int i = threadIdx.x; i < R; i += blockDim.x) {
        int r = i / cols;
        int c = i % cols;
        int n = n0 + r;
        int m = m0 + c;
        if ((r >= tile || c >= tile) && n < len_N && m < len_M) {
            E_sh[i] = fused ? strips.load(b, n, m, r >= tile) : E[idx3(b, n, m, N, M)];
        }
    }
    __syncthreads();

    // phase 2
    const int r = threadIdx.x;
    const int n = n0 + r;
    for (int q = 2 * tile - 2; q >= 0; --q) {
        int c = q - r;
        int m = m0 + c;
        if (r < tile && c >= 0 && c < tile && n < len_N && m < len_M) {
            int i = r * cols + c;
            float e = 0.0f;
#pragma unroll slot_unroll<NS>()
            for (int s = 0; s < slot_count<NS>(S); ++s) {
                int a_s = steps.a[s];
                int b_s = steps.b[s];
                if (s < S && n + a_s < len_N && m + b_s < len_M) {
                    int j = i + a_s * cols + b_s;
                    e += E_sh[j] * K_sh[j * S + s];
                }
            }
            e += E_sh[i];  // end gradient (from phase 1)
            E_sh[i] = e;
        }
        __syncthreads();
    }

    // phase 3
    if (!fused) {
        for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
            int r_i = i / tile;
            int c_i = i % tile;
            if (n0 + r_i < len_N && m0 + c_i < len_M) {
                E[idx3(b, n0 + r_i, m0 + c_i, N, M)] = E_sh[r_i * cols + c_i];
            }
        }
        return;
    }
    const float g_out = grad_output[b];
    for (int i = threadIdx.x; i < tile * tile; i += blockDim.x) {
        int r_i = i / tile;
        int c_i = i % tile;
        int n_i = n0 + r_i;
        int m_i = m0 + c_i;
        if (n_i >= N || m_i >= M) continue;
        if (n_i < len_N && m_i < len_M) {
            float e = E_sh[r_i * cols + c_i];
            E[idx3(b, n_i, m_i, N, M)] = g_out * e * G_sh[r_i * tile + c_i];  // as ddtw_backward_finalize_kernel
            if (r_i < steps.max_a) strips.rows[strips.row_index(b, n_i, m_i)] = e;
            if (c_i < steps.max_b) strips.cols[strips.col_index(b, n_i, m_i)] = e;
        } else {
            E[idx3(b, n_i, m_i, N, M)] = 0.0f;
        }
    }
}

// Cost and gradients of the end conditions of batch item blockIdx.x (single thread). With more than MAX_STEPS
// end conditions, only the costs; endpoint_min_large_kernel computes the minimum.
__global__ void ddtw_forward_end_kernel(const float* __restrict__ C, const float* __restrict__ D,
                                        const int16_t* __restrict__ B_end,
                                        const float* __restrict__ W_end, float* __restrict__ cost_end,
                                        float* __restrict__ grad_end, float* __restrict__ cost_out,
                                        float gamma, int min_func, const int32_t* __restrict__ num_end_conditions,
                                        int N, int M, int max_end) {
    int b = blockIdx.x;
    int n_end = static_cast<int>(num_end_conditions[b]);
    for (int i = 0; i < n_end; ++i) {
        int n = static_cast<int>(B_end[(b * max_end + i) * 2]);
        int m = static_cast<int>(B_end[(b * max_end + i) * 2 + 1]);
        cost_end[b * max_end + i] = D[idx3(b, n, m, N, M)] + W_end[b * max_end + i] * C[idx3(b, n, m, N, M)];
    }

    if (max_end <= MAX_STEPS) {
        float val = 0.0f;
        float end_grads[MAX_STEPS];
        min_dispatch_device(&cost_end[b * max_end], max_end, gamma, min_func, &val, end_grads);
        cost_out[b] = val;
        for (int i = 0; i < max_end; ++i) {
            grad_end[b * max_end + i] = end_grads[i];
        }
    }
}

__global__ void endpoint_min_large_kernel(const float* __restrict__ cost_end,
                                          float* __restrict__ grad_end,
                                          float* __restrict__ cost_out,
                                          const int32_t* __restrict__ num_end_conditions,
                                          float gamma, int min_func, int max_end) {
    int b = blockIdx.x;
    int tid = threadIdx.x;
    int n_end = static_cast<int>(num_end_conditions[b]);
    __shared__ float s_val[THREADS_PER_BLOCK];
    __shared__ float s_aux[THREADS_PER_BLOCK];
    __shared__ int s_idx[THREADS_PER_BLOCK];
    __shared__ int s_all_inf[THREADS_PER_BLOCK];
    __shared__ float shared_min;
    __shared__ float shared_sum;
    __shared__ float shared_weighted;
    __shared__ int shared_min_idx;

    if (min_func == MINFUNC_HARDMIN) {
        float local_min = INFINITY;
        int local_idx = 0;
        int local_all_inf = 1;
        for (int i = tid; i < n_end; i += blockDim.x) {
            float v = cost_end[b * max_end + i];
            local_all_inf = local_all_inf && isinf(v);
            if (v < local_min) {
                local_min = v;
                local_idx = i;
            }
        }
        s_val[tid] = local_min;
        s_idx[tid] = local_idx;
        s_all_inf[tid] = local_all_inf;
        __syncthreads();

        for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_all_inf[tid] = s_all_inf[tid] && s_all_inf[tid + stride];
                float other_val = s_val[tid + stride];
                int other_idx = s_idx[tid + stride];
                if (other_val < s_val[tid] || (other_val == s_val[tid] && other_idx < s_idx[tid])) {
                    s_val[tid] = other_val;
                    s_idx[tid] = other_idx;
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            shared_min = s_val[0];
            shared_min_idx = s_idx[0];
            cost_out[b] = s_all_inf[0] ? INFINITY : shared_min;
        }
        __syncthreads();

        float all_inf_grad = 1.0f / static_cast<float>(n_end);
        for (int i = tid; i < n_end; i += blockDim.x) {
            float grad = s_all_inf[0] ? all_inf_grad : (i == shared_min_idx ? 1.0f : 0.0f);
            grad_end[b * max_end + i] = grad;
        }
        return;
    }

    float local_min = INFINITY;
    int local_all_inf = 1;
    for (int i = tid; i < n_end; i += blockDim.x) {
        float v = cost_end[b * max_end + i];
        if (min_func == MINFUNC_SMOOTHMIN) {
            v = fminf(v, 1e20f);
        }
        local_all_inf = local_all_inf && isinf(v);
        local_min = fminf(local_min, v);
    }
    s_val[tid] = local_min;
    s_all_inf[tid] = local_all_inf;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_all_inf[tid] = s_all_inf[tid] && s_all_inf[tid + stride];
            s_val[tid] = fminf(s_val[tid], s_val[tid + stride]);
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_min = s_val[0];
    }
    __syncthreads();

    if (min_func == MINFUNC_SOFTMIN && s_all_inf[0]) {
        if (tid == 0) {
            cost_out[b] = INFINITY;
        }
        __syncthreads();

        float grad = 1.0f / static_cast<float>(n_end);
        for (int i = tid; i < n_end; i += blockDim.x) {
            grad_end[b * max_end + i] = grad;
        }
        return;
    }

    float local_sum = 0.0f;
    float local_weighted = 0.0f;
    for (int i = tid; i < n_end; i += blockDim.x) {
        float v = cost_end[b * max_end + i];
        if (min_func == MINFUNC_SMOOTHMIN) {
            v = fminf(v, 1e20f);
        }
        float e = expf(-(v - shared_min) / gamma);
        local_sum += e;
        local_weighted += (v - shared_min) * e;  // relative to the minimum, see smoothmin_device
    }
    s_val[tid] = local_sum;
    s_aux[tid] = local_weighted;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s_val[tid] += s_val[tid + stride];
            s_aux[tid] += s_aux[tid + stride];
        }
        __syncthreads();
    }

    if (tid == 0) {
        shared_sum = s_val[0];
        shared_weighted = s_aux[0] / shared_sum;  // weighted mean minus shared_min
        if (min_func == MINFUNC_SOFTMIN) {
            cost_out[b] = -gamma * (-shared_min / gamma + logf(shared_sum));
        } else {
            cost_out[b] = shared_min + shared_weighted;
        }
    }
    __syncthreads();

    for (int i = tid; i < n_end; i += blockDim.x) {
        float v = cost_end[b * max_end + i];
        if (min_func == MINFUNC_SMOOTHMIN) {
            v = fminf(v, 1e20f);
        }
        float p = expf(-(v - shared_min) / gamma) / shared_sum;
        float grad = p;
        if (min_func == MINFUNC_SMOOTHMIN) {
            grad = p * (1.0f - ((v - shared_min) - shared_weighted) / gamma);
        }
        grad_end[b * max_end + i] = grad;
    }
}

// Cell (b, n, m) of thread idx in a grid over all B * N * M cells (idx < B * N * M); false outside the active
// lengths.
__device__ __forceinline__ bool cell_of_thread(int64_t idx, int N, int M, const int16_t* __restrict__ list_N,
                                               const int16_t* __restrict__ list_M, int& b, int& n, int& m) {
    m = static_cast<int>(idx % M);
    n = static_cast<int>((idx / M) % N);
    b = static_cast<int>(idx / (static_cast<int64_t>(N) * M));
    return n < list_N[b] && m < list_M[b];
}

// G = dD/dC for all cells (only for store_debug).
__global__ void ddtw_local_G_kernel(float* __restrict__ G, const float* __restrict__ C, const float* __restrict__ D,
        StepWeights W, const __grid_constant__ Steps steps, const int64_t* __restrict__ start_keys,
        const float* __restrict__ start_weights, int max_start, float gamma, int min_func,
        const int16_t* __restrict__ list_N, const int16_t* __restrict__ list_M, int B, int N, int M) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    int b, n, m;
    if (idx >= static_cast<int64_t>(B) * N * M || !cell_of_thread(idx, N, M, list_N, list_M, b, n, m)) return;
    float grads[MAX_STEPS];
    ddtw_local_min<0, MAX_STEPS>(b, n, m, C, D, W, steps, start_keys, start_weights, max_start, gamma, min_func, N, M, grads);
    G[idx3(b, n, m, N, M)] = ddtw_local_G(b, n, m, W, grads, steps.S);
}

// grad_C = grad_output * E * G, in place in the buffer that holds E after the backward recursion; 0 outside the
// active lengths (where the recursion leaves E uninitialized).
template <int MF, int NS>
__global__ void ddtw_backward_finalize_kernel(float* __restrict__ E_to_grad_C, const float* __restrict__ grad_output,
        const float* __restrict__ C, const float* __restrict__ D, StepWeights W, const __grid_constant__ Steps steps,
        const int64_t* __restrict__ start_keys, const float* __restrict__ start_weights, int max_start,
        float gamma, int min_func, const int16_t* __restrict__ list_N, const int16_t* __restrict__ list_M,
        int B, int N, int M) {
    int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= static_cast<int64_t>(B) * N * M) return;
    int b, n, m;
    if (!cell_of_thread(idx, N, M, list_N, list_M, b, n, m)) {
        E_to_grad_C[idx] = 0.0f;
        return;
    }
    float grads[NS];
    ddtw_local_min<MF, NS>(b, n, m, C, D, W, steps, start_keys, start_weights, max_start, gamma, min_func, N, M, grads);
    float e = E_to_grad_C[idx3(b, n, m, N, M)];
    E_to_grad_C[idx3(b, n, m, N, M)] = grad_output[b] * e * ddtw_local_G(b, n, m, W, grads, steps.S);
}

}  // namespace

torch::Tensor mse_cost_forward_cuda(torch::Tensor X, torch::Tensor Y) {
    CHECK_CUDA(X); CHECK_CUDA(Y); CHECK_FLOAT(X); CHECK_FLOAT(Y);
    X = X.contiguous();
    Y = Y.contiguous();
    int B = X.size(0), N = X.size(1), D = X.size(2), Q = X.size(3), M = Y.size(1);
    auto C = torch::empty({B, N, M}, X.options());
    int64_t total = static_cast<int64_t>(B) * N * M;
    mse_cost_forward_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Y.data_ptr<float>(), C.data_ptr<float>(), total, N, M, D, Q);
    return C;
}

torch::Tensor bce_cost_forward_cuda(torch::Tensor logX, torch::Tensor log1minusX, torch::Tensor Y) {
    CHECK_CUDA(logX); CHECK_CUDA(log1minusX); CHECK_CUDA(Y); CHECK_FLOAT(logX); CHECK_FLOAT(log1minusX); CHECK_FLOAT(Y);
    logX = logX.contiguous();
    log1minusX = log1minusX.contiguous();
    Y = Y.contiguous();
    int B = logX.size(0), N = logX.size(1), D = logX.size(2), Q = logX.size(3), M = Y.size(1);
    auto C = torch::empty({B, N, M}, logX.options());
    int64_t total = static_cast<int64_t>(B) * N * M;
    bce_cost_forward_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        logX.data_ptr<float>(), log1minusX.data_ptr<float>(), Y.data_ptr<float>(), C.data_ptr<float>(), total, N, M, D, Q);
    return C;
}

torch::Tensor ctc_cost_forward_cuda(torch::Tensor X, torch::Tensor Y) {
    CHECK_CUDA(X); CHECK_CUDA(Y); CHECK_FLOAT(X); CHECK_FLOAT(Y);
    X = X.contiguous();
    Y = Y.contiguous();
    int B = X.size(0), N = X.size(1), D = X.size(2), Q = X.size(3), M = Y.size(1);
    auto C = torch::empty({B, N, M}, X.options());
    int64_t total = static_cast<int64_t>(B) * N * M;
    ctc_cost_forward_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Y.data_ptr<float>(), C.data_ptr<float>(), total, N, M, D, Q);
    return C;
}

std::vector<torch::Tensor> ctc_initialize_cuda(torch::Tensor X,
                                               torch::Tensor targets,
                                               torch::Tensor list_N,
                                               torch::Tensor list_M,
                                               torch::Tensor global_step_weights,
                                               double blank_penalty,
                                               int64_t blank_index) {
    CHECK_CUDA(X); CHECK_CUDA(targets); CHECK_CUDA(list_N); CHECK_CUDA(list_M); CHECK_CUDA(global_step_weights);
    CHECK_FLOAT(X); CHECK_FLOAT(global_step_weights);
    TORCH_CHECK(X.dim() == 3, "X must have shape [B, N, D]");
    TORCH_CHECK(targets.dim() == 2, "targets must have shape [B, M]");
    TORCH_CHECK(targets.size(0) == X.size(0), "targets and X must have the same batch size");
    TORCH_CHECK(list_N.dim() == 1 && list_N.size(0) == targets.size(0), "list_N must have shape [B]");
    TORCH_CHECK(list_M.dim() == 1 && list_M.size(0) == targets.size(0), "list_M must have shape [B]");
    TORCH_CHECK(global_step_weights.numel() == 3, "global_step_weights must contain exactly three weights");
    TORCH_CHECK(blank_index >= 0 && blank_index < X.size(2), "blank_index must index a class dimension of X");
    TORCH_CHECK(X.device() == targets.device() && X.device() == list_N.device() &&
                X.device() == list_M.device() && X.device() == global_step_weights.device(),
                "all CTC initialization tensors must be on the same CUDA device");

    targets = targets.to(torch::kInt64).contiguous();
    list_N = list_N.to(torch::kInt64).contiguous();
    list_M = list_M.to(torch::kInt64).contiguous();
    global_step_weights = global_step_weights.contiguous();

    int B = X.size(0);
    int N = X.size(1);
    int D = X.size(2);
    int M = targets.size(1);
    int M_e = 2 * M + 1;
    auto W = torch::empty({B, N, M_e, 3}, X.options());
    auto Y_e = torch::zeros({B, M_e, D}, X.options());
    auto int16_options = targets.options().dtype(torch::kInt16);
    auto list_M_e = torch::empty({B}, int16_options);
    auto B_start = torch::empty({B, 2, 2}, int16_options);
    auto B_end = torch::empty({B, 2, 2}, int16_options);
    int64_t weights_total = W.numel();
    int64_t structure_total = static_cast<int64_t>(B) * M_e;

    ctc_step_weights_kernel<<<ceil_div(weights_total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        targets.data_ptr<int64_t>(), list_M.data_ptr<int64_t>(), global_step_weights.data_ptr<float>(),
        static_cast<float>(blank_penalty), W.data_ptr<float>(), weights_total, N, M, M_e);
    ctc_structure_kernel<<<ceil_div(structure_total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        targets.data_ptr<int64_t>(), list_N.data_ptr<int64_t>(), list_M.data_ptr<int64_t>(),
        Y_e.data_ptr<float>(), list_M_e.data_ptr<int16_t>(), B_start.data_ptr<int16_t>(), B_end.data_ptr<int16_t>(),
        structure_total, M, M_e, D, static_cast<int>(blank_index));
    return {W, Y_e, list_M_e, B_start, B_end};
}

std::vector<torch::Tensor> subseq_initialize_cuda(torch::Tensor list_N,
                                                  torch::Tensor list_M,
                                                  torch::Tensor global_step_weights,
                                                  int64_t N_max,
                                                  int64_t M_max,
                                                  bool sub_X,
                                                  bool sub_Y,
                                                  bool compensate_subseq) {
    CHECK_CUDA(list_N); CHECK_CUDA(list_M); CHECK_CUDA(global_step_weights);
    CHECK_FLOAT(global_step_weights);
    TORCH_CHECK(list_N.dim() == 1, "list_N must have shape [B]");
    TORCH_CHECK(list_M.dim() == 1 && list_M.size(0) == list_N.size(0),
                "list_M must have shape [B]");
    TORCH_CHECK(global_step_weights.numel() >= 2, "global_step_weights must contain at least two weights");
    TORCH_CHECK(N_max > 0 && M_max > 0, "maximum sequence lengths must be positive");
    TORCH_CHECK(list_N.device() == list_M.device() && list_N.device() == global_step_weights.device(),
                "all subsequence initialization tensors must be on the same CUDA device");

    list_N = list_N.to(torch::kInt64).contiguous();
    list_M = list_M.to(torch::kInt64).contiguous();
    global_step_weights = global_step_weights.contiguous();

    int B = list_N.size(0);
    int max_x_conditions = sub_X && N_max > 2 ? static_cast<int>(N_max - 2) : 0;
    int max_y_conditions = sub_Y && M_max > 2 ? static_cast<int>(M_max - 2) : 0;
    int max_conditions = 1 + max_x_conditions + max_y_conditions;
    auto int16_options = list_N.options().dtype(torch::kInt16);
    auto B_start = torch::empty({B, max_conditions, 2}, int16_options);
    auto B_end = torch::empty({B, max_conditions, 2}, int16_options);
    auto start_penalty = torch::empty({B, max_conditions}, global_step_weights.options());
    auto end_penalty = torch::empty({B, max_conditions}, global_step_weights.options());
    auto num_conditions = torch::empty({B}, list_N.options().dtype(torch::kInt32));
    int64_t total = static_cast<int64_t>(B) * max_conditions;

    subseq_initialize_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        list_N.data_ptr<int64_t>(), list_M.data_ptr<int64_t>(), global_step_weights.data_ptr<float>(),
        B_start.data_ptr<int16_t>(), B_end.data_ptr<int16_t>(), start_penalty.data_ptr<float>(),
        end_penalty.data_ptr<float>(), num_conditions.data_ptr<int32_t>(), total, max_conditions,
        sub_X, sub_Y, compensate_subseq);
    return {B_start, B_end, start_penalty, end_penalty, num_conditions};
}

std::vector<torch::Tensor> mse_cost_backward_cuda(torch::Tensor X, torch::Tensor Y, torch::Tensor grad_C) {
    CHECK_CUDA(X); CHECK_CUDA(Y); CHECK_CUDA(grad_C); CHECK_FLOAT(X); CHECK_FLOAT(Y); CHECK_FLOAT(grad_C);
    X = X.contiguous();
    Y = Y.contiguous();
    grad_C = grad_C.contiguous();
    int B = X.size(0), N = X.size(1), D = X.size(2), Q = X.size(3), M = Y.size(1);
    auto grad_X = torch::empty_like(X);
    auto grad_Y = torch::empty_like(Y);
    int64_t total_x = static_cast<int64_t>(B) * N * D * Q;
    int64_t total_y = static_cast<int64_t>(B) * M * D * Q;
    mse_grad_x_kernel<<<ceil_div(total_x, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Y.data_ptr<float>(), grad_C.data_ptr<float>(), grad_X.data_ptr<float>(), total_x, N, M, D, Q);
    mse_grad_y_kernel<<<ceil_div(total_y, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Y.data_ptr<float>(), grad_C.data_ptr<float>(), grad_Y.data_ptr<float>(), total_y, N, M, D, Q);
    return {grad_X, grad_Y};
}

std::vector<torch::Tensor> bce_cost_backward_cuda(torch::Tensor X, torch::Tensor logX, torch::Tensor log1minusX,
                                                  torch::Tensor Y, torch::Tensor grad_C) {
    CHECK_CUDA(X); CHECK_CUDA(logX); CHECK_CUDA(log1minusX); CHECK_CUDA(Y); CHECK_CUDA(grad_C);
    CHECK_FLOAT(X); CHECK_FLOAT(logX); CHECK_FLOAT(log1minusX); CHECK_FLOAT(Y); CHECK_FLOAT(grad_C);
    X = X.contiguous();
    logX = logX.contiguous();
    log1minusX = log1minusX.contiguous();
    Y = Y.contiguous();
    grad_C = grad_C.contiguous();
    int B = X.size(0), N = X.size(1), D = X.size(2), Q = X.size(3), M = Y.size(1);
    auto grad_X = torch::empty_like(X);
    auto grad_Y = torch::empty_like(Y);
    int64_t total_x = static_cast<int64_t>(B) * N * D * Q;
    int64_t total_y = static_cast<int64_t>(B) * M * D * Q;
    bce_grad_x_kernel<<<ceil_div(total_x, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), Y.data_ptr<float>(), grad_C.data_ptr<float>(), grad_X.data_ptr<float>(), total_x, N, M, D, Q);
    bce_grad_y_kernel<<<ceil_div(total_y, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        logX.data_ptr<float>(), log1minusX.data_ptr<float>(), grad_C.data_ptr<float>(), grad_Y.data_ptr<float>(), total_y, N, M, D, Q);
    return {grad_X, grad_Y};
}

std::vector<torch::Tensor> ctc_cost_backward_cuda(torch::Tensor X, torch::Tensor Y, torch::Tensor grad_C) {
    CHECK_CUDA(X); CHECK_CUDA(Y); CHECK_CUDA(grad_C); CHECK_FLOAT(X); CHECK_FLOAT(Y); CHECK_FLOAT(grad_C);
    X = X.contiguous();
    Y = Y.contiguous();
    grad_C = grad_C.contiguous();
    int B = X.size(0), N = X.size(1), D = X.size(2), Q = X.size(3), M = Y.size(1);
    auto grad_X = torch::empty_like(X);
    auto grad_Y = torch::empty_like(Y);
    int64_t total_x = static_cast<int64_t>(B) * N * D * Q;
    int64_t total_y = static_cast<int64_t>(B) * M * D * Q;
    ctc_grad_x_kernel<<<ceil_div(total_x, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        Y.data_ptr<float>(), grad_C.data_ptr<float>(), grad_X.data_ptr<float>(), total_x, N, M, D, Q);
    ctc_grad_y_kernel<<<ceil_div(total_y, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
        X.data_ptr<float>(), grad_C.data_ptr<float>(), grad_Y.data_ptr<float>(), total_y, N, M, D, Q);
    return {grad_X, grad_Y};
}

namespace {

// Keys of the boundary conditions [B, K, 2] sorted per batch item (see find_condition), and the permutation
// that sorts them (stable, so duplicate conditions keep their order). With K == 1 nothing is sorted and the
// permutation is undefined.
std::pair<torch::Tensor, torch::Tensor> sorted_condition_keys(const torch::Tensor& conditions,
                                                              const torch::Tensor& num_conditions,
                                                              const torch::Tensor& list_N, const torch::Tensor& list_M,
                                                              int M, bool check_range) {
    int B = conditions.size(0);
    int K = conditions.size(1);
    auto keys = torch::empty({B, K}, conditions.options().dtype(torch::kLong));
    int64_t total = static_cast<int64_t>(B) * K;
    if (total > 0) {
        condition_keys_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, at::cuda::getCurrentCUDAStream()>>>(
            conditions.data_ptr<int16_t>(), num_conditions.data_ptr<int32_t>(), list_N.data_ptr<int16_t>(),
            list_M.data_ptr<int16_t>(), keys.data_ptr<int64_t>(), B, K, M, check_range);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    if (K <= 1) {
        return {keys, torch::Tensor()};
    }
    auto sorted = keys.sort(/*stable=*/true, /*dim=*/1, /*descending=*/false);
    return {std::get<0>(sorted).contiguous(), std::get<1>(sorted)};
}

// Values per condition [B, K] in the order of the sorted keys.
torch::Tensor in_key_order(const torch::Tensor& values, const torch::Tensor& order) {
    return order.defined() ? values.gather(1, order).contiguous() : values.contiguous();
}

// Step sizes from a [S, 2] tensor (on any device; a CPU tensor avoids a device synchronization). The tiled
// wavefront needs steps that move forward: both components >= 0, not both 0.
Steps make_steps(const torch::Tensor& step_sizes) {
    TORCH_CHECK(step_sizes.dim() == 2 && step_sizes.size(1) == 2, "step_sizes must have shape [S, 2]");
    auto host = step_sizes.to(torch::kCPU, torch::kInt32).contiguous();
    auto a = host.accessor<int32_t, 2>();
    Steps steps{};
    steps.S = static_cast<int>(host.size(0));
    TORCH_CHECK(steps.S >= 1 && steps.S + 1 <= MAX_STEPS, "the number of steps must be in [1, ", MAX_STEPS - 1, "]");
    for (int s = 0; s < steps.S; ++s) {
        TORCH_CHECK(a[s][0] >= 0 && a[s][1] >= 0 && a[s][0] + a[s][1] > 0,
                    "dDTW needs step sizes with non-negative components that are not both zero");
        steps.a[s] = a[s][0];
        steps.b[s] = a[s][1];
        steps.max_a = std::max(steps.max_a, steps.a[s]);
        steps.max_b = std::max(steps.max_b, steps.b[s]);
    }
    return steps;
}

// Launch configuration of the tile kernels. The requested tile is halved until the shared memory of the
// forward and backward kernel fits in MAX_SHARED_BYTES (only relevant for large tiles or steps).
struct TileConfig {
    int tile, threads;
    size_t forward_bytes, backward_bytes;
};

TileConfig tile_config(int64_t tile_size, const Steps& steps) {
    TORCH_CHECK(tile_size >= 1 && tile_size <= 1024, "tile_size must be in [1, 1024]");
    TileConfig cfg{static_cast<int>(tile_size), 0, 0, 0};
    while (true) {
        size_t region = static_cast<size_t>(cfg.tile + steps.max_a) * (cfg.tile + steps.max_b);  // tile and halo
        cfg.forward_bytes = (region + static_cast<size_t>(cfg.tile) * cfg.tile * (steps.S + 2)) * sizeof(float);
        cfg.backward_bytes = region * (steps.S + 1) * sizeof(float);
        if (std::max(cfg.forward_bytes, cfg.backward_bytes) <= MAX_SHARED_BYTES) {
            // phase 1 is parallel over the tile and halo cells: up to one thread per cell, at least tile
            cfg.threads = std::max(cfg.tile, std::min(TILE_THREADS, 32 * ceil_div(static_cast<int64_t>(region), 32)));
            return cfg;
        }
        TORCH_CHECK(cfg.tile > 1, "step sizes too large for the shared memory of the dDTW kernels");
        cfg.tile /= 2;
    }
}

// Launches kernel<<<grid, threads, shared_bytes, stream>>>(args...), with programmatic stream serialization if
// programmatic (see wait_for_previous_grid).
template <typename... KernelArgs, typename... Args>
void launch_kernel(void (*kernel)(KernelArgs...), dim3 grid, int threads, size_t shared_bytes, cudaStream_t stream,
                   bool programmatic, Args&&... args) {
    cudaLaunchAttribute attribute;
    attribute.id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attribute.val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t config = {};
    config.gridDim = grid;
    config.blockDim = dim3(threads);
    config.dynamicSmemBytes = shared_bytes;
    config.stream = stream;
    config.attrs = &attribute;
    config.numAttrs = programmatic ? 1 : 0;
    C10_CUDA_CHECK(cudaLaunchKernelEx(&config, kernel, std::forward<Args>(args)...));
}

// Whether kernel waits for the previous grid (wait_for_previous_grid), so that it may be launched with
// programmatic dependent launch: the code that runs on the device was compiled for compute capability >= 9.0
// (its PTX version, which is what __CUDA_ARCH__ was when it was compiled).
template <typename... KernelArgs>
bool supports_programmatic_launch(void (*kernel)(KernelArgs...)) {
    cudaFuncAttributes attributes;
    C10_CUDA_CHECK(cudaFuncGetAttributes(&attributes, kernel));
    return attributes.ptxVersion >= 90;
}

// Calls launch(tile_diag, first_tile_row, grid, programmatic) for every anti-diagonal of tiles, in forward or
// reverse order. programmatic: launch with programmatic dependent launch, if programmatic_ok and not the first
// anti-diagonal (whose inputs come from other kernels).
template <typename Launch>
void for_each_tile_diagonal(int B, int N, int M, int tile, bool reverse, bool programmatic_ok, Launch launch) {
    int tiles_N = ceil_div(N, tile);
    int tiles_M = ceil_div(M, tile);
    int num_diags = tiles_N + tiles_M - 1;
    for (int k = 0; k < num_diags; ++k) {
        int tile_diag = reverse ? num_diags - 1 - k : k;
        int first = std::max(0, tile_diag - (tiles_M - 1));
        int last = std::min(tile_diag, tiles_N - 1);
        launch(tile_diag, first, dim3(B, last - first + 1), programmatic_ok && k > 0);
    }
}

// Calls f(mf, ns) with compile-time constants (std::integral_constant) MF and NS that select the implementation
// of the minimum function in the kernels: register paths for softmin, smoothmin and hardmin with at most 4 or
// 8 arguments (steps + start condition), else the generic functions (MF = 0, NS = MAX_STEPS).
template <typename F>
void dispatch_min_function(int min_func, int num_args, F&& f) {
    auto with_slots = [&](auto mf) {
        if (num_args <= 4) {
            f(mf, std::integral_constant<int, 4>{});
        } else if (num_args <= 8) {
            f(mf, std::integral_constant<int, 8>{});
        } else {
            f(std::integral_constant<int, 0>{}, std::integral_constant<int, MAX_STEPS>{});
        }
    };
    switch (min_func) {
        case MINFUNC_SOFTMIN: with_slots(std::integral_constant<int, MINFUNC_SOFTMIN>{}); break;
        case MINFUNC_SMOOTHMIN: with_slots(std::integral_constant<int, MINFUNC_SMOOTHMIN>{}); break;
        case MINFUNC_HARDMIN: with_slots(std::integral_constant<int, MINFUNC_HARDMIN>{}); break;
        default: f(std::integral_constant<int, 0>{}, std::integral_constant<int, MAX_STEPS>{}); break;
    }
}

StepWeights make_step_weights(const torch::Tensor& W, int B, int N, int M, int S) {
    CHECK_CUDA(W); CHECK_FLOAT(W);
    TORCH_CHECK(W.dim() == 4 && W.size(0) == B && W.size(1) == N && W.size(2) == M && W.size(3) == S,
                "step weights must have shape [B, N, M, S] (an expanded view is fine)");
    return StepWeights{W.data_ptr<float>(), W.stride(0), W.stride(1), W.stride(2), W.stride(3)};
}

void check_lengths(const torch::Tensor& list_N, const torch::Tensor& list_M, int B, int N, int M) {
    CHECK_CUDA(list_N); CHECK_CUDA(list_M); CHECK_INT16(list_N); CHECK_INT16(list_M);
    TORCH_CHECK(list_N.numel() == B && list_M.numel() == B, "list_N and list_M must have shape [B]");
    // lengths and boundary conditions are int16
    TORCH_CHECK(N <= std::numeric_limits<int16_t>::max() && M <= std::numeric_limits<int16_t>::max(),
                "dDTW supports sequence lengths up to ", std::numeric_limits<int16_t>::max());
}

}  // namespace

std::vector<torch::Tensor> ddtw_forward_cuda(torch::Tensor C,
                                             int64_t min_func,
                                             double gamma,
                                             torch::Tensor step_sizes,
                                             torch::Tensor W,
                                             torch::Tensor list_N,
                                             torch::Tensor list_M,
                                             torch::Tensor B_start,
                                             torch::Tensor B_end,
                                             torch::Tensor num_start_conditions,
                                             torch::Tensor num_end_conditions,
                                             torch::Tensor W_start,
                                             torch::Tensor W_end,
                                             int64_t tile_size,
                                             bool store_G) {
    CHECK_CUDA(C); CHECK_CUDA(B_start); CHECK_CUDA(B_end); CHECK_CUDA(num_start_conditions); CHECK_CUDA(num_end_conditions);
    CHECK_CUDA(W_start); CHECK_CUDA(W_end);
    CHECK_FLOAT(C); CHECK_FLOAT(W_start); CHECK_FLOAT(W_end);
    CHECK_INT16(B_start); CHECK_INT16(B_end); CHECK_INT32(num_start_conditions); CHECK_INT32(num_end_conditions);
    TORCH_CHECK(C.dim() == 3, "C must have shape [B, N, M]");
    const at::cuda::OptionalCUDAGuard device_guard(C.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    C = C.contiguous();
    list_N = list_N.contiguous();
    list_M = list_M.contiguous();
    B_start = B_start.contiguous();
    B_end = B_end.contiguous();
    num_start_conditions = num_start_conditions.contiguous();
    num_end_conditions = num_end_conditions.contiguous();
    W_end = W_end.contiguous();

    int B = C.size(0), N = C.size(1), M = C.size(2);
    int max_start = B_start.size(1);
    int max_end = B_end.size(1);
    check_lengths(list_N, list_M, B, N, M);
    Steps steps = make_steps(step_sizes);
    StepWeights step_weights = make_step_weights(W, B, N, M, steps.S);
    TORCH_CHECK(max_end <= MAX_STEPS || min_func != MINFUNC_SPARSEMIN,
                "sparsemin with more than ", MAX_STEPS, " end conditions is not supported");
    float gamma_f = static_cast<float>(gamma);
    int min_func_i = static_cast<int>(min_func);

    // start conditions outside the active lengths are ignored; end conditions are taken as given
    auto start_sorted = sorted_condition_keys(B_start, num_start_conditions, list_N, list_M, M, /*check_range=*/true);
    auto start_keys = start_sorted.first;
    auto start_weights = in_key_order(W_start, start_sorted.second);
    auto end_sorted = sorted_condition_keys(B_end, num_end_conditions, list_N, list_M, M, /*check_range=*/false);
    auto end_keys = end_sorted.first;
    auto cost_end = torch::full({B, max_end}, std::numeric_limits<float>::infinity(), C.options());
    auto grad_end = torch::zeros({B, max_end}, C.options());
    auto D = torch::zeros_like(C);
    auto cost_out = torch::zeros({B}, C.options());

    auto cfg = tile_config(tile_size, steps);
    dispatch_min_function(min_func_i, steps.S + 1, [&](auto mf, auto ns) {
        constexpr int MF = decltype(mf)::value;
        constexpr int NS = decltype(ns)::value;
        bool programmatic_ok = supports_programmatic_launch(ddtw_forward_tile_kernel<MF, NS>);
        for_each_tile_diagonal(B, N, M, cfg.tile, /*reverse=*/false, programmatic_ok,
                               [&](int tile_diag, int first, dim3 grid, bool pdl) {
            launch_kernel(ddtw_forward_tile_kernel<MF, NS>, grid, cfg.threads, cfg.forward_bytes, stream, pdl,
                C.data_ptr<float>(), D.data_ptr<float>(), step_weights, steps, start_keys.data_ptr<int64_t>(),
                start_weights.data_ptr<float>(), max_start, gamma_f, min_func_i,
                list_N.data_ptr<int16_t>(), list_M.data_ptr<int16_t>(), N, M, cfg.tile, tile_diag, first);
        });
    });
    ddtw_forward_end_kernel<<<B, 1, 0, stream>>>(
        C.data_ptr<float>(), D.data_ptr<float>(), B_end.data_ptr<int16_t>(),
        W_end.data_ptr<float>(), cost_end.data_ptr<float>(), grad_end.data_ptr<float>(), cost_out.data_ptr<float>(),
        gamma_f, min_func_i, num_end_conditions.data_ptr<int32_t>(), N, M, max_end);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    if (max_end > MAX_STEPS) {
        endpoint_min_large_kernel<<<B, THREADS_PER_BLOCK, 0, stream>>>(
            cost_end.data_ptr<float>(), grad_end.data_ptr<float>(), cost_out.data_ptr<float>(),
            num_end_conditions.data_ptr<int32_t>(), gamma_f, min_func_i, max_end);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }

    // end gradients in the order of the sorted end keys, for the backward pass
    auto end_grads = in_key_order(grad_end, end_sorted.second);
    torch::Tensor G;  // dD/dC per cell, only for store_debug
    if (store_G) {
        G = torch::zeros_like(C);
        int64_t total = static_cast<int64_t>(B) * N * M;
        ddtw_local_G_kernel<<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, stream>>>(
            G.data_ptr<float>(), C.data_ptr<float>(), D.data_ptr<float>(), step_weights, steps,
            start_keys.data_ptr<int64_t>(), start_weights.data_ptr<float>(), max_start, gamma_f, min_func_i,
            list_N.data_ptr<int16_t>(), list_M.data_ptr<int16_t>(), B, N, M);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    }
    return {cost_out, D, start_keys, start_weights, end_keys, end_grads, G};
}

std::vector<torch::Tensor> ddtw_backward_cuda(torch::Tensor C,
                                              torch::Tensor D,
                                              torch::Tensor W,
                                              int64_t min_func,
                                              double gamma,
                                              torch::Tensor start_keys,
                                              torch::Tensor start_weights,
                                              torch::Tensor end_keys,
                                              torch::Tensor end_grads,
                                              torch::Tensor grad_output,
                                              torch::Tensor list_N,
                                              torch::Tensor list_M,
                                              torch::Tensor step_sizes,
                                              int64_t tile_size,
                                              bool store_E) {
    CHECK_CUDA(C); CHECK_CUDA(D); CHECK_CUDA(start_keys); CHECK_CUDA(start_weights);
    CHECK_CUDA(end_keys); CHECK_CUDA(end_grads); CHECK_CUDA(grad_output);
    CHECK_FLOAT(C); CHECK_FLOAT(D); CHECK_FLOAT(start_weights); CHECK_FLOAT(end_grads); CHECK_FLOAT(grad_output);
    const at::cuda::OptionalCUDAGuard device_guard(C.device());
    auto stream = at::cuda::getCurrentCUDAStream();
    C = C.contiguous();
    D = D.contiguous();
    start_keys = start_keys.contiguous();
    start_weights = start_weights.contiguous();
    end_keys = end_keys.contiguous();
    end_grads = end_grads.contiguous();
    grad_output = grad_output.contiguous();
    list_N = list_N.contiguous();
    list_M = list_M.contiguous();

    int B = C.size(0), N = C.size(1), M = C.size(2);
    int max_start = start_keys.size(1);
    int max_end = end_keys.size(1);
    check_lengths(list_N, list_M, B, N, M);
    Steps steps = make_steps(step_sizes);
    StepWeights step_weights = make_step_weights(W, B, N, M, steps.S);
    float gamma_f = static_cast<float>(gamma);
    int min_func_i = static_cast<int>(min_func);
    auto cfg = tile_config(tile_size, steps);
    const int tiles_N = static_cast<int>(ceil_div(N, cfg.tile));
    const int tiles_M = static_cast<int>(ceil_div(M, cfg.tile));
    // Fused backward (see ddtw_backward_tile_kernel), if the longest anti-diagonals have at least one tile per SM.
    // The fused kernel saves a pass over the whole matrix (memory bandwidth), but adds work to phase 3 of every
    // tile. With fewer tiles than SMs, the GPU is idle most of the time, the saved pass is cheap, and the extra
    // work in each tile lengthens the critical path (RTX 5090: 10 % slower backward for B = 1, N = M = 2048);
    // with more, the saved pass dominates (RTX 5090: 8-25 % faster backward).
    // Not if E itself is requested (store_debug), the edge strips would take more than a quarter of the memory
    // of E (small tiles, large steps), or G does not fit into the shared memory.
    const size_t fused_bytes = cfg.backward_bytes + static_cast<size_t>(cfg.tile) * cfg.tile * sizeof(float);
    const int num_sms = at::cuda::getCurrentDeviceProperties()->multiProcessorCount;
    const bool fused = !store_E && static_cast<int64_t>(B) * std::min(tiles_N, tiles_M) >= num_sms &&
                       4 * (steps.max_a + steps.max_b) <= cfg.tile && fused_bytes <= MAX_SHARED_BYTES;
    // E during the recursion (only the active cells are written), grad_C after ddtw_backward_finalize_kernel;
    // fused: grad_C (every cell is written)
    auto E = store_E ? torch::zeros_like(C) : torch::empty_like(C);
    torch::Tensor strip_rows, strip_cols;
    EdgeStrips strips{fused, nullptr, nullptr, cfg.tile, tiles_N, tiles_M, steps.max_a, steps.max_b, N, M};
    if (fused) {
        strip_rows = torch::empty({static_cast<int64_t>(B) * tiles_N * steps.max_a * M}, C.options());
        strip_cols = torch::empty({static_cast<int64_t>(B) * tiles_M * steps.max_b * N}, C.options());
        strips.rows = strip_rows.data_ptr<float>();
        strips.cols = strip_cols.data_ptr<float>();
    }

    torch::Tensor E_copy;  // only for store_debug
    dispatch_min_function(min_func_i, steps.S + 1, [&](auto mf, auto ns) {
        constexpr int MF = decltype(mf)::value;
        constexpr int NS = decltype(ns)::value;
        bool programmatic_ok = supports_programmatic_launch(ddtw_backward_tile_kernel<MF, NS>);
        for_each_tile_diagonal(B, N, M, cfg.tile, /*reverse=*/true, programmatic_ok,
                               [&](int tile_diag, int first, dim3 grid, bool pdl) {
            launch_kernel(ddtw_backward_tile_kernel<MF, NS>, grid, cfg.threads,
                fused ? fused_bytes : cfg.backward_bytes, stream, pdl,
                E.data_ptr<float>(), strips, grad_output.data_ptr<float>(), end_keys.data_ptr<int64_t>(), end_grads.data_ptr<float>(), max_end,
                C.data_ptr<float>(), D.data_ptr<float>(), step_weights, steps, start_keys.data_ptr<int64_t>(),
                start_weights.data_ptr<float>(), max_start, gamma_f, min_func_i,
                list_N.data_ptr<int16_t>(), list_M.data_ptr<int16_t>(), N, M, cfg.tile, tile_diag, first);
        });

        if (fused) return;
        if (store_E) {
            E_copy = E.clone();
        }
        int64_t total = static_cast<int64_t>(B) * N * M;
        ddtw_backward_finalize_kernel<MF, NS><<<ceil_div(total, THREADS_PER_BLOCK), THREADS_PER_BLOCK, 0, stream>>>(
            E.data_ptr<float>(), grad_output.data_ptr<float>(), C.data_ptr<float>(), D.data_ptr<float>(), step_weights,
            steps, start_keys.data_ptr<int64_t>(), start_weights.data_ptr<float>(), max_start, gamma_f, min_func_i,
            list_N.data_ptr<int16_t>(), list_M.data_ptr<int16_t>(), B, N, M);
        C10_CUDA_KERNEL_LAUNCH_CHECK();
    });
    return {E, E_copy};  // grad_C, E
}
