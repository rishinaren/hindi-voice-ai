// Fused 4-bit dequantize + GEMV for single-stream LLM decode.
//
// Computes  y[n] = sum_k  (q[n,k] - zero[n, k/G]) * scale[n, k/G] * x[k]
// without ever materialising the dequantised weight matrix.
//
// ---------------------------------------------------------------------------
// Why this kernel exists
// ---------------------------------------------------------------------------
// Batch-1 decode is memory-bandwidth-bound, not compute-bound: every step
// streams the whole weight matrix and performs one FMA per weight (~2 FLOP per
// byte). Measured evidence from this project's own serving sweep
// (bench/raw/llamacpp_serving_sweep.json): moving decode from CPU to the Apple
// GPU changed throughput by less than noise (12.77 -> 11.85 tok/s) while
// *prefill* — which is compute-bound — went 6.7x faster. There is no compute to
// accelerate here. There are only bytes to avoid moving.
//
// The unfused path materialises an N*K fp16 matrix in HBM and reads it straight
// back. kernels/reference.py:memory_traffic_bytes() puts the traffic ratio at
// 8.39x for a 4096x4096 layer. That ratio is the ceiling on the speedup; any
// measured result above it means the benchmark is wrong.
//
// ---------------------------------------------------------------------------
// Layout (must match kernels/reference.py exactly)
// ---------------------------------------------------------------------------
//   packed : [N, K/8] uint32  — element k is in nibble (k % 8), little-endian
//   scales : [N, K/G] float
//   zeros  : [N, K/G] uint8
//   x      : [K]      float
//   y      : [N]      float
//
// ---------------------------------------------------------------------------
// Mapping
// ---------------------------------------------------------------------------
// One warp per output row; ROWS_PER_BLOCK warps per block. Each lane strides
// over packed words by warpSize, so consecutive lanes read consecutive uint32s
// and every load is fully coalesced. Partial sums are reduced with
// __shfl_down_sync, which needs no shared memory and no __syncthreads.
//
// Build: see kernels/build_cuda.py (torch.utils.cpp_extension.load).

#include <cuda_runtime.h>
#include <cstdint>

#ifdef WITH_TORCH
#include <torch/extension.h>
// torch/extension.h does NOT pull in the CUDA stream API. Without this the
// build fails with:
//   error: namespace "at::cuda" has no member "getCurrentCUDAStream"
// Caught on the first real nvcc run; no amount of host-side testing finds it.
#include <c10/cuda/CUDAStream.h>
#include <ATen/cuda/CUDAContext.h>
#endif

namespace {

constexpr int PACK_FACTOR = 8;    // int4 values per uint32
constexpr int WARP_SIZE   = 32;
constexpr uint32_t NIBBLE = 0xFu;

// Reduce a value across one warp. Result is valid in lane 0.
__device__ __forceinline__ float warp_reduce_sum(float v) {
    // Full mask: every lane in the warp participates. Using __activemask()
    // here would be a latent bug — if the warp ever diverged the reduction
    // would silently sum the wrong subset.
    #pragma unroll
    for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1) {
        v += __shfl_down_sync(0xffffffffu, v, offset);
    }
    return v;
}

}  // namespace

// GROUP_SIZE is a template parameter so `k / GROUP_SIZE` becomes a shift for
// the power-of-two sizes that quantizers actually use (64/128), removing an
// integer division from the innermost loop.
template <int GROUP_SIZE, int ROWS_PER_BLOCK>
__global__ void dequant_gemv_kernel(
    const uint32_t* __restrict__ packed,   // [N, K/8]
    const float*    __restrict__ scales,   // [N, K/G]
    const uint8_t*  __restrict__ zeros,    // [N, K/G]
    const float*    __restrict__ x,        // [K]
    float*          __restrict__ y,        // [N]
    int N, int K)
{
    const int warp_id = threadIdx.x / WARP_SIZE;              // 0..ROWS_PER_BLOCK-1
    const int lane    = threadIdx.x % WARP_SIZE;
    const int row     = blockIdx.x * ROWS_PER_BLOCK + warp_id;
    if (row >= N) return;

    const int n_words   = K / PACK_FACTOR;
    const int n_groups  = K / GROUP_SIZE;
    const uint32_t* row_packed = packed + static_cast<size_t>(row) * n_words;
    const float*    row_scales = scales + static_cast<size_t>(row) * n_groups;
    const uint8_t*  row_zeros  = zeros  + static_cast<size_t>(row) * n_groups;

    float acc = 0.0f;

    // Grid-stride over packed words. Lane L touches words L, L+32, L+64, ...
    // so a warp's 32 loads in one iteration cover 128 contiguous bytes.
    for (int word = lane; word < n_words; word += WARP_SIZE) {
        const uint32_t w = row_packed[word];
        const int base_k = word * PACK_FACTOR;

        // All 8 nibbles of a word live within one group whenever
        // GROUP_SIZE % 8 == 0, which holds for every real group size. Hoist the
        // scale/zero load out of the unrolled body: one load per 8 weights
        // instead of eight.
        const int g = base_k / GROUP_SIZE;
        const float scale = row_scales[g];
        const float zero  = static_cast<float>(row_zeros[g]);

        #pragma unroll
        for (int j = 0; j < PACK_FACTOR; ++j) {
            const uint32_t q = (w >> (4 * j)) & NIBBLE;
            const float wv = (static_cast<float>(q) - zero) * scale;
            acc = fmaf(wv, x[base_k + j], acc);
        }
    }

    acc = warp_reduce_sum(acc);
    if (lane == 0) y[row] = acc;
}

// Explicit instantiations for the group sizes the pipeline actually uses.
template __global__ void dequant_gemv_kernel<128, 4>(
    const uint32_t*, const float*, const uint8_t*, const float*, float*, int, int);
template __global__ void dequant_gemv_kernel<64, 4>(
    const uint32_t*, const float*, const uint8_t*, const float*, float*, int, int);

extern "C" void launch_dequant_gemv(
    const uint32_t* packed, const float* scales, const uint8_t* zeros,
    const float* x, float* y, int N, int K, int group_size,
    cudaStream_t stream)
{
    constexpr int ROWS_PER_BLOCK = 4;
    const int threads = WARP_SIZE * ROWS_PER_BLOCK;
    const int blocks  = (N + ROWS_PER_BLOCK - 1) / ROWS_PER_BLOCK;

    if (group_size == 128) {
        dequant_gemv_kernel<128, ROWS_PER_BLOCK>
            <<<blocks, threads, 0, stream>>>(packed, scales, zeros, x, y, N, K);
    } else if (group_size == 64) {
        dequant_gemv_kernel<64, ROWS_PER_BLOCK>
            <<<blocks, threads, 0, stream>>>(packed, scales, zeros, x, y, N, K);
    }
    // Any other group size is a caller error; the Python wrapper validates it
    // before we get here, and failing loudly there beats a silent no-op.
}

#ifdef WITH_TORCH
// -------------------------------------------------------------------------
// PyTorch binding
// -------------------------------------------------------------------------
torch::Tensor dequant_gemv(
    torch::Tensor packed, torch::Tensor scales, torch::Tensor zeros,
    torch::Tensor x, int64_t group_size)
{
    TORCH_CHECK(packed.is_cuda() && scales.is_cuda() && zeros.is_cuda() && x.is_cuda(),
                "all tensors must be on CUDA");
    TORCH_CHECK(packed.dtype() == torch::kInt32,   "packed must be int32");
    TORCH_CHECK(scales.dtype() == torch::kFloat32, "scales must be float32");
    TORCH_CHECK(zeros.dtype()  == torch::kUInt8,   "zeros must be uint8");
    TORCH_CHECK(x.dtype()      == torch::kFloat32, "x must be float32");
    TORCH_CHECK(group_size == 64 || group_size == 128,
                "group_size must be 64 or 128, got ", group_size);

    packed = packed.contiguous();
    scales = scales.contiguous();
    zeros  = zeros.contiguous();
    x      = x.contiguous();

    const int64_t N = packed.size(0);
    const int64_t K = x.size(0);
    TORCH_CHECK(packed.size(1) * PACK_FACTOR == K,
                "packed K mismatch: ", packed.size(1) * PACK_FACTOR, " vs ", K);
    TORCH_CHECK(K % group_size == 0, "K must be divisible by group_size");

    auto y = torch::empty({N}, x.options());
    launch_dequant_gemv(
        reinterpret_cast<const uint32_t*>(packed.data_ptr<int32_t>()),
        scales.data_ptr<float>(),
        zeros.data_ptr<uint8_t>(),
        x.data_ptr<float>(),
        y.data_ptr<float>(),
        static_cast<int>(N), static_cast<int>(K), static_cast<int>(group_size),
        at::cuda::getCurrentCUDAStream());
    return y;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("dequant_gemv", &dequant_gemv,
          "Fused 4-bit dequantize + GEMV (CUDA)");
}
#endif  // WITH_TORCH
