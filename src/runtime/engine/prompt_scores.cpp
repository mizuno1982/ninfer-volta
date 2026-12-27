xpr (SCALE == kPerToken) {
            t0 = static_cast<const float*>(xs)[c0];
            t1 = static_cast<const float*>(xs)[c0 + 1];
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r0 = row0 + (warp_m * MT + m) * 16 + gid;
            if (c0 < limit) {
                out[static_cast<std::size_t>(c0) * n_rows + r0]     = __float2bfloat16(acc[m][n][0] * t0);
                out[static_cast<std::size_t>(c0) * n_rows + r0 + 8] = __float2bfloat16(acc[m][n][2] * t0);
            }
            if (c0 + 1 < limit) {
                out[static_cast<std::size_t>(c0 + 1) * n_rows + r0] =
                    __float2bfloat16(acc[m][n][1] * t1);
                out[static_cast<std::size_t>(c0 + 1) * n_rows + r0 + 8] =
                    __float2bfloat16(acc[m][n][3] * t1);
            }
        }
    }
}

// One block per padded token; padded tokens get zero codes and a zero scale.
template <int SCALE, bool PERMUTE>
__global__ void quantise(const __nv_bfloat16* __restrict__ x, int k, int tokens, int t_pad,
                         std::int8_t* __restrict__ codes, void* __restrict__ xs) {
    const int t      = blockIdx.x;
    const int lane   = threadIdx.x & 31;
    const int warp   = threadIdx.x >> 5;
    const int warps  = blockDim.x >> 5;
    const int groups = k / kGroupK;
    std::int8_t* dst = codes + static_cast<std::size_t>(t) * k;
    if (t >= tokens) {
        for (int i = threadIdx.x; i < k / 4; i += blockDim.x) {
            reinterpret_cast<int*>(dst)[i] = 0;
        }
        if constexpr (SCALE == kPerGroup) {
            for (int g = threadIdx.x; g < groups; g += blockDim.x) {
                static_cast<__half*>(xs)[static_cast<std::size_t>(g) * t_pad + t] = __float2half(0.0f);
            }
        } else if (threadIdx.x == 0) {
            static_cast<float*>(xs)[t] = 0.0f;
        }
        return;
    }
    const __nv_bfloat16* src = x + static_cast<std::size_t>(t) * k;
    float inv_token          = 0.0f;
    if constexpr (SCALE == kPerToken) {
        __shared__ float partial[32];
        float amax = 0.0f;
        for (int i = threadIdx.x; i < k; i += blockDim.x) {
            amax = fmaxf(amax, fabsf(__bfloat162float(src[i])));
        }
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        if (lane == 0) { partial[warp] = amax; }
        __syncthreads();
        amax = lane < warps ? partial[lane] : 0.0f;
        for (int off = 16; off > 0; off >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
        }
        const float scale = fmaxf(amax, 1e-20f) / 127.0f;
        if (threadIdx.x == 0) { static_cast<float*>(xs)[t] = scale; }
        inv_token = 1.0f / scale;
    }
    for (int g = warp; g < groups; g += warps) {
        const uint2 raw = *reinterpret_cast<const uint2*>(src + g * kGroupK + lane * 4);
        const auto* v   = reinterpret_cast<const __nv_bfloat16*>(&raw);
        float f[4];
        for (int j = 0; j < 4; ++j) { f[j] = __bfloat162float(v[j]); }
        float inv = inv_token;
        if constexpr (SCALE == kPerGroup) {
            float amax = fmaxf(fmaxf(fabsf(f[0]), fabsf(f[1])), fmaxf(fabsf(f[2]), fabsf(f[3])));
            for (int off = 16; off > 0; off >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, off));
            }
            const __half scale = __float2half(fmaxf(amax, 1e-20f) / 127.0f);
            if (lane == 0) {
                static_cast<__half*>(xs)[static_cast<std::size_t>(g) * t_pad + t] = scale;
            }
            inv = 1.0f / __half2float(scale);
        }
        signed char q[4];
        for (int j = 0; j < 4; ++j) {
            q[j] = static_cast<signed char>(max(-127, min(127, __float2int_rn(f[j] * inv))));
        }
        std::int8_t* const row = dst + g * kGroupK + lane * 4;
        if constexpr (PERMUTE) {
            std::int8_t* const word = dst + g * kGroupK + (lane / 4) * 16;
            for (int j = 0; j < 4; ++j) { word[permute16((lane % 4) * 4 + j)] = q[j]; }
        } else {
            *reinterpret_cast<char4*>(row) = make_char4(q[0], q[1], q[2], q[3]);
        }
    }
}

struct Timing {
    double quantise = 0.0;
    double gemm     = 0.0;
};

class Timer {
public:
    Timer(void* flush, std::size_t bytes) : flush_(flush), bytes_(bytes) {
        for (auto& e : events_) { CHECK(cudaEventCreate(&e)); }
    }
    ~Timer() {
        for (auto& e : events_) { cudaEventDestroy(e); }
    }
    template <class A, class B>
    Timing measure(A&& first, B&& second) {
        std::vector<float> a, b;
        for (int i = 0; i < 11; ++i) {
            CHECK(cudaMemsetAsync(flush_, i & 0xff, bytes_));
            CHECK(cudaEventRecord(events_[0]));
            first();
            CHECK(cudaEventRecord(events_[1]));
            second();
            CHECK(cudaEventRecord(events_[2]));
            CHECK(cudaEventSynchronize(events_[2]));
            if (i < 2) { continue; }
            float ms = 0.0f;
            CHECK(cudaEventElapsedTime(&ms, events_[0], events_[1]));
            a.push_back(ms);
            CHECK(cudaEventElapsedTime(&ms, events_[1], events_[2]));
            b.push_back(ms);
        }
        std::sort(a.begin(), a.end());
        std::sort(b.begin(), b.end());
        return {a[a.size() / 2] * 1000.0, b[b.size() / 2] * 1000.0};
    }

private:
    void* flush_;
    std::size_t bytes_;
    cudaEvent_t events_[3]{};
};

double relative_l2(const void* device, const std::vector<__nv_bfloat16>& reference) {
    std::vector<__nv_bfloat16> host(reference.size());
    CHECK(cudaMemcpy(host.data(), device, host.size() * sizeof(__nv_bfloat16),
                     cudaMemcpyDeviceToHost));
    double diff = 0.0, norm = 0.0;
    for (std::size_t i = 0; i < host.size(); ++i) {
        const double r = __bfloat162float(reference[i]);
        const double d = __bfloat162float(host[i]) - r;
        diff += d * d;
        norm += r * r;
    }
    return std::sqrt(diff / std::max(norm, 1e-30));
}

struct Problem {
    int n;
    int k;
    int tokens;
    const void* codes;
    const void* scales;
    const Tensor* x;
    std::int8_t* x_codes;
    void* x_scales;
    void* out;
    const std::vector<__nv_bfloat16>* reference;
    double baseline_us;
    Timer* timer;
};

// ABL removes work to see what it costs, and the result is then wrong: bit 0 feeds the raw code
// 