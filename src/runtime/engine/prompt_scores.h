(p.out));
        });
    CHECK(cudaGetLastError());
    const double ops   = 2.0 * p.n * p.k * p.tokens;
    const double total = t.quantise + t.gemm;
    std::printf("  %-26s %8.1f %9.1f %9.1f %7.1f %8.2fx %9.2e\n", name, t.quantise, t.gemm, total,
                ops / t.gemm / 1e6, p.baseline_us / total, relative_l2(p.out, *p.reference));
}

void sweep(const Problem& p) {
    //          WM WN MT NT ST  scale     MINB ABL
    run_variant<2, 2, 4, 4, 2, kPerGroup, 3, 8>(p); // 128 x  64, 4 warps, three blocks
    run_variant<2, 2, 4, 4, 2, kPerGroup, 3>(p);
    run_variant<2, 2, 4, 4, 2, kPerToken, 3, 8>(p);
    run_variant<2, 2, 4, 4, 2, kPerToken, 3>(p);
    run_variant<2, 2, 4, 4, 2, kPerToken, 3, 1>(p);
    run_variant<2, 2, 4, 4, 2, kPerToken, 3, 2>(p);
    run_variant<2, 2, 4, 4, 2, kPerToken, 3, 7>(p);
    run_variant<2, 2, 4, 4, 3, kPerGroup, 2>(p);    // two blocks
    run_variant<2, 2, 4, 4, 3, kPerToken, 2>(p);
    run_variant<4, 2, 2, 4, 2, kPerGroup, 3>(p);    // 128 x  64, 8 warps, three blocks
    run_variant<4, 2, 2, 4, 2, kPerToken, 3>(p);
    run_variant<2, 4, 4, 2, 2, kPerGroup, 3>(p);    // 128 x  64, 8 warps of 64 x 16
}

} // namespace

int main(int argc, char** argv) {
    std::vector<int> token_counts;
    bool shipped_only = false; // --shipped: time the installed routes, skip the sweep
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--shipped") {
            shipped_only = true;
        } else {
            token_counts.push_back(std::atoi(argv[i]));
        }
    }
    if (token_counts.empty()) { token_counts = {1024, 2048, 4096}; }

    cudaDeviceProp prop{};
    CHECK(cudaGetDeviceProperties(&prop, 0));
    constexpr std::size_t kFlushBytes = 128u << 20;
    void* flush                       = nullptr;
    CHECK(cudaMalloc(&flush, kFlushBytes));
    Timer timer(flush, kFlushBytes);
    std::printf("GPU: %s  sm_%d%d, %d SMs; microseconds, median of 9, L2 flushed\n", prop.name,
                prop.major, prop.minor, prop.multiProcessorCount);

    struct Shape {
        const char* name;
        int n;
        int k;
    };
    const Shape shapes[] = {{"mlp/gate_up", 34816, 5120},
                            {"mlp/down", 5120, 17408},
                            {"gdn/value_z", 12288, 5120}};

    std::mt19937_64 rng(20260923);
    for (const Shape& shape : shapes) {
        const std::size_t code_bytes = st