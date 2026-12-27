     kv_heads);
                        store_vec(plane + code_offset,
                                  make_uint2(quantized.codes_lo, quantized.codes_hi));
                        scales[kv_cache_nvfp4_scale_index(physical_page, kv_head, lane, page_offset,
                                                          kv_heads)] = quantized.scale;
                    }
                    __syncwarp();
                };
                float values[8];
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    values[r] = __bfloat162float(
                        input.k[kv_cache_fp8_src_index(kv_head, lane + 32 * r, token, kv_heads)]);
                }
                normalized_hadamard_d256_inplace(values, lane);
                if constexpr (Profile::kKeyFp8) {
                    store_fp8(k_u8, static_cast<__half*>(cache_k_scale), values);
                } else {
                    store_nvfp4(k_u8, static_cast<std::uint8_t*>(cache_k_scale), values);
                }
#pragma unroll
                for (int r = 0; r < 8; ++r) {
                    values[r] = __bfloat162float(
                        input.v[kv_cache_fp8_src_index(kv_head, lane + 32 * r, token, kv_heads)]);
                }
                if constexpr (Profile::kValueFp8) {
                    store_fp8(v_u8, static_cast<__half*>(cache_v_scale), values);
                } else {
                    normalized_hadamard_d256_inplace(values, lane);
                    store_nvfp4(v_u8, static_cast<std::uint8_t*>(cache_v_scale), values);
                }
            }
            __syncthreads();
        }
    }

    const int load_k = tid >> 3;
    const int sub    = tid & 7;

    // Sweep row_count in tiles of TileRows (8 for T=1, 16 for T>1 -> <= 3 passes at max 48 rows).
    for (int row_base = 0; row_base < row_count; row_base += TileRows) {
        for (int r = warp; r < TileRows; r += Warps) {
            const int row = row_base + r;
            int q_head    = 0;
            int token     = 0;
            causal_small_t_tc_row_to_qt<Geometry>(row, tokens, kv_head, q_head, token);
            const bool live =
                row < row_count && causal_valid_q_head<Geometry>(kv_head, q_head, kv_heads);
            float vals[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                vals[i] = live ? __bfloat162float(__ldg(
                                     q + causal_q_index(q_head, lane + 32 * i, token, q_heads)))
                               : 0.0f;
            }
            if constexpr (Profile::kRotatedKeys) { normalized_hadamard_d256_inplace(vals, lane); }
#pragma unroll
            for (int i = 0; i < 8; ++i) { shared.attn.q_s[r][lane + 32 * i] = live ? vals[i] : 0.0f; }
        }
        __syncthreads();

        int qabs[RowsPerWarp];
        float m[RowsPerWarp];
        float l[RowsPerWarp];
        float o[RowsPerWarp][8];
        int warp_max_pos = -1;
#pragma unroll
        for (int rr = 0; rr < RowsPerWarp; ++rr) {
            const int row = row_base + warp * RowsPerWarp + rr;
            qabs[rr]      = row < row_count ? pos[row / Geometry::GroupSize] : -1;
            warp_max_pos  = max(warp_max_pos, qabs[rr]);
            m[rr]         