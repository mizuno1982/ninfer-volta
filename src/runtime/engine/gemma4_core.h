tic_cast<__half*>(cache_v_scale);
            float* k_h64_s  = shared.scratch;
            constexpr int KeyGroups = kKVCacheInt8Groups;
            for (int pair = warp; pair < valid_tokens * KeyGroups; pair += Warps) {
                const int token    = pair / KeyGroups;
                const int grp      = pair - token * KeyGroups;
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int d0            = grp * kKVCacheInt8Group + lane;
                const int d1            = d0 + 32;
                const std::int64_t src0 = kv_cache_int8_new_index(kv_head, d0, token, kv_heads);
                const std::int64_t src1 = kv_cache_int8_new_index(kv_head, d1, token, kv_heads);
                float k_h64[2] = {__bfloat162float(input.k[src0]), __bfloat162float(input.k[src1])};
                hadamard_d64_fragment_inplace(k_h64, lane);
                k_h64_s[token * D + d0] = k_h64[0];
                k_h64_s[token * D + d1] = k_h64[1];
            }
            __syncthreads();
            for (int pair = warp; pair < valid_tokens * KeyGroups; pair += Warps) {
                const int token    = pair / KeyGroups;
                const int grp      = pair - token * KeyGroups;
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int physical_page = page_at(position);
                if (physical_page < 0) { continue; }
                const int page_offset   = position & kPagedKVPageMask;
                const int d0            = grp * kKVCacheInt8Group + lane;
                const int d1            = d0 + 32;
                const std::int64_t src0 = kv_cache_int8_new_index(kv_head, d0, token, kv_heads);
                const std::int64_t src1 = kv_cache_int8_new_index(kv_head, d1, token, kv_heads);
                float k_out[2];
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const int dh   = lane + half * 32;
                    const float x0 = k_h64_s[token * D + dh];
                    const float x1 = k_h64_s[token * D + kKVCacheInt8Group + dh];
                    const float x2 = k_h64_s[token * D + 2 * kKVCacheInt8Group + dh];
                    const float x3 = k_h64_s[token * D + 3 * kKVCacheInt8Group + dh];
                    k_out[half] = normalized_hadamard_d256_group_value_from_h64(x0, x1, x2, x3, grp);
                }
                kv_cache_i8_family_store_key_group<Profile::kI8Key>(
                    k_i8, k_scale, physical_page, kv_head, grp, page_offset, lane, k_out[0],
                    k_out[1], kv_heads);
                const float vv0      = __bfloat162float(input.v[src0]);
                const float vv1      = __bfloat162float(input.v[src1]);
                const float vamax_lo = warp_max(fabsf(vv0), FullMsk);
                const float vamax_hi = warp_max(fabsf(vv1), FullMsk);
                const auto v_quant   = Profile::kI8PackedValues
                                           ? kv_cache_int4_quant_params(vamax_lo)
                                           : kv_cache_int8_quant_params(fmaxf(vamax_lo, vamax_hi));
                const auto v_quant_hi =
                    Profile::kI8PackedValues ? kv_cache_int4_quant_params(vamax_hi) : v_quant;
                if constexpr (Profile::kI8PackedValues) {
                    const std::int8_t c0 = kv_cache_int4_quant_code(vv0, v_quant.inverse_scale);
                    const std::int8_t c1 = kv_cache_int4_quant_code(vv1, v_quant_hi.inverse_scale);
                    const int partner0   = __shfl_xor_sync(FullMsk, static_cast<int>(c0), 1);
                    const int partner1   = __shfl_xor_sync(FullMsk, static_cast<int>(c1), 1);
                    if ((lane & 1) == 0) {
                        auto* packed_v                 = reinterpret_cast<std::uint8_t*>(v_i8);
                        const std::int64_t packed_base = kv_cache_int4_value_code_index(
                            physical_page, kv_head, grp * (kKVCacheInt8Group / 2), page_offset,
                            kv_heads);
                        packed_v[packed_base + (lane >> 1)] =
                            kv_cache_int4_pack(c0, static_cast<std::int8_t>(partner0));
                        packed_v[packed_base + (lane >> 1) + 16] =
                            kv_cache_int4_pack(c1, static_cast<std::int8_t>(partner1));
                    }
                } else {
                    v_i8[kv_cache_int8_quant_code_index(physical_page, kv_head, d0, page_offset,
                                                        kv_heads)] =
                        kv_cache_int8_quant_code(vv0, v_quant.inverse_scale);
                    v_i8[kv_cache_int8_quant_code_index(physical_page, kv_head, d1, page_offset,
                                                        kv_heads)] =
                        kv_cache_int8_quant_code(vv1, v_quant.inverse_scale);
                }
                if (lane == 0) {
                    if constexpr (Profile::kI8PackedValues) {
                        v_scale[kv_cache_int4_value_scale_index(
                            physical_page, kv_head, 2 * grp, page_offset, kv_heads)] = v_quant.scale;
                        v_scale[kv_cache_int4_value_scale_index(
                            physical_page, kv_head, 2 * grp + 1, page_offset, kv_heads)] =
                            v_quant_hi.scale;
                    } else {
                        v_scale[kv_cache_int8_quant_scale_index(
                            physical_page, kv_head, grp, page_offset, kv_heads)] = v_quant.scale;
                    }
                }
            }
            __syncthreads();
        } else {
            // Quantized (FP8, NVFP4, K8V4) fused append.
            auto* k_u8     = static_cast<std::uint8_t*>(cache_k);
            auto* v_u8     = static_cast<std::uint8_t*>(cache_v);
            float* row_s   = Profile::kNvfp4Append ? shared.scratch + warp * D : nullptr;
            for (int token = warp; token < valid_tokens; token += Warps) {
                const int position = pos[token];
                if (position < split_start || position >= split_end) { continue; }
                const int physical_page = page_at(position);
                if (physical_page < 0) { continue; }
                const int page_offset = position & kPagedKVPageMask;
                const auto store_fp8  = [&](std::uint8_t* plane, __half* scales,
                                           const float (&values)[8]) {
                    float local_absmax = 0.0f;
#pragma unroll
                    for (float value : values) { local_absmax = fmaxf(local_absmax, fabsf(value)); }
                    const auto quant = kv_cache_fp8_quant_params(warp_max(local_absmax, FullMsk));
#pragma unroll
                