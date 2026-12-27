oll
            for (int slice = 0; slice < 4; ++slice) {
                const int d0 = slice * kSliceDim;
                float vals[8];
                if (load_live) {
                    if constexpr (Profile::kFamily == SplitFamily::Bf16 && CacheInput::writes_cache) {
                        const int new_tok = key_load - first_pos;
                        if (key_load >= first_pos && new_tok < valid_tokens) {
                            decode_bf16x8<true>(
                                input.k + kv_cache_int8_new_index(kv_head, d0 + 8 * sub, new_tok,
                                                                  kv_heads),
                                vals);
                        } else {
                            decode_row8<Profile::kKey, false>(cache_k, cache_k_scale, row_kv,
                                                              d0 + 8 * sub, vals);
                        }
                    } else {
                        decode_row8<Profile::kKey, !CacheInput::writes_cache>(
                            cache_k, cache_k_scale, row_kv, d0 + 8 * sub, vals);
                    }
                } else {
#pragma unroll
                    for (int i = 0; i < 8; ++i) { vals[i] = 0.0f; }
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) { shared.attn.kv_s[load_k][8 * sub + i] = vals[i]; }
                __syncthreads();

                if (warp_max_pos >= k0) {
                   