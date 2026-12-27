            b[n][5] = v1.y;
            b[n][6] = v1.z;
            b[n][7] = v1.w;
        }
        float xa[NT][2];
        if constexpr (SCALE == kPerGroup) {
#pragma unroll
            for (int n = 0; n < NT; ++n) {
                const int c = (warp_n * NT + n) * 8 + tig * 2;
                xa[n][0]    = __half2float(s_s[c]);
                xa[n][1]    = __half2float(s_s[c + 1]);
            }
        }

#pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int r0   = (warp_m * MT + m) * 16 + gid;
            const uint2 w0 = lds64(s_w + r0 * 32 + tig * 8);
            const uint2 w1 = lds64(s_w + (r0 + 8) * 32 + tig * 8);
            unsigned d0[8], d1[8];
            if constexpr ((ABL & 1) != 0) {
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    d0[j] = (j & 1) != 0 ? w0.y : w0.x;
                    d1[j] = (j & 1) != 0 ? w1.y : w1.x;
                }
            } else if constexpr ((ABL & 8) != 0) {
                decode_word_spread(w0.x, *reinterpret_cast<unsigned(*)[4]>(&d0[0]));
                decode_word_spread(w0.y, *reinterpret_cast<unsigned(*)[4]>(&d0[4]));
                decode_word_spread(w1.x, *reinterpret_cast<unsigned(*)[4]>(&d1[0]));
                decode_word_spread(w1.y, *reinterpret_cast<unsigned(*)[4]>(&d1[4]));
            } else {
                decode_word(w0.x, *reinterpret_cast<unsigned(*)[4]>(&d0[0]));
                decode_word(w0.y, *reinterpret_cast<unsigned(*)[4]>(&d0[4]));
                decode_word(w1.x, *reinterpret_cast<unsigned(*)[4]>(&d1[0]));
                decode_word(w1.y,