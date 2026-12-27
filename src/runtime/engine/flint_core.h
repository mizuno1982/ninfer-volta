tiles >= active_split_count;
        if (tokens == 1) {
            const int first_owned_tile = split * logical_tiles / active_split_count;
            const int end_owned_tile   = (split + 1) * logical_tiles / active_split_count;
            split_start                = first_owned_tile * Bc;
            split_end                  = min(end_owned_tile * Bc, window);
        } else {
            const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count)
                                                   : div_up(window, active_split_count);
            split_start               = split * units_per_split * (tile_split ? Bc : 1);
            split_end                 = min(split_start + units_per_split * (tile_split ? Bc : 1), window);
        }
    } else {
        const int logical_tiles   = div_up(window, Bc);
        const bool tile_split     = logical_tiles >= active_split_count;
        const int units_per_split = tile_split ? div_up(logical_tiles, active_split_count)
                                               : div_up(window, active_split_count);
        split_start               = split * units_per_split * (tile_split ? Bc : 1);
        const int split_limit     = split_start + units_per_split * (tile_split ? Bc : 1);
        split_end                 = (split_limit < window) ? split_limit : window;
    }
    if (split_start >= split_end) {
        write_neutral();
        return;
    }

    const int load_end      = split_end < live_end ? split_end : live_end;
    const int first_tile    = (split_start / Bc) * Bc;
    const int key_blocks    = div_up(split_end - first_tile, Bc);
    const int first_page    = first_tile >> kPagedKVPageShift;
    const int page_count    = ((split_end - 1) >> kPagedKVPageShift) - first_page + 1;
    const bool staged_pages = page_count <= PageIds;
    if (staged_pages) {
        for (int page = tid; page < page_count; page += Threads) {
            physical_pages_s[page] = block_table[first_page + page];
        }
    }
    __syncthreads();
    if (partition.strided() && staged_pages) {
        causal_small_t_localize_pages(physical_pages_s, page_count, partition);
    }
    const auto page_at = [&](int key) -> int {
        if (staged_pages) { return physical_pages_s[(key >> kPagedKVPageShift) - first_page]; }
        const int physical = block_table[key >> kPagedKVPageShift];
        return partition.strided() ? causal_strided_page(physical, partition) : physical;
    };

    // Fused append: the owning split writes any newly appended rows falling in [split_start, split_end).
    if constexpr (CacheInput::writes_cache) {
        if constexpr (Profile::kFamily == SplitFamily::Bf16) {
            auto* k_plane = static_cast<__nv_bfloat16*>(cache_k);
            auto* v_plane = static_cast<__nv_bfloat16*>(cache_v);
            for (int chunk = tid; chunk < valid_tokens * (D / 8); chunk += Threads) {
                const int token = chunk / (D / 8);
                const int d     = (chunk - token * (D / 8)) * 8;
                const int p_tok = pos[token];
                if (p_tok >= split_start && p_tok < split_end && p_tok >= 0 &&
                    p_tok < logical_capacity) {
                    const int page = page_at(p_tok);
                    if (page < 0) { continue; }
                    const std::int64_t new_off = kv_cache_int8_new_index(kv_head, d, token, kv_heads);
                