tch capacity")},
            "ordinary decode logits");
        ordinary.hidden =
            add_tensor(builder, DType::BF16,
                       {spec.hidden, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
                       "ordinary decode hidden");
        if (spec.backend == SpeculativeBackend::Mtp) {
            ordinary.mtp_hidden = add_tensor(
                builder, DType::BF16,
                {spec.hidden, checked_i32(spec.batch_capacity, "RoundState batch capacity")},
                "ordinary decode MTP hidden");
        }
    }
    if (!spec.causal_scoring) {
        layout.token    = add_tensor(builder, DType::I32, {1}, "step token");
        layout.pos      = add_tensor(builder, DType::I32, {1}, "step position");
        layout.rope_pos = add_tensor(builder, DType::I32, {1}, "step rope position");
    }
    layout.rope_delta = add_tensor(builder, DType::I32, {1}, "step rope delta");
    if (!spec.causal_scoring) {
        layout.logits =
            add_tensor(builder, spec.logits_dtype, {spec.output_rows, 1}, "step logits");
    }
    layout.text_kv_table_row = add_tensor(builder, DType::I32, {1}, "step Text KV table row");
    if (spec.loop_lanes != 0) {
        layout.loop_lane_omega =
            add_tensor(builder, DType::FP32,
                       {checked_i32(spec.loop_lanes, "RoundState loop lanes")}, "LoopCD lane weights");
        layout.loop_column_rows = add_tensor(
            builder, DType::I32, {checked_i32(spec.loop_columns, "RoundState loop columns")},
            "LoopCD column rows");
    }
    if (!spec.causal_scoring) {
        layout.backend_kv_table_row =
            add_tensor(builder, DType::I32, {1}, "step backend KV table row");
        const std::uint32_t width =
            spec.backend == SpeculativeBackend::None
                ? 