tof(OrdinaryDecodeIngress, text_kv_table_rows), DType::I32);
    state_source_slots =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, state_source_slots), DType::I32);
    state_destination_slots =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, state_destination_slots), DType::I32);
    sample_positions =
        ingress_tensor(offsetof(OrdinaryDecodeIngress, sample_positions), DType::I32);
    sampling = reinterpret_cast<const ops::SamplingConfig*>(
        static_cast<const unsigned char*>(ingress.data) +
        offsetof(OrdinaryDecodeIngress, sampling));
    sampled_tokens = Tensor(static_cast<unsigned char*>(egress.data) +
                                offsetof(OrdinaryDecodeEgress, sampled_tokens),
                            DType::I32, {count});
    logits         = layout.logits.bind(backing);
    hidden         = layout.hidden.bind(backing);
    if (layout.mtp_hidden) {
        mtp_kv_table_rows =
            ingress_tensor(offsetof(OrdinaryDecodeIngress, mtp_kv_table_rows), DType::I32);
        mtp_valid_columns =
            ingress_tensor(offsetof(OrdinaryDecodeIngress, mtp_valid_columns), DType::I32);
        mtp_hidden = layout.mtp_hidden->bind(backing);
    }
}

void complete_round_state_layout(LayoutBuilder& builder, RoundStateLayout& layout) {
    if (layout.complete) { throw std::logic_error("RoundState layout is already complete"); }
    validate_spec(layout.spec);
    const std::int32_t columns =
        checked_i32(static_cast<std::uint64_t>(layout.spec.draft_window) + 1ULL,
                    "RoundState columns exceed int32");
    const std::int32_t drafts = checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window),
                                            "RoundState drafts exceed int32");
    // Decode rounds verify up to the verify window; prefill bridges and proposals stay at the
    // draft window.
    const std::int32_t verify_columns = checked_i32(
        static_cast<std::uint64_t>(std::max(layout.spec.draft_window, layout.spec.verify_window)) +
            1ULL,
        "RoundState verify columns exceed int32");
    const auto i32            = [&](std::int32_t count, const char* label) {
        return add_tensor(builder, DType::I32, {count}, label);
    };
    if (layout.spec.backend == SpeculativeBackend::Mtp) {
        layout.mtp.emplace();
        const auto ar_steps =
            checked_i32(std::max<std::uint64_t>(1ULL, layout.spec.draft_window - 1ULL),
                        "RoundState MTP AR steps exceed int32");
        layout.mtp->position         = i32(1, "MTP prefill autoregressive position");
        layout.mtp->ar_hidden        = add_tensor(builder, DType::BF16, {layout.spec.hidden, 1},
                                                  "MTP prefill autoregressive hidden");
        layout.mtp->draft_tokens     = i32(drafts, "MTP prefill draft tokens");
        layout.mtp->target_input_ids = i32(columns, "MTP prefill target input ids");
        layout.mtp->target_positions = i32(columns, "MTP prefill target positions");

        layout.mtp_decode.emplace();
        MtpDecodeStateLayout& decode = *layout.mtp_decode;
        decode.ingress = builder.add(sizeof(MtpDecodeIngress), kArenaAlign, "MTP decode ingress");
        decode.egress  = builder.add(sizeof(MtpDecodeEgress), kArenaAlign, "MTP decode egress");
        const auto batch = checked_i32(speculative_round_rows(layout.spec),
                                       "RoundState MTP batch capacity exceeds int32");
        decode.verify_ids =
            add_tensor(builder, DType::I32, {verify_columns, batch}, "MTP decode verify ids");
        decode.target_positions =
            add_tensor(builder, DType::I32, {verify_columns, batch}, "MTP decode target positions");
        decode.target_argmax =
            add_tensor(builder, DType::I32, {verify_columns, batch}, "MTP decode target argmax");
        decode.target_logits = add_tensor(builder, layout.spec.logits_dtype,
                                          {layout.spec.output_rows, verify_columns, batch},
                                          "MTP decode target