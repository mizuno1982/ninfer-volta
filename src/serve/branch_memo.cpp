#include "models/qwen3_5/program/round_buffers.h"

#include "models/load_options.h"
#include "ninfer/ops/logprob_topk.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ninfer::models::qwen3_5 {
namespace {

constexpr std::size_t kArenaAlign = 256;

TensorRegion add_tensor(LayoutBuilder& builder, DType dtype,
                        std::initializer_list<std::int32_t> shape, const char* label) {
    return builder.add_tensor(dtype, shape, kArenaAlign, label);
}

std::int32_t checked_i32(std::uint64_t value, const char* label) {
    if (value > static_cast<std::uint64_t>(std::numeric_limits<std::int32_t>::max())) {
        throw std::invalid_argument(label);
    }
    return static_cast<std::int32_t>(value);
}

void validate_spec(const RoundStateSpec& spec) {
    if (spec.causal_scoring && (spec.backend != SpeculativeBackend::None ||
                                spec.draft_window != 0 || spec.batch_capacity != 1)) {
        throw std::invalid_argument("scoring controls require one non-speculative sequence");
    }
    if (spec.hidden <= 0) { throw std::invalid_argument("RoundState hidden must be positive"); }
    if (spec.output_rows <= 0) {
        throw std::invalid_argument("RoundState output_rows must be positive");
    }
    if (spec.logits_dtype != DType::BF16 && spec.logits_dtype != DType::FP32) {
        throw std::invalid_argument("RoundState logits must be BF16 or FP32");
    }
    if (spec.backend == SpeculativeBackend::Mtp && spec.draft_window == 0) {
        throw std::invalid_argument("RoundState cannot enable MTP with an empty draft window");
    }
    if (spec.backend == SpeculativeBackend::Mtp && spec.draft_window > kMtpDecodeMaximumDrafts) {
        throw std::invalid_argument("RoundState MTP draft window exceeds the decode frame domain");
    }
    if (is_masked_draft_backend(spec.backend) &&
        (spec.draft_window == 0 || spec.draft_window > kDFlashDecodeMaximumDrafts)) {
        throw std::invalid_argument(
            "RoundState DFlash draft window exceeds the decode frame domain");
    }
    if (spec.verify_window != 0 &&
        (spec.backend == SpeculativeBackend::None || spec.verify_window < spec.draft_window ||
         spec.verify_window > (spec.backend == SpeculativeBackend::Mtp
                                   ? kMtpVerifyMaximumDrafts
                                   : kDFlashVerifyMaximumDrafts))) {
        throw std::invalid_argument(
            "RoundState verify window must cover the draft window within the verify domain");
    }
    if (spec.batch_capacity =