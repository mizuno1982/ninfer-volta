#include "models/dspine/proposal_tree.h"
#include "runtime/engine/mistral5_core.h"
#include "runtime/engine/muse_glimmer_core.h"
#include "runtime/engine/flint_core.h"
#include "runtime/engine/kv_page_pool.h"
#include "runtime/engine/shared_context.h"
#include "runtime/engine/prefill_policy.h"

#include "artifact/formats.h"
#include "artifact/reader.h"
#include "core/arena.h"
#include "core/device_buffer.h"
#include "core/device_wait.h"
#include "core/pinned_memory.h"
#include "core/startup.h"
#include "core/tensor_parallel.h"
#include "models/expert_profile.h"
#include "models/kv_storage_name.h"
#include "models/qwen3_5/frontend/prepared_prompt.h"
#include "models/qwen3_5/frontend/processor.h"
#include "ninfer/ops/argmax.h"
#include "ninfer/ops/logprob_topk.h"
#include "ninfer/ops/readout_logprobs.h"
#include "ninfer/ops/sampling.h"
#include "ninfer/ops/speculative_round.h"
#include "runtime/contract/mtp_adaptive.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/draft_sampling.h"
#include "runtime/contract/grammar_masks.h"
#include "runtime/contract/draft_round.h"
#include "runtime/contract/lookup_draft.h"
#include "runtime/contract/rope_scaling.h"
#include "runtime/engine/bad_words_rewind.h"
#include "runtime/engine/context_image_store.h"
#include "runtime/engine/prompt_scores.h"
#include "runtime/engine/session_slots.h"
#include "runtime/engine/diagnostics.h"
#include "runtime/engine/numerical_failure.h"
#include "runtime/engine/worker_fault.h"
#include "runtime/engine/worker_recovery.h"
#include "runtime/engine/effective_thinking_budget.h"
#include "runtime/engine/generation_budget.h"
#include "runtime/engine/host_memory.h"
#include "runtime/engine/pinned_block.h"
#include "runtime/engine/score_window.h"
#include "runtime/engine/cuda_graph_mode.h"
#include "runtime/engine/model_instance.h"
#include "runtime/engine/weight_values.h"
#include "text/structured_output.h"

#include <cuda_bf16.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <thread>
#include <type_traits>
#include <variant>

namespace ninfer::runtime {
namespace {

using Clock = std::chrono::steady_clock;

std::uint64_t elapsed_ns(Clock::time_point from, Clock::time_point to) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(to - from).count());
}

double seconds(Clock::time_point from, Clock::time_point to) {
    return std::chrono::duration<double>(to - from).count();
}

// An image's token span in a prompt, named by the image's content digest and grid: a prefix with
// images is reused only where the same images fill the same spans.
using MediaMark = ContextMediaMark;

std::uint64_t image_key(const models::qwen3_5::VisionItem& item) {
    std::uint64_t key = 1469598103934665603ULL; // FNV-1a over the digest and grid
    const auto mix    = [&](std::uint64_t value) {
        for (int i = 0; i < 8; ++i) {
            key ^= (value >> (8 * i)) & 0xFFu;
            key *= 1099511628211ULL;
        }
    };
    for (const std::uint8_t byte : item.content_digest) { mix(byte); }
    mix(std::uint64_t(item.grid.height));
    mix(std::uint64_t(item.grid.width));
    return key;
}

bool request_error(const std::exception_ptr& error) {
    try {
        std::rethrow_exception(error);
    } catch (const RequestError&) { return true; } catch (const std::invalid_argument&) {
        return true;
    } catch (const text::GrammarViolation&) {
        // Raised by the output policy before anything of the round is committed.
        return true;
    } catch (...) {}
    return false;
}

} // namespace

// The fields of an image's record past its position: the instance's own (Instance::ImageHeader),
// or none.
template <class Instance>
struct ImageCodecOf {
    using type = PositionOnlyImageHeader;
};

template <class Instance>
    requires requires { typename Instance::ImageHeader; }
struct ImageCodecOf<Instance> {
    using type = typename Instance::ImageHeader;
};

template<class Instance>
struct SequenceCore<Instance>::Request {
    std::uint64_t id = 0;
    models::qwen3_5::PreparedPrompt prompt;
    std::vector<TokenId> prompt_tokens;
    models::qwen3_5::OutputSession output;
    PromptSummary prompt_summary;
    double prepare_seconds = 0.0;
    double vision_seconds  = 0.0;
    ResolvedRequestOptions options;
    OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;
    GenerationObservationOptions observation;
    Clock::time_point deadline;
    Clock::time_point submitted;
    std::atomic<bool> cancelled{false};

    std::mutex mutex;
    std::condition_variable cv;
    std::optional<GenerationStart> stream_start;
    std::optional<PromptProgress> stream_progress;
    std::vector<std::variant<OutputDelta, GenerationTimingObservation>> events;
    bool response_done = false;
    std::exception_ptr error;
    GenerationResult result;
    std::string content, reasoning;
    std::vector<TokenLogprob> content_logprobs;
    // ExecutionOptions::prompt_logprobs: the prompt tokens' records, filled step by step as the
    // prompt runs (score_prompt).
    bool scores_prompt = false;
    std::vector<TokenLogprob> prompt_logprobs;

    std::uint32_t anchor_at = 0;
    bool reusable           = true;
    // The prompt's image spans, ascending.
    std::vector<MediaMark> media;
    // The scale of each LoRA adapter (PreparedPromptData::lora_scales) and their cache identity,
    // zero when every scale is zero: the request resumes only from states computed with it.
    std::array<float, kMaximumLoraAdapters> lora_scales{};
    std::array<std::uint64_t, 2> lora_key{};
    // CacheRetentionHint::Disposable: no request continues where this one ends (a decision read),
    // so the store keeps no image of its end.
    bool disposable = false;
    bool saw_tool_call = false;
    // Engine::submit_branches: the prompt is the branches' shared prefix, and once it is in, each
    // branch runs from the snapshot at its end and its first token is read. branch_fed counts the
    // current branch's tokens fed, branch_results the branches read; the first branch's token and
    // record are what the content publishes.
    std::shared_ptr<const std::vector<runtime::ReadBranch>> branches;
    std::uint32_t branch_fed = 0;
    std::vector<BranchResult> branch_results;
    TokenId branch_token = 0;
    runtime::RawTokenLogprob branch_record;
    // With a grammar (structured output): the mask of the token it samples next, started once a
    // token is accepted when the request decodes plainly, else by the plain step that needs it. A
    // decode step runs without waiting for it: when the mask is late, the row's logits are kept
    // (saved_logits) and the token is sampled once the mask is ready. A speculative round fills
    // its own masks, one per column after its drafts.
    bool constrained = false;
    std::shared_ptr<runtime::GrammarMaskJob> mask;
    runtime::GrammarMaskCost mask_cost;
    bool awaiting_sample           = false;
    std::int32_t awaiting_purpose  = 0;
    // The last prompt chunk or accepted token, which the progress watchdog measures from.
    Clock::time_point progress;
    // Prefixes other prompts are expected to share (the end of the leading system messages, of
    // tool declarations, of a declared cache boundary) and the checkpoint of the prompt's last
    // messages, ascending and below anchor_at: a prompt chunk ends at each, and the state there
    // goes to the store for them.
    std::vector<std::uint32_t> shared_at;
    // Last image publication considered before the first prompt step.
    std::uint64_t seen_publication = 0;
    // The checkpoint among them (MessageCheckpoint), 0 for none.
    std::uint32_t checkpoint_at = 0;
    // Where the prompt departs from what a sequence or the store held when it was admitted (0:
    // nowhere past what it reuses), and the state kept at the prompt step's end before it, among
    // shared_at (place_departure; 0: none).
    std::uint32_t departs = 0, departure_at = 0;
    // The checkpoint as MessageCheckpoint::at places it in the last message, before
    // place_checkpoint() moves it to a prompt step's end (0: none), and where the template closes
    // that message.
    std::uint32_t message_checkpoint = 0, closed_at = 0;

    std::uint32_t slot         = 0;
    std::uint32_t reused       = 0;
    PrefixReusePath reuse_path = PrefixReusePath::Root;
    std::uint32_t prefilled    = 0;
    runtime::LookupIndex lookup_index;
    bool decoding              = false;
    bool penalties             = false;
    bool post_thinking         = false;
    std::uint32_t position     = 0;
    std::vector<TokenId> feed;
    // The tokens its sequence had read before the token that begins a stop string's match, and
    // whether the turn ended at that stop string inside a speculative round that still commits:
    // the sequence goes back to that many tokens after it.
    std::optional<std::size_t> hold_fed;
    bool stop_rewind = false;
    // A speculative round ended the request (its output policy, or a cancellation): it finishes
    // once the round has committed what its sequence keeps, so the session it reports is its
    // slot's.
    std::optional<FinishReason> finish_after_commit;
    // Banned words (bad_words) with rewinds: the tokens its sequence had read before the generated
    // token where a banned word's hold begins, and the purpose of the draw that took that token,
    // whose logits the slot's hold_logits keep. words_rewind: a rewind to that generated token
    // which a speculative round completes once it commits; redrawing: the deferred draw is the
    // rewind's.
    std::optional<std::size_t> words_fed;
    std::int32_t words_purpose = 0;
    std::optional<std::uint32_t> words_rewind;
    bool redrawing = false;
    std::vector<TokenId> generated;
    std::optional<GenerationBudget> budget;
    Clock::time_point admitted, prefill_start, prefill_end, first_token, last_token;
    // The prompt tokens and the prompt time the stats hold so far (count_prefill).
    std::uint32_t prefill_counted = 0;
    Clock::time_point prefill_counted_at;
    SpeculativeStats speculative;
    runtime::MtpAdaptiveSignal mtp_signal; // how far its drafts survive, with --adaptive-mtp
    // In rounds of several requests that a plan divides: how many of the drafter's drafts, and of
    // its context lookup's, survive against what the plan expected of them, and what it expected of
    // the round under way.
    runtime::DraftYield draft_yield, lookup_yield;
    float predicted_drafts = 0.0F;
};

template<class Instance>
struct SequenceCore<Instance>::Impl {
    struct Slot {
        std::shared_ptr<Request> request;
        std::vector<TokenId> fed;
        std::vector<TokenId> anchor;
        // The image spans among `fed` and `anchor`.
        std::vector<MediaMark> media, anchor_media;
        // runtime::lookup_draft's copy source, as its distance from the end of `fed`.
        runtime::LookupCursor lookup_cursor;
        typename Instance::Snapshot snapshot;
        // What `anchor` is: the prompt's turn closure, or its end where a next turn keeps it
        // (the rewrite checkpoint's response replay).
        PrefixReusePath anchor_path = PrefixReusePath::PrivateTurnClosure;
        std::uint64_t last_used = 0;
        bool disposable         = false; // its last request's
    };

    struct SampleRow {
        const ResolvedSamplingParameters* params = nullptr;
        std::uint32_t position                   = 0;
        std::uint32_t slot                       = 0;
        bool counts                              = false;
        bool exempt_penalties                    = false;
        bool logprobs                            = false;
        const std::uint32_t* mask                = nullptr; // a grammar's next-token mask
        // The typed readout's token ids, on a request's first generated token only.
        const std::vector<TokenId>* readout = nullptr;
        // A token the row cannot take (<think> once an early close was applied).
        std::optional<TokenId> ban_token;
    };

    Instance& instance;
    DeviceContext& device;
    const std::uint32_t max_context;
    const KvCacheStorage kv_cache;
    const std::size_t max_outstanding;
    const std::chrono::milliseconds pending_timeout;
    const std::uint32_t domain;
    const bool structured_output;
    const bool reuse_prefixes;
    // The most drafts a round verifies per row, the drafter's or a context lookup's; 0 without
    // speculation.
    const std::uint32_t drafts;
    const std::uint32_t lookup_ngram; // --lookup-ngram: tokens a context lookup matches; 0 is off
    // A context lookup's drafts a round (--lookup-draft-tokens) and the model drafter's
    // (--draft-tokens).
    // A context lookup's drafts a round: the most, which a table's rows take, and a copy's.
    const std::uint32_t lookup_drafts, copy_drafts, model_drafts;
    // Rows a round of several requests may verify, anchors included, which shared_plan spends (0:
    // round_drafts' rule), and the most drafts a request takes there (--batch-draft-tokens).
    const std::uint32_t shared_rows;
    const std::vector<std::uint32_t> shared_caps;
    const SpeculativeBackend backend;
    const bool draft_probes;
    // Verify through the first edge or prefix at or below the requested probability.
    const bool joint_floor;
    const float draft_floor;
    const DiagnosticObserver diagnostics;

    mutable std::mutex queue_mutex;
    std::condition_variable queue_cv;
    std::deque<std::shared_ptr<Request>> pending;
    std::size_t outstanding = 0;
    bool stopping           = false;
    bool failed             = false;
    std::uint64_t next_id   = 1;

    // Whether a step of that many requests, all drafting, runs a round or a plain step.
    runtime::BatchSpeculationGate batch_gate;
    // With --adaptive-mtp, the drafter's drafts a round proposes, 1..model_drafts. Each request
    // verifies every draft its floor and budget leave: a plan that verified fewer of the drafts
    // already made (MtpPackedPlanner) cut a lone request to none on prose, where it stopped learning
    // its first draft's survival, and lost 1-3% on other prompts.
    std::optional<runtime::MtpAdaptiveBatchController> mtp_controller;
    // The drafts each request verifies in a round of several, where shared_rows allows them.
    runtime::SharedRoundPlanner shared_plan;
    mutable std::mutex stats_mutex;
    RuntimeStats stats;

    std::vector<Slot> slots;
    std::uint64_t use_clock                 = 0;

    // The context cache past the sequences (context_image_store.h): images of the prefixes they
    // give up (the state a turn closed at, and where a sequence ended), of shared prefixes and of
    // the checkpoint of a prompt's last messages. A prompt resumes from the longest stored prefix
    // when no free sequence serves more of it. The host pages are pinned at startup: pinning and
    // unpinning each image would stall every sequence, and the executor's stream orders a page's
    // reuse after the copies before it.
    using Store =
        ContextImageStore<typename Instance::Image, typename ImageCodecOf<Instance>::type>;
    Store store;
    // Each sequence\'s host pages that its state still holds (--host-cache-sharing).
    std::vector<typename Store::Lineage> lineages;
    // The host images' budget bytes that could not be pinned at startup (pin_reserve).
    std::uint64_t host_refused = 0;
    // Session slots (session_slots.h).
    SessionSlots session;
    // --prefix-cache-file: the store written at a clean stop and read at startup.
    std::filesystem::path cache_file;
    std::string cache_identity;
    PrefixCacheSaveControl cache_save;
    // An image holds the sliding rings whatever its length (53 MiB in F16), which copy back in a
    // few milliseconds against about 0.2 ms of prefill per token: the bound is the budget. A
    // conversation's prefixes are many and keep 1024 tokens or more; a shared prefix, which many
    // requests reuse, once its image pays (image_pays).
    static constexpr std::size_t kMinStoredTokens = 1024;
    // Host copies of an image each way, about PCIe 4.0 x16's; and the prefill time per token.
    static constexpr double kImageCopyBytesPerSecond = 12e9;
    static constexpr double kPrefillSecondsPerToken  = 2e-4;
    // The fewest tokens of a prompt step cut to the room a shared prompt pass has left.
    static constexpr std::uint32_t kMinSharedPiece = 64;
    std::uint32_t decode_run                = 0;
    std::uint32_t decode_rounds_per_prefill = 1;

    DeviceBuffer sample_config, sample_position, sample_out, token_counts, score_targets, score_out;
    // A row's logits kept while its grammar mask is late (one per sequence), and those of the rows
    // sampled together afterwards, side by side.
    DeviceBuffer saved_logits, deferred_logits;
    // The logits that drew the token where a banned word's hold begins, one row per sequence.
    DeviceBuffer hold_logits;
    std::size_t vocab_rows = 0; // logits per row
    DeviceBuffer token_mask;
    DeviceBuffer logprob_ids, logprob_values, logprob_lse, logprob_flag;
    DeviceBuffer bf16_neg_mask; // BF16 -8192 (0xC600), the logit of a banned token (ban)
    DeviceBuffer readout_ids, readout_values;
    std::unique_ptr<PinnedHostBuffer> host_readout;
    std::unique_ptr<PinnedHostBuffer> host_mask, host_sample, host_logprobs;
    // EngineOptions::prompt_logprobs: a scored prompt's steps, a column per token.
    std::optional<runtime::PromptScores> prompt_scores;
    std::unique_ptr<WorkspaceArena> sample_workspace;
    // A speculative round's acceptance, a row per verified sequence: its drafts, the verification's
    // greedy targets, the live draft count and the tokens fed before the round, and the licensed
    // run (tokens, count, accepted drafts, last token); and every slot's token counts before the
    // round, which a round that keeps fewer tokens than it licensed restores.
    DeviceBuffer spec_drafts, spec_targets, spec_extents, spec_lengths, spec_licensed, spec_counts,
        spec_accepted, spec_anchors, spec_columns, counts_backup;
    std::unique_ptr<PinnedHostBuffer> host_spec;

    std::thread worker;

    Impl(Instance& i, DeviceContext& d, const EngineOptions& options)
        : instance(i), device(d), max_context(options.max_context), kv_cache(options.kv_cache),
          max_outstanding(std::size_t(options.max_concurrency) + options.max_pending_requests),
          pending_timeout(options.pending_timeout_ms),
          domain(i.model->resources().public_token_count),
          structured_output(options.structured_output),
          reuse_prefixes(i.executor->options().checkpoints), drafts(i.executor->verify_tokens()),
          lookup_ngram(options.speculative.lookup_ngram),
          lookup_drafts(i.executor->options().lookup_tokens),
          copy_drafts(runtime::copy_drafts(options.speculative, lookup_drafts,
                                           SpeculativeOptions::kAutomaticLookupDraftTokens)),
          model_drafts(i.executor->draft_tokens()),
          shared_rows([&]() -> std::uint32_t {
              if constexpr (requires { i.executor->options().shared_rows; }) {
                  return i.executor->options().shared_rows;
              }
              return 0;
          }()),
          shared_caps(options.speculative.batch_draft_tokens),
          backend(options.speculative.backend),
          draft_probes(options.speculative.draft_probes),
          joint_floor(options.speculative.draft_min_joint_p.has_value()),
          draft_floor(options.speculative.draft_min_joint_p.value_or(
              options.speculative.draft_min_p.value_or(0.0F))),
          diagnostics(options.diagnostic_observer),
          slots(i.executor->options().sequences),
          decode_rounds_per_prefill(
              options.decode_rounds_per_prefill != 0
                  ? options.decode_rounds_per_prefill
                  : std::max<std::uint32_t>(1, i.executor->options().prefill_chunk / 64)) {
        if (model_drafts > 0 && options.speculative.mtp_policy == MtpDraftPolicy::Adaptive) {
            // Each draft is a step of the drafter's own, so the narrowest width is one.
            mtp_controller.emplace();
            mtp_controller->reset(model_drafts);
            if constexpr (requires { i.costly_drafts; }) {
                mtp_controller->avoid(i.costly_drafts.first, i.costly_drafts.second);
            }
        }
        if (shared_rows != 0) { shared_plan.limit(shared_rows); }
        if constexpr (requires { i.executor->shared_round_seconds(); }) {
            for (const auto& [rows, round_seconds] : i.executor->shared_round_seconds()) {
                shared_plan.seed(rows, round_seconds);
            }
        }
        if (reuse_prefixes) {
            // The host tier's budget, sized here once the weights are loaded when it is
            // automatic, and pinned now in whole pages.
            const ContextCacheOptions& cache = options.context_cache;
            const ContextCacheOptions sized  = resolve_auto_host_cache_now(cache, 0U, device);
            const std::uint64_t budget =
                sized.host_cache_budget_bytes.value_or(cache.host_kv_capacity_bytes);
            auto* executor            = i.executor.get();
            const std::string profile = context_image_profile(
                Instance::family, i.model->info().artifact_id, kv_cache, executor->image_bytes(0),
                executor->image_bytes(1),
                i.draft_identity(),
                cache.host_cache_sharing.value());
            store.configure(
                context_image_store_options(cache, budget, budget, profile, device, diagnostics,
                                            [executor](std::uint32_t position) {
                                                return executor->image_stable_bytes(position);
                                            }),
                profile,
                [executor](std::uint32_t position) { return executor->image_bytes(position); },
                [executor] { CUDA_CHECK(ninfer::wait_for_stream(executor->head_stream())); });
            lineages.resize(slots.size());
            host_refused   = store.pin_reserve();
            cache_file     = cache.hybrid.persistent_file;
            cache_identity = cache.hybrid.persistent_identity;
            cache_save     = cache.hybrid.persistent_save;
            restore_prefix_cache(store, cache_file, cache_identity, diagnostics);
            stats.host_kv_occupied_bytes = store.host_used();
        }
        const std::size_t rows = slots.size();
        // A sampling call's columns per row: one, or a verification's drafts and bonus.
        const std::size_t width = std::size_t(drafts) + 1;
        if (structured_output) {
            token_mask = DeviceBuffer(rows * width * mask_words() * sizeof(std::uint32_t));
            host_mask  = std::make_unique<PinnedHostBuffer>(rows * width * mask_words() *
                                                            sizeof(std::uint32_t));
        }
        // A prompt pass holds one logits column per request that ends its prompt there, and
        // finish_prompt() finds a request's column by this, with structured output or without.
        vocab_rows = static_cast<std::size_t>(instance.executor->logits(1).ne[0]);
        if (structured_output) {
            saved_logits    = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            deferred_logits = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
            hold_logits     = DeviceBuffer(rows * vocab_rows * sizeof(__nv_bfloat16));
        }
        sample_config   = DeviceBuffer(rows * sizeof(ops::SamplingConfig));
        sample_position = DeviceBuffer(rows * sizeof(std::int32_t));
        sample_out      = DeviceBuffer(rows * sizeof(std::int32_t));
        host_sample     = std::make_unique<PinnedHostBuffer>(
            rows * (sizeof(ops::SamplingConfig) + 2 * sizeof(std::int32_t)));
        token_counts  = DeviceBuffer(rows * domain * sizeof(std::int32_t));
        score_targets = DeviceBuffer(Instance::Executor::kMaxLogitRows * sizeof(std::int32_t));
        score_out     = DeviceBuffer(Instance::Executor::kMaxLogitRows * sizeof(float));
        const std::size_t top = rows * width * kMaximumTokenLogprobs;
        logprob_ids    = DeviceBuffer(top * sizeof(std::int32_t));
        logprob_values = DeviceBuffer(top * sizeof(float));
        logprob_lse    = DeviceBuffer(rows * width * sizeof(float));
        logprob_flag   = DeviceBuffer(sizeof(std::int32_t));
        readout_ids           = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(std::int32_t));
        readout_values        = DeviceBuffer(rows * kMaximumReadoutTokens * sizeof(float));
        host_readout = std::make_unique<PinnedHostBuffer>(rows * kMaximumReadoutTokens *
                                                          (sizeof(std::int32_t) + sizeof(float)));
        host_logprobs =
            std::make_unique<PinnedHostBuffer>(top * (sizeof(std::int32_t) + sizeof(float)));
        const std::int32_t enabled = 1;
        CUDA_CHECK(ninfer::copy_and_wait(logprob_flag.p, &enabled, sizeof(enabled),
                                         cudaMemcpyHostToDevice));
        if (options.prompt_logprobs) {
            prompt_scores.emplace(std::min(Instance::Executor::kMaxLogitRows,
                                           i.executor->options().prefill_chunk),
                                  static_cast<std::int32_t>(domain));
        }
        bf16_neg_mask = DeviceBuffer(sizeof(std::uint16_t));
        const std::uint16_t kBf16NegLarge = 0xC600U;
        CUDA_CHECK(ninfer::copy_and_wait(bf16_neg_mask.p, &kBf16NegLarge, sizeof(kBf16NegLarge),
                                         cudaMemcpyHostToDevice));
        std::size_t workspace = std::max<std::size_t>(
            {ops::sampling_workspace_capacity_bytes(static_cast<std::int32_t>(domain), 1,
                                                    static_cast<std::int32_t>(rows)),
             ops::logprob_topk_workspace_capacity_bytes(static_cast<std::int32_t>(domain),
                                                        static_cast<std::int32_t>(rows * width)),
             std::size_t{256}});
        if (drafts > 0) {
            workspace =
                std::max(workspace, ops::speculative_accept_coupled_drafts_workspace_capacity_bytes(
                                        static_cast<std::int32_t>(domain), 1,
                                        static_cast<std::int32_t>(drafts), 1,
                                        static_cast<std::int32_t>(rows)));
            const auto plane = [&](std::size_t count) {
                return DeviceBuffer(rows * count * sizeof(std::int32_t));
            };
            spec_drafts   = plane(drafts);
            spec_targets  = plane(width);
            spec_licensed = plane(width);
            spec_extents  = plane(1);
            spec_lengths  = plane(1);
            spec_counts   = plane(1);
            spec_accepted = plane(1);
            spec_anchors  = plane(1);
            spec_columns  = plane(1);
            counts_backup = DeviceBuffer(rows * domain * sizeof(std::int32_t));
            host_spec     = std::make_unique<PinnedHostBuffer>(rows * (drafts + width + 5) *
                                                               sizeof(std::int32_t));
        }
        sample_workspace = std::make_unique<WorkspaceArena>(workspace);
        load_sampling_kernels();
        worker = std::thread([this] {
            const DeviceWaitWatch watched(device, "sequence worker");
            device.bind_to_current_thread();
            loop();
        });
    }

    ~Impl() {
        {
            std::lock_guard lock(queue_mutex);
            stopping = true;
        }
        queue_cv.notify_all();
        if (worker.joinable()) { worker.join(); }
    }

    [[nodiscard]] std::size_t mask_words() const noexcept { return (std::size_t(domain) + 31) / 32; }

    // Launches every sampling kernel a step or a speculative round may launch once now, on scratch
    // inputs. CUDA loads a kernel at its first launch, and a load while a decode or verification
    // graph waits on the device for the host experts' service waits for that graph, whose service
    // needs the driver lock the load holds: the first round after startup would never finish.
    void load_sampling_kernels() {
        const cudaStream_t stream = instance.executor->head_stream();
        const ops::SamplingConfig greedy{};
        CUDA_CHECK(ninfer::copy_and_wait(sample_config.p, &greedy, sizeof(greedy),
                                         cudaMemcpyHostToDevice));
        CUDA_CHECK(ninfer::fill_and_wait(sample_position.p, 0, sizeof(std::int32_t)));
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
        const Tensor scratch = instance.executor->logits(drafts + 1);
        CUDA_CHECK(ninfer::fill_and_wait(scratch.data, 0,
                                         std::size_t(scratch.ne[0]) * std::size_t(scratch.ne[1]) *
                                             dtype_size(scratch.dtype)));
        const auto* config  = static_cast<const ops::SamplingConfig*>(sample_config.p);
        const auto vocab    = static_cast<std::int32_t>(domain);
        const Tensor flag(logprob_flag.p, DType::I32, {1});
        const auto gather = [&](const Tensor& logits, std::int32_t columns, const Tensor* drafted) {
            Tensor ids(logprob_ids.p, DType::I32, {ops::kLogprobTopK, columns, 1});
            Tensor values(logprob_values.p, DType::FP32, {ops::kLogprobTopK, columns, 1});
            Tensor lse(logprob_lse.p, DType::FP32, {columns, 1});
            ops::logprob_topk(logits.view({logits.ne[0], columns, 1}), config, drafted, vocab, ids,
                              values, lse, flag, *sample_workspace, stream);
        };
        {
            const Tensor logits = instance.executor->logits(1);
            Tensor sampled(sample_out.p, DType::I32, {1});
            const Tensor logical(sample_position.p, DType::I32, {1});
            gather(logits, 1, nullptr);
            auto scope = sample_workspace->scope();
            ops::sample(logits, sampled, vocab, config, logical, ops::kSamplePurposeDecode,
                        *sample_workspace, stream);
            // The sampled id may be the non-finite marker; the zeroed position is a valid id.
            Tensor counts(token_counts.p, DType::I32, {vocab});
            ops::increment_token_counts(logical, counts, stream);
        }
        if (drafts > 0) {
            for (DeviceBuffer* plane : {&spec_drafts, &spec_extents, &spec_lengths, &spec_anchors}) {
                CUDA_CHECK(ninfer::fill_and_wait(plane->p, 0, plane->bytes));
            }
            // A round's width is its drafts and the bonus column, one draft to all of them.
            for (std::uint32_t k = 1; k <= drafts; ++k) {
                const auto columns  = static_cast<std::int32_t>(k + 1);
                const Tensor logits = instance.executor->logits(k + 1);
                const Tensor drafted(spec_drafts.p, DType::I32, {static_cast<std::int32_t>(k), 1});
                gather(logits, columns, &drafted);
                Tensor targets(spec_targets.p, DType::I32, {columns});
                ops::argmax(logits, targets, vocab, stream);
                Tensor extents(spec_extents.p, DType::I32, {1});
                Tensor lengths(spec_lengths.p, DType::I32, {1});
                Tensor anchors(spec_anchors.p, DType::I32, {1});
                Tensor licensed(spec_licensed.p, DType::I32, {columns, 1});
                Tensor counts(spec_counts.p, DType::I32, {1});
                Tensor accepted(spec_accepted.p, DType::I32, {1});
                auto scope = sample_workspace->scope();
                ops::speculative_accept_coupled_drafts(
                    targets.view({columns, 1}), logits.view({logits.ne[0], columns, 1}), drafted,
                    extents, lengths, anchors, licensed, counts, accepted, vocab, config,
                    *sample_workspace, stream);
            }
        }
        CUDA_CHECK(ninfer::wait_for_stream(stream));
        // Each request clears its own row of the counts; the scratch increment leaves no trace.
        CUDA_CHECK(ninfer::fill_and_wait(token_counts.p, 0, token_counts.bytes));
    }

    // A decoding request that accepts no token for this long fails with an explicit error rather
    // than holding its sequence, so a stall surfaces as errors. A prompt waiting for its chunks is
    // not measured: up to 64 prompts take their steps one at a time between decode rounds.
    static constexpr auto kProgressTimeout = std::chrono::seconds(120);
    Clock::time_point progress_checked{};

    // Starts the mask of a structured-output request's next token, from its grammar's state now.
    void schedule_mask(Request& r) {
        const auto grammar = r.output.grammar_state();
        if (grammar) { allow_rewinds(r); }
        r.mask = grammar ? runtime::GrammarMaskJob::start(*grammar, mask_words()) : nullptr;
    }

    // Banned words: whether the request may take its output back to where a banned word began
    // once its next round has read its positions (OutputSession::allow_bad_words_rewind). Before
    // the prompt, the first token's hold is the prompt's end, which the sequence can return to.
    void allow_rewinds(Request& r) {
        if (r.branches || !r.decoding) {
            r.output.allow_bad_words_rewind(!r.branches);
            return;
        }
        const auto& executor = *instance.executor;
        const std::uint32_t at    = executor.position(r.slot);
        const std::uint32_t ahead = std::max<std::uint32_t>(
            (r.words_fed ? std::max(copy_drafts, model_drafts) : drafts) + 1,
            static_cast<std::uint32_t>(r.feed.size()));
        const auto from =
            r.words_fed ? static_cast<std::uint32_t>(*r.words_fed) : at;
        r.output.allow_bad_words_rewind(from <= at &&
                                        at + ahead - from <= executor.rewind_reach(r.slot, from));
    }

    // With probes off, the time to fill a grammar mask cannot switch the decode route.
    [[nodiscard]] bool draft_masks(const Request& r) const {
        return !draft_probes || r.mask_cost.speculates();
    }

    // After a structured request's accepted tokens: one that decodes plainly starts its next mask
    // now, a step ahead; one that speculates fills its round's columns during the verification.
    // A request whose token waits for a rewind's draw needs that token's mask.
    void next_mask(const std::shared_ptr<Request>& request) {
        Request& r = *request;
        if (r.constrained && active(request) &&
            (r.awaiting_sample || !(drafts > 0 && draft_masks(r)))) {
            schedule_mask(r);
        } else {
            r.mask.reset();
        }
    }

    [[nodiscard]] static bool mask_ready(const Request& r) { return !r.mask || r.mask->ready(); }

    // After its mask is ready: false (the request failed) when the grammar had no admissible token
    // or took over the budget.
    bool mask_usable(const std::shared_ptr<Request>& request) {
        const auto& job = request->mask;
        if (!job) { return true; }
        request->mask_cost.observe(job->seconds());
        const std::string problem = runtime::grammar_mask_problem(*job);
        if (problem.empty()) { return true; }
        fail(request, std::make_exception_ptr(RequestError(
                          RequestErrorKind::Unavailable, "structured output: " + problem)));
        return false;
    }

    // Fails each decoding request that has made no progress for kProgressTimeout.
    void check_progress() {
        const auto now = Clock::now();
        if (now - progress_checked < std::chrono::seconds(1)) { return; }
        progress_checked = now;
        for (const Slot& slot : slots) {
            const auto request = slot.request;
            if (!request || !request->decoding || now - request->progress < kProgressTimeout) {
                continue;
            }
            fail(request, std::make_exception_ptr(RequestError(
                              RequestErrorKind::Unavailable,
                              "inference request made no progress for " +
                                  std::to_string(kProgressTimeout.count()) + " s")));
        }
    }

    void complete(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = std::move(error);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    void complete(const std::shared_ptr<Request>& request, GenerationResult result) {
        {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->result        = std::move(result);
                request->response_done = true;
            }
        }
        request->cv.notify_all();
        std::lock_guard lock(queue_mutex);
        --outstanding;
    }

    [[nodiscard]] bool any_active() const {
        return std::any_of(slots.begin(), slots.end(),
                           [](const Slot& slot) { return slot.request != nullptr; });
    }

    // Not a request's own error: the Engine stops serving, and the cause is logged here, where it
    // is the operator's only lead.
    void fail_engine(std::exception_ptr error) {
        const auto running = std::count_if(
            slots.begin(), slots.end(), [](const Slot& slot) { return slot.request != nullptr; });
        publish_diagnostic(diagnostics, DiagnosticLevel::Error,
                           "worker failure: %s - failing %td running request(s), the Engine "
                           "stops serving",
                           exception_text(error).c_str(), running);
        {
            std::lock_guard lock(queue_mutex);
            failed   = true;
            stopping = true;
        }
        for (auto& slot : slots) {
            if (slot.request) { complete(std::exchange(slot.request, {}), error); }
        }
        queue_cv.notify_all();
    }

    void loop() {
        for (;;) {
            {
                std::unique_lock lock(queue_mutex);
                queue_cv.wait(lock, [&] {
                    return stopping || !pending.empty() || any_active() || session.tasks.pending();
                });
                if (stopping) {
                    session.tasks.close(lock);
                    auto waiting = std::move(pending);
                    pending.clear();
                    lock.unlock();
                    const auto unavailable = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is stopping"));
                    for (auto& item : waiting) { complete(item, unavailable); }
                    for (auto& slot : slots) {
                        if (slot.request) { complete(std::exchange(slot.request, {}), unavailable); }
                    }
                    persist();
                    publish_stats();
                    return;
                }
                session.tasks.run_queued(lock);
            }
            bool worked = true;
            try {
                // An admitted prompt shows as running while its first step computes, which
                // can take as long as the whole prompt.
                if (admit()) { publish_stats(); }
                worked = step();
                check_progress();
            } catch (...) { fail_engine(std::current_exception()); }
            publish_stats();
            if (!worked) {
                // Every active request waits for its grammar mask.
                std::unique_lock lock(queue_mutex);
                queue_cv.wait_for(lock, std::chrono::milliseconds(1),
                                  [&] { return stopping || !pending.empty(); });
            }
        }
    }

    void publish_queue() {
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests = static_cast<std::uint32_t>(pending.size());
    }

    void publish_stats() {
        publish_slot_states(*this);
        std::uint32_t running = 0, prefilling = 0, decoding = 0;
        for (const Slot& slot : slots) {
            if (!slot.request) { continue; }
            ++running;
            ++(slot.request->decoding ? decoding : prefilling);
        }
        const std::uint64_t kv_tokens = device_kv_tokens(*this);
        const std::uint32_t kv_pages  = device_kv_pages(*this);
        std::lock_guard lock(queue_mutex);
        std::lock_guard stats_lock(stats_mutex);
        stats.waiting_requests      = static_cast<std::uint32_t>(pending.size());
        stats.running_requests      = running;
        stats.prefilling_requests   = prefilling;
        stats.decode_ready_requests = decoding;
        stats.device_kv_occupied_tokens     = kv_tokens;
        stats.device_main_kv_occupied_pages = kv_pages;
    }

    // Drops every stored image of a prefix of the request's prompt.
    void drop_stored_prefixes(const Request& r) {
        store.drop_if([&](const typename Store::Image& image) {
            return image.tokens.size() <= r.prompt_tokens.size() &&
                   std::equal(image.tokens.begin(), image.tokens.end(), r.prompt_tokens.begin());
        });
        std::lock_guard lock(stats_mutex);
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // A clean stop: what the sequences hold goes to the store, the store to the prefix cache file,
    // and what only host pages hold to the disk tier. A failed Engine writes nothing.
    void persist() noexcept {
        if (failed || !store.enabled() || (cache_file.empty() && !store.has_disk_tier())) {
            return;
        }
        try {
            for (std::uint32_t s = 0; s < slots.size(); ++s) { retire(s); }
            if (!cache_file.empty()) {
                save_prefix_cache(store, cache_file, cache_identity, cache_save, diagnostics);
            }
            spill_to_disk_tier(store, diagnostics);
        } catch (...) {}
    }

    // Ends one request whose logits came out non-finite, or whose sampled or licensed token lies
    // outside the vocabulary: thrown where the request's own handler (fail) ends it alone, so the
    // other requests and the Engine go on. Before its first token the request may have computed
    // its prompt wrong or resumed from a wrong prefix, and no later logits have vouched for the
    // images it stored on the way: every stored prefix of its prompt goes, so the same prompt
    // computes again. Later the prompt's logits were finite, and its images stay.
    [[noreturn]] void throw_numerical_failure(const Request& r, TokenId token) {
        if (r.generated.empty()) { drop_stored_prefixes(r); }
        const auto index = r.branch_results.size();
        const bool reading = r.branches && index < r.branches->size();
        const auto prompt = r.prompt_tokens.size() + (reading ? (*r.branches)[index].tokens.size() : 0);
        fail_sample(diagnostics, r.id, token == ops::kSamplerNonFiniteToken, r.generated.size(),
                    numerical_prompt_context(prompt, r.reused, r.reuse_path, reading ? index + 1 : 0));
    }

    void fail(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        if (!request_error(error)) { std::rethrow_exception(error); }
        Slot& slot = slots.at(request->slot);
        if (slot.request == request) {
            slot.request = nullptr;
            if (instance.executor->paged_kv()) { instance.executor->reset(request->slot); }
            forget(slot);
        }
        complete(request, std::move(error));
    }

    // The tokens `held` the prompt starts with, when its images among them are exactly
    // `held_media`.
    static std::uint32_t prefix_reuse(const std::vector<TokenId>& held,
                                      const std::vector<MediaMark>& held_media,
                                      const Request& prompt) {
        // A prompt's last token is fed, since its first sample needs the logits there; a
        // branched read's branches bring their own, so it can resume at its prompt's end.
        const auto& tokens     = prompt.prompt_tokens;
        const std::size_t most = prompt.branches ? tokens.size() : tokens.size() - 1;
        if (held.empty() || tokens.empty() || held.size() > most ||
            !std::equal(held.begin(), held.end(), tokens.begin())) {
            return 0;
        }
        std::size_t marks = 0;
        while (marks < prompt.media.size() && prompt.media[marks].begin < held.size()) { ++marks; }
        if (marks != held_media.size() ||
            !std::equal(held_media.begin(), held_media.end(), prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(held.size());
    }

    // Where the prompt departs from what a sequence read (`held`, with `held_media`): their
    // common prefix, at most what prefix_reuse() allows, cut back to the start of an image it
    // would split; 0 when the images before it differ.
    static std::uint32_t departure(const std::vector<TokenId>& held,
                                   const std::vector<MediaMark>& held_media,
                                   const Request& prompt) {
        const auto& tokens = prompt.prompt_tokens;
        if (held.empty() || tokens.empty()) { return 0; }
        const std::size_t most =
            std::min(held.size(), prompt.branches ? tokens.size() : tokens.size() - 1);
        std::size_t at = std::size_t(
            std::mismatch(held.begin(), held.begin() + std::ptrdiff_t(most), tokens.begin()).first -
            held.begin());
        for (const MediaMark& mark : held_media) {
            if (mark.begin < at && at < mark.begin + mark.count) { at = mark.begin; }
        }
        std::size_t a = 0, b = 0;
        while (a < held_media.size() && held_media[a].begin < at) { ++a; }
        while (b < prompt.media.size() && prompt.media[b].begin < at) { ++b; }
        if (a != b || !std::equal(held_media.begin(), held_media.begin() + std::ptrdiff_t(a),
                                  prompt.media.begin())) {
            return 0;
        }
        return static_cast<std::uint32_t>(at);
    }

    // A sequence that goes back to its first `n` tokens keeps the image spans that begin there.
    static void shorten(Slot& slot, std::size_t n) {
        slot.fed.resize(n);
        std::erase_if(slot.media, [n](const MediaMark& mark) { return mark.begin >= n; });
    }

    // Whether sequence `s`, or an image, holds a state computed with the LoRA scales `prompt` runs
    // (Request::lora_key, state_identity).
    [[nodiscard]] bool same_lora(std::uint32_t s, const Request& prompt) const {
        return state_identity(s, nullptr) == prompt.lora_key;
    }

    [[nodiscard]] static bool same_lora(const typename Store::Image& image, const Request& prompt) {
        return Store::identity_of(image.header) == prompt.lora_key;
    }

    // The stored image that serves the most of the prompt, and how much.
    [[nodiscard]] std::pair<std::size_t, std::uint32_t> find_stored(const Request& prompt) const {
        return store.best([&](const typename Store::Image& image) {
            return same_lora(image, prompt) ? prefix_reuse(image.tokens, image.media, prompt) : 0;
        });
    }

    // The message checkpoint at a prompt step's end when the steps copy or read the experts
    // (MessageCheckpoint::on_steps); where they stay on the GPU, as placed.
    [[nodiscard]] std::uint32_t checkpoint_on_steps(std::uint32_t at,
                                                    std::span<const std::uint32_t> frontiers,
                                                    std::span<const ContextMediaMark> media,
                                                    std::uint32_t from) const {
        if (instance.model->expert_residency() == ExpertResidency::Device) { return at; }
        return MessageCheckpoint::on_steps(at, frontiers, media, instance.executor->prompt_step(),
                                           from);
    }

    // Where the prompt departs furthest into what any sequence or stored image read (departure).
    [[nodiscard]] std::uint32_t furthest_departure(const Request& r) const {
        std::uint32_t most = 0;
        for (std::uint32_t s = 0; s < slots.size(); ++s) {
            const Slot& held = slots[s];
            if ((held.request && !held.request->reusable) || !same_lora(s, r)) { continue; }
            most = std::max(most, departure(held.fed, held.media, r));
        }
        for (const auto& image : store.images()) {
            if (!same_lora(image, r)) { continue; }
            most = std::max(most, departure(image.tokens, image.media, r));
        }
        return most;
    }

    // The state before r.departs (on MessageCheckpoint's grain), kept for the next request of the
    // conversation, which likely keeps the prefix up to there and departs after it, where no
    // rewind or checkpoint would serve it (#547): placed where the prompt resumes before that
    // departure. A prompt step ends there, so with the experts off the GPU the prompt passes them
    // once more.
    void place_departure(Request& r, std::uint32_t from) const {
        if (r.departure_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.departure_at));
            r.departure_at = 0;
        }
        const std::uint32_t at = r.departs / MessageCheckpoint::kGrain * MessageCheckpoint::kGrain;
        if (at <= from || at < kMinStoredTokens || at >= r.anchor_at || !image_pays(at)) {
            return;
        }
        for (const std::uint32_t other : kept_states(r)) {
            if (other + MessageCheckpoint::kSeparation > at &&
                at + MessageCheckpoint::kSeparation > other) {
                return;
            }
        }
        r.departure_at = at;
        r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
    }

    // The states a request keeps besides its checkpoint: the shared prefixes, and the anchor when
    // it moved inside the last message's closure.
    [[nodiscard]] static std::vector<std::uint32_t> kept_states(const Request& r) {
        std::vector<std::uint32_t> kept = r.shared_at;
        if (r.checkpoint_at != 0) {
            kept.erase(std::find(kept.begin(), kept.end(), r.checkpoint_at));
        }
        if (r.anchor_at < r.closed_at) {
            kept.insert(std::upper_bound(kept.begin(), kept.end(), r.anchor_at), r.anchor_at);
        }
        return kept;
    }

    // The message checkpoint on the prompt steps that run from `from`: placed when the request is
    // made (from 0) and again where its prompt resumes, whose steps would otherwise end on both
    // sides of a checkpoint placed for steps from 0 and add one.
    void place_checkpoint(Request& r, std::uint32_t from) const {
        const std::vector<std::uint32_t> kept = kept_states(r);
        if (r.checkpoint_at != 0) {
            r.shared_at.erase(std::find(r.shared_at.begin(), r.shared_at.end(), r.checkpoint_at));
            r.checkpoint_at = 0;
        }
        if (r.message_checkpoint == 0) { return; }
        if (const std::uint32_t at = checkpoint_on_steps(r.message_checkpoint, kept, r.media, from);
            at > from && at >= kMinStoredTokens && at < r.anchor_at && image_pays(at) &&
            !std::binary_search(r.shared_at.begin(), r.shared_at.end(), at)) {
            r.checkpoint_at = at;
            r.shared_at.insert(std::upper_bound(r.shared_at.begin(), r.shared_at.end(), at), at);
        }
    }

    // Whether a shared prefix or a checkpoint of `tokens` is worth an image: saving it and copying
    // it back take less time than computing its tokens again. The prompt's chunks end where such
    // images lie, so the answer depends on the prefix alone, never on what ran before or beside it:
    // a prompt computes in the same chunks, and to the same values, under any load.
    [[nodiscard]] bool image_pays(std::uint32_t tokens) const {
        const double copy =
            2.0 * double(instance.executor->image_bytes(tokens)) / kImageCopyBytesPerSecond;
        return double(tokens) * kPrefillSecondsPerToken > copy;
    }

    // The store's identity of sequence `s`'s state, or of `at`: the cache identity of the LoRA
    // scales it was computed with (Request::lora_key).
    [[nodiscard]] ContextImageIdentity state_identity(std::uint32_t s,
                                                      const typename Instance::Snapshot* at) const {
        if constexpr (requires { instance.executor->lora_key(s); }) {
            return at != nullptr ? at->lora : instance.executor->lora_key(s);
        } else {
            return {};
        }
    }

    // Keeps the state of sequence `s` up to `tokens` (its live state, or its checkpoint `at`) in
    // the store, unless the store already holds that prefix or it is too short to be worth it.
    void store_image(std::uint32_t s, const std::vector<TokenId>& tokens,
                     const std::vector<MediaMark>& media, const typename Instance::Snapshot* at,
                     PrefixReusePath path) {
        if (!store.enabled()) { return; }
        const bool frontier = path == PrefixReusePath::SharedStablePrefix ||
                              path == PrefixReusePath::PrivateLongAnchor;
        if (frontier ? !image_pays(static_cast<std::uint32_t>(tokens.size()))
                     : tokens.size() < kMinStoredTokens) {
            return;
        }
        auto& executor      = *instance.executor;
        const auto position = at != nullptr ? at->position : executor.position(s);
        if (position != tokens.size()) { return; } // the state holds other tokens
        store.trim(lineages[s], executor.take_image_floor(s));
        const auto bytes = store.put(
            tokens, media, path, position, lineages[s],
            [&](std::span<std::byte* const> pages, std::size_t page_bytes, std::size_t first) {
                return executor.save_image(s, at, pages, page_bytes, first);
            },
            ImageAdmission::BestEffort, state_identity(s, at));
        if (!bytes) { return; }
        std::lock_guard lock(stats_mutex);
        stats.state_d2h_count += 1;
        stats.state_d2h_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
    }

    // Keeps what sequence `s` holds before its state goes: the prefix its last prompt's turn
    // closed at, and where it ended.
    void retire(std::uint32_t s) {
        Slot& slot          = slots[s];
        const bool anchored = !slot.anchor.empty() && slot.anchor.size() <= slot.fed.size() &&
                              std::equal(slot.anchor.begin(), slot.anchor.end(), slot.fed.begin());
        if (anchored) {
            store_image(s, slot.anchor, slot.anchor_media, &slot.snapshot, slot.anchor_path);
        }
        if (slot.fed != slot.anchor && !slot.disposable) {
            store_image(s, slot.fed, slot.media, nullptr, PrefixReusePath::PrivateEndpoint);
        }
    }

    // Loads the stored image of `tokens` and `media` computed as `identity` (state_identity) into
    // sequence `s`; false when the store no longer holds it.
    bool restore_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                        const std::vector<MediaMark>& media, const ContextImageIdentity& identity) {
        auto& executor   = *instance.executor;
        const auto bytes = store.load(
            tokens, media, lineages[s],
            [&](const typename Instance::Image& header, std::span<std::byte* const> pages,
                std::size_t page_bytes) { executor.load_image(s, header, pages, page_bytes); },
            identity);
        if (!bytes) { return false; }
        std::lock_guard lock(stats_mutex);
        stats.state_h2d_count += 1;
        stats.state_h2d_bytes += *bytes;
        stats.host_kv_occupied_bytes = store.host_used();
        return true;
    }

    // Sequence `s` resumes from the stored image of `tokens` and `media`, as a request would;
    // false when the store no longer holds it.
    bool resume_stored(std::uint32_t s, const std::vector<TokenId>& tokens,
                       const std::vector<MediaMark>& media,
                       const ContextImageIdentity& identity = {}) {
        auto& executor = *instance.executor;
        hold_context(s, static_cast<std::uint32_t>(tokens.size()));
        if (!restore_stored(s, tokens, media, identity)) { return false; }
        if (executor.paged_kv()) {
            executor.trim_pages(s, staticELF          >                    ø         @     @ a `                       !   "      #   $      %   &      '   (      )   *      +   ,      -   .      /   0      1   2      3   4      <   =   >      ?   @   A      E   F      G   H      I   J      K   L      M   N      O   P      Q   R      S   T      X   Y       H‹=    é    @ UI‰ÓSHìˆ   D‹GH‹‹~`ó~F`ÇD$0    ‹ndM‹fHnÈD‰D$XH‹VH…ÿfA~ÁfpØå@Ç…íIcÙL‰\$fHnÒ@ÆL‰\$ fA~ÚflÊH‰\$(	şH‰L$)L$@fÖD$Pf~D$Aƒø ¹   E…À    @„ö…    AöÂ…    H…À„    H…Ò„    H	Ğ¨…    Aú   …  H¸   ÿ   fH~ÃH…Ø…    HD$@HT$`¾    D‰ÇfHnÀHD$fHnàHD$flÄ)D$`fHnÀHD$ fHnèflÅ)D$pè    HÄˆ   []ÃD  @„ö…    AöÂ…    H…À„    H…Ò„    H	Ğ¨…    Aú   u`Aƒá…    HD$@HT$`¾    D‰ÇfHnÀHD$fHnğHD$flÆ)D$`fHnÀHD$ fHnøflÇ)D$pè    HÄˆ   []Ãé    é    D  USHìˆ   ó~L‹‹GH\$@H‰L$FHL‰D$H‰ß)D$@ó~F`‰D$Xf~ÂL‰D$ HcòÇD$0    H‰t$(fÖD$Pf~D$ƒø`ó   =€   ~|=   Q  è    H¸?   ?   H#D$P…    HD$fHnÃ‹|$XHT$`fHnØHD$¾@   flÃ)D$`fHnÀHD$ fHnàflÄ)D$pè    HÄˆ   []ÃD  è    H¸?      H#D$P…    HD$fHnÃ‹|$XHT$`fHnøHD$¾@   flÇ)D$`fHnÀHD$ fHnøflÇ)D$pè    HÄˆ   []Ã@ è    H¸?   ?   H#D$P…    HD$fHnÃ‹|$XHT$`fHnÈHD$¾    flÁ)D$`fHnÀHD$ fHnĞflÂ)D$pè    HÄˆ   []Ã@ è    H¸?   ?   H#D$P…    HD$fHnÃ‹|$XHT$`fHnèHD$¾€   flÅ)D$`fHnÀHD$ fHnğflÆ)D$pè    HÄˆ   []Ã    PíUº  à:      @    :     ™:       F           €               ¸	     (µ/ı  ¸	 % Æj:0ss@õC!R¼™Kv
Øïo+wöÊù•¶-´KÏÖ–Éß_i±6²¶åºşİ~^©şïLl)Y X T ´ÒoE’¯./Kµ¢hk÷®êÃ‹]XŸ¦Œí¾ag’#W^İ­Tª¶ewk>º4ÖbZsY¨af]4oÙ]nfjî#G	øÉ?<5Â1Øùpçq 'àF#€”Ê‹	!H¶gˆÍ‹R¢û$÷yRZU÷õ¿•çm-Òw^~yÁ-ióÊ»M‹¢q¾$fm}Å—-S\í>ÏŠ”êö­TŞSÎ;ÑÇ*Ôa•Mº9ıµİ¦&¹ù/üB¶fµá	Ö­f«5®ÕBxƒÖ/é²Ç=–$Œ´å+gk¯hKW}­v%ºÑª{Êıÿÿÿ¶GĞæ[†·´0WšR?¥l;fW«Æt­Ü—°b÷|“^î1áä©Ã9Öƒk¤m+®¡àà7³ŸYÅ……K5x„¨Är ªp…O0Ùô!ìPø^ğ‚¢™ÏŒÂ] fÂ¨ÿÿÿÿ£N¦®Dâè“Uâ
j3»6“c¨A"$""IR’,Ñ!†i"C‚
¡8A(APB„"üAù4€Ezdp(/pbIwºY( êI0ÊœJİ‰¬’[ĞIA@âåÔÈ8’8õ¤ãCı£İA|\ÈÃ¨?§=î0»h¥]g#c8ÓÚ š.FLå´˜ÀÙC3¯´k mˆ-Ô5;ÿ3(oÊe•]©hô´es9A¹ıëæ‹I¥¿„ğ?+ñ˜Ğ–©uAEG	Ú–s8y=¹©êRÙw!|íwN(–uOE‡8rÓ–Í‘ãq³Ò…EK<’.„ôèN
3‹î­èğGnÜ2ºGœ oº°hiGÒ‹ğyvÚ9¡XÆÎ=âÈM[6ÇƒÄÍ5-ñHº>Ğû:)Ì„¹·¢Ã¹qËèÎo‚oZ9ß~¶yÄ(˜¼:ŠyÃC#ÒVw…IvƒáÁù<è:¯sÖe\ªRme!GV®áDuiKQVyïjQÇ¬«¸ªR–•UNV.àS½ käbçQ‡ë¬g:.äPNÃrĞ±2ào5ªó"¨á:ìY9.r„CGu9ĞqçNAµ9‰íå—4{Š®bÔ˜w±Ê:ğšã‚ß–DÎ·pÎZ´+9/ÄêuòšÄu-ğ-…l™á€¬.,Qï²vV$‡dQÊBs£LcE7 éE6‘]ĞŠä€,²pn”‰âFõ Ä¯2¨%à¥Aıë ­ê‹ƒYqPixÕAøäÜ•áóU}r›C
„ğó¯ÂSç×!¤8Çj„|+ú•Ã»*¡£Ê„^€mºŸg:‡¼yk Â†œZ…¤ `Áâô •«‘Ù!+
)ø´1hM‹‚šdspêÔëhµüá8º¼™:Ú™s=ÆLšAìf1ÖûAšl5£á ÌGßPŒºì^‚õ†-S¹S©ÃRJ/óD,l«Ãƒ)mû7hõˆQÄº
¨lî(ÛVÌú h¼ ¦v<ğÚæËK™Á‡ƒñ”1c¦y/ULşxàæ| ‰0h U.cG>ó&ü‰¡ïë¦¦ L:ˆ´*s_³+km
l e h G'?of`×[ä¢"^E&r È|êj"±d½DújyDş-YAä›EÁ)ÜÂğÿh•ï“£y¸v¿›^gBo}ó„~Íêğ4^.îº£{´ác¦:ŒÛâqş
Ã«@ÖgE¡™ORµğ#*ü÷![Æ¥=;68ù¬³’İAzc×Ä
¯ª(4Ñê"çb~­¸Œí²4u¥°ÔXËÆÔª÷ıç›!â™ÄŒ@Dšœˆ{{,îã× M>4$ßä|¨FğşÄ0g—•z6š“
^t)*†Ÿ9=~Ô?³	ÿEj	øKpâ—ÄVñÉ€zÌc720|iï‚·CuçÍ”™ç¸:òF‡
à »Ï¶Ã»0P¹è%¤ôÒ\êkøğa”OÚ0HÆ“=¬rnĞ ([“-©j¸¼´ı@àAò­¾Ûv6Qæ×m;û°Káë¶ç^ˆÃáp
ïÛ²\MËİ¶³AÎWƒ;×ùí[-÷¿MÜÄÃ‘ŸXççFÚeƒ»–
Û\ÕÎwşşá‚A~,$¿l¦|±#d¨‘tw’Ê0Ñ*I’$á…<B$$ÊÿIåfF2Ò *pƒÔx®È¢ˆc&hŒ¯¼2BáFıl…GDù£Â@§Ñ`K¼¦C¤&Q@:T	ğóÅ7ŞÃV/AG†M•xWc™|UOîE`}Ñèâ,ñ„‚ĞĞécêÚªÖŠÀA$Çk¾¶²“p4Ó¶=6’ätV¥,~0hd¯H¯˜ƒö%ŠmÜVsØÏÈŞ|işÃ3“ÚÊÿ"…öù•ú@Ûö2T¦‰+Sù4–É Ù~ŠÖfAF^ÌõIváıD,	š­BİËWÂ“”™•Ïá	LòÍ_Sğµ™È—ß¦í¸‹S+:ğ¦Ë~tâ¸¾¢{!qyò:
t1Znó5çô ØÀé^»¡¥~
ÉGº}…?‡ş?ºÿİLï¶¬Sú¼úÿ¡½|äOşÎxÇ8œwÓˆ‘ÀHY?ã¸yÊb ¨›akT)›	E=Ë6t Æm€1 Y† \ § ì––³Zˆ£€Xi*È
~?m.GÉÖ˜†I6Ç»Öéà9{G
t } l ---2kâÅ€ñi5ñÔ­&º0Îh5ñ¨Äh5oub´+ğ½£©(Î{Bšxç„™ğÕ‰Ñ–À÷NŒF„0å„³”wê°ç—òæ€Î~)×À˜Á~))Ïûe¡½y+˜òNŒ(¤3ZM	G%F«nub´ğ=¶Xï ø´šxÇróÌ«æÕÄ;h7åYÌY¼F‹ÆŞ›5Ï^ÀEK€€$h\Òõ¯XÉ*HE§ä’EŠ=q¢ML:&K–()bÊ;1!f)ïäÇù¥¼} öKùFöKåHypØ¯­wlØ×ğÅ;4l†B--{~)ïèì—òf4öK±HyŒıRÑzÇX¦¿óê{åx1±_$Zï{¾xÇØ…ï\¬‰w6|ZM¼cVÏ8£ÕÄƒg*­æû¥&¤³_Ê#ğû¥¤<Æ~5h½cìøâcJ¼cHÑ¼jÖ4KñTŞ(Íœï¤†˜r<b«“3*P€Å”;£Å[–@’¶K‚K£+mLçÙ¨ÔS­õ\cdm‹wŒQ(ñ²Xïôø´šxÇ­&qF«‰G%F«y«£U|ïÄhÓ”wb¤f)ïô"‚Ç¨â€{9‚İDdHJ¢
Ê£^õŸ5.GáËÎL?V.Ì÷÷ë|ÇQ‡ùWéZ„0ŸñB:ašv¨•şÂ•"SÔ°Ù(ZËj³ÃğÅET#L›kèSè-•@ÕQ”À í‰‘8`}ysSEç€$vS£E~!ÖO:	"¥Vz8ÕúÁ pœQ×¢qáj«¤0D õË¡£ú¤yÀĞ–Z+»G˜X îüwH´*aÑÃf¸sCzšÒwÔƒÂd¨pÒn†©¿#¢İ“´Åyûşõ1ÖX…\Ï#„dQ&r¾CuAÏáÍ
‹Ñ{ôQf[*ºÁøêè˜šS:e±>Õîs;S;NRíƒ®ğ\Ey^`Óüÿq0’Ù·^ï6ÌêgıÁªGÎ?ÛºëŸµP]ÕSÚi¿÷”4{nÅÛãjA|€#ˆ8uR5Ã>ºº^ëÂ‚0±UÜñƒMU´8 Ú]H5ĞrÌç•‰Ø÷d®Ğ0zŞJÄƒU3ú.W®µÓå‚'•KŒzògP"JÃ´‹Wàj)å Ú ç 	½.V	½wUBÏ*!·Õ‚ŞkÊYâ«åÈY1qN;G8oáTDB@úà<+V‰Ÿ³& C:#1ƒ´ŒÛêÊÏÇÓüÙ×gÈ‰ ÷Ój.y_¬„‹UBg•Å³rSğl‡ß,xÄš“6š¥ÎMs^£÷Ík”†è4¯‘aHâ§yc€¡ŞOó*›Ä’ïÕ‚W}¾X,Ğû
\¬R G¡ó¬L âY ‚›‚g!€ğ›ÏŠX³ày\ä½B„IŞO9Îk41¸o^£ æ5”ÄOó>õ~šWŞO³¹„ŞOï	$$~š×\½ŸæU£÷Ólîz?½XÉ».V	ı÷j¹ÈO³Ù™‚g$´Yğ¬ˆ5QÍ‚GgfAr^£Yî›×h€tš×è \®È{µ\õ%
b¾iDPıøáüUÄ—2He —oBOÒDSkš$™RƒRU•hˆCèT‚xJ"MÈ­5Ò)^êÕÈ\²X\¬ÿ°I4ò^£‰‰âY%-¸)x¦Âo<bÍ‚IÍRg¦9¯Ñûæ5¨åŠ¼M¢UBlâ§y3Èz?Í«Fï§Ù\Bï§+Šg•¹)xV¿Yğ¬ˆ5%m4^¡ıa“h•Ğ¯½Ÿ&Ãœô~ÂXd¦w0¸X}AïEçYuA\Å³ÚB7Ï²Àâ7]Agyo–«*èŠ)?Í+EEQï§
}‚ŞO;a®	z?L,Öô®«$è‘è<«äâYyB§â½ŸÎo^£Cài^#DñÓ¼A$½Ÿæ”ŞO÷`z?¹X;Ğ»\¬z"½Z¬èı4¯Qëzçbe}çYÕ@Gñ¬7Ïê7±fÁk£Yé›âY%ÄBóM‰N Ó¼Æ„@¸)xV>üfÁ³"Ö,x–´Ñ,xuÖh!’Ã&~ÖäY%ôŞ}uĞ¼Ü'’–Äd½ŸæU£÷ÓLä‚éÍbÉ{¯Ñ,Xm4^5š-Ñ’?kÏ*ù¦SÏz52—,«„Ş‰è<«„şÔa“hÉ&zÖ#EKœÓL‘o.ÒÇï±Ç #€#X Ÿ”	JR‰€h| 0¦‘Š„F0‡FÀª¥‘ŠFH§‘Fè³F³èaÎk4ó¸o^£x8æ5wØ‘øiŞ:’ˆz?Ís¨ô~:spĞûyc±Ü ÷ÃÅªz6:ÏjRã…¨£1¾ZƒÚ2e"S1HE"¡$±ü*Jå!ÀŠÍäÂ81¼‡"\Ø±K³q>€¤3  Cfy}†to¸’Á"Ì‡{ôÎç×A`J¶ÉßY¹sÇŒdÈ6>-©\˜iV@t¢Î˜h:î5cÄ'Aäz£‹}Gwââ¹¸;'=UìíAÑu¬e¸ïÿ¼H§û<Øç]F¹<¯•we¯P„àibÕI/Ù³6×og¦t¦2×¶ôûpp'¥2ÿó@ææ0-€a|Ô’Ögã…dm‡áÜç	¸n“í¹Æ7øT÷öÉÿhs@Ûw í´z"ÉÂÿ&>vlÖ{ıŒyÁß§'PæeÚœÆşgb1>Ò‡î´­¢ëá0x‚8€ıç´^W	(³(Âß`ºaš‚:Œü	¹9¸Ÿ b¹8¾âäpÒ­1‹ ‰¬Ò7±5?‡%iŠáhÖÏ®Ûì@Š*^»¼“÷Õ®ÜENA¯"˜hr¦TÍ´Mbö°€İÅ¦SËE©#Eşöl¦Œº‹bš"<ÛÃ¤ıv¼+>šmJB`YàºÍPiK…™Àx«KÒãV'Û£–ıeè{‰]é‡n_^_ØŞí¨®qf{¬êtÄ1úˆêd³n"&Üt‹Y UîÄWáòà°}Ú¨³uYÑ†“LmCù
Ï”’ñ	Ğ+9T¼%lÅ9·9Ë!É)À¦Ôú¢`à0ê:ÑXA|2£(bÅfÇ©ò…ç£ÜLŸ±!GE¶j9­®%K,¢¸ãb
•Í9>Ï7ì,†ÚÑƒ'\l÷aK´Î[Ip5pKT#ıõN]Å	;Y8^ä.ƒºe¾–;œH½´ÕI¼GuÌÍr
‹œÅ—™”MT±›rØ#Ó’cLø	ca×,aÔ(QÃ¢ìhŠ…Ü+-¢ğT‰{)°UÍ~ìûmØã{°£F3Ü{XÜ<aÔº >–»§m8±u´*£âà<Z!ÕA«f,-Dß8jnå³Às~øBwnxÓN›9d„n¢ÒK8‘Š`ƒıñÆ^«2 f­r*€K¡p«z§;°q*±ğõ°ÇÀ÷©;ˆ…o\ã(İ½,cÜõáB“Zğ‹´n)` f k Ä‰gEÒšxV#VÏÈy5ñê›WmˆæÕ<qÑ¼Šó.š9{ójŞ{5ñJô¬h.øÅ³"'IkâYXM<#çÕÄ«o^M´!šWoój†èM<«y,ˆ´¢
\ÏŠ&t8’Â<7ñøØÕµ£’£ZTÔ­åA²‘ñŞŒç ±hdl ÒŠF4p=+š~ñ¬ƒÁ‰gEÒšxV#VÏÈy5ñê›WmˆæÕ<qÑ¼Šó.š7i¼‹f-ï¢W°¢‘¼àÕÄ‹'N”ÖÄ³D«‘á¢×ÄÓHœ³^æ]FOM€µÔ6A•eBĞb5ñœW¯½yF6\ÏŠ~ñ¬H`pâY 7Ãkâ=Ú(€d &€/xójÆ»à›È‚!]0|3×½xV<c‡h>d@Cñ¬hx5ñ˜ğä]È£Ñw¡‹FÆ‹yÁ›xFCä Ü‚‚_0”Î	$øZAp1–¥¡Î¤¶È:ï¢×FÆ{^Íø¬yÍ›4´dm˜WÏŠDÏ>‚Ç¨’¨shÒTGD$@†zâDD$˜$

JZ>õÈÆ“Å)~'Fº­µà\u´£íÿÒ„ÿ&SúÎÓY²_ÒZ¿®¶ÁWgğºÌmx'‚A~Îİœ;"¤™ÚK‰½„³H'ñW0bq(¿u•1i5“¶#lNL|»ç)õ’¬ •ÉŞÃØİ~;šglnåÿA%¿3»QŞ°É‡ÁÉ^0Ã~¸¯
ÍŞ…µŞcË^ÌP/.Q„ê†ÛrX´Ù	vÜ°ù`Á()ÆM¸¿5”‹ëm7®n|H_ë9¸5èsp¤üVhêŸMä¶+'öÉYKYÂ|Ğš*¡œ°(†s'ğ(Vœe‹lâqò`EÑ™¿_$ÛÌmï¡3v¯’& N¾•Úİ‘ /â5	6N¼Ù>ôÂ V~AáFø°Fƒ•óóóù[‚’‹	šÔvd¦ÇgâÁı9hÙw7]½£Î¡­º;ÿ/fD*w”‹0ÛI
¨3c¶Úii—ŒZßê^¦¶j#<=sÕaXâvÚhFKQ£$NeVNTon*Ï©*Ñ™	¶Ôk³“Íub³3ÆüqŸØh¬^æ­CÔõúÌtcİšó'ä÷•¹bÇß0|-Lµÿ–î T öU<!r¿¾ó¯ºêZg¥gåùWê"¯ı­¦$4¯jV23 2 1 xVTPˆ7+áÕ<¾çŒ hM_=˜ÀS¶
¢˜àùB¼Yçîî6	¯Úâ½ó…xx£Û ôB@3”æúâ«8lJÅ\6›­ÏÍ¯æ§X±š×Š¾”3›/Ä{GŞ¼š8D¯æñpïÍ«‡V4S–¼xóê‘XÄ[«áµœi%úB¼Y“¾lxV£t¼zEó‡Í8¯¦ójhŠF_ˆøÁyOÀ¸à!~İàWË`‹¬®Ğ$Âkdı°r^Åc¸‘Ü¦B‰2"‰T¼FıÙÔ:[Uç´]ß®ğiŠ Ä¬EâğN6êJ·Wa™~‡”\÷íîj—v…ùOİãÇ\…ö%Øúº¬<eÂSWS[I×›zä?ÎSfW$*F?xA.%§úOÓpvUÁmw51¤ÒÕ±<T‡²ÁêÒxAa†‚–Oş˜ÄŒÚ™;ÒJ?3æ‰×Á-óe: û/Sı“Jñ5·äAİ°ì½É9ÜŞƒ7Ş-ô—¿\¨ì­ÚòİJ3İ-Hºvõ¸Mil•&oÚ}q—ÂƒVyUûWM¾¿Úïj·um÷ú¬¶‡i‚ş¥SüÀÓÜ]²æ“®?_iÄ}‚”ÇÖáÿ¤Ã+ù©5«¿XUÏz9dvÁ ş’Ó/M¦³ÊĞ{.=– }oµÙ<)öÇxV;â¯zÒcTCu?J«í£©gBñ½î]»´û‚¡¦ûg)”(¯Z­G52şŒí`ÇnvN9Áİ¶	Éiûùúğj;}6S6!Úò¬]dòXç›½İuQ‚t vãz; u3O@´¶$t“ÆˆZ$XD!•±füá¸‰§;`‹ë?`‘‰×£ÃÕlÙ¬í^¹²Wîq i k ^Î‚‚~ak$‘,ûÀ¸ÀïAFÌƒ îE”üWJ–¤´ô~ÉíG!Õ”-K²µ±«j¶n­]SÓ£¼M¥&Œ|ìÖÆ¾¦fìíªÎÒ²EşÖÚLò-»ª³Ôl­jºÎ<JXëêŒ\Ùu–zÀZíä9rHğ§õoÙ<ü¾ ¼÷ğ¸×séé9úÜ­=ÓHœ<•²ÍrUı4ò«p—ÕGŞ¥÷Ô_åâ'ß2Ÿ
^*'ï‹úb
zyÿâ›KqéXøÀ¸¸A&ã% t<
`:t[&Á•T=E«àP ğìh¯W5*q…Ó­NüÉEğîhÄìÚD{ù§êû0Ûãºî†Ã›ŸwE¥yo ]§.zÜı>¿¦î¯{;¼¦Ú»Ë
?|ÜßÉğYµüwğ´jŒİ÷J~ö`œâãòe0ï›9Q‚ö±ÌhÄüÇ6K7¨jâYOœßµeÇ_ä&ì†ÜäæÔ8³QÛ^h:ÉÅ_ô%âb.W!Jc	cT…»Îıa|¦şád¨Ñ|Š6IÚñ)‘!¢‘TBg˜!H¡
‹ŠJ’eÿ8.i£zÄ`»ç$§9òˆ‰ô=³c´¾‘PÑù@Úœ˜4‹6ß§8LİòP±ä 5‹‘ëØGÂçu6ƒL“ì£÷™>K Û35™áúøµşHÜš5ò!JÕHæˆ›4r2rœÕÛ&#0´†–;Ã?<cN”GÇ)Ûá‡òáˆ÷Ö/BU7û»3[èô<÷ô[Ä0¶Òµ%;¼+çÏÃÿñ':Rü1şãbü@âŒC\Îü,§2ëĞÏ‚äê˜ï&“>^›ÏÔŒ£U3Ó(fûÿlÀ›œ9õA_]â´¿g]B¬g7’ıdäôZK9şÚ	ãhYÎ] æcº!¶ º×àÈ#£Ô)™çœ´,Â&Œ—„0ZÈ$ÀI€!“ •Æ’Iy”xdp¨€8@(-‰yŠ‰Õ.¸ıDå¦= {¶É÷ä,¿Tª_ág$ñÚş¡åüÖçIö/ô!Ì-Ÿ&¸ª¦`~GO¥õä»#_y…Â+º¸oø»¹fúûÿîKÎŞºÕüöóüg|ª\ÑQaöIe<ï¨ƒİriÆs¹‡è*Ü:tâæb	¼p 
u€KĞ°ªú'¹¨Iß$,õ(ì!+ƒR/Pdè‹àİ„‚<Xkı•lw	­Yİ÷ÂvuU•àª[úddO¤K\·fd›mS~ŠÕ9®º¬ñaŠÆK¢¡*Œ£SŠô'3|ñÃãùòdãYôtúˆ‘!&Z…€¡”–xäey¡OAú„€£ü˜<Q%K”t&¼ÿ>:Q*}é_Y’¥ò3cdJr:Hi,Á^™Ÿ3H‘ÌSR™“`:’Ä©T"ToS
}½CªœÅ„S8zÓÌWÌÔF2URj£ú|@5z&G¯·
a(¡ñ09IñtzÿÂûTJ®›Î	°02	GG$úWuŒXF²åûz±<t3¹šÑ÷ñ ˆ¾“¯W£{"éÇÍƒ_æ;%À
O!ÃƒÃÅûh>ªqpÄÆ èE:úØ÷å£˜ÿ,|>"şcr<ÈYáù}ãÙñ;:FxˆL€ğûEğø£Èù>GŞ(Ãã=ˆ‘'şçÁN¯sò‚ğó=x¯@Ÿ‚ßqyQ†öi…^ ÔÁ‰ğiP ùÙ5Ó! !«|5÷Òñ×İ7u]‡ììÔf¡iãœEñÛxÈÇè@>f·ÒíV<–ÓcdvÏcÿ¾knÛÆÙ2µ[ã-În–Íb7^ÁÒóÚëö[[d¨Á¬â²|ãå:'?9æÍõä9¤RFÈ6ĞW#Ä	qó¸ú:”Ã.#Iær3¾Å°ÎâoYš&(ÓšL§S©”J…X4šmÏf²LVÓY7†«èÂ¯
ßÜ¯6’ˆ¦;vªâOîÓéò›Ço`ëÆ¬™7€7×–Ÿû~,“n‰¢¦22¤EâîØ¡%9øl1Äm™¸³´ÁèŒ…O$›^TÚOa­e*03¾Må+íQkiöú?Õƒ¡}:h‰Ãå*‹`8„vĞ»n>úÂ0uIÔôrTo~jm¹|¾íö7IG×ÌG&N)«iŠ£Bp%×´s ¦l“úÕ’¨C†Ø×l9 óÃüN¯©¶R¨*–G‹‰5rLG|gğÎ‚·--ı€Ëº¸q›‹³,Ûë×­YÈÜ¯|³Øä–|ÆÔsÍ‚Ç,ó:¾m¸íµÕö}å7ÎÏ^ké›¬Û4lë0¯Mwİ
ƒ­­‹mW^,ìµâz¹^2˜¼{Át±Ûİ;uëJÛ¶0–e_.9¦Ë1°¯u¯»¾]:Úåº.hå¦câ8î½ßsM–eZ„ÛVZkÛØ™‹¿±ıvu†‘UUÅU[Õ[VQ±å5¥şÅÀ‚b§ĞvWAñÔ*t-“ïY–¥È6e]WZUs2TUòÕLÛ(µŠ]ßtµ”Y–k”yí8u;WFÓtÌ]»i+îª÷LŞµ3ŞÆìC³,»cqöfON
˜˜´Z'NLNp“­ÖÉø8gë¤€‰I«•scáp%%HJ”” !)!0` 	I	0 DB²»¥27¸Ã?2""@7"2âaà¬X$NG>‘HÌb	ˆìlõ2¬šXÀNF nµ¥/öFöA·õøu°ê¯İ‘g^ç•P…|	/¦ÆÊfÇqMv¢/å:Q+++ŸzÁ^®»»P4EA3…B¡^°”+õ'	Íj<M)’,OeY–e‰è™J¡(zg™"•Ğò4™&ê„B¡P(”J‚ß	
{ØE15#Š"É”Íƒ|gy–(j…ÙÁlâ´Xår8ÜíÃ6ÛûºnÛÖj4Úl–ûËW˜Ç}Ç‰¢Û÷[üÎ7|ıİu¿·¡uµ}ÿ˜š:¿!:Ç¡q÷÷V¾Í¾Ïjr¼“Á¶<×À|‡µo-ûÎrnlZ»¦]Í´´»F›qluW{İ&§ÊZÕö3:ÕÔÚÏd?ƒWZìgo>âÈÔuÍ?Ù§2ÎlÆÒ[?+/÷p­² 3;c©«‹¬™ÑS˜­l¾JWµÿ©fjZ›ÀP-?×™óå%öâ²&°á˜-{yÌ.±Ù%AmÛğ<Ëb	Z—ú{ûşòò±í2Çsìo1O‚ùV×õLçú{ƒk29×Â4®–q0-Ã8ÛÒâ²+K‚5…¨cä…ãlÓc©CQ$ÓñF˜‰Â‹æÄ	D$‰#I’ÿ	PÀïy2 …À¼#ŒJûÃ—ì™…L'î(ÆWşÖGbÖ›õ‘‡À¤`Ò>Zzx<"C/+25¿LğgÆC_;2ç	Î®‚a}V2ÿ]%Ç&üû¥…ùï„¾9À¢?	˜º¿ø×ß¡±Ï"sÃt&üšQ‡£+»$¢Ø‚Ì»6æ›…3ìtHBÇ—fĞkm]­ĞŒ32Ï[ÿ-p’5shGEC„	ï®ğÚOì8F˜ò7s024Á\¦>v\†Œ„£ıq†…`~£3Â—O_“ -<²²üGx×ğ’ë6f²ˆÚÔXWcçÖ„ßí£Ñ‹°A'g_'3å&ú·¶pì[>ĞÑ ÿıš#üéíyş¦Y§'LÆ>Æ¿¦ş—ÌR2QÃ!›cÍÙsùéÄ›Ó8§iŞ×z%ƒÊÃÍ“OsIÿyØ0Xëc¾~õÜt7îã‚÷säfĞ˜-—Ò(;ÉÔtªÇ­ËüÄ2ZëÇP(´)IÎDˆ‰Y@ü'½€%b÷F×pMšA¾ÄOÕÔÌS—ë¤;E¢EG‚>‡¼¨=ğ›iD8|.ó ?.,c%e¤v°–q´e*%FÙ®™†á3Û‚P«&FL¶N$c2­ïû²ä#*yàÈ7òtŞRVU,dK$´™GŒv”îÂsƒFµp šÆ‚mŒÎğUmJ :wWl™‰lºs^ÒQ‚J¢øpÒ´ ÎègöæÓÀÉ”NÏš›µ7ì*£‚/…S´“ñ˜[Ü/ãq‹Ì“héãËãú<ŞÎLÇ¬<Ç¶‘™sf(øØx"<w¶éã‚ï$U1gif*šô¸¬‹ÓÀ¬´t°İkn–¿1åÃ“ÎÏ«™:°ÏL#òdh9™V;Tñğ„Ò‡2Úœ¸µƒLq6p‚–z=¾ãXÆÅÆÁ[~~öMó¸h2‚7?¾§‘÷,%éÏË<õàÜÈB¤9:ê5déõî³î<ùyL¶ì	@XkŸ}Ğ<#²RĞÓRÖiÿIh#¨Ï/¾fqZİh²ÔrˆS<Ôz_ù(Šñ†•Rb9‰tÛàzBQvBĞ™÷ã£$¦Œ%"ŠÄ†ˆl9Ş›Aõ@L|N
çîSÚĞ¼D±é>Œ¥Ÿ¤„ÍáïUUSnìøÖèe¦óCóÍşˆİÓÈ¸ÔNáaƒ[²6L`³±Ï¯’ø¿€hâ˜Çw˜'ŸJbãLäD­œ|¶&(ÙëÒ(A0éS“˜p}¤íü7éâaıq62÷©Å\SV#v¶ä‡á44ÜI5ZıÆ4-5JÚ^]‡Ã×Éñl¹oıİh²:iZ%ÍzÑÉæ‹Ì°œM¥fF2ès9nª"5Ô1¡éçxßD¼Ì‹Ñ—]½âÍVŠ'ì2j¨ßd4~@f™ÖÂf>¶oø4E}lzlÖ:€3xŸÍíÇxö³áh3ã“¡6ÇÖoxè°E¼ak‡ªà ˜ú@Z’¢†ğÓw^‡Eg(Yì<HAv<ÁäSCà,¨¸p5ÆéÌ\cÿtò¡ô?^Æ‹|ÀPB*ê>C¦¦6œZ2rPÖYfŒ5eİäEŸñƒYKŠ¡^ ğ¡xÖZªĞø’p=„°¿Ñdb¤a°ù£{¢±M	ºT+)o±Gï0;
ÔªĞÈ@ŞfÿÆMmMB8.†%
4sÉ‚3¼è¿ˆª9q
o8w>hQ¡MÃÍ[Å«öƒ£aıÕNCßè áiºeF\á„î¡©k¬qËaÇ%ªg¼/ÌD‚ì'o–§º6ƒŠ1h{@C)`€¿Îû¹ ªÇğÁk)#aË`¸ĞÍÒÌ†¬ı*;İÀG&µÁ0fïqSTÜ‡ fä’œ%ëÑ1¾œÆc‚EÌjPC"vbeÜ€:ËFƒn GñøÄäÑ¤{¯ip. &ŸÓ3ğ¦IE~¬Ø?¿2:¢	¯EÄ¿Áä—)ÂÜŠiŠÌ°SÎ²9)œEÌk “ƒ±VûÃÎu/ğïKö	uĞ÷z˜Â¸jünŸû¼„Ò’x›‡Ğş$<ìóÑØfzPz|§™}ùô˜q;C*'Èm0ÿOİ,êÌJ¬ò‡¡iœ}Ğ¸blôÄü:7~	c>Døü$Ø@‡çaxA´W2H4áò'‘±*…±S4£“w ¤TZ¥Ü–~Æ2˜(óÔ	ÂG¬MÚ±øƒS,Ş/úSßjçJGı•ÇÂiV*=iìH“*f¨m9[¦_D§%N¥PóéNÃ¾‚Dã®aSkÌÀĞG,lÚŠ—YñGôñR—õ[Cêÿ¬QÜ–3Ø¬Á‰›±“º¼æo¸ød([7<j”hdô4ªu‚Î2ÌÃûH£6~xÍ]ÁÁÆÆ'ì÷?­´æ|âqÚúÏã€åpç%6n´Q£pÎ¦#è”sşµŒ43'(âÏ_kú‡Ìüáµœ#„Søòòc0)LD»ÛrœU€”­c)<»ê?Bu¢Tİ€’
ÿyÁ8Icægæ)K”Yª–G&®×„0Ë€Âá=Ş[ÀÚÀ†ş¹€usq¨Åº“nfq°–·Bê¹¬©Š–½		Â	'š¡qjt@CãCÈX‹ ‚ÿ HÅÏ´Ád='ëº‘Á‚|Èİç ŒÇ¢$Ğ3Ô/a>ü(*ô-ğiÊ‚‡ÏS÷U•…*„†_×3_O&š3Ãçi¾Ù¤iÜG¦	ü@8¼ÀÃ‰–VW¡ñÎîÊ÷x\ĞûŸ2|R¿6ü†©Á
åßj‰ôgÑú?µÀïè]3œÔ}oXà¾›Ûıáp†¬†çàXÁÿÙ>Ç¿P¨ÂI†9¨ÀÅ¼lpâáÀX H‰86İ¸ùû©")€ÓÏÏ}ÛFA»¢ßÂ‡t25"üø|³—D › È×µÈ	àºÅÁ÷z"¯¯Ğ‹G^ÄO¿–Xö%ÇËiOI¬‘4K€	S3ßBå%ù÷‹ïÍQüé¤¯à¢úé½/+ü%Şt?ÃÔdaşÄ÷Cñ #XáD?|02SBx·Ûív¿ÛíJ_*ÁñïÂ,Ë²üòH–G£Ñ¨£Ù¹\.—Ëår¡…n‡Ã=îƒÃ}>Ÿfk5µÚÈ×¾V«qÃ‘€3ÍÃ‹¢ïF£=MC£i4>ÃgğpJN•H<œ‘¼§ÖˆÅb±ØÇb±×M¹®•H$J$’?_"9O‰DrJ$/É‡Ä}øgØ	ƒÁ`°‡Á`;]`°ËEã/uÁÿE .ˆ>øZ­V«ÕjµZ­Wƒ'&üÿº>P¨G4J{R©%|*…ImŒ:<ø%,a	§× á	ßı£2Fv:ÔÏl10000#ÔZ„h”‹¥âÃb)((((‚‚‚Ã®8 øM¥R©K£¢P¨5ñ¯™¸<y		‰—xS.*‚I¡>P® `ˆW¥RµÀƒÿ“êô¯Rş_õ§Wıÿ¿ûƒGo€<-ìàà4ÎfAÃß§WQ(µÖ$Ä ê Ü§¨Ô£˜¦ÚÀè~@5;ñÀé—„‡ÿ½şóO&Ìè‡%¬¤&à÷H'øÂÿŞŞèW²O¨‡E'¦ş	4½C8$ÓGô!Ï§ôû=)"8u"~´ÙI2èHS‡DÊ\øÆ†\”ıùÎ…óõÃğÓ¨‡²m¡°ş%ØødÖz£ùØu³#ÀÍû£]ÓûA£M‰dú0RgŞˆŒ 0¯ˆ¤A‚[B5OáR
1ÏmÄs,¢øÃÜ” +8­
ws©¸/ªEMKqUH±$‘Ï¼;1Y¾M/¿A‘^å¢B\Öí†RyŠ„æ@`ZÌÿò/+å$¹ñH^6è¦… ÛñU…úámOÆ¦]Û$ºLlRˆ
){s–:L—ãñ6Ej‹š6úùyûTAUzm;.•NcoğPQßW‚’¨	šÀ'ü‡OL I@’S‚9_Ãƒ<HÛ¶M"4`ÿÃæ%ÔôÑUÑODÄf]›šşÀŸ!Cr9áÄd^İDl˜.?Óp<h"":ñf³ápĞôU5"P9«†Óä ñaSZ7ÍH‡:§ÆËÍœçy‚dNÍ@÷!Íğ ã'ÄÙMµíà$ëŞn÷‰Q(ÖéB"İEøgô=CLÄ¼Ó‰Tİî=(öÀ1ªÕÁ«îtB‰D"ø+!!Òk"Í¦Ñ)4…ĞN…ú´oîsëxÔÎiUO¶µ½oËÑŠAL³ö|>”V_›Iµõ<'Ïé´ÚhšîÁ&øÄ‚ÖW„Õ¨æ3‡è7Ïo]ƒk4˜V{gÚ+«=jmò &M¶¢»V«;µí¡¡:´÷A'ÄZ«&J•Õ|möĞf¾N§ã‘Í«¬®kß	uš{ á€:½OmúœDz¦7vŠÁN°˜éÃL®¥¢P¶ª«kEaØ÷¾?ÔÃæöşT”^gÕµúÔ—Ã=Ø^×÷}aWouù|>{çŞ¥öüÖÊ	@5(rŞºãCuft£Ö¨M[-VÆF†ˆF+CãÍ@¡Z¨ŒŒi4Â¸¸°¨°¸°¸À¨¸¨°À¨¸°¨À¸°°¨¨è‰D¡PMÁbÑ«‰úWõŠESLĞ¬‰™£®W5p‚µâ éwb¦`­¾·ªëzâ{4M÷@Õûó¡%T©OÑ)ÕL?*¡zŸ°üõRô«^!=ÿ–ú|>à°Nõz=ßë
…Ãßï\iš®=ªíI{ÁĞîüP:hÃ(˜=™b”IüËöNgÏ²n@&*Şá@Ü¤“c£m¿ö¼;ƒx?şb ˆâ?]ÑX<rppà³¶Äû4Ó&ášk qX9fâ+|ç×tB7Á9
ÖxşúoÖQãÏÆ÷tk‚r¶Û·ñ<x}§à‘Xä@…Âğ}oÍ„¢=Šf‚gö	–ÕfµšŒ&³³=ç&“©Ã°ìt:ıìm6“ı~öÏ‡²í ‰†ƒ§z"=û}_øƒ™N"0êeB¹\/ØæŠÁbóŒ<ŞÓ†1°…BÅ^&SÌƒ±¯×<Ï®Óşƒ4Jÿ™Œõ¬Û¸±WÜuãÆ†ÆFK#Cccã3Z-ŒŒŒVKCã¾‡Ã‹‹‹
‹‹‹¯ÀÀ°°¸¸¨0^<òã‘L‘]‰VTGƒC¸)(r–ş¬òY«	
}¥Ô‰,V>‘SwŠ\‰,®VG]ßYÊ“OYI$‹)’Tî;’Âh4®våj8’q
¾JLH üÔKÜáT
V½„şE"RO"‰*Õÿ~Ì%R#E]eÌU8?1	ÃğşFı¨#w¤¹'“y#_™<»²ø+&g¼E,­~pÇ)/ÚÇ¥m|;Lúû¾Åwùvô E=:¥OB_¤¢Ÿ#"ÔtÄD7À0æóÉx™FFƒé|ÚáÍ¤Ã$)¾(‡ñªÉ
‚0Í‘G®ÍÏ0…B§â&•è|›¦DkDZÄ×ä$ éÚyˆ*2UÕPğIoü¤®jØfÆ÷$Ğü$Ï©¨‹§(ÊâªJ"á·§LP&„K¢hvšU7ª.éF2‹ğ\'ÊCÄ‘5Œf¤ªªh³Ù°£ƒÖ5]cy4âp8£P2~„„ƒFÍQG…7ğêáÑ¼ˆ†RÑ”¦é1-¦¢4·á8 æ&âhl¹[—³‰öQhÏE¡İ6›MN£ÑØ8ÎmT,ŠŠ?
…ØÑH4Â#@"QO7MÊñ„ÔêÈ§{k•Tz]‰ô¹\N7ñx¼™ëÉl´µ“Ñ¯\/Vïb<—ÚÛ‰D (ú„> PH$}B*>"Qú|p>Üîvóx""<N‡Ñ‰àtD8d«ÕâÍ&“ÙhæÏ¸õkjú]:óËh~›MÆka¯Ö¸áL»ö¼ÙpÔµæë_†ƒÎÔîvƒÂ ‡mÛ?šœ}3ècÊŒÜ¶¿ÇXx»¶2[|s…n­å‡Á´oØóÉ²<ÿìŞÏRa+öŒÙµíp¦1BËÏ÷«üèJ+¤[Û¶ÁaP”ÍóL‡¬j-K{uÌÆ‚è\›À¯¨°ŸÅº¿‚Â÷¬G´y+;fİ,Š;WQÁZùŠ? Ì»…¿;G±b±Š>{%ôUT@Šx³Œ6¸ºí±H4
…ÂúloƒÃ¯÷Ã9ˆA!öáº §cñïv@‰˜ŠU*‰cnórXôñr¹‰8µÛíT*{Â'¡z *õ@ÛöÙBÙçşêÜo…»_Ú?Ú§Óıt1
›L>Ô‰ç3Á§"œ3™NGe‚y²¯hûŠ#<ßî$’ƒe“M$Â<"
õ§/rğùLHÜW„aÛæÙ@‘WïæPîù~?û¦y:.™3æä’<J’FÉø}G%RÉø–’ÏKòâQ.—#É²\Ú½¤7Y"‘x<;ªc;GœåÜŞ!}{îÃ‰ôÌ‰¡.ò}B ¨hDoĞG$
…@ Ïg„!‡ÇÑñt:8‡Áét>‚ãñt:OrçD ÷ˆä.	;‚Åàq³!âÍFSÔà®›qs]£IfF÷Şl’yÑ¨ÁÜÇó\ò˜ën1ßèI]³gt÷w7¹>æÔÌı~:$ƒ9Û6·`,EKÛBÅˆÄÛV¯äÇœÅ¢çÅûˆi‹˜6ã6ây.?‰‹ƒDîÈ6™4VödEß•¼[¹Ã;ìÜÒ&*eãÒá+êNPÆ:n‰Ñuè”LÍãpÆ[ÑF¬á´ÙL&{½r.Ö¦¾.\jéP5v ¡ÒâİÊ‰lÈ­µÎ`:¦îµÕb.#~ÓjË}~ïÆ‡aNF4]í÷ësZÌ¦ßëL'ûü¶ÛŠºû¼F›áúçšåhªŒCÍ¥ÆpGßãŒ»
›wãléL§­ºKßqknM!r©^›¬¸É§LMÅ«*ÅİZÑuõª`UP°Š6Š•­özµZ´—ªª¬u]W.ŠÚŠvÛn¯×ë¶ªÕh5]‹F»­6˜j‹­:—MöBÑZj›ÑÒ4MS[Ú*¶^µ—*%AtµŠÅ­F¼Ùˆ.¼f;J´^ª[±X+‰D›ÍFÔo:òV»óÔU+Öğ-ÖJ_2›jToë=«­ëº×{=¾ğWmkÇ#µáÇ¿o´×ëU«ÕlÇÛíÖÂhë+V[m²[«…»f.—Ëår1Ï^»¡íM·Õj5‘Ûíf´½Ïºj'X»¹l²×‹6£Ñh4m„İĞ>¾ëjºU¢7ZZKmªzCÏ{CÄë±£f¼×»ƒF´µZ7Ìqâã˜ÇsœH|‰xãÉvß÷%í1G×qY3Ş®{iÃ/åıZŞòã{/ÿ11Mãst`7…—¯¼œv»#ğUÖYŞmİ7	áBpˆĞñÄ p©bì^,nèÍ1ïCˆ¿#O~EâÛ·×>b§ŒcL½£-âú$îìa¼îz11æÍu,ÏÁÙ7ÿ2¼8åÏÉ¼ÏñpÇòË——y¼ßÅ±¼ÛÈ<y'Çn=üÔ5Ñ¢–ó]EÅı,VÅJH‘óv·puïX,
–µÊvş³‹¯0¦ˆ+v+ŸÅŞwEç÷‘¢ˆY¹…¯ŠÂãxÌ?`Ñ8äıîŸ0X{;â0hä89€ÁùglŠƒÅİÄq§Rı&$~ªT—(ñ1VUÇ‰	UÊæıŠÀ_q·ÛáöOÄ'§x*"1e'&Å¢Ä±xT!qUQñğu¤M´qáîåpl‚îÚw÷b£wÓ¿<¨ß³ms‰|Ÿ²1ù(”Ñ¤ŸP§ıÄƒ“&8‰BÁºïd:Q§=‰ÛIı¶õÇ±‰wò¡L¸ÑˆJ÷Û¸Ÿş¨›’E“mÛGX/î;¾ã7®ëİ}1H`Üã}DÚFşöü‡ç™õø}ó˜G:–Ş’²Ä‘F9É˜ßïñß^,éq“ÄÒ=Ú½<ŞÛ¡ë<–T4æJ¢Q‰—J»~$uIú~T‹Å=iÇÇ5$¯o¤½Ë{¼œNúŠHQÎg£,ËIÉ”sY$DQH„‡@ Hÿ„B"èó…>4rpx<÷t8OÇƒw""8ÓéŒ@ÜˆÇÓép8'¡0DŞ›Mæ6f6F÷x#sIÜh6¸†ÍäzÆİèîrGj”»FÏ,óÌíºø¾AîH¾k\ß3¥R©/—Kd˜çyò<îŒ7ğîñû§<ş–q~ÍcC,ZF¢Ñ‚¹1¬%oï¤RGî:²X,b,FãkÌ_™£{^¹uŒlõÖ‚L"•J¥^AvTîä¾ïÈ%¯˜çùÑ>.w6ñèS.åÛ·ãË8Çqüˆ[àKîqæù’çët>MSõñÖƒãsáƒŸ>ò÷>™l6‹Å.A iâŸ†®_z¾ –*- Aüì€E3F>µó\B4‹?LòuIZl!_‡Äƒ'ì®(Œ#c¨ºòW(t7¼^L×d Väºvàª=´…Ã›‹qÔ‚¶ß­Å‚:§¯Ki³-æóİvDYM_wæ³¸}÷ï×İèÃÖ¦L3tÁ`EB{ı^÷c%«¯Õ¢7¼t4Ó­³ªJdwñv‹Ér´V;eAöa®Ô–ıòüdl¹€ÍL×á\_ùçbæ°UAèfÍ^3Ş0vçbÒh—ÓXƒÉÔ—õ^¬l×ŒW¥Ÿãv4™,ş5†å`g_¸´qÖzWÌ|ÉZ´„Ôcƒå^"iµVØú-‰ë×ÜKmµ^Ÿ¯¯Ö+×é,ŞBGq¹PŠëµ Ğì|¶Ii1Ì”«áü¤s9?¡ÑÿãââKğ‰}TâeW€}‹€\ÌESÃäÙ	e²RÖU²’§H(§d"9'”u‚şä”¼º²‰ä•°ªD¢JĞ4fY–eY–eW	+şvÒ‚8|%¦P&¶R¡L&û·`‘ßB`*F¨´“ŠúvBùŒ
…e9ü)Â¾ »e5+ËRX¶MŸBI),«K[ONş”¿™¾Íf³$sæÑœÙf¡Ğç}< Ïç
…>çó	…@Ÿ'ÏG$óìt8œNg±áp":Î&bÃát:N*İÅ¢FãºšŒ‹É`\7£Ñ¸˜7ƒQ1®«Ñd’I×¥˜1d "§DN¤ŒT¢p¹è(€\¸°ò¥‡E÷¨è ­dy¹´Y‰!©D<@>’ KKGåÂ…-]÷øĞ/—”Jˆ¤=ao“É¤ZÙ=0`ÀpÂÇÇH…]Æ-å[e¼ Û’!?¿¤<Ó‘HÉ#C$H¤Ìá#ÂŒÉL¡$µ›™ºwY’B…!ÂàëG£±X$q|Y+gO§óõz4½®ªº!…p8PÀ€#¾p¡¶?>ŒÁtÿÚ®ëä6!Œ(1!FÄ8äˆËÚ’éÎ»RyÉÍz½;f¤ô.µñ0±p~cßÉo™û)_ãñ|”=–¿¦Ò5•©ë¥pˆÃå|öãìá.Pım˜wéì|™:é°ş É>A°«¸\o¸Ávã{Gö9Œr°Wä Îñ¾ŠÔëªÇxoúµ4çZÓí,d3S3‹A^ç»tĞU¯G›15¹|BĞt™ï“Ûa§D]c±œÎZlÜN95ı¼…+ÆÌlœlN²Š²®Óâ+ĞîŸ§D6¼DÂ¡VË€+ÁÈ‰t$™3"8Å¨}¸83.˜­†$ãK4ÜsCÓtA¨.N4…uÖÖ§IcWZ^_œRË]e¥™D¯ê	E+:48M%«DÔTT¬4¸,MÂÒZ®Dm‚„‚™ri,Z¡€¬Ø“&YihSƒA;Ñ–ÿ¡mßÒ¶mÛ><¼ñ»•J¥R©TTŒ†#5]O‰TÊ!p.Ëo.—Ëc.™Ëå‚¹\TåÛµUÕ·´ifµX2¨j¹d0ËåU1j»ª«
¿‹Á`0ßb0ŒåÂÁbQ×¿¬uÅ¬*æbÁ jEµ¬ªúªªª¢0Úte ª¼Û>Xä7mkù¶m[‹£ZÚÖÅÀªÕ€
‘`4|X1'úk‹y-•ÖRAÑ
šâ5¸í¯ëÚ¶Öµ]W÷òË†,kemãIKë 1é €W_÷WöÙÉ˜L&“ÚĞ”óüõ<ÿ<Ï	z¢ØõÑèW õ0yôŸıŸ¼DÔLP4tª‰¦V<¬ªÎ±h$"5œ1`!w0€È[­ô uL.WÚ|ATu½^·Xx¹à6Â`¸ŠS_Wa±XV8Æd²XbÙlÆ‚YËH£i|h­-f† -Z­¶j6Û
nÛíÖƒf¼´Tà¶ZC–ƒ#¬†€´Déşƒ(èAüeş~'ğğ{_‰\Ò<†¼ø²}¾>€_¸“©¿ššºézSÃ¾VŸ_äÌLİë‰üQC¦KàÒóL¼Eæ|qïŒ×³ù[ï:y»İQdÇ,ÇŠ#yŸøÆä8¾‹ø
 ŞÄ×Å8q·øéYQQQ¢(ı•
¥¢â?,‹ÅšHš){,Öy'ú¶-üzM™nŠáÀSÑál¹­0«ÕjµjWoY­Ş4EÑNÇÂ™˜øŸ˜˜˜¨MLÔjµš…b±ü¿²ÊóbŠå[KKi[Ê·ÕeV©Hè6‘_låÙ
Ë²¬ÄDBbòu2¡ßµ¦x-u2I¥RjjM¥Vt]×W÷˜4G‰È—uEa P®ª¢ÿªú?ò&ŒÓét:N:Ú¶µ€a†aøá†Óö}Qô}Qô}_ôeß—eYN)ş‹¢(‰ÕHÓ´TJÓR©T*•ÒR	MQ‹ÔÑHô!Qh4
…F£Qh$D)øÑwE‘($
½HzQHt>¦ş€^¤ñıèz!èó Ğ¿ ÏôĞôjœŸú&ù¤®?§dCrj|>/´mûóùúCuècÛ¡ĞÇ¶íı±C¶}¾P˜ÕÂÎ¼¸÷á>"¾Ûø9`îöùär¸·q·Ïç“Ã=÷¹Å8ÜçóŞpß©sãxşæ¹u<Æívv<8OçvÃu:Î­ãéx:Nîã\ü©ulmGü-âÆÁEhD<0"aÛßáDp"8Î¼Õ\Ûsl8§fÛ6l5øvpšÓépl6[ÇÆ±ulæö@;wæ25PÃÁÍp¸üòk´ÚŒö6Z“ƒûW«ÍjNm6ãp8î‡™âÌl#4gFÓÌh±ÍÏ6¾ò´l¦‘Ñ(¼Óui›†FcÃi6²&“m41ÍF³Ñh4³ÇÑl3œÍ­q/Í¥Ñ–Ët|ÌU!#ËL`´×Ğ2OË°òóÊd2næİŒ›q]ZÖÊx7s1¾ê
A»262Œ€¡áº.ö˜#ÃÕhÜŒŒM†›¡Éf4;*¯Åt[Os½Z*ü‡íEiŞ¤¦]\—…Ë¥¦¯ÃlÀ¸ÑŒ»!eñ¯cf\L†é~°°pıÅu±p]‹KsÅ¼ëâº®…{qa``TÁ¸î‹ßÕÉÍÌİ©½`(–¿X0˜K{aÙ°´—ËÅÕZ0–örÁXÚ¶½´–Ó¶íkñ®†…ƒ­]l{A©\\HÀ…°8€rñÌÔ¥R©ü{Ñ¶”¶Ri)”J¥­P*m…Ra)®å?yÊÄb‘€Ka?ŒT&¦ËjP(ì¤Ë„¥P,–e)ì„µ°,[ù‹KE…‹KT_4]”­,Ÿ]+	\üÄ¬úõ…Æ×ìˆ‡ª®öWV]WõWµòÿN@ªôƒßpáM7Ruu òÏa¢ªĞAãëÉ{~jlügÔ¯¡ññìÆÆ	ßTáœÀÅ…ˆ}½^±×ËårIdÿŠ½\®é‚µ\çë3^­—É$™Æ·¾Õj¹`®×ëõjÁ`±w¹\¯ö‚}ğÁËk¬®Vëc1J¬µÑr5(gÓ•Ÿbõ¬O–u,ÖjUQ!Çd
[ŒB„72Ó­lêªb'«UENFÁÚ­rëJ–åÍfËÅ8^§‹oríf‹k¼Ÿ˜P©$&$RªÍãÉ?S©R+šz^Œ§‹IĞÔJËä5¥SS<U5Ë&b™Ä¯)7ëtºøi!;„YÎ&ïj¼\M·ËÑû|ªi™JóN'“Á°…¢côItµŒË*ŒêÉP´j:íd'ÓÇb1¼[aUUW,ƒfZÓx±yFÇ3yÑJZG%ÒÈFkZÓ¥Ò«kL"éĞÜhEGò[çĞ/WRm:âÃÀC](á ûÊaÓ±ˆ+,•BX@Y×²Z2Ï"3¨g¦‹~=ƒ»nfî—ñPNºŞíDd ñş¾K9ğq¼B¬Â3s3ÓAd#ÆtUüºŠhXïWÕ‘WWÀ@ƒKïXÃàÏ3&’³şx|ÈÆôu¦kü/‹”°/‘éVÜÇq¯Ø ıTe #@ ì=™šöN²àß_‹ƒ€ØöA;swsÄ¢¡ƒO8H3ôšéş÷z:Ü½‹š~eúS)¸Ó$Wq6-ŞÜã0+ğn7|r¼[¬»œ^¸nNgsq ÒA~;ÈMWÿÚ“Iî9¤	<¨úEQ¥  8OLºKMÓ4MÓ4EÓt•6 =QVÌbÅq£±ı’Èår¯uMå¾¥R©T*•JuS©n·Û­…ºıétªÕj€×¬µ7™2L&“Édš™L³Ùl†±®ªúïì%L(•J±b1Éj±®ë«ëºªëªªëºªë:Z‡k¬GbI$‰D"‘H•DRUU­T*
¥R¡TDê¯ò¡J(
…B¡P¨rVv•
…R¡P*•J¥B©|*•ói‹¥µX(-ÅŠÑ¶¥P*mK¡T(Š'¦|Å3_N§Óét:¹'GkEÜZ›KC£Ñh4ndÁ°XZKk±´oi33Œ¶mÛöÅÌ(—år¹\.—Ë¥bQ©T¾­T(-¥m)•e·ü‹Z,‹ËV*J§2W(”y®P(”™R¡T(•ròŠP7¿N·;)’İË².G9å8Æq Æ·ÛIÉ½ÍFŸF³Õh3 Œ¾á`2˜dÇ¤c·—^§\á³ßçR!ƒVÈNL+ûØˆ¦}-×·.*^°e¬ˆi´,*D^²˜lãCW4a¯Š‰„…ñnë*Ö>^[‘ «° yU=c‡øÃ¯^'’ ïÃHÅ…$çjÕ”‡­½¦DVÁ4
EÂÚâ´1]2ßõÌVf‘¡yM K×ê9c²0Š¬Â¥f¬’¦‹=ŸÖ‚zb°,C}ZĞ²¦„uãÉ‰ªpÒ"‚íA*9Ox¥Ñ kšn`•pĞuxI:¡€...@ØÙl6›áp±m6Ãáf8Û›Ùt±×‹¡³ÙW›Íl1‡Ñx‹Y9³Ùp8.f›­³XlÄ’]!C{ğÉ…¤éÖi½²f,Û„j›HSkµªëz‚ÅšXQ°&8j¡e´*…òÑ(•FñTªTjFûP**E«=ÕÛT)júNAŞ\ÓõüÓ	†M'“	~ÀWN/m2Áğø{å½ÕÓÉ6íl¦¶×´[_ĞgË²¼ëÍ¿x¦{<_Ì“EzñĞ¶Îî¡HâD©Í·ªëm4ZÓ™m8Ş"=#áÔ[ê[E´:ª@›ô6Ò8›Íl"ÑHÓ´½»S.İä/ÍÍb9¦Ñ´¦¢(j£2š¢ ˆGı|<!ôùx<!6P(ŒØ gÓéDlnÜ†Ã	íú7¬ñ¦xÃÌ3'B,@â[ˆ\ï¾}6™X,Êwñæ³ô€@ ‹ßÚßH-7}·-]¹qÇ‰÷pWÄ¬>µgïÒaŒÛñÚÄbI$êH"qÈš(‹úNü÷'êº¾ßn7\~Dâ8Nl‚E;7ê·Ïíüí<ÚøpD×w<ÿå9ãyÑ7”ï¢no"~Ûöğ¶ß¾Mû¾Ã°rø¾§“	†ß÷İ9¾Ûä¡Ìùı¥ÒğG£i$ºŸtóû‡÷0©“rÑh$*•ş¾I'G£ápx‹D?Ÿœÿ†¶y>O(ú|<ãÑh\Fl"6ìf™w>8œN»Ùp8_)v— Äw&“L1®‹9á8x3ÏáÇ[ö<éá¡î;r%ÒCiI~||\È—yÈ¾{ì!z‡ƒzè.\ñ ùaĞ‡8åğ–ìø}mHûB‡½¼‡³ü¾o»ãÖõ<óx»]ët¹\­¶ÿ’#[
×5ÿeğfŞ5Äs,g¦‹¢K^³Şuèû'uäN×1Ìu¹äğërä~YK…±_®¼zı¥ªş2Mòæô—¨²¶C—5'k¹u…Æ8Üú¢ø{x;PäoZK¢iRé&“÷-‚¢É&ènİL7mÖOA±ZY¬	Öj"™Ö±µ®†«u¨¯Ò‰¹rÌC”"ê«•Å±NÔu^c+6åÙkÉà°¦ï9ä0Ç±•/!‘JÕ*	•*…êP*ƒ)Ô¼«T©µÎSi.”PÎJ}J,ë¥¯y0­U1J,vLNÂÊ*î©.˜äPæz2?æ‡áÚt2!Mğë±\æğ;+áµFÂ)R?–óÒÃ´Ï&=?}Ô'x¹¾È}EÖ¦Ø<Ï1¤Ğ¤çH¡rî.‘Á½ù‘–òtT"%I#Hú[?£Xš/G«¥É½TúÈ?^˜2'í+2]JôÒ*R®IÒèBl”çù$–¼ T*;<ju]c)oOuÈI½LwyrVªi¼ªªê¡&™jª2SØC¡ıóI¾”¢ëHò“Ê’)\   {‡Çs
ù|R@ê(x<öÇR8ˆ5 |ÔB>rr'ä9†æf³98rÌ™b\ÅWÂ`0ßuä¬ì:Òò"w¤­ÔH$Réëcj]ç\O‘yçg®_åQ–?Œä/Nı?ˆ6nüàl¶!'şvå‹Û{òç[s¤ï£Çt;rİşÙ£xìıİQ4Ê8 ÷·›ˆÛ >ú7û¸ŒĞ¾mÓ½uµœ)g8|oÀ÷òÙí„ïA¾œÙftÇ²Cië±³¿ÿeëh‚4fM
ŠÕÊ¨S°ôÕ+9±2®XF
ŠÕÄ4e#ÎRõÕj‡ NLü‚BÉ2şŒ+%n5aÄMìû®4"ódÈsyÜE¤„D*…Ü%T{
¥ê@¥)—H¡”H]Fâ*Ô¾ï)%J¿IH,Ñ2µÄ¥PHj‰L;@8Ñ¸'‹JbQO¶ÓI¶ÁğÉ„SÂïïM?›í_'aSR?à÷[Ê?4¹Ëº	øÂğòf{÷Ûéôñû™’¿$üƒo÷.—ËdÑc=é@$QÙ/‘øŞ1C2K%Ü…Ñ¨cY"Ù–#È‚»‰pÈÑˆÔ±—J#‘M¹)å„±"å­´ş†ÑAHz‡¨'’eYÁ:n·Îfï62	£y¨ô§W®Î€£šQ˜Ã9D=ˆ`ä !AçA"AÂ”2 € AÌ @4cè$À±Ÿ8%Ù€à&ì¡P†·3 ”³Mi<:›	Íáüõo+š¡ƒ®p0¢wO°ÒÅµjÓ€†xràù9G¡Ñì0t[)6Ñ¦®>€C9¯i÷gDüyœuN=S‰Õ|ÁĞ»Òo}VV<ç\ÂIì:V`Şò|23´!üÇT«–ÕıÕ8ĞLY9ë‘~²«8ûsïg»úyvét.fÊ} @©a ˜g„Éß	
MBwÌ)“¹C|ê¼±phÆ@İÆõ32Õ4)“yƒ1`©£õÍ )œ¨>Ÿ#ƒEÍ•85dâ'®hVÁƒLuú3ÍkõØĞ`î0¤pè²‚yßås˜-Uôì‹`éìñ¸k¬Ö"Îég3:íIâšUó1M?…kÍ@ÌIÎïh„†&’ÕÜõƒaç|`Ÿ'š2‰îLò7nBÒŒgA™ Õ‘ğ  nFÓT1§ÁQræ€—‰3oÆ7ÀNı“	Kåh¨˜>WˆÂÜÿÿ×¯õlräF&Êufz×ö©›ÄãÚÌìœDåÄÈÃ]gÙƒÀœ3û)v•‡ØüO•2\“C¸ÊxÀÓ¹:¢ÖÏ§eò(Ğ¬qKãöüû¼’x£c©Gÿ¾ÙÂ,h([¶˜"z®¶æu’·£QhKr%»˜«á£Â@¦9cíidd$‘w<QST{ rÉa!:’u‡yè¨¹%®ØgÍ	 ?y‚Å¯ÎOz(1§géO‘b&æ8ˆ4Ô¾²ü`™a )gCÔï9«ô2Ã^O5…;Cs;¦ƒŒë0 Îà€ºSB¶•7ÿ”áÍZd95=À‰ÇÒ @m1Ò~µA4ñk·ÜP]M;4¼Õ?,ö¥8KäÆ[cz\ ›,|‡Ñoù´Fiç=xúïy"è-·BŠ¶+äWñ¹bwl (Ì/ë+J?8mÏÒÀg–°¡ ­A^¬+b{ÍpF§Uºƒ˜YVÍò3ó*´ ¹]ë…ÒYfÒ½(·¼NsG£Ğ^ndÜ‰£{Š´$“æİàğÚstqj•¤š\¦à¥kØï æ®:[¨tÀ^Z¹˜‚,Şy¿Ö_Ñ¹¨.]CˆfY=Y:i‘¿¿“i¾^Š¬Pñ<,-û‰’R4¡OšVÏ¦.[€=qœ&ó*—Ş­O»©§¹Aİ7½øa£ŒÎ€&ş£aˆŒ8ÒäAÎ¤1Íˆíg‡¯6ƒÂfŒIU3Jö`a7f;5“¸9ó®(3Ù<Tø,ÃcvT‡&‰™É8l0¤aÀªÅP…ÃîŒÇS‚òFRÇ»à&ípá’¦ïØc<lF7oK®Ji9}("hRUugË@ÓC>-Ú5Júa7ƒUÒ¤ê18¸é©Ù(ªœ·B={*8œeÓ‡M†4Tb¬8ƒƒ9_ÏÃD£DNX0^Ø
×J˜8éÑ)tÎ¦jºWÌ€Í˜%ìÔ<äaà†—cƒ‰6¼´1ßw¯XëQcx¿¡Ïr Üçø(÷Ê>aI~¬ŸÔê/ƒÚº…	ä9m›	l˜ 'Pß CÄTÈC†dz·qİç$Hô1ÃZÉ$P^3÷ÈŒwV¦Ê‘°†njÉ9Ø«©B’údî:†7AkÚïâÓ7—4ìTí#ıháWxì÷¼îêj¤X–XSöäQâ¢œñÌ	 ×áic²ë"~Øõğ&»_ÎTÛgğ9Œ¥ÊB=Ã(}¤ğƒ¡ê¡$ÀDâs«›P²9†»GÕ˜)æ¹636°²‰+N8ÑÚéf^.zÅcw:µa¨ññK„Lf„Øë"rp¤Ï…Öô§M•3»³jê¼ğ•²¥U!Íİ¢=Šl;îÔ­ÈÒÿ‘¡_·Y<@dš‰>ÈØw˜•ºóS1W^¬‡vøXª|$Ö‡fÖE/Ä˜WG1lÍÿ/ıoö•G8FW„Ù€ãyIÓoÇoötApuäç_€b^éXm(7xœš`£›Œ—Mò™cÈ](UuoAÕ7\Û¦Š‹çYùØnV¸´8B’äQ‚1ïºQğ¬•<A,|ày3¢ÍæhÂXXU-jeo=Êoúûğ…ç1"ì8r¬D‹æ”döp¿š—çs‚ ÑrYƒkLÌa¼æ7”ÀMAÕ7¿æèñ8oC(Vëláf‹ƒyzC­—ŸØ¥¤Æ4®p§bÈß<ì¼ñz’æFÓ`â²8F\.?Ïd•t;-1;aOªYş4AOƒöÔ£ï áÅ„dÆÿîà¹.èmn\y<¼¾f‚£;­´}yÜÖW™ }S>T~ú<­ÿI°Ë6ít¶?í¯§0ôÄ«H>Ä…è,˜÷{NâãN†;Â¹Şljğ> “&˜±ñ‹¼È©Š¡cŞn–RŸJE¹–Qaì]É`¡aæ6“y£€ìûOKÚÊp^ß¨õœÁøŞéyz9é…+©Òó8Ÿ$Fp¸M”Æ¾.Óµğ£ÆE÷2·ôAÍÛÑ4Bîæ§3Jª¨¹õÂˆ¿uäôîBöè&‡õÜL¦Á¡4oGÅnOÄI£ã×ÆÅŞbğÆVõÑ°üü	è)9Ç¥G‘Á½‹I9gz…¹bÅ=¦ÖÄËç6D’œŸNüeÆ­Ùr38 —P‚½Q:{·…Ï-#öRfR»lSˆÛzæ·^ıŞ˜@i4İ¡…ëÑ™¶î,…ñ­ƒ ¬@ùtÎA\Û=)"_¯Àl döuM…ƒw»ósƒ¦|h|‰QØ?­qûN;ÿ/:“ÎâÒ_9^.<°øÑ¸"bÇü*ÿÍwl³ù÷Ö5·iÆ½Avß¼8­!¼w6šqã,|•ôH9eÒa³?à]+É4İ|P‡é§7­–Ã)«ÀJSÎXû]*lGúöâ½î–.»6×¶©HwhB<¹6MA.y81ç­ğ .	X{'z$PZ:İsE„'b•R˜[FH‚N²qÛÜòÈ„EÜGÉŠÑñ#AÚ©”WãAˆËnšÿªÉ—ÏJšÛ[e™É@–ñï‚¾ÀÙÍzŠ²k9ÜgÁ2ãkã˜pTZ";U„ß¿‚(Âd¸Ú@P¨ @¡°¬ëO œÍ­½òSÓu*¿Á©`]Øï^ƒ8¸¥7±Aaxl‰ÿ/öñæ•Z#_ .v¬ÃÖ¹ñ’r^~˜Şö×ÑÃ¹ŸŠPœF·b9ûÜ“NtòaªMÑzŸ¡8w¼ÔNUÇ™ëan•çæ1F ¼Ôí©)‡‘`Ëé²)Ÿkdôbcéó€]Àzy¯<µÌ£³læ-)ÆlpáÊ¸sK¨ÆO—ÍBŠç‚%‚0/…ªÛ-vÆ[PPşHóäc ~ÁL3PBéİğ5hƒY–+·TÜWS¬êdÌ¼KŠx	g,_KçÇÀÃ 0ïÜ³SÁæÖò˜BûÔz®î:³`ÉB†PQükœŠ¬¡şK¹ñÏDJ”7MÛá†Œ›Rs²ó*Óˆ2¦Zø6·»Zv)_–Wç`.=2ñâËé‰³ ¥£¯/óüÚy²â,˜&5JÏW>Ú™Ûg¤®d®“0ÿÁŸafÏœéoÚêÌmÈÙ2®1^Ò¦#­#+/¿ÈmdeÏƒ¸qÓxİ2$GÉ±‚	¾$‰
U©øğ–™å}ç¦eáß#¤ğ§‘Yj°X9²´’ºÉ®îÜ“]´Ü;½¹&‹ò	D¢€:çÙaên)]dXÔğ(ËÉˆ$°ÄuYûğ’ß¹şH€àÜVÜzFe[7G\<¾1®{ŒsÑ$÷…;9Q©:#ÖPSî3|Ù<Ê}”#“î^4O£PèP?ú¸À!Ö¯bƒcD3ä$ğœeJ1ÆP7áŞÊ¡¹§'†|gzqk¤x,RÆøsÀªûñÊxfaš\œl<t›ãD2 ¨ë~®vlZği\ '6ª˜‰æÀgfá[Ã(´}Ñ™‘hì	MV4J®êÇÀécî#L ‰'dLÓõíM“nóĞ…õiø1fk Æ¸§!V²Ø„›~—‘“Ùp`R¦ÇÁZTd7‹| ŞS”Aºª#ö˜—îñ~ÓÙâ†ÄÜÁHå{Ñ”Oà~¼©Ú¦ƒpÅ½ÿiÜFKp¦ñ‹ÎÛÉŒàª2s¯¥€H¦0nµW5Á#°ÑG°ŞæSTü¢*,$
Á:–ûœÂ!3£’üKÆ¸O²šÎÆê¬Ÿï™§o"L5pÎl”@›
í3×Vz9Šj~$"H&(LÁµñQa¤…š”19»0¦Óï´"œRïĞ0:qºÌ\mõt,œàf\tdœ4ú?âß>{Cî™›¶&üÄó3Åôóx2d<º<ILÜËîdÁ¯£®ÊÍN$âá‰â7 İ8ë=p=Œ××õ¦ßT"÷Ø\€¡ÏÅg0±ş,J5ƒ5AV·Wf/¤:!‹2°ØÔI}ğÿ•v×ı-‰Õdš¥AKF¶WØ<+zdŸrkÎáÄCH¼‰¨OŒ×fÊõ8;Î/§ã¡I™ŒÍp¦M¦ZÓsÛv‰¤Vï^ˆóÅÂ¬£«TxÚÉ™X,‘ºÈ(EƒV™GŠ¢Á'3äIÔ5)¿Ã«GÇåD4*£j‡óéĞtÙ ÷BËïƒÍ	ˆbÄ…Ç0Éã§R²EíÅ\Ä)#†‡\[&lÆ¸Xò&O¨Oòõd5'yÊŞ‡ÇL0rkxi•|ºÊMbBój›ÄLÓ‰uRxœ“m³ºq§Q§Ø5ü&kºE 
Å¤¹lbİÊÔ9ÓWgIL•K9nÏ.ƒMrfIšVÈWŸ †s¦l9©F¹¦ccFG¯"ô0T†N«Eî› £,f9åeîö<‘ñFA/Ó¢“ûÌ÷N`òNÌ÷ğØO–
ZÙHñÀ 1]Âˆ•3~3¬ãÄ%â«.¿(ŒF[<ïÏ£¬!é†ªtùóá]Şs†Ä<
@Âˆù °F–:7Yø³üó‡áK†;±Ü>82jJæó„•fˆÅœÕ´Ò*€fÉ'ŠØ›1—)¢UpÍƒŸcŒÅ¸a×›^ÛÒf „Ç§&ıoâ:QL&Æ_§ñº?iÍ–pJÔyí_²êys²‰œØñÌ>ª0[Lf..¾ûà şCM?€Ù=eÈH.tQ¶ñ 8òÈ¼’v:º…ÀA™ø×¤ÑõŠÄ\Qš?2”Èh!ø¤¡F§‹œ`0çg¤´ÄÁ‡Ç#Óû(r6˜#_¶!v.!Š F“Æ±è3Gs<Í’¡›ãÊ"j­¦¿£pfBVô©¢¤S?Bùæ:_Ãôûô<@$…›”ØÒO.§@N4)ğ`ş>ì.,Ûhh‚Œúğ	pbx'µûÃkmö’ÿl8¾A6Ó0`+beFÕ"œ7Ôn †e’uõlB¬¢­ ¦#Ò±ï@^cwGõœÂ°vw‚ †1SÌ¯;D¦O‘iúœ²)_”n˜Lº0H÷yş‘ºĞêƒaaº­–ÂQ×óì‰³ÎHV2›"2"ßQ`OGR´I"#¯Ç²ŒSŞKs$Î Gv§–Ç£‚8#W¦z)]®:	|/»ï1EâÜâ‘Úz>#‚P]ß;²eÏXb&1$Âxl´›òÃ$v½{.ãù€ó]/•Y mÒ%4/¨Ïk¯£_Dìá]”7|¹Qƒqœì>c¼eÙŞùsôø¤à¯m
(O[y×&€Îl-:1sŸAAMÂqgM
æ6Äúäé9q€š¡ŒÙALUşÆcí‹º¦i7@f*>yºb¥±7
é2z®Äµ©.; ı¯ô³7˜3Uz¯;?Æ1¶fš¿X›­èõ‰àÌyçm²¢01Ï‚‚c,¥6øÊ0ª\«ñJQ Tû	“ƒrâÚòa@Ô-*s2îD4XîØ İŒD„ĞÈRZôíEÅZ~óè3vÑ¨K´\Yu—dÈ¹™@Æ€¼ø Éÿ89Îœœ6ö{úcÀ§‹æNYµ£ÇNUœ¡Kã™šFcW>°üœ
w$8h23²} ’áìP‘#ºÌ{øÈrÿ„Ğ%ó²:–ó öóÀòçÍ³™¿ÇS
ˆ­s¹ËÂ5ëTBä ÆÆ€¨SÚ'‡E ¬u5˜Ùeêä^«©ĞŞašX‰Êe§RïÙfô×Š˜Áåê‘š‘—Œôñ‡~Dş.7#,Öó$TY©áòkwg 5u«
®ûŠvÚ	›:Ğnc8à£8î)±Ùàlâ°G/wó„Êp~Ô–Î¬Àv Ñ-*ùû©ƒA|-Æ#“2)Ç9u_>F›'ŒßÃà:‘÷}%kÀ)àfK\¶H‚il
¬Ï¨­ŒRöFÑPb#–Á-ëğpFĞ
 	ndš„ş r9}Oºâ`…/êºPeAlM<î•®=-e¥a^&sÈJ®xÕAm´”ª_Ã‰H‹*ZÕ³©ù	¦±{%*—U‡Q¢rbÀQùğ:?½Y5"—H`ò‰Ìñù3ƒ;B\šFÔkÖœ9‰Œà¤yÁ*š#Kc[ì'\Î:&™ä2Şx€ãƒ|#ùü#¥ù6lª³/Ì+_\ÃŠ7=ıwpcd° !§yÇ<r"
ç)jßCM²È0âÔÎÕX€IşÁ¤¼tXxÄšûup†ÄkÀ89!À8z¦áuD("ÍØƒÿÊP`2Pköü¬UwnX&­¿x‡°$;C$-§uşùªçÀä0
RŞa“yÇNşu¸Àñ¸ş¤àãŸ°Ï»¼R^‡ÿ74‹ü`q²Šãk3NCip% 5­Tè¤MFŞÃnyÄÃûL†Ã’qÃ1BõålĞñXrÁúyh}…ëcœWc)»œ:Ş¨¬ØÏP¸UºK™»	/çÅ‰ÑD6àŒK6pôğ‚Ø¡f47NïƒÏ%bc¹Ïì%ŒXj—åZ‰ÙÀçÜl…4iÿÍŸÑàü­HNk6Ar¿1G3‚Ü™SùŸT6eÊ_ôPÍ6Í˜!ó#5åÌ9éœXRä1¬tÔşj›jÄ5Jê#Q„S%òßÒÌbÔêPµÙ2rßécÄ§•áï=)Í–Óæ«7Ğ6#ø´/áğ ^»UáÊ«“¦„%S)Mæ›Ó2®nFÜ>øÁT6':^3ñš“^1İYæT:/<Ş ØhºÃµuo‹°ùÎnè'³1§eıÎ(„\`²ÎfŠ·§#åS@#|7k”¥Ì:3!âğš¿µO	=ß:\7Ñ¶Ò›JC²wAcÁğ$c¸¹›ÜUn½ÈÔ‡¡©<Ö1{Ÿe"ÓÇÅ=òÇQ§u<wŒ8Kë†­S„V³6›)Ï	2Ô)7~‡k´Æ=ij59s–Ídâïæ33¨â1C°ÉàÙqçPƒFòyÈ=
ØGÜ8eY‘èÿ:å1¼AÚzêŸ5¯^ÿ÷×à°¤`ÌòF	\Ÿ20›.2I/™˜xÆxÇÑ4bÔŠCØ;saŠòÓö1—Tì|?ÌC#5’OŠÿ‘Í
2íc¼4móœdk-mP;îÚ¿ÍfÓğ|ÖÍX†Ş ¡äjjîñˆáÁWùÕÍÚ´ã¹V!é&z¢î]1 ÄEè|F"“‰ ™
0¡Èï1èŠ1›áasæÖ°ÏÍãXF¨”ÆíÊôæ­³åæ„¢bŒS/\1œk&Nô¢oc@Òı¨™oP=P÷ÉÎhØR2MÑ;„Û/äv&¼Ëšº˜6¤O&“İ‡ıØ3Aƒ~xš„Úïq‘9´®,ŠX[#£mmØœ±¿÷S¤¨—7ô:ı’M•‰Ï»¶ƒVóvÊ\}C ª¹	Å~b_ÌIoê8Š%Ó×m’ºm½H/¯Ÿá¯CÕ÷ÃïAp¨ØÒ«u!,ø¥$”f@ßrÎCrŞxvÉHì ¥Ö¸#õDIÆ#L2Ï»–—˜}›•Fç¬Y0’É¦€îø².åÜ]¾ÅF
1ú‘`¨Ú ºdNY¬5Ï#4SíPQÁ¤è9v—tÉ¾¡‘ÖÏµK§Òød2%‘»{ĞWY»/›ë	c|¾:ÃêşÙÄˆÀT¨mÇp^hLd¼èÂÙ
 )1êd	’zJ•pòñ7í+š†‚ÆÌàçCuğ6sª×¼‰&ªÍ}Ğ…yZŸ%çØéØVÆ ë±ÌŒbrg¾	JĞì.*MüMwtAšŞèäËŸçlG¡xÁ¾”·7iø8½e½œKbr‰ĞÔè]›DıZ–=«ìÃ©A“¸¼Ò<åµ†U«zìzš1´œÌÙ1~ÇÈ=™ûànÍP¨–­µo“n¾a—PšÆK(pW(UÂ1Çqt;‹ë¬Ã<0v`Ÿúx5è#kDèy;Œä<—ÁK´·µ5L¯¹ 
¥_cÖ¿
ÏC0ĞÜ@fcAxxØV¯Ü¥Ì[t­™>kï@‡éòí!u[Ì°Vn¿}÷S®åvÎê¶†ĞA,^÷á<êi¤ü´ğ?^Ëºõ`P9œ¿Œ5k´ntwˆSĞiª1ecvq;7÷@ºù6áx”ÕWw|Cè¶u2xIC¥`33Ó*âñ•œlŞ¦éS 6‡±×ÈämµæÀVŠQ=ñEoqãÍ]^Œ.‰¨”ImZÀgHëcòuÄ6‚¨Åö•µ7F}Ï™7e†Ê€¿}gÏ†/ƒ`7­+5NÔÛBê±cr!;°Zêgq£×8KŒá¦qœ†B_ iÂ‹ùQÛÁx–øÌÉÑlr5ÛyÂPŸ‹)ü<¤Y\*!¥†‰39ƒ$¹;vãIP†ëÔgë¨iˆ•G•ã#»•ÊVÖj9#¿´/6Ìœ^n:—ºdN¸ğû¦iÇ¨­ÓFç•hâºƒáì7õÎdÛ1>Ü€u^A zá'«Q›Â±Ì ¼î4ë•R˜¤Şl˜i@Ïfr	Å¨øşjv+lÆøôîèp­úP ''sVy¸H/†µñã¬£%?4X‹V„ªòÊyÑ×>¤ıØ‡ á»/ç<ŠÙYÖ&ÃÚÃ;´
4-$QyópBÊagí‰ñ=óY3ÕÔÄúèÖšÉ_£Ğçéğ°ÖğUÜ\°òf¶h=ñÈ‹`T9—ƒ°FWä-‰5u¶ò;Š[òÜ<? ú1£ï¢el&‚ˆEÂpĞT^†53ç,…!|–'Ëu+ğLg”çoO2¼\ šr7ó+ØÜÁ„E$ÇO †2ÎäEŞLK“TÕIgz1¹ÃZ9“Taa#èÓjn’3H)]óÚGmä¡­3.w$ s_uPÍÍâ=ºUfw¡şeÓXÓı#ıKm;»ûçÑ'¼
õ{ÿq.q*˜=SKeç•T¦¯€9¤V''â˜ñ]“‘ƒ&ŞP êjÙ°u¦`ÁÀbğ“n<˜Ïë¯YrbgİEõf}+:(rØoK™çoik99ù ´o„ñzf®xäÖN07â[pzïw(¹æ4šFòÊ–†í^–MÔµ³?ÃK®ıTZş@ZPœ¸›ù­ğ¿À(ğ¦Ä¥ç‘7#2ĞÀ¡ÿ4üŞ³¦6Ã‰fB‘™DaÒèæ•gWKÄÙs|¼Ìƒ’oË»>tŞ8nŒ¨3ì¬9¿Âë`ö/Ò™Š^h}Õ-\LŞ³Á'Ù&¸>OñÚqüìí“`œåö[-4­ç¹nâ?—WMÄ„>óTØ¹È¬à¡¾ğNYGK‘u½ˆ):Ö½Ş!{4•øğ_3!MŸìT‡eğ	f~N÷GØ?3¼ë›à²Xîû#L_Ã²gË·2)1Zš­±ŠjT«ÄˆÅ2R
ƒôeâ8§’İdE3 CÅ ş„½•#aåC¶æâÌAÿ–ÁÙ’#›Í>,¾†iH“^RÓÇ¿`ÒXáº&9eãÆäPš›ìyîs¨T²ˆ$sÛ©M56âĞ9*;J€ıS{8¯È:#y4Œ~¶D§ê¡à•©JS3òRF³5'÷q†•l2µsò© ×\ÙXĞ¥>6	ZX­¹ 6à»üÁ9‹Ó@Y'ïÃ¸8Õ{äOÔÍH:ûğŞùˆü©œ‰¬ _Õ9{jŞ8$	'Š<ECÆië+’:-ôÜ‚HàÕ£‰¾Ê^’Ü)EHÌ,ŒÒ³£Ô#lxÇ¸' ³{Õøn¬ñé†àXU©óŞëAÊ‡šš­Qá,ì£0á:tsÁÁäªÀ8\Èœ>Ù„ònk(~AÌ««,…Ã=–fFœÜÑ™ÅQÓ‹C5Ó˜S|¼ñ¶™ö6Ü×Åæ]Æ‰›b'š
š–&«ôèÙ+öPĞO{gİI-)Í§4¯³oF·‘öÂtÒå˜ŒCö€™x}˜1Úíê¡K›P`f+'¦Mƒa¼>k”–Œ‹?3H+‹l~cx5L•:Ğ…YÉÜ[?{š©
MÅôáÉ3ò^ŠãòĞ„’L¬ßê’î³ŠPTÀóƒ¥'Y$h'q.i'pµ}Õ ,Àh÷áºŞ	Y°9âÒÍÅ,$¤`ñ ù8ÄÇq6ºAfBá;G+›Z”ÖÃ¼’š±\F\J˜CÍCä†ö=]ü1l‡	Ó­?§LHF‰*£75Ğ¿Le‰ÜØ1ê0Wgv:3ÚoûM™ö¬)E¢3–İWVKş,9’µ@üà§DÓc yî“
cÑÒb«ğ;ˆÇ
 Ã/ÎÓ›áYN¶¤&›Ö/–ş÷›ÌR$Æ" 3Ñ·*ÑÚá æË	ßèà}4¹ÕÂ'®!–¯2A˜ÃÜ¡Pê[Å{â&K3BÏ»‹KˆRvin\Q L’,ÄóŒmŞÄ™+A3
Ü8°ıÃ\8K¦¦}S3<{Ú¦æ}Uœ“mòàƒ::Î¹eŠîâÅ’Öæ¼nÃÊ}^Ï­uÈÔw©Ù2 ”x:£9\x4Èc2_Şåı¿ä@ÀgÜ0CìOıÌr3@ÿÌ£0’ô¿`Ïƒ™7ek|ã¡%òPÎ0ù€ôä´¹5Šî!BÏ;ºE$8gûí|@Dæ¥Ñ£{h¥ÃšÊb¾`±v3ïÈŒÏUÅ®iæyAñã.TLiƒÙ0'æ?Ì¦ø3Éå§Î$Kæì ghBık"xdÄ9s•\1~ /4ˆ<á—^ }“ªjf5ƒAfŠ?SİÛciGN³ÁEEqŸ
ª”j H÷)Â§Û®²õ	›ËÚÿs1rrSÁDÊ*hÅ¢`øm¥{¬Ùªt‚ÙAµªÀXN	´Ø „Ñ¹`±€ ÄdõõÁËà
¬ò…i¢ì_/G‚T,è™vİ5tQ4Â¨{ÍñàHıZÀ2Ba_-Ñÿ’ƒAi1£¨°QhäŒIò1>Èç»ƒÃÂîœ;{ø>ÜÌ†E› Ñ±FŠVÿÃüÆÄ½”R«È¹]Î²N3#jOúàmÒ‚Ÿ~³o÷hô`Ù°M6_?ˆœF,›ÚÂa|+F›f_âp•€ä<ˆ§ E†”ø´é[iz(HPŞº)@Æ,¡á8zOw®A
".é‰e@uqÎ§gQ¿4ØH9µFÈ£Ş­Ò™Ì5c2Ê[ÕO‹?˜¶K«#s1;F‡ËG\’ç¼UØ9k‹øq‰;lÍ$; Xn’—]¸X®qì:d~?~ÏºÂB—L3c6¼Jg€÷ßæ-Ø·šÙ{EI8pf`·Ê2¶€Â?ÕyÑô°2ÇéÛ;Á"±Ëµ7+ŒÖ[YØPk4û-)T`f@eM8û£äwQù±ÊÀ¾äçå¹¶K´ùrúîœx_€Qaƒ®eLÖncVl,åJLY!gj8ÎÔ‘İ97ƒÛ *¥Ø¬ÊTÆ9`@*•jÆ`@ ¤ˆg"^áÄc¦	ÒŒax|`´L“Æ™‘c(.%iLŞ9T­Ùœ«ë)ôÃ¬“`°‚&œe.Æ<–©tşÜõ¬ŸŸx°!à8ŒĞ[3âZjœ§ä“¼0bAÌ‹³H¸û>0W?nİCãxF‡Ó£ša•2#MiĞÃs%kLb=ĞiFd£#&‰ óPN¨Xg<0`[ò‚FH9Q|¨1¬Wä™wyzÿ +.»«ë<ã}ÂV3Ô­:ÏîÃqcRo¤ĞSM;Š[²µ_£Åóó„HÂÀè4c"$ …ÑqıÇšÓ æ¨e`Ä·&·"GC´G»ŒÌ…·ÿˆ!àŒz1£J8É°´ÿœYxş[fFô0H†îüÈ³\Œd|¥åF}‹wgúş¦œÛ“r^Æ8ãDv£Ì?ñt50wËHöœ#¨<Ö:PÆç2x“G˜©Ô•FÊƒ)Ëü|¼Òå
¢ãœFDİ=ê¯; [°!‘L\®Pœc,DlÄõ€=ç®RÃÀËLMKĞ;¼'•Cç¥KŞé˜´9F: ²ÕÎ¦WÇQÁıÃëY‘ÊŒŠİ'Ôúl.{Èê	pŠ~B ì±'İi84†1š–×0ª@{`hP«ÒüE´3p}Œìü=Gr
P§yHbìêS„gXBwğ¼ã¤‚
h7ág¾e¬ˆ“ùèíºà&T¨IMù­‚£ë õÜ9?¾'Ù–Ü½ÓÌĞ(ÜIûUm0mâ²ÿ††)WÔ£Œ»;íĞAºÍf9a0q¸6c& ­20½Iğ8É—8Å»…Ò§ÀĞäÑ|6Ê$Pcáyól›2#ÌSÍoãíxñ‚l}ÉmfÒ½T7ÌN-OW#SPOJ;Áê
{QÌ·‘9jm¼™ãà¢ukHß3²?­ac3âæµÍ2à‘Í]¹Œqtá¹Œ!w&ä¤&à`š5
‚6ë–‹ § i ‡å	`;£„ìÑ&î1¦G”ZÌøƒUËİŒòGÄl!?ÅÜ—íŸ@×.c|[dßh ®ó©X2™B6™x?¼â7$D}” ŸCO6ÂZf1=,5öcøÔ˜Ø+’7€[Zxş[M–µ$kpÈ¬ã=30(H÷	æFøÀØöz´ßÜ£a…*Š#…¾s ¾ÆhGÓàÓ0?3¦F\ngàXG›#L‡Òˆc ´»øÎ·?;0mfïLŠØ9õˆœdèÉ#Ï#¦Ø…'“¡I—Ÿx;qMæ}êÌ=ˆ9eÉô¨Œ¥éL¦léùQG6¦ØqtĞhÄR£ï°Ô&u´‘Cv=c¨:ó¨N%mö™r£#|`òQŠÇ>)Äó0¦Z_ÍÓÂÏ¢ÿ²š‰Šó¦(—Ä¬‚g¦ôAN¢š•±yB3Í7ˆLp›ÓDr“O»›éÍù±Ç’(/¦‰«bÏfÌÏ)Áü“‘¨O9XÎr`Àı`@hÿÇés@Ú€§'ÅÀ~ÌÌrz$;3ÇĞá}1Õ‹G–ilÊŒÄyA6.P°÷c÷+M˜w2fCvÛcÀó¥ì?Ì-·µ°	ëÁ xêòæŞ<rÓğfŒ˜·¬‚á]ŸÒ§3ê0-6Àˆ&.LIçø)Ç‚óu%"ß
LgjoáeŠGñ‡˜ÃašŠĞj“·pÔ*ÖÓËñ)Şÿ¢kÃ‚Ôp+&¿NÒPƒ pàäÌªwâ?ßÛÊÚü3Ş£ã½
ƒşMOú˜˜WNó8ŠRÂ×ò)ézŒ‘÷¤&¿%ÚÔdÖqR£	:•¾ğÇñŒ @NOµÎ˜ŒŒ8VÿŒoÙ	¸Á(—³ÖáÔÀ'ôˆMİ5íª¨Lrã_ÓøLçbhL|sÍÎøöä.³xÅ©}Æ‰6¨Áy–|u"¾Òñï\«´Î½>¶iÚÍÁò˜aÌ‚¹ö~6®¥öè#¦qËª"@ß†ª´††‚°ß2ÿx\5pom
kbó>;g@ ·ŸÍÖë8Ğ‘éÀæy¶™’<ùHĞ·en…¼3Ãw€$¢ôa£ÈxĞáŠ6œ–ØÊÈTÈ • ÌĞÿØsf=úüá%/¯©Ô/;d!ì¡É¹‹B”Nª26°&Ae1z±©ÖœuİÓÖÎsxV£'æĞc£ÌÒA3à6ø®7°”¢yÑòQšãÓ ÒW$m
÷Ñ JÑd¾•›áà*
Ï_Ò2N¦G^‹†k“¸1Î)ÖïÒ4OëË2ÏJ©š,'ìisLºÓÔÈ4Ö+Sˆl³x$‚|04S]«£›wS¦)¥¥¹ğn³¸zËLNyBï³
¤­È8axœ·'wÄÁDD~sàñø$]ùºD¢™Oï´6Úi	¶ãË]€”uìÜ’Â
©ØJ‘xl}äñ:oÏë ªO…™ëÁAıÑš)›ˆšé™øG‘C%)IGæñ\
|oHLP‡éìÍ¿3˜xï2– +f%J¡
häyŒÅ3™¶bØ ¸|ÑÒ/9|JÔŞ¸Æù¼E£í·9Ï’73T²[*°W”ÃÚÄçŒÿ>såæ¯Çà:Ol™Ñ]ü–pX3hÏÜIv6Ùf8ÅÈüÙ~Î µEzVî-ó°¯Kç§gt/‘şáX s¿ñu‚OºR`KH2×jĞg„©òè†fZ·Q#¶{yÇT†9ºğ	ßsÑæAH‰	¾mS3«Q%Àûü-E¼©ÓTšMDF#»ÿƒWËwm¥…ÀÓá(çLùyôx‰/I¬˜~´«_d+4Ï¦ıK>|¨ààòy`†øvë<«È7vÖr–«»ËHşğøqN³8:qˆ9NE¾½Äü]W×@:`>Šs…iQ~C.'C)Ó´İwk{(¬˜¾'µ	€pJƒ–AñÓ$¨ÙK]÷¥ı£»®><©Ih§vWâãõıåÖéö¤wé`ö±îõVÿè.us2mvø‘aO9G÷,şY…#–ã%†Øyİ2®æ2ÿß ³^pé¯1ŒÃ|ËB5[/µ8/­Ÿo4=¦£èTÃNÔÌíny-§2Óq=µóMÈğh‡Ñ[d&êél±«Çì4,¤mÚQJşjIù- iK˜Sh” @ãJ<ïéÂa¢]¢lu¾š’Ëix §=ÛïĞ¥7“EN›®–ô´¦š×]phfÈå7ó?¦è¯°1™iĞÔË:ü)Ó ŒÊ'Ù?%§şK…¸‹n0qÁÍ„ÿW™ÆGÙphQht·­³8«!cÚ3L`¦øøÂË@³Oß:Lò€;Î2i.Œn‰b0o—Ô9±nÈ×¸0rš0M.j>]:Ó·ñç  cšLzTIÌÙnˆ'QŒ´×´TÒ0*OyåONŞ$n<Ğ7êI&4±¡{²+˜ıaMfÎÂ/¦Îq7“™¬-M¨lwÀ¹Åus)ûæŒŸ»Á#1½Õ‘ßIÒ Ìu˜“hÓFå-q%5µÔÜŞ¡¾†Ö·±Ù·I9oƒ£ âÒPVB}HÄÌsÂr,g.
vÎÀÄH5#rœ]Ã˜#!¹~Àä3ÃqÒrõx–n÷“Şá²Ì¶AZY¼ï$_Ğø1Ìç8¯'äŒP&º;ôï7‹ö<Ä,Ã—2>¢­æ¼Ó—øCx9µ¹¹„vÆ›í3÷„™†–1ô2ºpU°jÄÌ1ğ¹;Ap†¹ÓŸ"™¿@¿Í>ca€ïJóŒMó¬óÂ4¶ìV¹'qzõ</Ó4ù<Óâ(‰¢$‰¤(Š’·é¯Ã|=½==»´K’yR×ä9ºÂ–‚@öÅMv³°U‹Š›ZaÛnsJıÉÍ87¿Ì4›gø¶ï9›iš¶sø,›ñÙ¶m<7×·û¤k›Ûä:Õ±\×².ÓÅjY„b±XëäØ>ï÷–s9š–å]NÎag0r\—nY—í<ÏuU'ÛÕxmŸ°.–ŸmJÇj]*¥ÀyÏ
lïÄQIY¡q8º$éfÅ†5;˜œï›Ü•+°×µ\’dÂ¾ã·ÊmÅf‹©áÿ…BÁƒëÚa|ÆÏ¡¯kĞÁ³?…şë:ãëP´ Ş÷\Îødxb;~_›óäÏß¶ë<¿aX–í}¶s}ÎoWkì0¼bÛ:,Û+2™Ëû¾¯è´zÃ0,«Èxtª¦ÓY%¶Ó'¬’ËÑ ú®õLúï\ïáÜìEş»ö·Ë‚ûÖïîtø–ï’p£oAéoıÇ[ì™âß!™ e…7t”…Cº‚ÀÃR8Ê³‡¢<“[v†¨Û¹,ÛzŠÈ¶Iø’{¨ö ‹‹Š\î®Õæ
‹
¨vånØu3WÔê±V Û]äÜ‹Š\©",Õ`ÎãX¢ÑûSCk+L¯u~sâÇuM|$hZ—ËÕ£;û|$D­'&fµD.÷Á]Š‰‰R®$ëhb®íœı´øàº l{GÓ7„ÃèæD×¡sÙ;ˆÚ‘o‡Ü˜Gšvxp¿íğ%‡|'nDbkÆi\´Å…Ü/˜xiÄUD»$Ú:sœéSÌ54à*%Ñ´í}n``0ïq!¡d—L]¥$Š"(ªFsĞEĞãét:‚çVàt:G¡ÓápPt]WìÍæ.kº$éfeÖ¬ĞôLŞÏ²šé’$Îí¹º®ïŒŒÏP	­Ğ5FFF(DJØw¸³Ğ,4½b³°ÄĞ4ÇI;zÆ7ğo.‘>·À8Öét:]¬;Oİ¿N·Ã^Ó­zæ®Óí:]¬;óS·—œz~êç~g®ïç)ÿHI˜pr‚@3º -*.*,f‹‹9,*nûq«9¾¨ +pihañ©
Âeó¬VXXÜp·Ù¶í:wçh[Ê­N±ë
ŠÏ§~Š‰Ä„D]Çºº'b$>	
Š‰ZV>µ*1ÏõûÄ6Ü}³İæÔm[É""d·a?8¬NˆÕé ¾÷=§;¾Zínzu¿¶mã©J§ù-»sõVqÏiš¾u¶İ|ÂŞÚfëb¼i]=Ó*Û©=Ÿ³
­¦JãxÎújE8sQ· §*mæé>ÏøŒ/ìêÂlâª©ëú~ç7¾{UÒ4=cõ«;aôùZídºìNmšJ¥v™Ô—:SO§Óáx:ÇÓá(Äp:ìp8Ÿ\.ßlj¼,í’´7ü…a¥¹ñ²Ôè*öŠ¬u›MIŞ·†e…“%ˆ·²ÉÍ¦ES¶Ì%Iòx¼–‹}ãå7Ë?K("ãÎÀ¸ñPã3>ô÷ƒ0ğßW+–ÿûfÉÈÈ1B?‡î}ÎØ÷—ç¹ÚÙTVl,ñ¾‹óİGÛôoiÙØPÙàhpàø½¡opè:U‡ÆjŞĞ˜y5®ïµ®ãhiié¸5x«•ï«YÇu–yçñô¹ƒÇ²ÛªnµZÍ+o‹ºí´^‘ñ<`Ÿ«•ÚFQ1%™’EWŸËÚ?¯ö;íõÙÛ9:?ÿÇc±Ri_4{A..--ß·x¼ıÑ=“Acuİ°øQ•mƒ/ˆâàÛ§¢Qz]¹€äŞ­Åvã%|ò’ÉúçÎ\4Ö3¿VÎåúXØ²5Q´ÆDOşhBKk‡â_lö(Á@¨J.¹dŠà¥•@Øö(+#¦¹Gá‘–·+× xXÅ¬G_ö¬rİÙ££Ë~«×£«Œ¦^Ú[‚Í¶²(¾|¬Ìm¥±®Õ‚ÀT]O‰5Ò^Z§Voª˜”}‘8„œôœZ8•Jû,f$V;}ÔÊ\éñQ¥%óŒ (iá &sø&G… œŠ–” $^Fä’|!2ôhDÌd4ı'ÿ#Ê÷½˜L'p$G„ßI•ya@àLß71f …Ê|#‘Ñÿ>DÁdFï…%£ğ1EDH%–ã8‚FW CB–$I’ ²üçšM©)Ë'Ë’£Ñl6šr#	Ác3äã^ÿˆ¢Hş8Š"9ŠbM‹šğ_üÆ¡ñ Šâb©ÅñK‘$É²|ñ=JñôdD"Ñ‹<DxxÀcô!ŠßèÓ?¦¦ç9§ÁºŞHÖÇ †ohÀùû†{fI¶Í®j¯câË]ì»³X°CU=3„s‡²)]¶c/Ò8c®ñc}ßGcc*SD¡N)Xõ½,Œ'«Êj?¢¡ßùÂ1cf–&H<Ú¢lF:X0ùèªÜÃeşcªôıøÁ¬k¨Æ$Ìg2",ÔÚL´¢0#¨ê$©YI:;AÅ“<ÍFT½õ…M“=?$pl§êEß7v4Î`6˜ÍBÿ1#q úè}  š‘Ò‹àË	)<HˆIH/–|ÈX*Ÿ	O6¾RI“IøÌ	éŠß÷e"è'?RZ AäÉx22:yxƒ7ø|$LÙøyU£(Š' ÁLù$yz±Üp6âÆC$7&cùAè¤‚’ƒÓŸ!M€#CNö ¬ÀÄÄäML&¦˜Ltğ™7õ"œt1#xx ô8ñğPcºŞ€^×
è+Sàƒ®Õ(PÁªF£QàoÚl¶Ìì¾]÷”yÙÀ$q3.×\™Vë™äë™-0Ä²,x‹ÅJàVø*•`Ta¥(F&JÉÇT0Š0v^A h„@èûæï%×3Ç””¤:âàÈ@À€Fo±H@¤­¼@7@ƒX£gı3 IT+HHF³bÀ2ÒFg@hEØåyÈŸdÎs «€åd`…A<gT¨ÌÉÛ/ŸÚi-`m¥*`PÛ+›*|p6¨^Wô£g
Xéô@ª	‰aha† z¤~ùÈ’$!t>sq¡r¾/ó}å«,Ë’¡¢¬¨Ğ”çg2è÷i4$…‹‚Âår¹Ì††»ğ«i6<CƒÉÀ`2˜…ÖÂÂù	4¤°ğ




‰	•G¥zÇã‘HŸÔy p<		‰ÿ¯C:52hÆ×éDDDDDD˜DD˜˜˜˜<˜@@@ŒF£‡ŒƒCfô¢†‘H$Ú }ß· êà00t˜Çì˜fçëˆN§ãKb©4>gäˆãø¢`–Phcïi
œ§Ãé”ÀÒ+K%0CğÿKÏ)q8œXŒó
 XÒü‹Ãqæ¾/‡ã~Ìåp8î¿.Çu9öÒ›f3n4ÿj4šß˜4Í	%Qz?FÆb_ş«üù½ï–±/c%ù_–äÿ—O~ùÿ1”÷í½/“ëYmû®X;¶.Í¿1“FCº¤æuµmÛ’m«iáÖ´Pr]—$[ïj½ë>	á[ß¶ŞÔz·E>ªÕ"IËu©¾µr´ZìÿjC]_µbGvä®~ÔéÔzS‹}“éY–5±Ï>kb]TÉ™V$«ÕÇŸˆĞPÏÅ<Æ¯%¡•„dõ%«’P¨¤$b1HB%¿Âè…HN$â¯ÖŒÓ—œ``Ä”˜¤$Œ'Áx01H£©gv¨#=sD,)ùÆj„DBÁ ‘`F00F@œJP>MW§T-­2FJJJ2jh|hFÆyB(y‘‘’†ˆˆJ‰FˆHFˆø%!'zş(DcCC#äE@DF$1DãC44F¢ˆFÉDCd¤1ÒF"_B)!K%/²!"Âñ#ÑÇƒpF#‘	„Œ@8PH£‡hÔ1zÑÇ8âø‡Há Ÿ$ú}p|Œ8>D"‘HD€FJ¤Oô xİ‹<@@ğuxü‡‡( Ç'B)åˆ@¾¤C$êèytxtxxx¼@¤Ÿ
àû<Dï‘ùÈ˜Ÿ(úÒÇ'zôÌ‘H "ø¥‘XzQ),•@_ø2™Òh4â`t‘`õñ ‰DÒ<ÏT*ug*UÓ)ôå“:_t‚: •J ú@QôSèy–PäS©óDÑÁ/©÷AL•@°Æ”TßÀ€|Ï•1+Ü‹(º¬±âõÚknF“ˆµ&&((^®˜Dë~$\á,¥˜øÀ^‚5J¼`+W;‹ÍZ­ûr[–ÃËbµ HÏ”õ:Y¯C‡¯"B–F°d±8&{Á\¯«…µb-˜*M…©×iŠ)œzâ+†1†1<UÙ™¾`çKa36ÊÂ24ÄiÃk!>ÏóMSÃDVÃp|Yp)¶/¾«GÓé((¼ |§Ã©Õh´öµÙ¼Êò•ÉJ²}M{{‘ê«|KÍ#ÓİNÍ.UYªyÛ·,IòUÉW!İfpìºqª÷µÿ¾mûŠCñg|è[ÜªcŒÇ¥©­mA¡PFv¥`Ø-½ğ^ÁÚ÷KÓó|Å«Õ+[½ØívûZ¶½^=8MA²ô|Ù^¯vÄql;G˜Ìº‰-,«bPİr¹Û­¦ë›-v»¨ÈåùßŸ?F¢İw-oóûÛ»†‡ğĞ³,ÄÎf÷ì½*ºU øŞ ®Zãh‹¦ƒó¶Oİ‰µş³×}ûú[è;Å¬Öéìvö­Ş>È‚bWUT<Ëâìlfñ³ŠWU´m;£xê²wµ½Ußµ¼İÑô›†ïntgmv‡Öè®úì,«Š°ïİ¯ë§ÚåõıúÎ²9+êèŠmã;{W×+ªÚŞ©Vv,Ëª6hëÖÍPÊªum®XúĞÀk€€xpphh UhŞ</x\ìİ
îiiùOìÃ*ğ^ÛµJË·|§e“ëxşºİŠ¾ß¹‹-®Óéò––üÆk,5VKã¿òØ¥»•Ş}ÛŸ»èt¸-¸.öÊ¯ìx-÷­KK ¯ä+û­Ãq	tx¾¢kii‘`ß÷–™Ë}ß:›İ©Ìx¶J·Qœ¥mQiwû¼k–Z¥gw æ4rê-hP)†BÁ;)†7¦ì¹Í6Âz&ìõ¾ÖQİğQ¤¢äR)™çd8R|w—WİŒbÌ%†'ˆ®-ª)7—âR[*Ka/”¼Â ^TåÂ˜ Lªª(•ùªzs¨”öN)Ù‹³qÙFİn/N¦¡¹­7[JÃf³İb¯œÃÁduŠ-§Ød¹~Y®kWWG½6µÎe j]ë5!$§@¸î3n\.“q¶|³İrêï`Q§d÷ıâyŒşuªÕ[FW bÖõÕXÜë}§n&«mø)öêä¼–m]½®{}Ä««®ŞºÕ÷¨u-S÷G·êt]WI©ªº¾;*³KW}¥Ÿƒ®¡âD¡Pv.—bzb<äÉãa0I$ÎãRîpûív€¿‚‡£ĞÙàßÁ7»|ÇA1»õí>$	Ş¸
…ÚØN©[®ëºî}¶n§+QoŸJ»E·;ıDÙöiÅşÔ-®ÙIÔ”à&u]………EŞÛ‚B}Öü¤ê4§ÔN¦ód,õ)EÕu½ëÕ¼—úDÓóÜ¶½ZÁ³Â¾qÏIú0ş#­&Úã¬gÒm‚HkA(w‚c¾Ö[—V]®U˜·ğÙÈÊì+[<Q,ÕÈºœ§ı {B¶&²3Öu²ğ(í‚GÛŒS5 æd_Ìï„¾œH'TÈ9b¢ÎÓCİù8_>¨Ÿk3‡j¶¡Q³qvÑ³Ù®ÁhKoÜ¨T†áw™Õâ™­±p]Ã ÍhøÉEqÑh‹B¡(Šºáœ¦i{†kÖì®ás¾çö]jO-…Õ¾«uÍ mÛ¶Ş¡Ú<ÇQùîO-ZGÓ=¬¹¤İ®Y=³ë…¢'=¡öŠ¢ög%%¡CE (Š:±ÚSË>­\®ó¤BÏó<ÏÓùààpÆ§eYÔnš†OhU‹m6

äyÒÑVh-èl†"cHbrM^Ú{{jÏµ].T.çâ’r/¼Öu×Ç[ÏÌAğ_xk¡]n¹Ø(ï0Y·¹á›ËÆ—Ë‹ë‹1Û%F“ÖS7—ÓĞÅ¹6Wª0|zÕ×ŸÊøôUW˜5MÍW!¤)õ¤¤iBHJ…)¥¡—ôå†ßn6~ÃÉn2h«*N}_ÇËG|o2ÙÆ½n|èUãÆáptÃaò-7×)ö-WßÒŞ7çò<Ûğ|¦e³MÕ¡Ğ«jˆa¿sH·†@ö
ÒÑ´b¶L.qµl¾Ñ÷üª2µ^ßWWUÙ\×ôšË^=eÓ :SØªˆ¿õZA¯;UUWİ¶mzSÛîl–éä¼–m]­Ïô,!±ª:UO}ôZB'ñÑåªšŠ íuŸi>ëêˆüuÄUšŞS­“øU‚^#"à8®#S1[UÕ5»ßüM¹ó-ÃÓÔKMÓt—Şi*…€ppphxppxh Aº†ˆüáÂíàĞĞ°’k±w¹=%eî}¦izLsÁÃÀ`z6vÓô00,˜¦ÇƒÛáöÛ÷

gó¼ïğ8œÎÏAçİ<ıî€b>‡“ SPèpXlÎ}ßøFÅŞ°¼®ë*+¶Û-óv²>Óónf¹5øM’5ùµ¦¤K©B–*{M?Şr“o³ğlİÖ”ÚIRÃ‚³¼^ß-t©‚«“à«Ü¯ëºŠ†^óº®oz÷îtÊŞÉô™Nëyş~^ùæİh¦ãøûF™yô}à†ø} `)€'¨¹ĞZftŒm²Ìkw—ŞÊYø
T¡èº‚ ø à[@,w‚qpW½H.?º€nË-aJiØƒÜ˜ò ‡£Q`»±´	âØe”{&›iáñÄ–Ş÷6ë?êb—yÏlÙp\¦Ñ›N"„4™FLğ0"J)– Ñ“É Ji*Eq=L¥PPPÅÃT2‰ Ğs‹`|½ecFL›½À¶m¸Vy¸F£Á!0æÛ Ğ>îÀ¦Ù/ œzì¬$Ó4hÛ£öeÁÕ1`±>.h±ÂĞjõa¶V!*•èU¨%2#´<€ÀpŠúiDÑ/€Buè¨+DP‰¤¤p¨Ä”¹±ÁyŞn$'h“eY#t:qpzá “É¼$dœd02 bè0.3B„‘`ü®!DâÂhğHüˆÄüï\Wöç¯Ç°ªjÂÌÜcA5•Åcªg¦©˜`¡ÓgÌŠñiBÅèúÏ{Ÿª££Ãd2©62ÓÇÁÁÁÁÁÁÁ±rp¬ëº~kŒ$•J‘„a(…b``Œ„!‚ ˜‹‹?…§SHEF(((((£0I!H211NLB^F$Â¡ÉGü|>ŸÏçóù€Ÿ‚`)F€¯ò!J²„€(M¥ª,I²$É²,ËÒÁäÑj4¤F£yX¿,Ë’$Ë’$Ë†Õ£EÂÀÀÀÀÀÀğ)35B. F@ŞƒRPP8…”%çT¾¦ÔÍ?IvPÊY’eI–äEC’¤¦ÔhJ“RT–eI–%I–eI–%Y–&u)–eY–%«,]Ñuİg¹®Ëz×e±Şu]–ûî»,d­2pU.x¬XÏ²0Õûª“]M-öªû5¥¥ç«¦VÔû²Ê¤J=Š¶4ÙG{U©„T(-ÙI[*)9Y&mú(’É	
	‰‰%™ F¾H‹dB2"}œ˜ŒˆJNÈsõ#GåCBÓ»¨ñ„ÅÂ3FAG¿úMªóĞ?d%şxÒ>$D"Ğ´h!ğ ­>D“j4
ÿL¹¢Ñ„‚áû.œˆÌÖ=©E%/'ß“@‘ğé™¥	…¶"¦Ó)Š-éÅ<M¦Şø}¶â~gû&m&¶|b¦3 ø 0s‘^È$ç	ƒBÑ4EEˆÏóLÑ3MQ0(ŠNizJÏú¦À ¡?Ï*ÂH‚òAfç†T¤ï#óbºŞåz½FG‡+u½4\"‡›êàĞØØp].—Ûš½f­ÖÕ¶Üg¹.ŒÅZ=(#ÃM]Z¹"F*#År]7örÁ\+·ûW,&{½\Š‹‹X{©Ò—ŒÂ‰©‹WêE¡+*ŞX,öªTªKÆ²\Ø*Æ®T0vÇOúy_|k#ìEXìó‰ AUBbÓõMAÏ*ÂÜk±Ï-5ñ¥`®(‘¦?ilŒxß—æº.D­à©¾T14•±ï‹uO²ğ‚áCƒCÃDÃC<88Ìfm»à1=ÓdX0M—«ÕrÕU¥Ñ8›kÛ¬N§ÆÙÈÜøåÆ:1…÷U£Á6 ‘ÃQ]·Ssk2ÙëÅù•ór7µUV{˜ea2íµZÉ®FórI’öš²”a$,iµÙ\—üUşU•1í]i_#Éø5ÿ’KÚ‹fK½ª»®¤ì’ëëiîËïûÒÈÔsE˜LUƒU¶p…ÙXÆ¾ ,£q4MÆÍ¶8m·Mƒsò-§Ä7X–mÚ–e™¦Õ¶ÚFÓt=ãì8m5'Óæßâ†ŸÃ58–Áµy¦á³ßğmÛtÇµÚ†Ó`Û,Ãrã´­Æq¸®íZœÓj8¯iZÃ6Nëjµ¸®Õ4šV«ë_;¦ÉdyÄƒƒCCCîÎå))½V›±ç?¸w«u6qgÃá<oVP¨u8s6oàØ–Ûö™¦ò1×J®ı>Ïq¬²×b]ë0l«Ğ*¶ÖáğLşLÆÿó‡j»wŸkª]KÅ2ı–á´Z
Óh´í¦Õ°1AËÎZ­P¨q‚	N'O«p»È[¤´0Ã%‚°@ô¬úğ‘EÅ¨g¯èñ|2€U¨ğÑÓÈBÑZ&Di‹bÙ‹Xé‚riáí:œ[€»Ø·–'ï£Á›¿ÔáÄlUÅ©¶	TY
K_î-]]Ù}'HSn,USî$©´gÖ·Ü-—
É N¾İln¯mıÆe·­ÓÕ{J§«*®’¿w¾RäoÓÉr]ïRº½òj^êËÕu}_™,M¥kNÍ¥RRÒ‡SS·ô¶ª6[J–ÓW}×”L–ş OÆ×‡¼†kùÛÚ
"šÈvÑ™½mi¿°6®@Z´ôIÁ
g¡ k«Æ“¥E6¦€­=xÎÂÓ…Ò@
bÎ³¦àåS‚9{&şõãÏkÔ5Şâª:nëMÃÆcÖ®gµjC£ViÄq\ßtÎªJLÛ÷ŒÃs|Ã…¨„ª›¾³ªa¢
1…T‡ d€à Fb¡Ä*Å !À € d ª±Á`&Úsö@L¦)sì¯mÇßş
§Ë`Iô6^oÜFøÔ÷ët¿(³èÜüÅ–ú-œg×j¹j”}b­–qt,qóÏÂ´4ù˜ã.N.¤á•M“¡Ç-‡Ó¦}äö>ÆÍÅÛ²¿â—0çâ>ƒ”	ó`¼¸;[ó4SÆ¶`Ä{æßw“Q…IN¦>®÷9“Ã;_£ ™™¨zù±+JÇ/zˆV+§ûq©·ÎT½Ÿ¿42r\ac »À8]?ş¬xg@D“Âtãaáaàf1wÊÌØÓ5µùÎÆzkì0qç íW3zFsOBíYæ>³ªİ#Y+NİĞo‡œÔÉ–fL5Aìßç:±Ÿ}•gQ43(py7ü(½Q	È ÎBşÖ|M&+"T&T4§ĞcÜteV ‰PÆxü«5ÕIìU˜d#ØË<ô‹—éáæ2e¸Çç¤!H#­yÚô´šæz8èîÒxùÆãy
ğ\Q‡}œÌ<Ò€ü5™[y_¡íØØXoÚÊ›	ïÇ_v0è³kó§Z®Ÿ
6GqR5ÀÌ(D”>NrYcÅæÇ7m:Á7c8}³œCgDm*H¨Ù8MÁ”1Çâóf”…C"WOkRïÒøÍfÛüãñŸÃèhB:ÛÙ³{Bp¸ø¿xŒ6pf²ûxüj # ¿Û‡‹Jp$Èš=Ğ %!2¿e8¸sq²—clu6á‘çX4t8şU‚ÆÙÁ¶1ùc$Ş€ Ï¶Çóç¶È²zNœÎ‚wÑ®°lêeÆiCK=xRæäİ§Å‡Æãhµ·´İXÍ¤ëm¾s—áé—G"b;Ç{=WÚÉ7Ì×çºº-0-àÄJeS§ìe.í#µÔ"Èç°šÄ\»±Ù;—ú€tÀ;}òª”Ÿ(áß¶çz)AÊ¨†9’î[-”Ş´È»FÍOx&\¦;„$*<SKé‘W„¡ZØEÌ{OıÇsî¢u‡Oâ”SS)o×C&7;#y$÷¼e—ÜUbg„8K~›Î¬¸×•X¾bgïĞbB.œoUNà(@^•NR \×0£C‡ÛRİõ¸÷¹<·j5h†ŞënG)0èŞhïÄÀÜôùmo,‰+x>£ùñØ—ÚÚ{¬;Dî ÁriÊ±O]‹…aB‚é‚ím§t¢ğÿb²r# ‹+§	,ªEû¨§ì‰`ş&±À+é_1›9.°òÊ°ÏŒ&tæ¦‡1®a9·´Øıïƒío¶Ò ‹².¨yøÁ&ìÿŸYïİÊõcÔpŞÁÿìï‡©&ïÖÌjuÕ¬qÕgİvÎ: ’³0ƒõÎ€Š†?ÇÇ`ZIz-Õ±·C5FÇã£êŒ5bvMÙ{èíëp`-(æ¦fÑK8Õ)M}Ÿüÿ°´sw»<p6~“f\ÍIynÙdïs±t™ÃñnõäsÄ¤hˆ÷Ôüš©ÏOÆs~üÖ¦»NÇ»Üd'}/¦äıîÅ’SƒïÔÄ»„àğ	İféU‰çÊ(?LŸuLFhşúÈå±ÇùÁ;OÄs£¹‡‚ã)±5/iß±šƒ(ák®´ÇOÇoo5xÆŸ–Ÿïy A*`f’Úå¸¼{¯«“Óãó(FS<­•ƒw…Â¶û®%Ä|Îu}y\ª;Uó7"¼+ŒÜÃ½|.Øšîc×P’üä¨şÍÓ¦äySÓñİ|ÒşH
À“Ï]ŠÌ²ËîĞ RÌÁscÒVOmP˜ijC¡¡»]İü|ĞGŞ6ûïäÊöA‡ãùM÷`Çâ£üSpƒS+ÏÃ·˜nrYÿßÔÛˆicöc<~UtJezCîø8U¼’L Ü²ŸËzJdÏ˜8jÀC¾9%?N¡ŸÃÇ‘¹[ãúáx±N¦2€–²O¾;F×c$»¾áxô‡Ñ*?˜rS…cx ´rt%
7	íì5G:®¬7T˜tjÃ#gJ¨‡õšãh|i@K÷5cÀw„V¶Àâ8ÆÔî]íJ!ıo`y²…•3Q¿âÛèíÖ‡LÜT(r†"Ëáå<G¢ÃkŒÏfNtè-â‚hÿú}9|ñ¿BÂ£ê¥¢K}\ÚVD¤#rnOH7ò6¤\¾Ê2d5£ô‚{|kl!Óe’[5‚ÿŒÁ§ÔE[wÚä¼Yä–É¨èP£S´©GnÎ äò®î”Ì`!†I„°U(æ²É™uï»æS \V‰u>æ›ÁM/F„`ª‡ló\\>TT>ïç‹‰ÛaÕ©–!ã“ÂQb²è¯İ/cŠ2Lø…SsÇ¯™£ÎÖ‡„”…qqÛÓaŞ	èÇóÀ Á¾…Èñ–L›tMRt,¾®s£¾k.¯e-gNªé(àãÙùåôâ¥ÜœLÿ\J£c]x¼ÈhŠ6ÒÊ^XŸg_6ír&	á#·Y}0”4<Ú=44T‹³8lá6“" °fo:h4U£Åœ!è¼Ñûc+"ÙªÅsÎ›Ú—6ºÕÜáU"„6é·`xâğîŸ-1üºˆk¤í¨1¼Ùè¨~ÊHâ. p{ÓÓªwÿÑh±ø'{â8¼ºØxÖ˜OChWŠ4ñ’)¨ÇzÒ Cs’¦¤¸ñƒI¦rPk´Gv¥‡AviËˆêÇŠ†“Œ§dÇVèØéøGhO“¿Îˆ2N5x„1»ÎäÇ24’H‰Ôwâx‰3p[ù")î¼’¡Í‡ìSÓ½ Ğß<yvÈˆ«hÁìác ¢ê9Îñãe)`–3L2¹ø]h±‘ÉÒ„ŸÔQ6d:•ÑÑ¼¦o†à¡`¤Òn“>y‡Õ…@˜›é™˜F)N„y%.DÎ67\ó”[u’é}Ø<”¤>²
éÔ(ù(â±o Ïk|ºÆN
àÉée(ô‰öäÆ Aˆ}š÷LYª¿şĞ•1
øh&›À+?N©F’=•‰æYiv,2åŸ×T!4CŞf ıò¸M†]‰­D7¨¯sXSaÑ1™Îı¸d¨vÊUı#«ÎåZÒ\n%Ò‰RŒ“&Ã(£‹†J®»ÉG}Òdƒ?¤‡ÜuNŒ—XòÇÅØÌ!‹6˜‰Õl>”â
M‰È¯@KF¼Â÷›–c¦¹†¬âg²t&FàíÅ®•(:ÜæúeøXjÆ"CÌšÆP_µRp7dÕ›İ|ÊÊà†{èCi‰QcÕeÜöºNw‘KÇÜÓrx¨ÍñA½(÷F\–‡ãÛÇYäx>µ5<Û,}dP™Øş…¹–&[•ÒûR»–¸Ğ“M=ÅÀq:¡SàGO¤z-U®àó§!½'9hÁYƒÿW‚”Æâ°Í‹ÉÚÓ¶í¨™ñè#ÒxAj°ÍÍiØæ¥_fÏÁÕš¶Í‘Êg3¡lÁÚç`Ú+C*†ëthûÁ¶Še“ö‰5gdAzD’q¶=±=’uÒtnuì5ÅD³^)ùPà(4K^Xí¿'t«‹ÏÊ„]Àş,Lì má³fÂĞæ]g?²>ur‡¢˜ÜXyeÛPƒr£;9låˆ4°à×$„~=2eÂT*Õ¥¬°yÚ‚Ÿk8J
Ï/åäñ·R I4tÏ&
‚™Mİ1på:leê°F
-²HJU=Ôú;ÃR•CRÂ—ÎU¿ië÷xÖ²‰aËŞ0ÿ¸TÔœT‡ÖìÏH¼Ú€R –7ÆtÎ¡„é!C7óà›ÏvA˜EëĞ(Ø‘‹¹Ñ¾²ã-7+:×„vgYÓJÏá?ÂíÉåÁoñ”‚5Ùã‘å<®ËÄ›êvğÏ²kF·[ó‰i<+X¶ˆå™¹ƒKek˜Ğ¾f	º£ódšíI“&t˜ªp—©3¢“„~ß\ÎÁÜÖu’ïì–ìJ[Äçİ­XÑòèÎwzv³L>Õ6GĞUá·Æè:7]2’¹Ü²È‡“¡©
7¤³ÛGş1.¤w–óp·49U—º7núß‹*:éòÑí;[†ªyP­xd:8j&nt`¯IEÈá	?…[>LÍĞ†:À,‰Àu‰§%ÌZéï—!zÌ »³tÃä^'›!®Œ§êù÷‰1Ô™Şo®i[i`®šõIàÇÃ] <c>ÍyÖ«ÀEğ5„Íy˜¨¡7.¢Ò3_Ü¸§`òMa½I8Oê0š0©Ó¦˜‰ƒ‹éc*t¬:æœŒËd]â´ò‡‰AOãKû=Ñ §N´¾‹¥|ã
>d‘ †­ô@½ãQ®Â2³ øÜÔœDÌ¦p\†ÇÄ$H²%£˜ÕÊMò™¹ÒWÚSk¢”P‘Ñè	QxFi>÷<º½
;Aù†Lgæ™’rlŸ¶Ñ9îà°÷À}ĞÃöyƒ·Ô67¼Ş …“S619¤÷cÜí>Ü‘½ñ—©ÑËâ¸ ;· 8±zNh_uzÚ“×¶täÊá u¥/ÆĞ½!ñùÜ>gµQ|OpŸˆ~âgÚAÌz<•Ôáöà4±L`5áìÏ'êëÃ–¼Í…lpÏ'=· Ä è¢'#M?‹Nœ|pŸ¦[øäjrn‡gF&É\Èd|\/ßıvXé¼­”9ÃÖòÜN#ãĞ³¬ó<¾Æ£ ¯<=°óšµ¬ê¼áòÍé¸T!M–kª"6IOœä°m‚³MyQ+K’Œ·:œìÁ°M{`–ãvö”	Ş½vÍÃ»Ö„NOÇ– 6ÏŞİNµ¸ÒA˜]´G‚9Îœ8¶½™¬I¢§¯ˆiÂ%Xíšr»~7©éª>æù²ù1D8Å¶ÎÂ2lãi)1J”'àZ2Ï‹L’¢ÖÌÜvlM	¨tÌÎŠy«)9«İHÙ¹5“#qyMù&…b1Óy{S®UpcA’&O/d«ñ:¢LÆêAì‡I¦QWõiûú¼oÍÚŒÎ³3\ozó*G-(;˜»DfFm ÇŒ‰“è¸hnÕRx˜Ç"~l1ı˜§ê{Ö²0½"½Õ¶9""º„¦‘­¾;ä ‡oã!Î4è®5ÚáÍZ<çj>´C37NÌ8{<$­º¦/ëÌ”k9éÒ+ÉÌD0µòz<sÃæÛäõÜ6oÖSIæ†™ï œc¤…ÀC> £>€Á•‰fÇĞ
£l<ãlĞq“N­áğ‡Ö„ÓüšcÛ_'œpùqó”sâğ8fß¿YÃó#Ö™ÍKÖ 20éh·#ëXZp€#¢‹[ùÌÛS³9V¤SËØøºÉ%¸V¤?kãd…Î›–“~Ş2ûm ª¤O[³LÛÒ¸€wÎã½É2jR@hj¶IoX}ïS•hÃ†afhe˜Œ­ycx‘%Lmÿìü:qÖâ~e¶	ôªA²z`4µrJ'·4Û
áª7gNgÉ†õt	†¬o];®Qæã }Ø7úc{Á×üÁ?]’^‡øZnlZ¤´Áe6Ûf€99á@=ÂDS‹õ†Ô…	úLœÚC¾V›¸,™iÕÜtŸM§xğÍq}qö.À¤¾ñåá;Ášá¹rî‘6j™†şüÒæ±ìC:l'C}Ïİ[àüı!SnJ³Ç¼÷ù0My‹Ï,ˆÎä¾Q<Ãÿòé§Xx›YSç¬²7Ÿå8Š%\Dõ˜ËæQh˜so~jêÇ4cÛGgn‘…Ó*Ó–"éÈ©Ò4¯ïÄ(µšïÁZEœ¦Òf	İ;ŞBNm¿S‡‹ĞÈßÀ'@3r:&Ò‚€\R#%nä_c¹Ó…()şì\‡4È¶éxø©“¤gñİü´P@È¼¼àîgØ°¼bBÒf€óV­ÂØÆtÿ¯§)¼6Kè†ñÔÄºL\îÓcn ãÄ…yàwEÃá³ÊaâôÂ±µs¸:7zæbš>ğCÍÔx„¦Ö ul5§Óèá†Ú"Äñ'=:‡G¥ª@¥ç{^õ}''Ö¤’íÏ3º–¦ÔEÍùZuÃıgA~dë0„7öÎ£ÈšÆ÷ÂnÂNğÎóú€<”;Fé¾­KÜxØM­$TL¢.b€.h;Ø¬¡ğŸá637G¢—)úÒaÊ÷ˆíÄFœ˜.Ñæ:mæ:ÃH¢c;™.õÔ–üLù
ºE’«Á|›j9z¢†·ÇÖŒÏ
¨N­Å4ÀÀ;I;¶jjê¹îÔA‡V+NbÚ.{’?·¤^êØìÇv&¢¿ÌÿömzĞ¡üU÷uRúŒÏ4%Ô
¦tw'	†éU‰¾*À ‡³Ã=õ÷;IØ¥Ô=tìÈ9Ç?æx›¯¦/=Æ%02[ßæÍ`ÄğœÊHw?æBÄaÜšÔ‰ƒ­™I¹bÏŒZŞ|3Ì™ zÚOúŒ 2Í`è<W	Â5ønïØ³A—œ™Œ?f¡»ÀEO‡¤âµg{ãŒÃ™vJDÓœ©{Ş±bšÂ®Úø&[<ñ;…Ãv¦mŞÄˆ2ïíãPçÙ›²~\ï{Um† I=îß4²ññÖŠû<¾­*ZÃËC³-F×‘–b.¥€\æ5¦¡¨ØS´x4ÒàM>U-†‡¸Î¤ÍÕ"ªO}Xç=Ğd=èKÀõÙãYH¥’:µÖ,cşf=uqçêoÚäî¬#¬ÿãPÂ©pŞ<ñHE$ÿQLC‰†0¶&¤«tĞ¥˜ÆUçlJ¶…´ã…Iu95 T'Ã½®¹H.àÅwà|²Á—Ú¬C9Gã;C…Ì0v’›tÍ8v*ç©5J`®óN*li$Ç¡´A…ú‘lŸv†–‰-ä1èãhˆÓ^ëÎ3¶;Ød:”“r(gKat<Tådóİ]_R¦:ó>K†ä:N¾A9[Œ½uæğ=PÇP„Qÿ=ÌÄ¼Şş¤Éë
œø°¦<OıÙOÔÅu\ó÷®ª–B’ 3F)3i`Ú3¤…Í­İÀÇ[7ÎD=îÁR`…¯(i¥y« e(§™†¾Üà\DöìÆÆHê‡#8Q¡ËO6lxŞè*+p·Å¦.è†Ÿ[Ç´ïû= `š–µL£‰¹Qú¼Ì_aöÄ†ö1õmY¯"=Ù×›TÆéqT¥cšrOÃüœ°‚y'–9åùø÷-GµystÛä™šQØ ‚µ!Sî»Õ İ>æ›JÕúD„0ı­ğSCv‡	iµÖÀ[Á.ú><	°C"—$D²0_€è|êÏ%Q7±Ù O¡Š¸æ}¬ Ã»4#­»æƒÆ/¢¾¦VÍ5
3"ñGö–b¤ˆá”¶yùL™f~Œ0ª“£jÇøê2\Z=Ş7ßX(o<ã5˜çÀUÿøÏí5ç{
‡ (4{+œ	J``ãÈPã&ı‘ÀZ9eø°9Ş2hÆï°9ÉÕLÏeììÇîQ‡¯sĞ ½ò?c…ÁóûYI$=/Şéí<ä`ˆøB-˜›¦ÎÜ:úAÉ†Æ(/‰Q’Ÿ&Ãô‡÷¼µöN hÑÍœ5h>]{%¯ßAÂ¢ÃfT¥ƒ„Ë &‡””p“éµG*@æt¸¼ë¦1Bã1KrğÌôéÍ£,Òc
Ñòp†CIM‚›òarøœŠÎÁÍ‹ú(aĞçuŠ3Î¸rVš±A:é;9ñƒÇl%iba‚¨œ›xÄ3<f>3Ømì|Ÿ™JÃ¯8ØP#Æ~J*””Œ.?í ”İŒX¤,<èÆ	ª°»ĞÇ0‰]ü-ÕÔ:G2V8Ñ?:Px"ƒz!e‰¹
‰0R8ÿSšõaùÁ<oÄ¿%¢£ì-ÃÈoFÌ•£ajaZcW†
İÑ˜dUäYÜ8}œé©@Ï”ĞÜØù¹‹æ Ëïgjx†Ùa:AÁ1În\º³2;qÚÃ¼´ç®Î×´çJ˜Ç]‹=íCARõIœE/«5ï30“PÍ»_=ŸøÇ–³ÑÓ¦˜Tä6ÒåŞ1JGûğ;û»®º­$P›õ<u¼CÅ‰D™|q$H¨ÿ5ÿS±N›ÁÀÍQÊÄÓ@JÕì[?}“¾.Ò¨‘ç“Çq¨21lvthÙ3Ëè­û§ïN˜FmjF™¶>Ù~yŠKo4¯Óy\(Ã?ilŞ°™i–ò»—²G£nåA%š~fˆƒF š¬´¬‚µ˜fd­f^X4[1?Â÷Å…˜©Ì„¤ˆë«i.~}6¯Oé>ğ—fÙÂüğëS§<h|ŸôıHIæCÍ’X#›³?nâ¤ë>$Ú¸Ó¦ç2£i}|åÆ¿†qÀ‚ğùğb±q<+ºi–pãØöãAvnˆõÈ1€ Î‹kòš´Lb‚â/An¬‹i zş7G9r|ù£´1bšãš¥hüÕtâ]~Œè]İÙÇ:9£¦Í:‰pé‘ÜZ>Ñ1KŒª!Ç„Y-$p¹hc)&Œ$®È½7›ƒãQä)ABnªó–[Ä ÂÎ<â¿g‰Ó?Ç.e§Éü Xª.Ğj×ã\3G°ì¨ímb—£½WòqZïa>Œg¨Ø	oPNF{Íğ@17=d€>
VÅq‡Ğã‹`Ã.ƒ4¿®êÖÉO5œ°¡µI€Ôà¥¿ıÀÌÈƒŠ>«¹e	.x—0©é¢š§_	4¹•!Y¹5Ñ–]1rÄ´ÙaÆr~=Êæ‡å£!MÕšÊÜ%G‚cä2—“ İAÅhùÛ õÎ3J÷Óş:Û;‹İƒ¨F‹|sŠéÄbÿev³—1xC˜‘¦ÛBwàç‡¾ ¬Wo¹°! gJÇwÇYÏA#5¯ëÆ8¥j–ÀmäGğó‘Kù¥A·ã l:!*¼§şc2¾5–1×n l²s–jåÄœƒĞµ}ø|ï „è·]÷éheÒÒ¢yiß ü14@şpFÖaöò$•‰ „Â8›!â°1tÕiv~Ìõ y¨Ş/fÆFä0øÇûô˜©Í,æ=Nl¤~ÆßMÜ)ï*‡|¥<Ô¹Òòè²}ÁÏ:vš5Ç˜tğ<g q´uïÒ¤‘õ«…ëW¦ş¾SÏ¶¸×Ñ¶¹†¤ÄYıXö9(êXP8ò@‹«aNt“·ô bÈëus9rÄ¼‹—ŞT(Ü!’™¶43¹¹íûCSŒ¸ğ1ÿv#<,gœ*=îØ˜šUx²İæD2k½¦œY#Í%ÆIõ9œ—pc”ğÊ*˜Ú@CÎÛİÌ Ó1ä¡É4Öœ¸„_î+yğ0’1ÈæTDœÈ©¸‘C¡E®M6Zyıs|‹âSEÃd% q›NØCÛ6¿?áLÉq€B‹1s_“œ½Ç~aG ê#³f èªÇÂe „šu,nî9óĞ"wBt0²¶v}ÈˆÙgğxî
„+ú“ğÄj­æ[‹È˜OS¹$wzW‹Ëõ9\ü’lşœ+§6æX­ötŸ8F2±Z¥Âş‘ÑÁ;„‡±]î¶ÎéÁ´‚9E÷˜@œãyS£c:¡€Ô›¬
kîÑŞtMàjÇ`Dƒ±Ê“‚¬Ò¦(svÈ2ºã	´6'Œ]fcòœb‹ÃAE
.£91,£”Áñê›básÅ;/S5§˜Ê…§ ÈO”8j`Ã&	ĞfğDávbëqõ9š'Çºšè7€‡H‹¯™g¥Ùéè6mƒ'vòú2Ûv¬pĞq½‚Î¶›J‰‘3ù”í ‘î£wGß<¡>ÅN5xè8nä?®P(MG™Ø³;RßÂáğ™«LšÚ§j™6®Wø@d Ï!~¦Ù[¢sv<kú	gÃf‚Øª‘hiƒ·©3=µ}ª³+½‘:“b9sh$Ç¨ [Y¼ØåRJQÕÏMzàutM	‰çôOÑw@3DØéHíi·™ªøá:Ap:t+ì`ÿá¢p	š¾§¦›.’4CÕ„Ñé-a¶H¾¹bË†lok´HÉ£i°=|ã5¾æoh­Îğqa,ä2^TÆ	Àœ§Ìo°ØÆg3ÉœM<à­NÚÜ½çÜÙ2Mè#ş‡déGŒu‡Ë'4Í¢}~9æs\Hømu|˜E¤âèº˜§›àLÆØ~FJæ&Ñã$-ó¶pşkF(æªu&õT,lä…ö“8"‚t^ßfğ015í‹}¿ß~ƒ!çíFÇ±;*ï%é2àãc²ıÓ0½uÊX!çñÌË$8XoÓL±Çç~CHLğ™ª‹[u÷f&9	˜ÁfŒ×iìå¸e‡ëàä¤¶ó2R(«Ê&æßôğ<hƒ4—O2ªNdìGÿ›ØúHl˜ßU›f)Œ3(ÍæıÙğuÎ=ìµù›ç¥¬_>ÎÄÄŒÿ·1/åÌ—åóQqµCâÔK<Æ/¹_j+œ WHĞíE¯•¥½‰&»wó×‚9‘,œ<2D'ˆZªsİ}Æœ:ó¸ØÁãlŞ•}r^Ò‹Ùl!*,}<¦u&1³ÊÍÙhA„)-&¯qœÂNˆøQPƒÎ–@9/—ä†<ÆII–€§§ÑãRyA%U.Û8 ›5©¢Nÿ53YPİüwiòPg4KÅ ô4!3¹¾y#ò%#½Wk¤£!cõã1o…ÀÊ`¡ô_9\W”‰Îfª`a$·ö¤Á½2ÀSRŒÛN{DŸ·ydg[0*¸#Ct‡:RµkØz´8›½×«Ê\N³Æ­lz«ÙL\Yˆ­(¼|×IPìgÃ;İs,»k?ãÈ!¥6‡4+\ËZ-*{Jd'M’&xıò„ï¡OM2À¨˜zÈ8ëWBfŞ$¶à3Ó¥]7Ëv˜á®\ËPoglJzóyK?0·,ˆ!¬Kğç§ÄN¨y¼
h(waa,{l</_¢¹7ãîÏµã¸Eˆ˜Ÿ+»cCÆV1@Î?K€ÍÛ·s>ÌX¡-XÀ´{£Ï¨)ªë'‰‘2d¬©o˜1ÙqËò8šavó;Kiõø%óµ	[§kÓâP§Äß©‹ñw@æ[DQØCÆm?L„Š™Û7b¿ÇŞØYjh1¶Ãqyf‘ì¹L{ëx¤|8·Ò
ñööt¶çïqµÁ]ïE^ÓOùG˜]ºÏœC[²ë±[’5¶Äì7Ü	zã
_:êÍ-ÿ?èlu_ÉZÀ5Šn=šŸHõ*ìŒ:(ÕL9j;¼ò¶joõÓcñy´¤ô7t«kÎÊÔóµC‡<Ìd:nÉÆJu˜cB±º1Ù FµTL$+4«åsKZX4d<È>›3ËÀ&IĞ7dzÁ?Ç$'¸Ãƒ%Ó³c`ÉÕş‰u>}bÖ&×LQ÷êZmÜK>ÌjÃ¶Mùà†Œƒ.®ŠËñ[ôÁ-<s³_3/–†ß©Ü&p“½›jg2µ¹õ©’Ş}9ËŞU*ôÔó²æ±eÊ†ÆÂ¡7qØäªÀ«óF76cKÑáZ5Ø˜›­ğÈ<‡×ŠI^54><-JÈ&ÕÃ¿ìŸÎPgx¬;
kow¼Ì‘ÿoœ"Ë¥£÷Ü‚;î6ü,:³ĞaõLìçgÈH42Q¦†2¸2ª[Çnâ¿ó±P—n…"ßÙ<ÏFÍSU³™ƒ¡3Ùû×5æÎì¬ù‚2Ri­çÛ<eÜi}&÷kW¼z^ì·EõÇïÂ6Vûäa˜ÍôR¥¹Éƒy3­×¸.àMĞ†Œ¦óø†ıµod„¦ŒüíÌØ)aØE5Œl–CÆ²İ¶.Ê±Ô¸Pâ3CœÈUåF?uYÕ!dMg£&uáÌ$YŞÁ±*Zã<[&p€Ò‚\»3ãäœÆiì3 wDˆ<Œ.¸å˜pÉ˜‘b2r'\ôˆlsÛa‘¢y0Mâ¼˜é3E§2ç¶'FÇÊ1¤Æ€Í6i¢‰³Ÿ™ö{Şh[˜2êè3F	‰ò¥gg8¶>JæšµaÌ¸ÂtaÄÙÜÎwfú>Âˆ€ßd˜€›š[5áyzïrİÓÉrş„Q6
¹Ù?ÆÍ%‹Á¥Ä¸Ş9…¬²	İtû™_*Ï¡²ü Q©-‘×X?À¶ÇĞDCFMMÙ/ÚÏ"*œRIóH)şxkOG}¸óŒóz4=Å€9Ç•Í‡‡øŒ
`öÕºQ¦±=;-^“f°éhÓo"ï&ÎÅ–/îãWù·L9Õ“‚'LzÎq 8
Ë“2C,ªš»j¢ü²çñÂ¶ş«!,øQ3PäÕq:(ì‚%Í2Ò«§ë*åÁk«”ØñÄ=‡ã­lJd˜æ÷Tş¢º«mÏËm›ÛP†Ş%Â¦ır¹óDÆëXF¡1anài
ìœğIOçuúhÎy"9;tGuê ”Õ™Ö÷A÷Éê½i¹Ş{ğğİÒÅ"2-ÆŞä”À,g`‹ÙçF|„ÀÌä´¾9Ì;ÍU7š(ÕícåœÁù#×1–¸ó,?T.Ãc¾Ó1‚n.ACr7®6{2™tíYçAMÃ²­ú­º²G1»^Á4Aãik	õœ‹?dä°İ6íÜÒ=h7rÅ¦Íyk Ëq^g„&òqv€¼6CC j†#ÃjüäíÙj06S †]›kº¥¹5µ)l½.E<Óö DˆŸkq“”ù½ÁãŸÍ9±ê^í6³’Æö:A;;ÅÕ™jCÁÏ}Ùî´ª…÷ÛšÔwç€ë	ÌÙÔfh45tw¢Üò@Šóç\©lLîÆ8¸öº!c]wŸæp®‹.a7¶hÀË•ÀvÂ¤é‰t@¥›ú×Z÷œcHsÆB8ËœQ¤©Å?Ÿoƒœ¾=)ı€gÕfSqNñ°&ì·w¹¨Û#/šÀÇƒÖ´L§‰p0·È]²›9}N.^ô“KrÉd(ôˆ±•§¾}”ĞyÚ¾›RıãÏÅ{Ø“5h.Ç?!TÃO%ú…ŠéÄœ”…“Œgˆ&ól3’—Ã,jÑdO—ÃÆ™‹R&sÜ”µ‡fšÃ‰İÏ0²ßÌáÍKú2éØ8£{ˆÇÏ4g*BLÆ~îÖ£©Í‘qÑS‹…Ì¡2ç!ee…³NtÈ½Ş$8 ì(‡R¹ñ*à›Oì°7ó&6ÄÇôpÂg¬
>ÓÍ-7H¦‘2Å²=‘¹5Ç©!cë	£õ‰mæ@€e²%ˆ Ü$‹ŸÃS^Ã	aò[ŒˆÓ|x0ºRP’,9İy¯u»‚®!‰rÈ(½º#˜ÑËü:!ùòğ)ŒÎ9½(ş$JX€‰!„ü	LŠXI‡ã82V­ ft£$½AB«0vBq<KŠùHw‡ŒóW5¯˜ç4" )Ş>9ÓŠkSŠªfU/b,ÏñÙz„!¸‰‚^g¶ü&4GÍ?ÇAb&çœ%0Áˆ6aæÄ›Û 1î!5˜è’¥aBCÆ=ss^Gf,ùL>MYHœ3¾i}&L¯±Ä$÷¸ÊdnÅc‰2ª+‚fª€ö
R–[Œ‰T:G ô¨êÊxe¨*WxlÔxõàœT`¡ó´BtÔQEÊéfó¨qC›®iº¯ÒÛø23ªHAaÌ4¨ÒW*ĞçFcC”¾5oúŒ"oÙb”èömrÏİ¸ÑŠÙéÇ.gô8‚C=Ü0‘¾,KdŞØ’L’MäqÏ<ªÖ¬×Xwœ<¤Ñ/Ğc.XÒ~™š?pŒÙ¦'†bS‡¹M.>¡_BÖ')ĞxÆM§ºyÌ Ú•d Gà¬Ì$Ã±†Ô£P¹FC<DÓ0Æ##&ÃËmÑ*Š$IJ›F‘”$MÒ¶’TTU¼–GvfB„EŒâXJ”HIÓZSôêëç‰rç‰†B9=].—
é©hb/åè÷.¡iuz¢):¦çúL:^\€>Ÿqô„¡ØéˆaØéÔÌ¶MA°ş>~ŸJÌópïYÊRÇØ<ÅóªoD½‹Í»ÿ?ş÷ ¿ÃÀ|2¡l“ÃeN§o"É5;İìÉ„cM7n®K$œ$Ûnœe´M&‘æ5ãÏh©”³%\SÛ'÷ÿ7€Ñ-
­£Üÿk(·Êìû¾¿nÏXQÈfCzN³ß²ªÎûÅ»>ù(ÿŒ yYÇë¯ãæµ¦Ç\_Ùõâ„³ş£c?ß„¶g¸ÿZUUU¿*Šèé„÷}ïtêP=N'9Ü9;øÑ^ëtùlß,,$mŸÅ©9›Ï×¨ mïk[G{Z£ôeJC#UúZÃÏdÇRÚ
ìº®mÛSË
Xlz×í
à:]ÎR­T4FßÀ÷´YXT¥yµb±(Ê%…¸û–E9!b^0<¾%–¢çÅGˆóøkZ)ò<‰±@I|üR¼gEmùğ¨/»¸hJŞû`d¤À+¢FÖƒ°F¾—ãÀ¾¨{ÀåŒtt¼ä}¼-!‡FF_ˆG«µiy„­¤GR1˜È¢â#RA¥Œ»DÂ ¹´Ã%‘220J%)Mqôƒ  ‘À(…h~D¹4W;Ò[÷nu#OánHä]\§.û½QMÑºâ®äôT¯[Pí¶£›Ö­®ë{ëæmš¦h*Ò¢(ªCq4E=ane·WDOv:3.ßİ;••z%·7ùmwNEEÏ=Û¼MFÁûû8œ~_m—Æ¨/Ào\E¿k¿Ûm¿ïßá;{eEÇñÚŞíH[µ±ÁªW+ëÛ¥¨ùaš- §JnX©))((·ÛÉ‰Í&Ë³™L»é'ÿcZä”¢XŠŞB„—M,–)[<RX×õ«ÿÿs=ÕÿÏÓ4Mÿ¿éÏÓ4;8üÇ9ïûvC™êûVg(Uf³ö?Ù2Š–óƒôe³<ÏÕ™ìÛÔœı¤şK6›¶o¹|b{©öÉ-Ût}’Ír]×ÕU¦şÑÈf]ÖU”û¢ŸSi¹¦ÙÏª ö«ãWW1ÿ|tõ³_UÕ¶¾T3wJÎ<ÏşY`ÊÓ4Ï“ì•©›çd]¥ÏÖ¹ï%Ì†NqÒ;ÚT1KòeĞ¢¦ñÄ‰fÄŠ	1-1ä¹y‘_8e…çÅƒ¢hÛ¢~@ëé0!”P¦:.¡ùEOWšÆqlkDóœ”9I®´D¢SRN×¬×ïcì·­)²™½™ÈLfƒÙV^­6Ş˜Š¥‚}›¨b¬ÙúáÚúRÉ/ù}½2ŒeY±kûš˜Ì…q7ê6ŸfödšORp)('²ÍFËòLË²Í†a›ky&×2KªeÜ¾ÙNp/\›ç7BµÀ,ıûÕj5œí…gØ×¼¸¯u5Ğ¼NÔ÷Êâ0üÁÙÏû?VÃÍjÕ†PìtDO§†)5{^¼™ã¯Ç8üûî¸ÆÙ€àçkßívr¢ÃÕ<Ã¾®Ád¯Ly_Ş)²ÄÙöš,ëvÜçxÎÚ Wøj¯Y*ÜJ³xª;†É:×c|Æu8VÏÃlmÏò¤øÒ{ÉoRÜÅÚlÒ>Ó4ÍÙÍ iôDMó4'tä9*7İ&“ÃúKzéÚMÇ5¾ïõhw¹à½F?ŞZi-^Jî”ÄÆizŠøêm%M¦Ó)å$åäë3eõÜt!]†×yNëÖüï³ı±zßAØdù¯+»¦°((7¶E~#&"À(úŠ_ìŠç·FR¾0Å‹‹¦qå%#’›Ií¦sªAk0ƒ–†– #"1êŠ¼".h*B‚¦"L_ = y^×(Mßy·o]×Úún]G™h×tÂİÆ¸š»Ñµ!è¥"\òÃf³C_ÁW…af¿LÆƒŸ£ù@LFó…åúM¨Ñ€›f³á„0Áßhû0Ì¸ªùi>Ì÷ù–/A9`(r8)NùY€¤…æK¥Rè¿¯%ói>¯ú”e‰)U¥J¥Zu°@®8¸!&p@@}€‡µ—cÇ(@B "8`‰`9 yl`ØpWVîÕU)¡S-)ÿrh¸$×#Jê$ä5y0Õ20dxˆdŸ‘a¦Ä‰¤ªğÂ_\Œ£÷>{×ó½ïëyÃLñ\0>€ÚzĞSµT¼²ô¼Õªç3¸ğ0P$H0Qò!!!!!!!¨-½
EBŠ¢èêÏôDQ(zú gHËKÍ€GZc	¬¤…:L&¶D-µäë“¦’ÓËô"¡Á\$¤ØF©D"Áb&¤˜È71y•ÄDFH^¡YûD¢6ŠÍZ ®êe­›	½bØ—MÀ4­Ìddæº.Lî^­ˆkÒZ|ŒŠÑ€>./&–ù Mfı|bUƒù3õ¿1öSAlfÅ\Àÿ°Ìh2Ë|bôUuŒiFXæ¾0,ÆÁ¤¬É™yµ°—(v:¢§zÂĞŠèétÂÆá¼<¾0gƒßº‘¿—ÉûÆØš—××·Á^ëÙÏV"Ë°ŒÂ¨äOµÜ#Ë…€  1N™Ò4g C`€ b`$
õ( aÀ €¤ÈŒ€a ¥‘m‹maÆÙ2«	’ùÄ”sÄğ‹<
[Y$J­¢NMŠ3¼Aø6è`”å2N"=—ù>‚:ÌÍ„ïé ^âäãdV31Lğ&²ØÙ[ åêÔtÉWÕÄ:e¤TsKÑÍƒ¿ÅU$ÑæÁ{Ñ‘ èë¨Ãc¦QáÇ:š:œ#	35î^[ÅûRÈI p~´£å-½Ç/rÛSKÒ¥à§8eÊR)Î¯ÒÜ×?mE ŒÍd&ó(éBƒÅ†9lx­tc€ä¦°¨ğh @±/â¢ò-Ë½)içQ|I«à Züf^Ê9Ù,4›«ì/·†+êŒb”¶õÖÄ½1…öjxáz™$ìp©–R‹R›hÃIwÜÇüy!öÍŠ†R@f)–›H"áôĞ¢1nQ¹å°K›®h-l‰q–ºŸîÈ0l“ˆ#Df%ãğ›iKÜoùÇF'ï6Š4š¬U°ÜÉ§´#o$m0Ç¤º™~ŸN½¢«}ÜS»çxÍã¢íO¿îwƒbN¤9=Ü²Ã&ÈãËÚTMÔm0KúÈ.:.¼	-1bó”÷>zJ=œÌr!Ï
˜¤2˜[§®É,îpı—ÌªÅU"yif¹^ç£?GjŸgS¥ÊªƒY.]&³\ºNò;· ßÁ,'2D654—Å¸Òß&³t‡q¼Å3ÜB¿rŸÌ‚q¨Ç²4-fÑg0VÆ[†Ï+qß#/ g$=ô’Şr=7ı9Æ'³\™sï	hˆº:òI{L1ü±D>õùÀzOª/-üô*330İ²Èá«AÅæ|è˜“§á=ıïĞ†%ß‡IdsYZvÚ†_ŠoœnÙd:ObÂQÒöñÅ"Àp‹5®×OeÑíOgÖqCÃŞl?ÊŞºÆ	µæk•§j³³‘¤4¦gg†¼f9ŞÌÑV–ÜÍ·¬mkÀšÎ û^µªÊxjd§PÙ¡°n«Ù™K k5(wt3Ç8Ï· fG·Ù`{aN%w®V/oA;Á	‰ú\¥:ÇıbTº¦ÙÀÊôoÒ#D”Öï|‹Öu›}g”^8Ä[k(F‡/ıg™= !y‚ú$Š7kÉóü;•w]Ã©yG-†³˜Ip=ÓF¶{Ä\"îeèªÌ ¥ò@2ş4U&ëe)»'š»‰]„iÛSHµ(îuŞ³ŒÎ·l}Ç6GßŠÍß4 ¸‘m7w‚ç	~)MÁİiÙ¦é[H™}ü·£ÛZÿoYxûãUkó‹B2'C;ó‚Ğ6†‘Ó÷ÓÒOPÃXüj«·¤Á»?óÖ˜ÏÙtoöv÷ÚÂçÈè›W\&~,#+ì1ÕYˆ!ïşEÌ·8O4òm‡G,ÉPãÆä“‰.,ÕQÉÉâÉûbŠ-ÈûÌäà-upw°ìYMóüùãÃú‹i¦ß	˜Ø3Îa)ÓÊ%Q’2±J½¡z«¦ã mvè’¹u8
öwş…­`³ğf~d†ìD¨¸Z‰¡YÀ>ÊŒR Äür™í¸èø×•CEİøğ¨Ç¯r5ã_ãÚód]›×Í·ìL¤iÍIÍ(\—ã?dÇN¸pI„õ|pE}óæÅ5JhBâ<PZ³ÙCìİ…tŒ÷šf1Í¸Rjùƒ"7F–qo€fÙh¤5U»ûŒ?ß"ÆzŞTÆıZ`Bcƒ5šå{qÿY
È  RUN‘Rì:æ6Æ—Ã£:°…ñÊo$/ìÍ©3	Íì8ïç‰,ú/·•¡å²J"ûëbƒĞgİ/Öi·İoÿaÆ©{ÈŠšé?pi Àø¹Õ¡âaom»&"1o‚A•Rõ$bVÈ¬~•¤´0âÑO+Aú3À7Î‰..şŸ¼£2>ß‚úBõğªÚÙÏ·÷Vf´Z>ãhs¦ótüdr£¯ùëàë5T²5ó6h€ß	µ Ğ¬	½
}Ü¢vydç­İKßf*fXYKûó-gæÒ+"óî„VşG  
~¼¥ªöÅC6h:fƒéz$LSr˜ä«ÏˆMÀ­é˜eêLH­'3dq˜ßöñXG?dí¤cÌR8éG8íQ8¨~ÆÆU/¦ YX9Ó»G‰vØ¿ PQCd8Âºæ5R`Èz€İY}¨K°¬7Ë>Ç`úƒ¯²¹™·züC¡ªNÛ.æ{‡¬	C+™l„t®†36±SCó8y*nsdÈêgRŠI!®Ï·èíY$&÷ÊHp‰ ‡æ‘mÆ¡3nÁ’µ 0{ï›5»KĞõ³ÈÛg°9øAF•`GXSlÙypZ 	>/kÑæ[v=²¦ÖáÿÊO,¹ğBhHI(b÷<ÈÙÇĞÉ¹IÇÍpŒH8P$ Ãe¢¼%Æâç8spö´µ¶ƒ-*e(hS†>U8#ÇÙûw4ònNú€Lú„É¯g¢+3È´é[æîÈÆXëñ 4Ækê1¸>m)JtÀDù¡íüc¶wGrÔi‰«5_ˆXÕØZ0­K„@R“#ÊÌpWŞl‰—é³¡~¶7Tæà™•ÑÊ„nEìüğeàÖ›ÛyN?ÚzZOš…˜Í·„§¢–CeÛá!fdn#‚=éÎ²³™÷Ê0e8qç¸ğa<g&]‹ÙİŞ¢ Û9Ñİıº"«l˜o±ƒLÜ¨*Ó˜üÇi¯hMú“ü°›ó ½-è'.¿—ßF^ÛzÄ%L.\©ü¼™î\Â+·¹8UÉÖ}8{ÏSıÚ‰8b¸¥Ä<ÓØV}{ô0k…ÛCCöÚº¸ÄÏP¦ØAp6e{ôïY`ÄÔŸo‘øPn‚¦«!@5¯Ò0½#Ğék¸¦M=	Eæ}q˜İ?¼$—i~8üùró@¸ìpÛ'œ‰ĞÆ=\n6BÒ!ÈNt1ğ£K&ÒÑî‹áÌÜk~—æ°é!wÎôBÊx@H5l”Î·Ü¯º˜àúØi‰ğ½Q)nËêk&«—ÙŠYN{Q®ãy»â­¤“cğ¨P¸=N§4ÂÙû&ÄyÔk?Õ?”O¸q‡Öußr£ªá;q§nŠ>-Qîpà%oà&Álæ˜#¶‚OÃ§_ÃëS1Ov¾ÅÍô²çLæ£P°PÌg‚ÂàèK*3ÈÃÏÉ¨“Œ>ÒÎ7’O§Ôš&˜¿´ŸtŞ~C mÚó-A`Üw’’‹AÎ“-	R¤“,2ãât¶…f¸çğ@>ø¦rFCİŒ÷1âº#-#F\Ç’\ôƒ‹‡Æ&\zå6ûÍH´?¿ahåÓlË­Y¯œª–u¥íeÕ‘¹=ÌÍ·ˆÛò„L©ä[}ŠmnÕ¿õøx»Ã„ËwrÆsG†í0òÁ†äy³¹ú)öUáªÎ{ÇV 
Î·`–akRXS•‡GÈ)ßğÁò±‡™·3ÒŸ[âÌ'\BÚïe¾Ã£iAÍŒ8×4µ9râ°6¯ÂÍfäTêõ,³8°‚ál¾6¢ãm§üŠS ÁmÎ¹µ­enÅüÎË’‡biäĞ°e;·°1vP;ß‚x¾ø#ıoå´OjWL4’Å$rr¾ålğ?lÙ?ÍË:¸ƒO{x´#`–óMD'\xÆövÁãì’K1Æ^3‰Vh—	 ÍÒi ôéœo9”Âfg^ “œí“‚Dw	˜0/à°MpÊ©A{}Ö¾jrr=–E¾P±}¢ÃÖ¤ó&ç[ö#{çIâñ‹±u¸™C‘ÏtX~¦6–9õ«ò;µ¸õb[?
Ğ<lMovÔ&=Ï¶ÜØE`Á´ò˜?ä¾Üc›Tê4\¦vğ?åàúÃ6Ì·ˆèØÒìºÛ‘GPK!¼'%j^úÃ–Õ˜qçÔFÄìJËù°‚yf6yz&WYh?àª •pˆi/> tÜ–ú¦›Y›W5Ë¶Î.„[Ì)¨ìÔ7§VãÂÉ&)Í°„i¦4çºã|ËÜ'¿¥ê9l³ã-¡æ[ĞN·”Q`ŒŒ)årXñ®v°¯Æ[r	)6ßÒÛW]½¨í)CòÆ–oÛr-TºÂ^©ó^Øœ{ÈëÌô€O«—Ÿ—sF’\èã-D„±²7’Ó¼Ä Aql$éo¼¸v‚ó6nÆ¨‰¤arÜŸ>`©zÀÅ[F•Ï0bW7`†Sb»3-h./sKf¾Å…3ˆª“ƒçS2µcÈL9¶&›1ÒŒëiM ìsûÈ)¶ñx%X	ó-©¶+ìÄ;Üb³ç©?Bç“mí%ÁjÈ‰/ïÀ2¶…£y
&hnÛrÍNj×Ğ—zÓ¶ùœ`Ş¾/\*Úp¦úÂkú|Kàn4ùH<å±Ë«WsÈ$U	?m/ÃUË{“Á0Óâù–‡=åÇ	¸•Èn>¸Âı=c;¬{ÈJŒNíÜÊJ8ØÔ|K›áâ¼‚Šºc‚I¤dRâº¡'GÔíÂEë5Œ2µ³s{3VQwåµ„×›o¡Ğ^U‰É7ŒĞz®“yæsºÅıx@=G×	‹Æ{h}=Ìsd?|·1öú7X=Ä™iz3ÈÎOæĞ‹—7Íi*ç‹2%jIp7&tZä6ßÂœPŒ9ö0ÇµE=ÆîÊ`­Q8ç<xWådíÈe+“$–jóü“å»©XÔ»|óØ/ç’IQÔœ'IîŒ@6@d›û—îö9ö~Ae¶q-6Æş‰ÖúÎîû*Óy^…“µÇ2ŞÆ9 Jà›Fr™z>ß"WíÙ3ÈçáÈxÿb[¹+¢Ñ^§ÜÇèÍÖªı¡ñz,:ƒdT"ñ06Ò“µĞ7Ä
T¬‚ ûĞ& ¹æËŒ¢ÚN*1ÀÕs+Lõê¼…¢?£ÈßÁèŸÇd¯rïÄ<Ö{‚ÔUuf«CtÄ³¹ày+´³¯×˜ê¼7ãåQ¬J	BÄclÃÇæ[˜D%¯óÔÉüƒ·#šIÂx,@wÄs)ùS§‚t	ñÌ;œXFÙÑN Åãd˜Ü¡ĞFN´ã~è@Z2í‹™{¡&Ã’‹ù–g™¸›ä<^¥”æ€qjÌ[¥ŞoêcpÑE÷ Cí…#Ii®¢EÂ4.	¤ŒÑqÜ?3œb(Ú²©x%İÌçV²»¥ş¸5lõ)â‰ù[N«#÷Œ>H@L•†î?(ÿ=áipë{òQ	›û8v±í-ˆsÁ„šI‰¡öE1-^³â˜_ÕzƒCãC¹OYg]„&W1&€Ü¿?ßºVX„Ç©gø0l²Ğ±ECí×Í·@÷š…¤‘ìûXqt¤WeºÅñÚY¶	—œnÙâ¼‹Ø”ôÖaKaÈıxK4NğêÇàf]Ìg´Åy¶…¦q—ón!PtÖi'AïUÌ±Ñ«Á–§[€ ÆpÕxËè˜e¸é‰U./Í^Ô!x{&C\Zfg¿Ğ|¶ˆ¦!	³‡ç[\şÀ¸ÑájP
àÆBûá—w¸Ÿ™Ë0\Ğ fúAKqºı€ŸrÉãC0¸NàßO«É–ÎªÌ$e¾Ó@gè¤Á#0Ûb<ïBî"<Ñ2£TÌ·ØÏÛª*[Øƒw§è®¤ò Êê(0JğnDÈª)ßÓÑg`¹¦òZ¹¯Ã2Ög @¡ä´Ü@¨ç\eo¼AÑ‹ì8ZEG	z´Š¶ECy}àÑQiÕCtÈ­SêİŞ¯·Ç÷¢{Ÿ€ÑH… Ğ¡2ğ< ‡¡²¸ß¡Ì5™xuŸ,ÃÚíÏ]ˆĞŞ¶m6†-º.ğã¿ÇCüûÓÁóû8¶=¼/f±ö.ˆµ©ŸßÏóïáİÆWõ÷lnß8‡ã~ÒÙWìA<ëîìÚ"³j…ÑáÇÃóÔÖyZmfÙuUÕ¶eÙu­ÕF×¶*»fëÚfÖUUé•V³|Ïõ.ç19}³—[Q1WTæ‹¥eoÚr³ú·èy¦+¶Z©o‘Û*ÍV<¢ˆsúré-ú­Wôu…Æ‹ø^Õ4Ã,òÌ¯½xü“Ï.Ï#–¢³’Id„OF:ÑU‰dj%›®ïzÄ²,²ëP;Q#´äÖu[§ŒöÑ$´‡$£\²GByDt‹F·}‡ú™µu;çğ¸Åa•Ÿiü­{ˆ÷Ü«k¯ëÚ¯üº‚aˆøAÂ!â^!ùBü>ˆ>Šîé†çñ÷:<¤m¡Ûã5ÿHİFê¼>´çéç¤{³;nçy¢Î÷IDÂÚ,NÓH!mßwº®“0æšçùPÖ·÷ƒÅÍv¿æ}äÑ{•Ç Gº—ešÃ`^å_U–e{è}ıs]„ıĞøy²,Móg8?	]+ë}åÙuí/ÛmK™Æq–åô/ëØUyF£Ê
}yº>éeó_æSŠ>KÏÕI$Ğh%a¦ ĞÂHĞ8ŸxÎ`ÁéLÏ/·³7ÁÅïÚaë§ñVßD5”¬¢JP*İ©dÇ:Œ—‡Ã7ÍO§yY*nš£è¬hQ¦êVå,¦+®WÓCõ)‘^o‰û&ZU!HQ‰¡»¬-YY&Â2¼òÖ_¹“t¬s¼“’§¹fx—ÉTÀ×ù°HET‡™'ğ‘¢Œ$+Nöÿ5•Dl"ÕŸ¬§(	2‹&Yø4Éò4aÒiúF~¼@ñ×,Ë\ã?D.39Jê‹•¨u]†úÄ*Ìd"áT™2–ÿGìŸ¸/~•5(œ6u]>QöŒ;¶ÓÆhÕ¢†c–eÛ·’ÏóDÉK%Ít­\ã¼¼ZìH–ç8ï¸ä¨Îù…QXáLÔ'ÒYß—UåT9¯›¾ìdÀ0,s:.Ç£ª¯úz:išªoG–eëºo<Î§ƒ^¨Ù0Š¥1)·¤{¢%ç<ÏølOô?H‚`ø…_UY–üãÿMû|¯“'oŸ­ûh1,ß±ü™ãO§İó[Ër÷‘?[oqËÚÖè›®çyşœ0hD=#'‘´‡œ; OMË.îÖ¯¥^+p¼uİ·BËuO×øMãª…eÙwmû×½ß½®ñße\®è½¾ß÷»³ú¾¯œƒX^mPëzèü£ÛŸÛß<µS7u]Y‘)“I+‘L^Yş–¸®ÛF^‰DP(‰$‘gvue¸Å×WöØ»ÊãªÓ;.ƒ ø…†ø‰øA  ôù¤$Yîj’Ş‘h™×5^ınd{)¿I+=Âï‘İ‰r¥!ÇyÔ“Fıˆ´ß÷=Ú1r>­4¿¿öÃ•W5¤æé× OÓT”†RIn"Ç/ÙqÿÜJ=œ'—şüBQóçX'„|üUG¤NZ?çp!ÏuûÆ~òdJšÊ2“ëuüùùé¼º,ê$;–	ç…Y–\òtËÂ0øk,ae–…=tlEZ¿ÒĞës.½jT\§Ÿ?c1:iË¬.üYYrSCÏ‹år©ä%_aáCÔFuÓ4/|òUUYÊÊyv_Dºªó¯ó"EQÇC!;$²k›—Í:¯ñûªn²”ÏCû4”Ú÷X÷·Å›»‰¢¼>áOs×#»YóøÍŸÕ]›Eñ}ß1xÇĞïûÖô>ÂÀqQuîz~Õ9iöšc·Èõ^æcY–¢²/óü@äƒ„!~7† B–ÓÔ‰B6m´õ¢ÜyZ¯Ïpw|7²¸-´w¡<¤ÿ3§ëÒ™ë«=qMÇÔç+0İö{ã9ƒ,´Ìí™6ASÎ¡¨ßù%üŠ&åqO¸µ¸h=Q‚ÇUï ŒkÈø–¼K]Û$U¢4úII3OMÔãæõJÆ¨õš#.~êÇKQöÕ{]-Og¡hÜVmÚi!½ºøœĞCæê£™ªp5È¸§(AõTEy«Èìº&(°ë2«ËÌÄ™mç¨¦¯eçm¨‹ê*ñ5×d•¸_i4Õ×`ŸÊhş,Ë²û_sTö?tÚÿ uGã‚v^¤s0BšV@Bú7¨ëº®«ª¦ë
ÈèjbƒeQà5!‚‚üš8äÓ6‹Qù8(‰)2Ê²´¡/«¦)f%â<%8-E#€ƒˆ3@ıTêKèÚğù@àÁçÁ$òr|z\Ì³^[i6c<>x08„@u¨òs%>ĞÅÙ0<ÂÎßwÄ'E¼Ä®##*y‹¶¥ ¡uˆ`Ù»|’Şl¾®¤ˆ.%W
ªÊëä{j—:•ÓôıD¤ü%s¹d2™LEæ“°X,…B¡P(ŠƒBq8|’8¦Éd’Ù"™$ó 3™¦išna¸a²mÛ¶mÛ¶MÛ¶oÛ0k×u]§yOm©ëªÍ×6›¦iÚf£m6ÿk4â¿)Î‚Ã@“¹Àd`ñ(?I±áJ\ƒ²€¢ñÇÑ÷ÈF‹ÌIÌG¶yh¾……yXT£ƒÌßLVCä°R‰5ÊLfÌ0§‡ŒÜpX¨²ñúº(ÇßXTCsñÅr…1cª°Á`R1›ß-s}ñAÁ”Yü?nJchÀ'Fqü?fê[ŒåpXÙ§&kú%
Š«Š.¦øŸ‚‚’$?u~Ò<I”™o–$‰×©¹È³ü×H–"ÊaıÆ‰q$Iò—dYŸ$ËrâÃxdşI²,Ï³<Ç’Ì7äd§‡‹id7@QtdT®¨h3ò´tĞ³‚¦m…¥ÍÈÌéÈ²(Ÿ-ÑLÚöQ_£¶M›4FM—¦ı1¢iájaj´1¢‰h4“mì´Í‚aæÓ6ÿÛ|Z‚_~ø7 öi›†ØÏÁÎÃ¼Îû:Ô2 ˜‘m‡¦yh4—Ñ=8nÓuÍ£Ó´ÇC{h¦iÜßpçĞ8ã4¦iÓßpœƒBÓ4âÇm¾ËØ6.kp\ãS4¼Ææp4$8NCãc[Ã‘]›ƒÛ.lûÛõ7W§Ù(®K¼&ª„mÛ€$Ë
…n»>ªŠâ¿®ËÅ½\èåŠŠk¼.»0Ã°«¨P&•Ier‰aP‰@ ‘0†^~Ÿç}İ×y^‚ŸçuİuaXŒ‰-ñˆ>¶üX«Ke‰cÊÇ”IE¥B¡TâIeS(“
õUã4]áu]×u„‘	%’†1zøyİ×MÜ×­×àçy•†®³8õâÜV•5SÒøskÇq|åùßóı<í¿_(ºÖÇâøï{ù÷òÎ÷ÿ~ÒöÎé@×ën›»N–—5Ş	Œ4GÂ²¸$Æª*U×Xé%J­5°*ƒj—x^"¦>µ[ÄˆÑR›Ùy"ÆÂáphúB[vù¤kìªKSFë1k’cÕ(Z19ü]óèç|sšÀØy\Ã1,Ï1N^š¬|¼®3'Ïó<Ïü”ÍSFã˜óA\œu™§…^gZÀqA«·I—`Ùû¶?b]y¹Ÿwùöe?Ï‚P?¿~>?¯<hşü«x"d€ôúÆk[=ø§î¶zÊâ©š¿Ğº¿³Z§-h}Ó_¥¯ºVié}_iš¦¸çøÁSû×ú,b0—ÆbcVËåbaö]İ¹MUµ2ZÕ	+f¬UeB¡L**(“f_·MÓ!’P‰@"’"‰@$!$dW5ığ®óÀü>ï;ü<°û<¯ëØUM3™Œ®½´AÿÜµi'ŠêØ#„Ñ3_mŒÃ¨ÄéÖ?ã*Q”CŒËìd¤€ á†"A…iµÀ   €) SDà å°â§£ˆ>7“ÿi¾˜†P%:J`ÔîÓûkØÆHpa­Bá|\É·ÉäÀ·€Ï;Ìl@›ûFa?ÇP6Û`c’ Åä]æ‚5ÀgÕÒéu—ÙH„EgÊ 9|tè~³# ‰yIÁìA£7ƒ…ád†©x¨‰ÚĞDÃÆ{Öø:æçğÏ³
/“ëœ3Êãtè&ç»ç‘i¨ÂI •ÇÁ|NdÍøè-,9²UDÍÎuËÕ×û'	P©û¿LV0Jfigò JºÍÂÓu¯ÜF…éyÚùÉy ‹Ÿ¡?7=ƒ“×œ
‘…ai¤İƒƒU•©¿Ôhwæ’šÛAÒ\Íà/âô š˜Àdq¥yX"PÛ¤{İ‰õ”U"ä¢ĞF©gR‡:’w³;J˜ôp`ƒN§w¡îZÃe|¿{o¡–18°ÌÀßÑjjC…X«]i~{’¿{áa.;<¾¯ÊÉ6İ¦± ÁŸ½©Ğ¥´>:‹ÂÄ¶•;ŞZLzÚd¦%Ã*ÜÍ»©î€«Fr¶wS!­€¶Rø¥@‚cì—˜Ÿí÷®¬›N`z¹¿îXVax„·ˆ†½R‘İ‚·5^1YÁ:1˜J\´$¨¸_©ƒŠ‹xÈŠûŠõÊ,çş7¡‰£‰°yŸ832"¹‰¡”H¬Ä^5[ĞŞÂõÇë[g!¨ØÿØ×ã&lÁÖÈxÄš©û’“ÿÌùàŒ½o\Œb08ÓAÛ%¡³Ì¿Î)bÁ,7ó?ªŞù;±ì‘y@´ÿ™š¦aû½)#ï–Úœ4nAû6hØÿyyÿ[æ`idqÂ{ÌˆªÇ\±¨oËj)ÀŸÒün'álaü«o£PpÖÄ•ƒ¡ô¶-IL/B=2ˆø¤Å
¸~m¬Ùİ<où”¯e&ßıÄ„-sĞ±´¾äX#ü!$ğ+Oğ‚qzåì3ŒEN=ÿñÑ™¡ÇïŞÄ>}m†8»×4^›è¬ÃPÃA{Ãò”òÀ¨“ï°.9xı Úß¤
MŸƒß~={/Niâ×PC`‹&~š7gèè4x¤Èä	ô£óô<A%õğßŠ5ğz 4»Èş-xGøf5oò'ùˆ@ıDã¹‰g¶9vbâaÅ}–z†ì9íÈ,Ö¯Îcº½cS)ûw}rà@Æû}8:É|İøöİÕºí4›ep“Êp2¢ÎL±yª24JòƒÏÿôøÄ6+™­:˜•†™ä,ÎïÜ³Uh~ÍÜ9	‹gÅ¬„ëğÚ”®™ Sşöşg_µ$¦wğŒìz3£—Éİ=gqœ„²üÙôé=Ÿßƒ|ĞêúkdÌü ËÍM(ÍtEÛÔå)İqÉjÃ¢ÆsŠ˜ak°á¿÷¾âOÍğ›Mğ½¤hx-ğS2 ’Ü8zN•Øfx¹¡Ö›!?îüW{¹„"…|Íå<rĞ¬Æ˜²xVLœwZç?åF—idG½¼Ü#YrAvC~?ˆ|¿ßšSµ$ÚÌE¨ÚÉV/²e­‰‘*×ëŒ3Âç¤é%
àËæôEùr…v–Åøq_÷küÄPùEüÃæâ}£{Sø¬,e¿#ÜHF•¶s½Æº½àºa§Û'¹êzà{íOŠÔá}9›\å<KõóØC´k²xuİ9#âã¡ó(È<Ã'rğ·±Ñ¡1&½vÀ®ÑôÆij+=¾ã—	úÌS<åòÆ5£kˆKšÉz˜Ö+éD1>\¦k2âkdÆ¡ñc,‡×¢7Í‹1B ×ì >#z2Ì'm‰i3Ÿƒ[ÍAôô?·½j0Ê2z#|o¦Õˆ¡ÛQu÷5¸êcojêÙÉáÌaX[s;0¾?AILFï§­¦ùÜ€	¯ş9ìcêö™=ó$” OŸËâåh7¯1ş'Ÿ‘10-`rt óûÈƒ¼™Õ”08ŒMá›ÑL¿BÚ©Q~`Íğ:ÄnÔ-èĞå¸ÍD¦M×ÁiÕvv}ÜœIZCi Õ}˜Ì‰©4¦Q¢ç]É»0f_gù^™úºá«1•ØÈŞÉ•à!^ÚĞÍé[˜ÌÌíOGµ2ÁÃ‰•ùŸà&™ï›Ù®w2Â·ŞŸ°.ÍŸwAS'éºqê2Ç€í^€“úö™Ãdó[aôê bV&šİlÖu°Ä^Ò;8¾OÙpïQãÑ”á³ë×
d^·†NÒôŞ4À_(Ù“¨Æ]İEj$H6bÏâ2ÍÒÑ
dÓ?Os#JiÕ…~Œw„ù )¾kye¼eÒ¶ºP$ônÚs8uÃµĞ0)ÒÍ|Gß7¨ëSÖÑÌfÈjŠ=¤-¸ş%RL³(õŸhÉÚÄ±•í3N¯aĞ2ÀršğIa“iŞ»aq@Çãå…?†‚æ–‹]ŸAbVÎ<S^ğc ]ˆŸ
ôÇ>szjƒB>3LTåeé¿«ó×ÅKjagÛú+3í·7c:4
.''yªYFHŒ"ÛY¹Q?Îdº×P€Ğ€dÑi…f´¡fè]yßt<íºœlÈïüÄtš¤ëZ¼œé’å¹Ä–¥ÅÚ:÷æps|¶3ß™j`ˆ)‡r`bî¤V›)§øË4~‡üÓÕRP93`“9-è2ƒH2¿xeÓ´ìGàñYSÓÜ3{æÍ÷\G3­
İó50½mğ+I•Ì•;F@GÍ
[a>ÏÌG1³íú7\‰tS¬±ŸÇéÇ Œ‡fÅ>)‰»%fXPòÑÑM¡‡¢a(şà¬ÔÊ˜9/ ïç÷ IZç6×Í±ê§i£súô÷Ø4S©6ÌR'ø?†E-’—'qMr³&ğ7º‚^+Sâc6C¦æ9÷Xqè,l%«]µˆ§8ÿ–â†£NúXfÈàùx¼àåçÙ·.Kø‚9X›ÑD×ñÓÙÍVZöİÌ]«Ò:	á›#ìL<S·u6¢q 8½|çPÒ3ÓÆK;På˜)/½*õgØ¶}ü4÷ƒïVšÊbÉG9æçüÍÿ#»¬!Óÿø2†•Åüğ˜©Tİ'°¤û¦è†öÁ€úƒ”…`Î ûmÓ†j‹FÊ2wÌ³˜¡Ğ$íÔ,0$0aò£Óş42œ—ùCjÌğDş­q~ÏÏı¡O3h3l‚ãpÌà~
ıO2ÎñÚ.ÑĞÌÅ/sR`:ú½N—ıü_‹Èü°í	ówh,‰%ÙvÜ2ìg/ğÙœjc>¥œÈÉ ™„k:ëŒİtXï0@‰!‹ÂOŞœ5Æ)âùJˆa*&˜Yá|0TÃ„œœ;ÔÖ6!¦içO½+¼IÒc–—Y‹_¬#qïnÙ˜ÔIgæÑ{¼Æ<4ª“4r•uWüZæ<ì£¡Æpğ±Ú¦X&=Úsê‹òTxÅŞy×‘¹ãÂ³,^áğk6&+P›56ß˜M¤"|ÆyÒÓ¸óò¦ÿ„ŠVá›n1iŒ"êC“G ˜ivöÀóÁŠ ¦j/wêó÷oö¢FÒØläø¹aÁcÀğ&IûštzR´Ù!îFèŞ%+MOï |N=ü±o:a„Îf]3¼¸¼İîÜÃ½¿•¶^ègI™%“ätÒ^6õ‹FSëUŞ#x\şK’Æ6^¦pVqã ¶ªòî5S®S¨8ôûAœï©¦gÓ;ëõ³i£XÜğ^¤à_NÚ0_Œk+V™Èø½ı0©§ZÔÄ`4¿Ñ&ûnøûÅh}@TtúFLµÒ–Ó|%ïYeÖ%ñãõÅLd¿E¼-Ê¥ø}‡ÿ¥Á˜C®°•¶°±.ê™sAŠ,ßy’ğ³T?òåÅ?8ñ¦“ÒÒËá+iæfyO >ïÑ¥×kHàS:ÍŠOÿÆëv_Ş&¬Ø«<Ü8ÁI: Rw9x‘Á,ªbİîá¹ÎÃª¹2Kş/-‡dhİ_PWPlŒ22Î@\3²¯*İü6Õù?ø÷hÖ3°F˜–Míé\úì†ï},ÏÃ8¿_<W0Ûëî .%˜FUä,ƒr·wèlXó1`ßàeM}#é›yrâó9&ƒ6rá¼ù9$OŒï­üJÆx¾æë“V6:š|`œHğwîhB…Ğ›i¹ÂFò’éSeÙøSùä‘s„ó™4È­Ù¹d9ú¦ı0ƒ¸sçÉh®x£ÙæBÏ¥	¯G|l_n€L¹3Øğ#wíÂÔ¢–õàËkd§“×VŞüh¦	½<¶«-ñ¬A1®Š3àÈÙ8òc+Â7t=·n”šz¤W©Ñ)†¼ \“¢áWö*<ÚŒÎß§õúø³¡É 
Ì—ƒ†Šºú4ñkZLğSnƒlS@İ&"90Ü[›ÉW'ã+ı#4V7ƒGğ&Yd“wL*I<qóñÙ²£9Q ó8O$ÚGB÷Zjëš Ÿì ¸"¾Q'ÂBÖS Ÿ6cŠ¤'ü`òÈbö:*
”şRŠ-Î9ô¹U1ú/¾šNu)¢òËòÒèc¬Zİ²:¾6)…#‡»ù_çÙ°ÂO·2)YşnãIA“{hí<Q:ZAÄA;¹“³Vƒ±bº›±89ëÄé¾Éë`Ã8,á9Íßöá,óé¸2ÜF‰¨COìtçÓ|;´ÎşyNéz‰f-&tÆ2âğàSÙ›(=0ššõ1†t÷«QN%0!;
>×³ë=ì¡Obw³‡Äc™<ç:>>Š3gTÙA)ÅI­¢}åØø6Òg¶sF¦!ÈäªÓX ‡ş7Âsõ˜˜¨½‘…‡›‡îëğ“ÈP6\´Åüm‡Â?‚mpˆé±{\6X1§0÷8ï•¬l¾º$ßï0"c!V(aèy.âbg=|P±±{*°óEƒ‚5+>"¤ãİd's`ÇE‚±Í³ÑNô9o@Ôë(ìœí$¼u¹ÎÑ¿æ'â`¼)8èôGRÿ!Ï¦.!ƒìÁ$›éğê>(ïiÍšÃ°òû*]räíñT›!'6‰Ùˆ1(v ~ÇÂcßSjñæNÜÇÔ	"™Ã"Ê§é‘ÉÔÄ½F:Še@Æ‡áÑÊY|¸ZÇd>ŸéwŸ)(Ù	bNU$!¢g—3òÕ ì|_®Õ~ËAÒÓ³«öë²Ç®^x?¶÷ Ã·wıÄ§:‚Á–/KÔûÎX°6…å	^¼„õ_Q-«WœÍg·“ó¤ÊéFW`4İŞÛÉ¶ñü dTVµ…3ÚÆ0aÄG"e:ã5/£™&€!Ÿ—ìNÒ…#Ä\;‹âEñ<æ`ÌW^»¹Ä»&M›Ÿ÷êÖRd<váX„v5‘)ó¦İãj5»½qXf5sªÙe(Ş!ï™9eC(ŸÌñ©i&’ @OJfùÑmªa‚@ùÃ}Ÿ4Eô¤ıø×>á"èû4=#ykÓ'
lÌASj¿¦fgÉÅ¬cœÊˆ4âÍıšvæØ\ş¶1"b(îĞÍƒ!Â'|<ñæxØ´fŒŸœ¯Ñûú‰jt0@ë¨‰@½6ÇÈ=ôM‰c¿‹uÂü„9ÈkÒ|qÏ‡½vX¦¥ÀØùN¼H˜©ƒámÃˆ«	}#Õ&g:ædL«sá&Î®ø¶äí0~hÃ#vüÈçÔGÑ'W¯KM£Ó†Á™Çü,{$ÑC3±¦ö¡-ö«1Œ~ÔèËE’Ïxâîï™–Jc‹œ!)ªxèêÄéL\’=½‡qßéVì±MÌ;˜ÑU6ÚpúdvOB ü„ÔÃÆ7álÈµR¦‰Z‹½sí¥ÃÑ˜Á˜‚ª¬óÕ;ÿ>-‹Õh
BIÁÌŞ$F3í>¸Tø y1{c8¿*;æPg?6 -×i°‹Eß9(“Ò°ŒAğÆ´ÌõÖŒË„ŸnÄ¡Ç¶8zcÓ¾ÕXD§ã-ÑÊ›%SU€ÚÌæ0LšDâòE#
.ãğ¦R+ág’!§H½R#Í~ËÃèÇ‚sÎ!®Vq5†qo`WiüÿÛö²®-ëº›ZRÓu¥…õÚÿ3mEZL ë™¨;kEú!²ìƒlÉf˜PÌF.³ÌÃì3ñ¸šRRû¦Y¡VÆª¨í_¿‹¦éO+™5sœ¶=±ŒÊr\·ıÿãsZIu'¬hBWfÃ†hêšñ³à:f¼×xMöš²<{ÚIïMQ×û¹qÏñÍ)’İ1œŞßÆÏª=-KózZ·M-EÑœ'†¡è»²¯úqV¶ÇÒ°šı·İ¼ëºvl\–eßŸ‚ãOæC³z»Ñ–g<Çl?’²ÿ«,3¦æ,9,r.Û\fş(Š,™Ï0=ìNôFÖÿ¦˜E7/€Á‡hZ‚ò¬*L“şLÊQ…U-LS¡h8…³ZV%“y±›¦šÖÕüß²Ö§¤ÏšQU«p\›ÃV«CSiÛ–†éšğ[~–e3%^rİ„j	°}G÷Ú€ôYMÑŒnĞwgloœòïû›õé§š-vªòÏ=Ç?ÖåÛ5SÎ?Î?½¹çÔçFİóóÙ"©û¥+÷*ÿS2ŠÙÁÂÁÜò«°$G­¿ÏÎw°ÔüßL{g;ú;‹ê¢²QÍ5aœkÎRR”‚VŞ´ã[X‰
…b¦oÅ}SJe¹%~	³²Y?%u?>ªÅ¾o‰L‰Ìæíøß*áZûg6.+Âr¶¹¾+Úöt«^Ù~Ÿ£;4Ûò•sjÎ§ãh‰bšøÄ?âc{Ò“-I.dC1,5	CÏ"vFT’V È‚¦ÙáyÛ41m‚ÊüI/D5¡Éªä\ài‰çy§êı÷q^>¡t{Tï¯wüó¡çmO›Ï›ßŞ6µŞÛãXô^«½zŞÚÓ´²ÿçcº²HE}ÿfÂòôO××ôs›ı8¬§òğ}.h	CáyA/Òë¥0AßEZ€â‡ç“İ(š[ybÊ_‚\˜r%ùC+€¥¨ †(†Ğ+1Aq{6~4ÏÓ²PÛ ”
V1MkcU6)£X”Uíøêæ<OÌ¤ (j¹k›±ß²oÇO+›wcu¸®ªª/¶q1ÎÊéXÿºÑ”ço?¾‹YÑÌ”¨Ê)ª’“!WßüŞg¯É>3Â³½çìGäÒ¤®sYİÏ—$ÉòüwçæRïÃwïpj²#G¶cÃğwŸÚbÚ¥"İ™İİœçu~¹qöïncø¿8~üÜº¸¥Nâº½œ1}ƒ 8åoóx–Á,W§aPŞ‡F²lW¢®r®62Ë×+½1¥sf uœG4$m²dŒOº2bTÄ7¢Óÿ#yxµğ0·L$Éb1Ã$U–¬1™*œs,3T’Ö	7röÀ°Glœ˜LP ˆF2,–Š²ñ¤±“IedB©T,–Š¥šP*Ê„d‚@•‡<*ˆ¢h’áıD‚È$¦áâÃÀÂÕU/2øEj1†,e\	*Â‚† âŠ“ A"“€.$.—ËeW!)¬N²øø*Nppe"8&+8XpÂ„)€e2$¸!bB’@\d¤iâ“	ŠÁ
Š$IQâ8®££‰‘ËrŒÆdD ¥÷!À¼i‚@ó<A°%Jäè#Ûã|Eg…‰Ì	áÂÄûfÊÏ!ïˆëÂ]Û–\[!X–Å:pƒ	¬kf¡uÅÿ@¬ÈüUUIÄ*€©®HÓVdÒõ‡5C€	‚¦ªªª
aØˆ®ë0‹ã8k›T•–aÉEòa‘Yà ÁÁcïpŞŞ?¹÷ÎSc”ÏÿÒ£gyjÒûŞ«÷;û‡z”ô(©ª½wòõy¨õ9òtÜ_—Šê—uÎOÇq)÷qf‡8:t•\.PŠIã¦ËåëåÇ5­•zÚ0úb…ï¢ËiïNÆõ­GÉöM;`Å{‘×®×}9¬å¾Í»)ıÊÉŒ·éšşW*İ¬ãˆŠ¡:’fê:“³läÈë:.Ãˆê*¢hnà†â
v$%¸^º­ª>‹||Åóa•ˆ`6ôeÅq4?ijScš1è”797¹îy¢:çG¨zšßöuÌÇÕÏ+ñ§ÇşóüG½lïlÛ—ıïy"mÛş7c½®í
¹ªñªËS÷ã˜“-×²Ô%§,UrO±ë®Oy1r¡º’¨&–«ØmâˆCR/—‹¸VÿÇ§úäî	¯=ĞÚó8—TŸMÔ39ŞÁøçqÓ4ºi£ùª½ÕwıùË÷}íe‹_"ú‹¸~Êõ²$(öşqŞ·çq­;÷<Nw°ïÛ»c6o·÷Ù$Ş‡d{Ûóù|°ÎÓ•Wø{PÍß*/,UQ®Œºf(Š¨jiš F¢ãJ†¯nd¹z“ôì`b×u«›®§zvh›®k&U3h×fÜÌÇÒvµ8¬¥ºvó7œŸfvXG4RÖ[Åî]7SÏ»ö~ß
*×Qí`¸Ó"ØÜ×qÌ§®ß40Ûƒ¦uwßZ}ÚîÈ¶õÖºãXôºbˆ”?®REVËlŠhÿ`aáö€rmIUÑM,ÅQI’$7R/-ZÏ1ãÚú G©<­Pq…Œ¹ŞÁ09¿f»îüBõDŞ7wT˜fIv±mùºbxàGåT”CK^‘ÃHfçºT~Î5½éU«V©Qó4’l¾ö”1kZKÛEWÒöt1Ñ}ÕM %w]Çq¡£Ø"Šƒ„Ä‚âD@Š’2ƒ‚ƒƒƒƒcÂ®Ï„ÿ gÓw/-áéû"°Âw>ŒÂ
#Vß{Óa{ÛãZ“xrĞÊÁ#w«gOÙÁ"’<·ÉA Î‘Ô%	<³ÂæQ·¬8ŸÚ·‰aˆ!Ááû.ì` È}pXMåÓü<…rQ(g
%_X$[XÂÒŞ°hª ªªªJ”£¢ mP’‚"‚¦	š"‹(
‚,€¡,ê`ĞÚ€²	•ƒ¸d‘¿\0”eU62†66º€;P”e¯#ÂùzÂ¤-ñëºnÈ²ƒÁàˆdÓZãlÈ²ƒ?€Áh&Ã`´æ0­1ZË8ÇeØÈ–1>abo,²lkÁ2onSâèı'Z±S0Šö¥çCOìÙü(u7ûÑ²J½+"Åy—ı¶Â0Ë²ôİÖµÖ$gv7v”bB‹Ä”Y§é,ËYF‚HY—uÂÏIŞ¿òûç´ìHŒBv‹ÒÍ_ş-±ı}ß'ÉÕ4Q²t•ÔLWo•ei¦şÿ¿’$éÕ‘£(šæŞÁsìa×½R¿Ú3RŸ"ªµÖ]Ÿç }´5ˆoT§5ßS÷g'µíÔ(M—ÚnÑ;ÙÏögĞeYÏùgÎ¬©ÊrR?3¯jšüMèMWËÉ´M†e?ÿ¾ofå§[¢›ÒÜô¿nu¥RíöWkSoôª]sJGÊ‡Y1øôHÜ¶ÙüÖ5mÚÙ¤â“>4J¤´ı}Ó$ŠTŞÚÄÉ­y’÷å\¤<ÊÛ™OŞÎ“J¢¤æUÕñ}YT£Ù¨¨Š¾$I*ËnÚ&e5ÿmßÍjißU£Q?ššªoÆ“)›®ÿıù»ù9š)5n©~/Í€ˆ®øqÈq¤v0­9nì¢j=†d(f·u‘ÔT§‡àBŒ¨ËÇ+.ò¬îG+]U!]%Ûp3v€côÿ©}—%/}æ˜ÿ|®o™¬%Zÿznw?¯ºü—š’u½uÓÑ¸¸DÁT#£èDEq3Œ´ÈÌÆtÏ,·0’B’
Å'„„DáHÎ 82MQ¤«¨ƒ¹®»–X¯–uÛÿNv‰…-ñ¯ë®.em+–u3%2œ@óÿ7·¤U‚mÑÚŠ,ÉQ¦;kÈ&eI±šOñKÎEÎÏküëØ­“zÚÏî¿]×».ÃUÓÒUÿ.³ˆôy½r÷²{QC\’b4Ë(,Ñ1Á12©ÑŒF3DŒ:15Ñ‰Š^*e’RÚ7åüËÒ^/ËáLÒvu¯IşKÎp*ç½2œÒ\×·[qCv„„6ĞTª°xØûkşòä+ïÕ{èÿ÷Tİ¼İyüÔšâşÿZ„lEÇ"×AI¹»G";|XÁÜ”ˆ|üHŠx‡î	ø³[”tT×a`,$ÃrEpˆÏ×4QKIm5‰Ê¶$a8`‚`)EäãÁ•Æıí™!W­OmïoKÜsMñO÷ì±5Ÿ<>‚}‹xWy•ª‡_‚q‘E>wóÚù[Ÿ¤‡!ƒV¸I¬WèF®ëÀR,ÇÉş}|ïE>ß£õõi{{™Šk¾G¨¼5ÏĞÛ
õªrşºæ¯r8ëßsuİ·ã»‘4¿š–³b¸í¦Ÿ«ïÎn>«¿Ï|ŞC~ƒñ,ä3æ‚§FzQôfj ©‰¢fezJ£Aj$Ël„2†À1Š@
9^'“×´X,—æœPÔ‹â-Š¼×ä]'+ûUU“ªÓüæ5ù{¥ïªa5–ÖÂnğ¥i/(MÛLi~Mı¹(¹ÓÈ%£Ê˜[A"·A]Æ†Hƒ²AAĞÍ…¼æ¿Ö/MÃÈ[“.­dëŸ6v°Ò6ˆÔ$ò~æ¥ÚæI˜£IÀNaöş m“¼0ƒÕ–é	Ú(èÛ0‡U4°©ÒûYˆ0¸¤ˆ]„Œ»s®Òu*‹8mëHÓ°ÓŠ°ªŒµ’¡QU*Y#c£2"ˆØ1"‚v$Y46FDÑ#Ã#òÃ£ê@!8c`"v…+‹x#Ãb©>”	e2Ù<0ğ„¢L&ª¢lŒlxTrHÆ@mèD<†ˆeÆÅ…TF"8Tœ¦ïLéùôc{›’Íó<`…¶ág _.ÏåÜ8xğıòl³kXµOãáÖ ìÛlÀ<tŒÙ ôÄ ø(
fI™²òdYÓDIÒDQVEYÖÎöÁÎˆ:”Kª
µññ©¨ªº,5iX,vQT¦&Œ'LY&×db±Qa
gà*ƒ’¨)c’sl‘ˆÈ¡Öc`1”ìÏBkZÆÆmÇmÛÆqÜEÛ6MÓZv‰\dÚ#ã¾óœè‰›sz_×qÜ&½‚ÈEQ$»®Ü»‡;,µµI2ÔY‚ ßu¦¸‰wŒÈi7ndß@îÒeS•™ UKğ&Ô:85@“-ğ8A™€iƒÆLâY€ğã€YÚ-û2‚€	PQ\ 2J„ 10nO´Àh«ƒB$p„ `¼J ¤ÊnøÁ «Ø!¯Ešb‰!-
<€¡†H¡ô!
ò.ĞÃpD&‘(ˆ‰‰@3Ãn•‚0$>|	ë´p„ä@#¸P€ŠÀ! ˆ€¢ãBxñkq@°G¡Á=@À (	`9Eå‘ñ…
3Å«0æ<àÆ€ĞÜà=Á
d`4U¸à3ÎODP§X¹‚$Iµ ( Î0¢À.ÄËz€+ø-„&h€Á®ˆ€o‚c¤£ F1ÂWY//<Nä C$Tà~2)³ U%”]`H€6^à…(“ Å2PqHÊ$ı@qàÂ|èA’$jÔex˜D“I„=Ÿ	cŒ'K	ªÂ"…E¡T¦i¢`
ªhhhP¦
¶qU,ª‚aX	æÈK
bÃiÑˆI’AcdÃ q¹\²-‹ğeÛ²,Û¶í¢eÙE’.RÈÅÅ…Û4°ƒ#çõ½mš¦¹±‡\/Ëòò@Ü6Rë+Ü´İuç8Ncï®/üº˜•Û¶uZöxjâ&>}š´qM{ŸÇE¾j-jßG®¢‰Š¦FÑœğïó&*Izú©¤¹ªãdkõfïtò3ô^ˆgô• ?1[‡¶2“YæISä4Q\’tÎ“$}¹oJ÷Í“.^îYÊL³zÕ45d{«zjZô½÷ä$ıúUM¶´l«YW¶]¯7}5)š¶ê7¢µ2¥÷TNº¥êıí©ªQUì@âæ4®ƒí}é>5l®Ãº,‹Ù÷q_òüìCÓ9cùM§åŸ×?Å/Ÿ×·oÒWnÃ¼}iEÔWö']ÿ§ò„c
Š¤]ÿ)¤t‡óÍË_¦T?·¾/™ÊNú%şûsM¯Mß4ã­®w®iãJß×f¼ëWïÏ!JÎÑ_$I’ºçmIê°Êş"—§â¡¯åi_€Š­¢{ë™¿¹Kñe½ÈR¼9Ç²ÅfAuçÅ+­W©µÖÎ`4ëıŞäÌ"[w Şç33¾ı…İó>®õóÿP—ç³?pşçUaÇT…ÊCÿ>Oœïo›T¿ô®½şy[wÏÓZúT/,ş%"%/X°È`¿ˆd,šÔ‹ÿZ|¦ŒO
j u©xPŠiæóº<P·2¥éb^J¿Ëe•;Ò"êÂ»&ñïÛ$} ¯£±%Iã0‘4A›ä'’Åb±T,–…bQ(
…B©pT" Å32&“ÊE$‚ê˜XtâÃÎsÒ›Fş*ŞŒ¥®‚út(Ó¢)ê¬ÀJ?`ßÑF0æ@ÿ6Mòá
}“´LåÃFuíDõ-Ó$"zèç6‰¢¨ÂQUÈISREeTQEP$‚(‚ ‚ (‚.ªªœ!±Èøä 2ªÕSf—KFF”!á¨AR&a0{H+d Y–…« šh	ÇM“š¦iš¦iZ„3¬i—emãR[™e¤EÉ Hâ‘•\¹…:ôºæ·mŞ¨=°ëÎË²Ãpä¸}unÛ¤çHvZkì®qIcË8Çqİ%jå§…[Ş›¤Ejü¨m'BÑ‡‰¶¨³¹Èûg~åŞØ4=ñšˆİ2é¥J–&iòÏş¾_–ŸEÅË»å’ü ËQıæÙµ'Šâh¡!ïİöá×9ô ¹—!¨Äi™™>ƒ™ @†ÁH’s*´„Â¤` aæ¢ åé•€Q…   FD  rÄl¬\y$¿øó]¨óOc·©•¼úRßâ|Y.QlşjŞõ.ÿ5ÛQ·5ï¸›Ÿšw½ÃOwŞåÇªÛºÿé%ûB1ƒÇËÁğÛŞB¿ln°,k,9›áıÆ‰6HÑÎãÂeò üNì Y‘İ67eKK<×7ÜÏb¢¶ñS.1D0ba!,ğŠÎx!°†ß¸8¢gX D¬Â3h¡çáhP;ëa;	·å®ppc€ğØpÛ„iÎºõR©ĞúLeİ·ã7ûhªçÀ	]<Ó$fA³‡1™TçÀR5NS$ÌB].“$gÕ’C{á„¨ÿD ÏËX~­Ò*«xÿø£ÛfgÌŠ¡&ØSq³LÃ;‚bä—¦pËÀíC–½¥ºãğİøsnİúcP'+*e«J¾ÏåëÇÇĞëº¯Ó\—L™Í…«—®°ÕA×
g›ÓhX†À×o’ÕŠBÖÑ/´k²øŒÃcªR‹¥™ÈúÎy:s¦…<i3p¡‘!Œ~7
äšıòAÚğ.ãÜÁ›ÎmÊW™’E±£_Hû«ÄÍ˜åiØ«˜'M9ü>"[Z,:Ğ¥–LÃ±=¥Z…A~LnJç¦A=õŸdÖP)xÒè×pš¬nó±.5-ÒÈşäWXú™L(Ô4•vdçq¸œı*w¦Ê“Í»l:e<ñf™VE;úmùHùU‰º0eÏnèMÇ–6¯àœ¤~àsVx
€Æ;8‚Û]ïpæAFáı(NíÒKœÕ7ÿÄ2…2EÉB…èL•"{Yh8‰5OEn×gÊ¿
s¬5ÔdRtbŸİD¸†EÏ,yM®ÔÕ<óŞVÑ’3uGÃ@¿CPÓ0¨Øwnƒï¤q†F:!.«ÆœÆzv >œæ!P"ú¸ëÌÛ= GHğœÊA»sİë/ĞO£„"ìe8³²×ˆºÇp›Ø&é5yED0ûï%!|ØÓĞ¿İØÏ’DzNëX‰ñH9İÁ7*û¾zkÌ`éÖUS-ôâ3~ù§SÍÌéËŞ¨Ï¼Oã}±ÚSæÍç×£9V–w¸Cb™¦ÇDÚÔ.¹Fµ‰ƒ¿áVü¡rÍ¡ÿ"ÜÚ©	´ÛˆÅzyJ›ÔéL5™Y•Á
oğXÙ``¹,p6 ÷wğŞš©
Â} ãÃa#tÖÇ, ‰ÇkT‹gÈ1ôª¾}%™xüß·r"^ş)"-¹Ï1[bbmZ{ôèÍšÊúL2Êä|•ò¥Œ¾·rÙx$ù“o$Ò>÷Q7×¾(g¾w6³ì†›ÂåIÔc
ıÈ?X6W¹¢9–;5¾5ÈDË™{«ˆDÆæÇŞj5“îŸjœœ{©*ÅØätöÄ5T|M»gÌcÄ°137øªxs¦IÍ?UC<¬&ıh(l°	I'zB£G†¤°L
yfÀYƒ
2=7Ó’§Ã÷tL ^Ï½3…5l?‚¦|ùÛ æçXÊˆs”Õ³mÌ[‚SïÙİÄeM–T=L‚£†#´S9P—ælÚü8zÂX”`üs¯˜ŞyU\«6:éÄšÔÓ!a¹ä2ÄêF»ÎªuÙP\0“yìâMµÌ‰Uë3Õ<´ nÌù´ÀPæ¢fëÌš²€á™8€>±+7…Í¶};ƒÂi-f¦lCmö]TÒ´å£ïª˜ğœX‘ÃH|uµâPÒ¬§òã8%†&â-Ñ"”[ìºg<øNÒO\+>0MŞ¸xp™|­Ô4”í
£T°!ı#XKxdfdüa*éd,<åyw:{ó'C%Sy»äĞœK¦Cí£ üm–:ô‡¦4ùâ[rlÏŒƒüÿ8Xìsç/Ò+#ØCì¢ÊùåŒâÜ¼¢‚Bm½oæÁ„#6ô‰9«›Ë††å^Â3«½ç)ts˜zßğ«×Ö?O•#·§Í™0À,8üï‘›QÃ“şõñn?cë|Âó=ÅÔ˜K–à~øİˆö»8¦D*ß†
sP¯Ú¢´`Ğ¼€<ø7k¢G=Ë‹#³Ù×¨éfº[ùTØãäï]Ñ§´ôgÄãŠdq’ó6/ Û@AQ—‚¾»@×ìôkl”º7(ëš}¿æo v½¾>YU”ÓàØÿ4Èº•#=oH@46Ÿƒìl§ôÓo_1sĞ—ÇÜ´ŞÜ1üºC&`LÜt‰:ıîw’EX®á 9?ÎÕë^”‡²©
`Iìh·¡ÔøfßåƒèXï=ür³øüìøKDè€LKHÎ?ÕKú…(ñx¨ôâçXéœ‰—ù—pı NÇÄTtÿO¼Ûj8Ô+2÷5GïÎøíĞî‚à¡®ı¸à‹ğÀV–¨åà;›,…bVF>n¾0À@J¹n4z)e‘Îíuóı°Z%ÓÌ};nÉÜ=8Šk±ÀQ'¢–2sÉó
K;"rİÈÂÚòIêPÁÀ›qòÅ %ôÓı÷xòˆ$§ê“ÙÓFÌËÚË:õh.éd0•L>_ÛÎA¥Ÿıdcp–E­˜a ÛraQş_ğĞÏ%ÍİÃ*cøKMÖwƒ)‹¯Á5vÇd‘L^œ3†^øÿ0JYh™×ü19•Š9áO³QãİPp{M4i!XnMªÍÕÇ‘S1ÚÑdßŒEÈ rxP¾Õç©c=›9¶wÄz†aÚº]±Ñ7ŠŞnÃ)MEín49¢áíà°3î2¶Í5›œıÔœ±ÓùÖlcon}
‚!aÈØ,cä2´«!¼y½2‚ÜN±Ò†İYçÛçwG¤#ßt–š<ğÇ5!kçšM&C[íœ@'­1wÖí„“g‡‹†[lÌ€İ/ƒaf|Ú¦dS0¡ÄŒ!âUÊÙl«pNU‡³ÁSĞ…]™QÔ`ˆ€!¶z‚Ğ=úº3òS› ÓÄ*+1BNà#Éš§ NØÉWì¾Né1†„= •Öe‡ò=Rİ3Ìæ†1$ÁCÄb„øXIàdÿyäQ¹ÇıÆa*[7”7—
›×µ
3@¹(od€Löè›X#<¤`˜cÇdğ§‡ñf1ì6SòÓT…ÔÿÁ@„ßkîm-Wà^st8R¢^t
M›¬)>¿òk|„ÏiÎj=ÉÙÍñ«áÅ§¡=í®á%JÑl0ó$`ê°ÿZ†ÊÎôaM%é:"ÑÓf“Ñ;}"¼ü'$²a¡HŒ¹oOŒœ&³ËĞsÇíz`®,L_C¦’Áÿ¿)7B>b2B·›F6OÎ»’M!s»C”=\ ¿ÈsV¨]Grş´Vóà¶!ç³joˆ[Ü‰YÃŒ™e¨îSDšæNÍ Ñ
Î‡eÏ§Ì/Ç{ªîä*ıÏÏ0¬¸ƒèt5MåIÍ™ãH¤Ö*Têà™fF–ãë8Õà#â”©À$¦
"`ôœbbP—ÄSÍ p¿S¶x­”Åt«ÉøtØbÚğ@’š1l¼îF#š[*Q§#–ú[·&eŸƒèX…wãDbE lD7#„æ×ºwJ¦#ú¬+vàÛæ
Ë ƒ\jKá,^–N­y„;I0bø`O^7Ü¸R,A§ÆXá}¦aèç$,:ŠôÔ‡ä˜#1|eì[g\PĞªFG9+g‘èCò¼;Ô#•©¤*›H‡œ^¸×ÙiÇì»!¶Ù¸¦Ùüa¤Í÷sÿi¨5"^)ÔåŒ®´6õòÁ¤ÒÎ˜6fˆ\…ªPa˜­FÁróæòÓ0o¹ŒøSÏ˜Ù?|ØÆI>²šíáÁºsØ‚n<H,C–Ê$˜ÖÌÒ{Æp”ÀÌK7«ô’ìUã/¤Å:Rúß³˜!`¼ùâpÕ5¶•Üh%8÷©Õ7¿çA¾«ûÎ8ğÌ%UğÍ’¤ŒqŸ"É1®!_%ñ§Ñ+° Êã¡be);ß};Ï´–ã	œÑŒAI÷cÀ›+L`OpˆR§Çø£AÅœD„{â±[#Gu¾3cvìÉ	è›\€N_ŠuòÍB^?fÌæŠóŠºÍ%Öà	[OÛ6B>xŠç kÖOg	€¦Ä§ã!)¦ +ÂvN3~#"fófPìzŒ1×ÁS"‚“ğIFkª½‰ì8óÍDû§ã+Œ*ŠÜ¼Š9‹Í(™ÎÃûÕˆ·Î›Îß{ÑÂÓNNƒ€‘àÓJpNÏB&sĞúæ¹>“?e'O*->
Êñ<ìÓI¨;è}Ğ”/²ĞiÕÃÃ67Ò›Ê` e¿à¥Ÿj“šÇ¥ĞòXÏŒ’™6Ä™ñæCÃØÅT3)ƒÈ€œ©_f±«ş÷ÌÑˆ.ƒñø¹FPÓi:22¼˜›}TÀ¼ItÎ5 ¼™×ÿ"}D!‡>P‡´v[Áf¨¤P19 6SPƒÊ³çFÇm°øÉZøjÆ•Ö%ÏÇ™ÇŒÑ²íùğÁıä% 0ÃŒÑL¦ƒçS§èC¥Š½[Ì+gVßÚ|˜Nª!tvBÏO-'¹p ­£!¬!r8AÎ#=dœ=1zÅ¨G©ÆblìHÏHüÄ@Tøaæ3ÍFé>H—s"şŞƒƒr¨‰ĞÌ:Ù-´R9Êuu^M&"‰®¯ˆb~™W7-×8.Å ¥QáqjW-»”ŒÆ&ÎÈsæÀœUÃ®ƒP'’^¦²²3ç=\´Çáù“ëçñ¨¼LäıG1?fq‚ïV|«O#İqä_ñ ½Iæë-ñ¤Î¸[ıHˆ¯Á¼šÑ¨V§cà©qZV(`f˜ìf|kƒÀäç$ı78©5*Ø/÷	1‡…¹2@;xsƒÿCşûc•³ŞÀZÅ‚{M‚Iè, 5u¨—Àrz=®ÔğÁÓÂ(\c"é©ØQƒÒÛ6Oa#z¨+<Œ±õ”ÿŸÛäq@gtª4ÍªÅf†ŒÔiÓšáJœbz‚ÌŒ#øÄ€)ö QÏ²ñ¸ §\„ mÃ¿‡09XMg›çKçÃŒ’Y'†uâã2\]¹¦¦y™BCËäÆÜçğ1T]`ÿ¢ŒyX{ù¬IùÓÙcÌæó…\4æ•úOg¦rÃ‡²94j¨¡:ÉğkMÕõtÖlğ~b'³zvlØ1´ŸñŠùñü±“vÄÚL$Ğbkky?!qTi’[öšQL´÷'¸mîÉ™÷c3újàqx(#…”€L%W{lø½ı_ŸÉÙÊµf˜0ÇÁL·„©ÏÉLsä(¯Ş“¹Ÿ; –üë^Ú;ç“9VGmrq€GQÂ7à˜^†ùDPLáôgSe§´«‰	õh5ÌlüÈ0m<Xy|×ÜÇÙñ˜£W:ÓpZ³
»r*é6íQT¸ğæ€|ü¤Ø$;Èâ/œ÷Àâëü‘LØèœ-ÄHa|›KÏÎœiFn°‚ÕÖóqâ#¥{hˆò3ñaïç„iÏıŸ¨WS‘ §("æ‰ÁÑFÌ•·­Ã	\´s0rÏZ×·mH¬Wa’'_øß~J¬Pñl¶noÙ8xìÆóCĞL‚$˜¹Œ@ø?¢hxæØ4ñL™n1#¶N@±†9±w¦©e©JiÑNf¡5/ˆæ ÑÉ‹Şejvvã„}>OF(fÜZ”ŒòÑMc¡õ=©€sŠáÜ¼*cÖ”™mBÈ³‹Å\®Nÿsƒè™]˜MAÅ‘§r¥Äx¨»v” 9í$B<]!zÃës—Ø#áTÀ5““ê»/)êä(tà±:A¡ÄP50cUZªş$¥ECxb’C¡¦	M®wèbÚ“X%âöÂ+y³È¹9lšçÄxûQ-œ˜†BMqmÃ±zËÎEúœ6€ï`@¸¡÷Oô~äÌ­ĞÿAl?õÇ6‰ì©ìt™ó±5X^–ºØ‡˜Ójnºë†ƒØæ™0H9LxÀ`™£âMÌrë;P]›³ö<Ô‰b¡7@¸/ø,¾zHÒŠ#ù Ç9„*s^®¯ÄàõıœÁYi3ˆ”XTÆ¸‚EsQãösÇábiåÇ¹ù—-ÒÈ4öÙË%ßÙ<°/ÙÀúÄÁèCæ¾™%“'ã\s Šæ×‚ÑÈg·4l1sWrxöÏ»ÇÊœ°†É‡cÅElœ¾4qÎs~J›N¡¥‡b Êˆí•Cà\Å‘ßÉ(n®b:Pünv.Õô®McCöö8Ö§º¡†¹FXaDVÅ¹¥Í±dlkƒó˜¾§q6é,9YUÑ_³Ø-uÈ‡ç‘Éy¬t8¸ËyãÍg2Ä?ÛÏZr>ó'¡SÃ†é óÊôš–YÕä3Éäİ¹"uJO:¬±Œo\xÂ¦we8ñ_ƒçÆñG <ƒ¥ù6“™ÛÏ0¶¾•ƒ=¨cêÜULº,¶9 C;<bûd¶>:õÜH¦x£HôpLÌÀ}Cã5•»}Ì/©XâíNC,ÃûHçÄÎpD§`È1ĞÅMkfŞk‘ù£'æÑ‘Æ·uŞ-´ë°ü‹ºƒáœóêš¼fjLÛHÆX­õ´ßå4c˜¤ÒàA-èÊôg¦:Ş™Ğ±Su2RØ2ÃæM›ù½€7f4?=U2Æ…±øõÄAóÌ#,(Ì¢ƒÙ¾FÍ™nmódËÈvüUÂî'ç”0ßÎPWcŸ	†3t'j´uƒÏ¯’ÎÕ‹×sû,>Rm=ã:
‚á‹C,—JáŒGx–ÊŸf.b3ôÿ8"ÚCg[£‡tƒYı»è2w3è/ÛuÕ$º/BĞsèàndñÇÌÎÈÓÆº4á(Yjrv“Ş§f*£z”I ÷0*kOfu 
YÏëDâ 1ºßØ1{Æ~,&?Uö²Q=«ÕÈ¦‡×xÖbœœL"fÅÓ–¸†­'—]ÿ £c¾^üpÖVé€ãYà«İL:yqO¢ƒ¶ƒ˜ì¡xÒéwÖÑ0×˜åà¢3lüœ0šQ¨ùÍÀfÆqùÎfÛwbİÄ¸Kº­³Gèpæz]ğÈ¸Ør£;•È; KÿI6PM™ƒ
¹”kÊ
¡AH^cL5¯¹±ÉÃ~ğH‘‘Ù§fx.Vï›¨}~Ğæh†Àkz z.X}½ƒ³Ùˆ‡³gMP”œ„G³ÛÈÜè(´‘Ä?š1'¹lëlæálk0šå JÛ¨èêDÊˆ0ìˆıÄ¯ÙŒrz¡ö£ —zÁÖ3øÃwşz:Ö›¹s§«7ãÔ›WÒzçÀ4³¹ı¨D(>3jIF9ËúÈÑÌ½‡u(ò÷¢ppk!+Ö;sQ§eÍœÛÁ ÂM^mÌŸÚ¿)tºv<bÕ™{N\*}ÜÎÃ½#+|“‹¢x«ÇÌ”Ş4aäUñÃÅÍèŒx)ÈáÁØEm:kºÏfôY÷ÖOıv8`;àÇ…)nª«_úâLø§ğ`6™>çÕ§ˆbĞ{sp†ÆèsyYSé“8½©şù~ššÌŸ0EÅ6›¤ùïÃ8I÷8Š‹Ú(	¦hOÙ`€†û“‡3İ[¼CLæC­faE´ãtVA`SPk¢@ËŸ_\Âhç@Ço“}s0¹”5&£Ø±Øoq=GyúÃŒsŒv!´GÿŸ<c§rí+’M:L„cä0q.O4]šï?ÔÕz‹jŒşÉ,>I'ú%
&d^è²œÊµóã”4SKÜÈ^é|º0æqÍMØ ¤3Ñ^ÖyhËhÅgb¸`ªÅóüÖ–ùğFn£“ã”TU+ÖsTï2§Ê…áxë(6f™/‰³‚ giFnœâ°ƒaTÒZãuãêÉÆ TèoTÓoBÓE*ÒÈ‚\ŸñÀÜöÎ4}vAŒé+-F›b½Ş>Fíİ30î<Ò6ÛôÈØi×OhÛ4º@9)ØaƒÜ´qwl²ÇÄ}#o-³ŞÆûtËñÚF¿
ß3²~x¶s„;uš)Ãg>‹h,ÌxFç}JÓóY'; )Z;kæĞğvr¯	3Fh´„ÜË jÎ‘IÖS‘8î~È?p@(d-q>sLJ“Ï2"šÕç.Ë”­<ÊRã	Í%N×1“/ğ)>‹hœ§ùsÃ)IæıØMÒîåæ³8Ó^ÂÈÌ'4ßö¹ŒóÚcÆ9ì±Œß‚êè£HÀ{ĞDºE-†Ã2›YxÓÙ6äÂæ³dw‡¦	Ê'3ùÅ×é¿LoÒÂ¯LG8âÚ:‰>µxÎ`‰#Út¬!Íô[$¢xÔ † ¯xsÙ«§³ ºîÌ`±Æ4<ÜSE3ª#'ßóÁè%~-z‡ÆK2·ù3§Éûuí²mßßOæÇŒ)*ôL¢ŞëÉNÏúoøJŒt{˜òvrFq¢&pœ³Á‚Iæ„‚«29hØoN{k>úzé ]?À-OEwˆ˜&ÙÕA9ÂÑGqŠâóÄìGÌæÑ?œ%f‰mZG98üaÍ€A¾c«EF‡
Y,àyÊL%ÃRl³5‡‘?xí4Ï}4÷ãæ"s–Ó\f{ªñjÂ“©Ã>ÿ˜;ÌÅà ëñ¨Ö<¼~zÃPiJ“ı{¶ÇÏäêşÎ3¯†¡„VÚvdĞ\¿ø2†ŠpßŸâa(YÈ×=w!œcÊ~	Hx>CtsÚ†ˆk%”ƒßş27ÜtÜÍ†8á¼cY\"G²œeÇˆÖ„å¬Îmò·ù,"Ä(ƒÊÏ*ÚüœÎÑ´"Lš‚Ì±<ö†®
?Ş²xg†r:\Ï,–£=Æ…Ó¿ÿöƒiÿÂ<9MÌhÀúTk§ƒxÀ¤gÒÜ‚9í5³ci_Óæóš±±L <˜m±pkE1ü×üg+ƒx€^ß´_]ó&E3‚Å0úJÇY¸ş³S\û£˜Ø‰açÈğõgßD»šQÛÎB¹G%+İ,B•§”ş†ùii#-TœıĞ©´ErÄò†àqNÆtGƒêùh9ù?5À—â±³­V|bM	l:?ŒS3êñÁLãY¸F3•ÂXFLq1+›~ñØÌ·ÑIåoÒ4öµfÿy1ãè©şD%z|à`'ÜÑ }â?âeHt› ×²ÉQ™‡aìLç`Lº’ÀÇ&)ûÁ…˜%õ'ÃSJäßÔ@˜Aä:Zú*{êÓÛŞsÔzøgüÇFYÜ …ªs®EÖ¸Õi[èL}2£pÜ!QU8
ç[tµ´r7÷„ò!-ÊE¦ŠRİRÃô@{ÊÈòâñ6Ê¦ÀæYeÓ³>3ÈÄµ½¢Yà§
Wø-×Rªá ¥1¢™Qê'Dªñ	f–»RF¶İ§ÎX$iİv€²-èhL>É†‘0?Ã³zf.¬6Ÿ•Ì€â‰,öƒÕädWM^ÔsÄÂbMê”(<ÛäI š‡ø.P6ä{‚éqÁ+Iı‘ ­&Ğö<  ›ŠUìe¶¼R~Ó9ïPª©^ÍuO)Ÿ¨1wƒÎìCV¾ßŞ2¢FúÔ> °¼Q:f˜O„x*í)EbtTHŞDôŸu¨Â[ÕmórÃ8Irÿr"+2”ÅÎ?Şçİ¦17ã€Àşwv…65-İÅÇ<SÿépÎqzem™¯Õ™ÿIb<Æ>2ÌÄ;oÛG·şÍ—Ğê—0€2¡Ñ¿ĞÿFB¯–‚3vŒÂG0P=¦›Ê®Ë1+Ç,ĞÒJwÀâV‰ø9´ôI"zÉ²gEÙ£Hfj­Ÿ›9¤²I¶Slò&6f¥ù,ì±s¿œKª$­;d™¡­Ş/ÜOÛˆ\1J>{Wù‡	KÅAvKÉvÑ-İ'$ZŸåf›áÂŞhH;ıáQ€™åªA*d2;=ŞÔiüsD\é¥ËÆÍİ%.:3c,8ôªFÁgWsyjÓ/ŸËîË9€¦‚ÁÙ"Ã³H?Ï¶‚¨HãùAñ™ìÓBä¹ày k7vM‹*Ã 1‰úç2xOÎ³û”İD|ŸÆZ†Ì¢wŠfÄe¿ÌSj~Ïbaút¸´ah1£$½›šîÅƒ¨ª‡ÜÓ `èY Ã`€QMÚçÅ5‚4HV~tìÿÊdÂ‹£ŸŠ>Ü‘†±€@:`ÂºØSŸ‚>MÇIzÆ~¯eY„Ò^–¹™7éøû#ñ”KqAƒ¾i-øƒiQw‡qb*®öA‘ô˜\¯fŸÛIp†¹¥Ÿîiâ½E÷¹öašI4DÊÉhÀÏ…]ëY¤Œƒ;š7Œø{¡˜/ÉÁÈ¦kÇ?JÎ×™UJW‡jû2j`ÎA†¹5Î}“R¶aÎáÓP™…vµ:^&èNƒŠúµà¦ñAãŒ²ŸÂ“¨±•¨ F½ÅT_Ú	i4Œ­iëw¦sô÷I=¡iÜ¸yÌ[ù±¬RòÍòáÍÇÖœ¢äòõû7h†şÌøÊñøÕyj›rEs©?fašO¦ªih˜À±Ø˜«7Ìî¡èÜJšvÚ¸Ğ(u |ö¸fb Kjd®f±ÓAÊ0¡Ã6´2Ú¥¹m­ÎêÜÉœ¤ã´î±–Á}e7÷wC›şCğM' 7d¦@É†1ºQ^™pß„Æ¨ƒút/ÌyÄ`MS RÁ€ŞÇé„Âˆ´´rgñxv6²<,ºòÇÍc;˜›|ÒÁÅ¿ÙòT%„£†¹Ü˜ôú5bÕj'ToçşéYiÔ/7ò @iºÈ V¤]¤ ®b;ZpNâşú+yÃšv3Ña2¢Ş5› 2uò4DšYÂ)óŒ5
œäYè:ù)’qlvÑcZï< 4‰NÓr€ qôy ››3f\ééáÖ¦© |2¨L÷~9à“dƒİş±8}ã…&S$mÔß!Ró5VåÏ¹Ï§“éğ¼²ÓRnùŒ9D' ÑÕã•ËŒŞWœËı3JrÖÌëÕ¾ÊæØ0OCÙNqÕ\`gÈ©ëPŸÓùeBÄ6BŸøé“y–™8xé îÏbİ–&3)u@X4ÄoŸ ×v1®.cj§°›J;Ec4@ùAÿï‹ÇwFªÙó‡^õ‡’$ßj‚|ç¤ê9Äì}Z;u1X$}³¯äQs–MDùÍ|”	×9™Êë*n%–R	Ãê*OÂÇGCÎR9Á†mŒó*e`fÁ÷ñ G¬GNB`q<‡Pã|âßïîx¹FâhŞ11…Úó Læãg›fK³(¬şPßø·Í4Ô/kŸc±!Èby`NÌlg.3¹û5è¼„4¿T`¨ øp<ü4K³ù=½y–‡y÷´¼¢#ƒ$G\Ú·ÓWœtˆ¢VÓ©oU›&ŞşQÌÊR\û+ˆcpÖïâÉYúAÅ„{9:{‡4Š3 Å?aŸáÁÕªóùxÛ›õ1úÖ“ãs”P3äçˆ‰×œŸæWxz>œQwiŞ“'›‰·rİ~@àzßÔj”Œ5µÙc&èSÏGçXıÄ$¶AkÚ£u4ŸªSª­ˆ~#Ä¼ÏƒĞTQÈ›¶!Är5¯ñÛ|h¾Zø«c2¼©šo&öy2ğ•ˆr|d,·²¡KËÁ¤Óî	%º8mÿ|N™,I€/Ï}¸C~HCˆCö|6Å%c¼¥¨¦j¤©ü»Û{ÅÏÀÒ£Ø‡°Ş|<ñ 5z's€SúÃƒÉ#Ü‰Z]Fïxã¥Làİn˜<ï?–ƒ,ZÖQ¦%/?Šğê%¯‰
à,hH”ÌÕ2ÙVºDu†uÊ¾}ßù¼9M¯qrD~|‚ZV–º~ââ€ÎRd<êšÏq;Lj+T&mf€›º8ÏÃD:ÍOggÓÿ0s¦Q­›LhØ%k¬wP•TÑ0®Ÿ=9)3àø5 æ5¾û}4Ÿ“Nı²6Ó]42tašã¾È^`š@O}<×{€C×°åö·×˜óİíÎC¿Í*j˜•`ß¶!™YJ‹öÅŒ¡_#%œÔ|XdV1G76Æ{¸`{ƒ4ğè7ê¿è­a_\SKÀ„…É©ÏÆö©ª&³Q¤3Óó9 	•Ççğ½}¦4XÍI?Ògó†Ñ*b2ÊÎj"Øn„W<?g©!T˜ÏéŠÍ¶£Uİñ'ã¾5bTÕŞçï™xE×=3kÙ©}á&ù~UlíIÿV—ÅU9IÀİà(:=šª›©ËmÙ(H5H@shSÃ:@f0áèaFe               HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã HìÈ   ‹„$è   H‰$HT$8H‰L$HL$@‰D$ ‹„$ğ   H‰|$(H|$H‰D$$HD$(fHnÀHD$0H‰t$0Ht$XfHnÈH„$Ğ   D‰D$flÁfHnĞHD$D‰L$)„$€   fHnÄflÂÇD$P   )„$   fHnÀHD$fHnØHD$ ÇD$`   flÃ)„$    fHnÀHD$$fHnàH‹    flÄH‰D$HH‰D$X)„$°   è    …Àu1ÿt$@H=    ÿt$@H‹L$hD‹D$pH‹t$X‹T$`LŒ$   è    XZHÄÈ   Ã _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii    _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii    _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii    _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii    _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii     BF16 templates require positive N/K/T and aligned operands      BF16 template static K does not match operands  BF16 MMA requires complete row/K tiles in every split           SH=    è    j E1ÉA¸ÿÿÿÿj H    H‰ÇH‰Ãj H‰ÑH5    j H‰    è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ E1ÉH‰ßj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ H‰ßE1Éj H    A¸ÿÿÿÿH5    j H‰Ñj j è    HƒÄ H‰ßE1Éj H    A¸ÿÿÿÿH5    j H‰Ñj j è    H‹=    HƒÄ è    H=    [é            token slicing requires positive dimensions      BF16 MMA grid exceeds CUDA grid.x capacity      ./src/ops/linear/bf16/bf16_template_launch.cuh cudaGetLastError()               AWHcÎAVI‰ÖAUATUSHìè  H´$À   H”$È   fHnâfHnÆH”$`  H´$@  fHnêflÄfHnÎH”$¤   H´$    )„$   fHnòfHnÖflÍH´$¨   H”$¬   flÖ)Œ$€   fHnúfHnŞ)T$pH´$Ğ   H”$Ø   fHnæflßfHnêH´$P  )\$`H”$€  flåfHnîH´$°   )d$ fHnâfHnöH”$´   fHnúH´$¸   H”$¼   fl÷fHnşflì)t$0fHnòflş)l$P)|$@…ÿÍ  …ÉÅ  H‰ÊHcßM‹>HÁâH‰\$H‰ĞE‹_H)ÈH9ÃI‰ÀH‰D$LNÃ1ÉE‰ÁD‰ÅAƒá•ÁAÁøDÁE…ÛECEIÃHcÉAÁøMcÀI¯ÈHùÿÿÿ  ‰|$1Ûéç   f„     H=    è    H‹    H‹    A¸ € M‹M H‹¼$  ¹   Ç„$ø      ‹´$$  H‰„$ğ   è    …À„x  è    ¹S   H    ë‰ÇH5    è    9\$µ  L‹L$HcÃM‹>I)ÁH‹D$A‹WI9ÁLOÈE…ÉAID‰ÍAIÉ1ÀÁùAƒá•ÀÁ…ÒBIÂHcÉÁøH˜H¯ÈHùÿÿÿ  ‰Œ$  M‹n¾ € H¸      H‰„$   I‹FM‹fH‰$E…É„ëşÿÿH=    è    H‹    H‹    A¸ € M‹M H‹¼$  ¹   Ç„$ø      ‹´$$  H‰„$ğ   è    …À…ëşÿÿóAo<$H‹<$‰œ$¸   I‹GI‹‰¬$¼   A‹OA‹wóo7)¼$€  I‹|$H‰„$Ø   foD$ H‹    foL$PH‰¼$  H¼$   foT$0fo\$@‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…óıÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZéŒıÿÿ@ óAo$H‹<$‰œ$¨   I‹GI‹‰¬$¬   A‹OA‹wóofod$p)Œ$`  I‹|$fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…ŠüÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é#üÿÿ HÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè    ÿÿÇ§  ¡Ú ·  Óß ì                 AWAVAUATUSH‰ÓHìè  HŒ$À   H”$È   fHnâfHnÁH”$`  HŒ$@  fHnêflÄfHnÉH”$¤   HŒ$    )„$   fHnòfHnÑflÍHŒ$¨   H”$¬   flÖ)Œ$€   fHnúfHnÙ)T$pHŒ$Ğ   H”$Ø   fHnáflßfHnêHŒ$P  )\$`H”$€  flåfHnéHŒ$°   )d$ fHnâfHnñH”$´   fHnúHŒ$¸   H”$¼   fl÷fHnùflì)t$PfHnòflş)l$@)|$0…ÿh  HcÆ…À]  H‰ÁHc÷L‹;HÁáH)ÁE‹OH9ÎI‰ÈI‰Î¹   €LNÆ1ÀD‰ÂE‰Äƒâ•ÀAÁøDÀE…ÉEAEIÁH˜AÁøMcÀI¯ÀH9È3  H‰t$1í‰|$é“   €    è    …À„c  è    ¹S   H    Då‰ÇH5    è    9l$Ÿ  H‹T$HcÅL‹;¿   €H)ÂA‹wL9òIOÖ…ÒBA‰ÔIÂ1ÉÁøƒâ•ÁÈ…öNIÎH˜ÁùHcÉH¯ÁH9ø  ‰„$  …ÒL‹kA¸ À  H¸      H‹    ¹   Ç„$ø      H‰„$   H‹CH‹¼$  ‹´$$  H‰D$H‹CL‹H‹    H‰„$ğ   „ÿÿÿè    …À…ÿÿÿóAo} H‹|$‰¬$¸   I‹GI‹D‰¤$¼   A‹OA‹wóo7)¼$€  I‹}H‰„$Ø   foD$ H‹    foL$@H‰¼$  H¼$   foT$Pfo\$0‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…şÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZé¤ıÿÿ€    óAoM H‹|$‰¬$¨   I‹GI‹D‰¤$¬   A‹OA‹wóofod$p)Œ$`  I‹}fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…üÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é7üÿÿfHÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè    ÿÿ¸Ï  ¹ò Ï  ë÷ „  ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    H‰ÅH‰ßè    H‰ïè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    H‰ÅH‰ßè    H‰ïè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    H‰ÅH‰ßè    H‰ïè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    H‰ÅH‰ßè    H‰ïè    H‰ÅH‰ßè    H‰ïè    ÿÿ´£  ÿÿ<d -  Iw _+  ¡î ·  Ó é+  «Æ Á  ğ‹ †  ÿÿ_˜ u  ‘ ª  ÿÿ¸Ï  ¹ò Ï  ë÷ „  ÿÿ_˜ u  ‘ ª  ÿÿÇ§  ¡Ú ·  Óß ì  ÿÿ_˜ u  ‘ ª  ÿÿ¸Ï  ¹ò Ï  ë÷ „  ÿÿ_˜ u  ‘ ª  ÿÿ¸Ï  ¹ò Ï  ë÷ „  ÿÿw³  ÿÿ&d -  Iw _+  ¡î ·  Ó é+          USHƒì‹O…É~;‹G…À~4‹W…Ò~-¨u)H‹H…Òt!ƒâuH‹WH…Òtƒâu=   u9HƒÄ[]Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè     AWAVAUATUSH‰ÓHìè  HŒ$À   H”$È   fHnâfHnÁH”$`  HŒ$@  fHnêflÄfHnÉH”$¤   HŒ$    )„$   fHnòfHnÑflÍHŒ$¨   H”$¬   flÖ)Œ$€   fHnúfHnÙ)T$pHŒ$Ğ   H”$Ø   fHnáflßfHnêHŒ$P  )\$`H”$€  flåfHnéHŒ$°   )d$ fHnâfHnñH”$´   fHnúHŒ$¸   H”$¼   fl÷fHnùflì)t$PfHnòflş)l$@)|$0…ÿh  HcÆ…À]  H‰ÁHc÷L‹;HÁáH)ÁE‹OH9ÎI‰ÈI‰Î¹   €LNÆ1ÀD‰ÂE‰Äƒâ•ÀAÁøDÀE…ÉEA?EIÁH˜AÁøMcÀI¯ÀH9È3  H‰t$1í‰|$é“   €    è    …À„c  è    ¹S   H    Då‰ÇH5    è    9l$Ÿ  H‹T$HcÅL‹;¿   €H)ÂA‹wL9òIOÖ…ÒBA‰ÔIÂ1ÉÁøƒâ•ÁÈ…öN?IÎH˜ÁùHcÉH¯ÁH9ø  ‰„$  …ÒL‹kA¸   H¸      H‹    ¹   Ç„$ø      H‰„$   H‹CH‹¼$  ‹´$$  H‰D$H‹CL‹H‹    H‰„$ğ   „ÿÿÿè    …À…ÿÿÿóAo} H‹|$‰¬$¸   I‹GI‹D‰¤$¼   A‹OA‹wóo7)¼$€  I‹}H‰„$Ø   foD$ H‹    foL$@H‰¼$  H¼$   foT$Pfo\$0‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…şÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZé¤ıÿÿ€    óAoM H‹|$‰¬$¨   I‹GI‹D‰¤$¬   A‹OA‹wóofod$p)Œ$`  I‹}fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…üÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é7üÿÿfHÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè           USHƒì‹O…É~;‹G…À~4‹W…Ò~-¨u)H‹H…Òt!ƒâuH‹WH…Òtƒâu=   u9HƒÄ[]Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè     AWHcÎAVI‰ÖAUATUSHìè  H´$À   H”$È   fHnâfHnÆH”$`  H´$@  fHnêflÄfHnÎH”$¤   H´$    )„$   fHnòfHnÖflÍH´$¨   H”$¬   flÖ)Œ$€   fHnúfHnŞ)T$pH´$Ğ   H”$Ø   fHnæflßfHnêH´$P  )\$`H”$€  flåfHnîH´$°   )d$ fHnâfHnöH”$´   fHnúH´$¸   H”$¼   fl÷fHnşflì)t$0fHnòflş)l$P)|$@…ÿÍ  …ÉÅ  H‰ÊHcßM‹>HÁâH‰\$H‰ĞE‹_H)ÈH9ÃI‰ÀH‰D$LNÃ1ÉE‰ÁD‰ÅAƒá?•ÁAÁøDÁE…ÛEC?EIÃHcÉAÁøMcÀI¯ÈHùÿÿÿ  ‰|$1Ûéç   f„     H=    è    H‹    H‹    A¸   M‹M H‹¼$  ¹   Ç„$ø      ‹´$$  H‰„$ğ   è    …À„x  è    ¹S   H    ë‰ÇH5    è    9\$µ  L‹L$HcÃM‹>I)ÁH‹D$A‹WI9ÁLOÈE…ÉAI?D‰ÍAIÉ1ÀÁùAƒá?•ÀÁ…ÒB?IÂHcÉÁøH˜H¯ÈHùÿÿÿ  ‰Œ$  M‹n¾   H¸      H‰„$   I‹FM‹fH‰$E…É„ëşÿÿH=    è    H‹    H‹    A¸   M‹M H‹¼$  ¹   Ç„$ø      ‹´$$  H‰„$ğ   è    …À…ëşÿÿóAo<$H‹<$‰œ$¸   I‹GI‹‰¬$¼   A‹OA‹wóo7)¼$€  I‹|$H‰„$Ø   foD$ H‹    foL$PH‰¼$  H¼$   foT$0fo\$@‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…óıÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZéŒıÿÿ@ óAo$H‹<$‰œ$¨   I‹GI‹‰¬$¬   A‹OA‹wóofod$p)Œ$`  I‹|$fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…ŠüÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é#üÿÿ HÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè                   USHƒì‹O…É~;‹G…À~4‹W…Ò~-¨u)H‹H…Òt!ƒâuH‹WH…Òtƒâu=   u9HƒÄ[]Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè     AWAVAUATUSH‰ÓHìè  HŒ$À   H”$È   fHnâfHnÁH”$`  HŒ$@  fHnêflÄfHnÉH”$¤   HŒ$    )„$   fHnòfHnÑflÍHŒ$¨   H”$¬   flÖ)Œ$€   fHnúfHnÙ)T$pHŒ$Ğ   H”$Ø   fHnáflßfHnêHŒ$P  )\$`H”$€  flåfHnéHŒ$°   )d$ fHnâfHnñH”$´   fHnúHŒ$¸   H”$¼   fl÷fHnùflì)t$PfHnòflş)l$@)|$0…ÿh  HcÆ…À]  H‰ÁHc÷L‹;HÁáH)ÁE‹OH9ÎI‰ÈI‰Î¹   €LNÆ1ÀD‰ÂE‰Äƒâ?•ÀAÁøDÀE…ÉEA?EIÁH˜AÁøMcÀI¯ÀH9È3  H‰t$1í‰|$é“   €    è    …À„c  è    ¹S   H    Då‰ÇH5    è    9l$Ÿ  H‹T$HcÅL‹;¿   €H)ÂA‹wL9òIOÖ…ÒB?A‰ÔIÂ1ÉÁøƒâ?•ÁÈ…öN?IÎH˜ÁùHcÉH¯ÁH9ø  ‰„$  …ÒL‹kA¸ À  H¸      H‹    ¹   Ç„$ø      H‰„$   H‹CH‹¼$  ‹´$$  H‰D$H‹CL‹H‹    H‰„$ğ   „ÿÿÿè    …À…ÿÿÿóAo} H‹|$‰¬$¸   I‹GI‹D‰¤$¼   A‹OA‹wóo7)¼$€  I‹}H‰„$Ø   foD$ H‹    foL$@H‰¼$  H¼$   foT$Pfo\$0‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…şÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZé¤ıÿÿ€    óAoM H‹|$‰¬$¨   I‹GI‹D‰¤$¬   A‹OA‹wóofod$p)Œ$`  I‹}fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…üÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é7üÿÿfHÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè           USHƒì‹O…É~;‹G…À~4‹W…Ò~-¨u)H‹H…Òt!ƒâuH‹WH…Òtƒâu=   u9HƒÄ[]Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè     AWAVAUATUSH‰ÓHìè  HŒ$À   H”$È   fHnâfHnÁH”$`  HŒ$@  fHnêflÄfHnÉH”$¤   HŒ$    )„$   fHnòfHnÑflÍHŒ$¨   H”$¬   flÖ)Œ$€   fHnúfHnÙ)T$pHŒ$Ğ   H”$Ø   fHnáflßfHnêHŒ$P  )\$`H”$€  flåfHnéHŒ$°   )d$ fHnâfHnñH”$´   fHnúHŒ$¸   H”$¼   fl÷fHnùflì)t$PfHnòflş)l$@)|$0…ÿh  HcÆ…À]  H‰ÁHc÷L‹;HÁáH)ÁE‹OH9ÎI‰ÈI‰Î¹   €LNÆ1ÀD‰ÂE‰Äƒâ•ÀAÁøDÀE…ÉEA?EIÁH˜AÁøMcÀI¯ÀH9È3  H‰t$1í‰|$é“   €    è    …À„c  è    ¹S   H    Då‰ÇH5    è    9l$Ÿ  H‹T$HcÅL‹;¿   €H)ÂA‹wL9òIOÖ…ÒBA‰ÔIÂ1ÉÁøƒâ•ÁÈ…öN?IÎH˜ÁùHcÉH¯ÁH9ø  ‰„$  …ÒL‹kA¸ À  H¸      H‹    ¹   Ç„$ø      H‰„$   H‹CH‹¼$  ‹´$$  H‰D$H‹CL‹H‹    H‰„$ğ   „ÿÿÿè    …À…ÿÿÿóAo} H‹|$‰¬$¸   I‹GI‹D‰¤$¼   A‹OA‹wóo7)¼$€  I‹}H‰„$Ø   foD$ H‹    foL$@H‰¼$  H¼$   foT$Pfo\$0‰´$°   H´$  ‰Œ$´   HŒ$è   H‰”$Ğ   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )´$P  )„$   )Œ$°  )”$À  )œ$Ğ  è    …À…şÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    XZé¤ıÿÿ€    óAoM H‹|$‰¬$¨   I‹GI‹D‰¤$¬   A‹OA‹wóofod$p)Œ$`  I‹}fol$`H‰„$È   fo”$   H‹    ‰´$    H´$  foœ$€   H‰¼$p  H¼$   ‰Œ$¤   HŒ$è   H‰”$À   H”$à   H‰„$   Ç„$     H‰„$  Ç„$     )„$@  )”$   )œ$°  )¤$À  )¬$Ğ  è    …À…üÿÿH‹´$   ‹”$  H=    H‹Œ$  D‹„$  H‰´$4  ‰”$<  H‰Œ$(  D‰„$0  ÿ´$è   ÿ´$è   LŒ$°  è    Y^é7üÿÿfHÄè  []A\A]A^A_Ã¿   è    H5    H‰ÇH‰Ãè    H‹    H5    H‰ßè    ¿   è    H5    H‰ÇH‰Ãè    ëÌH‰ÅëëùH‰ßè    H‰ïè           ±CbF                               €               GCC: (Debian 12.2.0-14+deb12u1) 12.2.0        zR x                   (   0       /   GĞóØKàaØAĞG   (   \       /   GĞóØKàaØAĞG   (   ˆ       /   GĞóØKàaØAĞG   (   ´       /   GĞóØKàaØAĞG   (   à       /   GĞóØKàaØAĞG   (         /   GĞóØKàaØAĞG   (   8      /   GĞóØKàaØAĞG   (   d      /   GĞóØKàaØAĞG   (         /   GĞóØKàaØAĞG   (   ¼      /   GĞóØKàaØAĞG   (   è      /   GĞóØKàaØAĞG   (         /   GĞóØKàaØAĞG   Ì   @      X   AƒNK O(L0PHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0IHV E(B0PM          zPLR x›      p   $       q      BEE B(ŒA0†A8ƒG Z¨G°N¨A S¨G°N¨A O
8A0A(B BBBA p   ˜       	      BBB B(ŒA0†A8ƒJ ò¨G°N¨A W¨G°N¨A N
8A0A(B BBBA <         ë      A†DƒG 4
AAF–
AAA     L             ƒ†,   h      ¯       A†AƒD 
AAA  p   ˜      	      BBB B(ŒA0†A8ƒJ ò¨G°N¨A W¨G°N¨A N
8A0A(B BBBA ,         ¯       A†AƒD 
AAA  p   <      q      BEE B(ŒA0†A8ƒG Z¨G°N¨A S¨G°N¨A O
8A0A(B BBBA ,   °      ¯       A†AƒD 
AAA  p   à      	      BBB B(ŒA0†A8ƒJ ò¨G°N¨A W¨G°N¨A N
8A0A(B BBBA ,   T      ¯       A†AƒD 
AAA  p   „      	      BBB B(ŒA0†A8ƒJ ò¨G°N¨A W¨G°N¨A N
8A0A(B BBBA P   ø      4      A†AƒG ×
AAFi
AAEi
AAEiAA   L             ƒ†                            ñÿ                                                                                  I                      T                    u                                               W                                            !                      #                      %                      '                      )                      +                      -                      /                      1                      3                      6                 ”    6         X      ³    U                È     5                 Í     5 h              Ò     5 Ğ              ×     5 8              Ü     5                á     5               æ     5 p              ë     5 Ø	              ğ     5 @              õ     5 ¨              û     5                   5 x                   <                     W                    : `                   ;                     :                     : 0                    >                      ?                      A                      B                      D                 %   B               ›    5 à              ¡    5 P              §    5                     E                      G                 ­    W                     I                      K                      M                      O                      Q                      S                 ³   B                  U                                      9  "          /                           ¸                     É  "          /      -  " !         /      ‘  " #         /      õ  " %         /      Y	  " '         /      ¾
  " )         /      "  " +         /      ‡  " -         /      ë  " /         /      P  " 1         /      µ  " 3         /                           1                     H                     c                     j  " <         q      
  !X                &                     S                     o                     €                     ©                     Â                     à                     ö                                          +                     7                     L                                          [  " ?         	      û           ë      l  " E         ¯         " G         	      .  " I         ¯       Q  " K         q      ò  " M         ¯         " O         	      ´   " Q         ¯       ×!  " S         	      x#           4       tmpxft_00023487_00000000-6_bf16_linear_add_gemm_mma_unified.cudafe1.cpp fatbinData _ZL26__cudaUnregisterBinaryUtilv _ZL20__cudaFatCubinHandle .LC0 _ZL24__sti____cudaRegisterAllv _ZL15__fatDeviceText .LC1 .LC2 .LC3 .LC4 .LC5 .LC6 .LC7 .LC8 .LC9 .LC10 .LC11 .LC12 .LC15 .LC16 .LC17 .LC13 .LC14 _ZN6ninfer3ops6detail7unified36bf16_linear_add_aggregate_mma_launchERKNS_6TensorERKNS_6WeightERS3_P11CUstream_st.cold .LC18 .LC20 .LC19 .LC22 _ZN6ninfer3ops6detail7unified26bf16_linear_add_mma_launchERKNS_6TensorERKNS_6WeightERS3_P11CUstream_st.cold __cudaUnregisterFatBinary _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii __cudaPopCallConfiguration cudaLaunchKernel _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii _ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii __cudaRegisterFatBinary __cudaRegisterFunction __cudaRegisterFatBinaryEnd atexit _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ DW.ref.__gxx_personality_v0 _ZN6ninfer27raise_dynamic_shared_memoryEPKvi __cudaPushCallConfiguration cudaGetLastError _ZN6ninfer10cuda_checkE9cudaErrorPKcS2_i __cxa_allocate_exception _ZNSt16invalid_argumentC1EPKc _GLOBAL_OFFSET_TABLE_ _ZNSt16invalid_argumentD1Ev _ZTISt16invalid_argument __cxa_throw __cxa_free_exception _Unwind_Resume _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS7_0ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ _ZN6ninfer3ops6detail7unified36bf16_linear_add_aggregate_mma_launchERKNS_6TensorERKNS_6WeightERS3_P11CUstream_st _ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ _ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ _ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ _ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE _ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ _ZN6ninfer3ops6detail7unified26bf16_linear_add_mma_launchERKNS_6TensorERKNS_6WeightERS3_P11CUstream_st               üÿÿÿÿÿÿÿE         Q   üÿÿÿÿÿÿÿã         `   üÿÿÿÿÿÿÿx         f   üÿÿÿÿÿÿÿÕ         g   üÿÿÿÿÿÿÿé         d   üÿÿÿÿÿÿÿF         e   üÿÿÿÿÿÿÿY         b   üÿÿÿÿÿÿÿ¶         c   üÿÿÿÿÿÿÿÉ         h   üÿÿÿÿÿÿÿ&         i   üÿÿÿÿÿÿÿ          >   üÿÿÿÿÿÿÿ¤          -   üÿÿÿÿÿÿÿ­          -   üÿÿÿÿÿÿÿ·          -   üÿÿÿÿÿÿÿÀ          -   üÿÿÿÿÿÿÿÉ          -   üÿÿÿÿÿÿÿÔ          -   üÿÿÿÿÿÿÿù          -         ]         -   †       g         -   †       p         -   †       y         -   †       „         -   †       —         -   .       ò         -   ¸       ÷         -   U               -   š      ş         -   Ì      n         -   $      Ş         -   V      Ó          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          ?   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          B   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          C   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          D   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          E   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          F   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          G   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          H   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          I   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          J   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          K   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿÓ          	   üÿÿÿÿÿÿÿî          @   üÿÿÿÿÿÿÿı          L   üÿÿÿÿÿÿÿ!         A   üÿÿÿÿÿÿÿ          =   üÿÿÿÿÿÿÿ	          M   üÿÿÿÿÿÿÿ             üÿÿÿÿÿÿÿ/          F   üÿÿÿÿÿÿÿ8             üÿÿÿÿÿÿÿ=          N   üÿÿÿÿÿÿÿP             üÿÿÿÿÿÿÿ]          H   üÿÿÿÿÿÿÿk          N   üÿÿÿÿÿÿÿ~             üÿÿÿÿÿÿÿ‹          G   üÿÿÿÿÿÿÿ™          N   üÿÿÿÿÿÿÿ¬             üÿÿÿÿÿÿÿ¹          L   üÿÿÿÿÿÿÿÇ          N   üÿÿÿÿÿÿÿÚ             üÿÿÿÿÿÿÿç          K   üÿÿÿÿÿÿÿõ          N   üÿÿÿÿÿÿÿ            üÿÿÿÿÿÿÿ         J   üÿÿÿÿÿÿÿ#         N   üÿÿÿÿÿÿÿ6            üÿÿÿÿÿÿÿC         I   üÿÿÿÿÿÿÿQ         N   üÿÿÿÿÿÿÿd            üÿÿÿÿÿÿÿq         E   üÿÿÿÿÿÿÿ         N   üÿÿÿÿÿÿÿ’             üÿÿÿÿÿÿÿŸ         D   üÿÿÿÿÿÿÿ­         N   üÿÿÿÿÿÿÿÀ         !   üÿÿÿÿÿÿÿÍ         C   üÿÿÿÿÿÿÿÛ         N   üÿÿÿÿÿÿÿî         "   üÿÿÿÿÿÿÿû         B   üÿÿÿÿÿÿÿ	         N   üÿÿÿÿÿÿÿ         #   üÿÿÿÿÿÿÿ)         ?   üÿÿÿÿÿÿÿ7         N   üÿÿÿÿÿÿÿ>            üÿÿÿÿÿÿÿG         O   üÿÿÿÿÿÿÿN            üÿÿÿÿÿÿÿT         P   üÿÿÿÿÿÿÿ                      Ã         ?   üÿÿÿÿÿÿÿÈ         S   üÿÿÿÿÿÿÿÏ         %   üÿÿÿÿÿÿÿÖ         %   üÿÿÿÿÿÿÿ         T   üÿÿÿÿÿÿÿ         U   üÿÿÿÿÿÿÿ%         &   üÿÿÿÿÿÿÿ0         '   üÿÿÿÿÿÿÿ5         V   üÿÿÿÿÿÿÿØ         B   üÿÿÿÿÿÿÿİ         S   üÿÿÿÿÿÿÿä         %   üÿÿÿÿÿÿÿë         %   üÿÿÿÿÿÿÿ!         T   üÿÿÿÿÿÿÿv         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ7         B   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿè         	   üÿÿÿÿÿÿÿ‚         @   üÿÿÿÿÿÿÿ          ?   üÿÿÿÿÿÿÿê         A   üÿÿÿÿÿÿÿ         W   üÿÿÿÿÿÿÿ         (   üÿÿÿÿÿÿÿ"         X   üÿÿÿÿÿÿÿ)      *   Z   üÿÿÿÿÿÿÿ0         [   üÿÿÿÿÿÿÿ8         \   üÿÿÿÿÿÿÿB         W   üÿÿÿÿÿÿÿI         )   üÿÿÿÿÿÿÿT         X   üÿÿÿÿÿÿÿe         ]   üÿÿÿÿÿÿÿm         ^   üÿÿÿÿÿÿÿ¹         T   üÿÿÿÿÿÿÿÆ         U   üÿÿÿÿÿÿÿÒ         &   üÿÿÿÿÿÿÿŞ         '   üÿÿÿÿÿÿÿã         V   üÿÿÿÿÿÿÿd         %   üÿÿÿÿÿÿÿ¢         %   üÿÿÿÿÿÿÿµ         T   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ®         @   üÿÿÿÿÿÿÿÌ         D   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ9         C   üÿÿÿÿÿÿÿƒ         A   üÿÿÿÿÿÿÿ¨         W   üÿÿÿÿÿÿÿ¯         (   üÿÿÿÿÿÿÿº         X   üÿÿÿÿÿÿÿÁ      *   Z   üÿÿÿÿÿÿÿÈ         [   üÿÿÿÿÿÿÿĞ         \   üÿÿÿÿÿÿÿÚ         W   üÿÿÿÿÿÿÿá         )   üÿÿÿÿÿÿÿì         X   üÿÿÿÿÿÿÿı         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿ          W   üÿÿÿÿÿÿÿ          0   üÿÿÿÿÿÿÿ          X   üÿÿÿÿÿÿÿ       *   Z   üÿÿÿÿÿÿÿ&          [   üÿÿÿÿÿÿÿ.          \   üÿÿÿÿÿÿÿ8          W   üÿÿÿÿÿÿÿ?          1   üÿÿÿÿÿÿÿJ          X   üÿÿÿÿÿÿÿQ       *   Z   üÿÿÿÿÿÿÿX          [   üÿÿÿÿÿÿÿ`          \   üÿÿÿÿÿÿÿk          ]   üÿÿÿÿÿÿÿs          ^   üÿÿÿÿÿÿÿ~          ]   üÿÿÿÿÿÿÿ†          ^   üÿÿÿÿÿÿÿ          W   üÿÿÿÿÿÿÿ—          0   üÿÿÿÿÿÿÿ¢          X   üÿÿÿÿÿÿÿ©       *   Z   üÿÿÿÿÿÿÿ°          [   üÿÿÿÿÿÿÿ¸          \   üÿÿÿÿÿÿÿÂ          W   üÿÿÿÿÿÿÿÉ          2   üÿÿÿÿÿÿÿÔ          X   üÿÿÿÿÿÿÿÛ       *   Z   üÿÿÿÿÿÿÿâ          [   üÿÿÿÿÿÿÿê          \   üÿÿÿÿÿÿÿõ          ]   üÿÿÿÿÿÿÿı          ^   üÿÿÿÿÿÿÿ         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿ         W   üÿÿÿÿÿÿÿ!         1   üÿÿÿÿÿÿÿ,         X   üÿÿÿÿÿÿÿ3      *   Z   üÿÿÿÿÿÿÿ:         [   üÿÿÿÿÿÿÿB         \   üÿÿÿÿÿÿÿM         ]   üÿÿÿÿÿÿÿU         ^   üÿÿÿÿÿÿÿ_         W   üÿÿÿÿÿÿÿf         2   üÿÿÿÿÿÿÿq         X   üÿÿÿÿÿÿÿx      *   Z   üÿÿÿÿÿÿÿ         [   üÿÿÿÿÿÿÿ‡         \   üÿÿÿÿÿÿÿ’         ]   üÿÿÿÿÿÿÿš         ^   üÿÿÿÿÿÿÿ¤         W   üÿÿÿÿÿÿÿ«         1   üÿÿÿÿÿÿÿ¶         X   üÿÿÿÿÿÿÿ½      *   Z   üÿÿÿÿÿÿÿÄ         [   üÿÿÿÿÿÿÿÌ         \   üÿÿÿÿÿÿÿÖ         W   üÿÿÿÿÿÿÿİ         1   üÿÿÿÿÿÿÿè         X   üÿÿÿÿÿÿÿï      *   Z   üÿÿÿÿÿÿÿö         [   üÿÿÿÿÿÿÿş         \   üÿÿÿÿÿÿÿ	         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿ         ]   üÿÿÿÿÿÿÿ$         ^   üÿÿÿÿÿÿÿ.         W   üÿÿÿÿÿÿÿ5         1   üÿÿÿÿÿÿÿ@         X   üÿÿÿÿÿÿÿG      *   Z   üÿÿÿÿÿÿÿN         [   üÿÿÿÿÿÿÿV         \   üÿÿÿÿÿÿÿ`         W   üÿÿÿÿÿÿÿg         1   üÿÿÿÿÿÿÿr         X   üÿÿÿÿÿÿÿy      *   Z   üÿÿÿÿÿÿÿ€         [   üÿÿÿÿÿÿÿˆ         \   üÿÿÿÿÿÿÿ“         ]   üÿÿÿÿÿÿÿ›         ^   üÿÿÿÿÿÿÿ¦         ]   üÿÿÿÿÿÿÿ®         ^   üÿÿÿÿÿÿÿN          W   üÿÿÿÿÿÿÿU          0   üÿÿÿÿÿÿÿ`          X   üÿÿÿÿÿÿÿg       *   Z   üÿÿÿÿÿÿÿn          [   üÿÿÿÿÿÿÿv          \   üÿÿÿÿÿÿÿ€          W   üÿÿÿÿÿÿÿ‡          2   üÿÿÿÿÿÿÿ’          X   üÿÿÿÿÿÿÿ£          ]   üÿÿÿÿÿÿÿ«          ^   üÿÿÿÿÿÿÿ¹         T   üÿÿÿÿÿÿÿÆ         U   üÿÿÿÿÿÿÿÒ         &   üÿÿÿÿÿÿÿŞ         '   üÿÿÿÿÿÿÿã         V   üÿÿÿÿÿÿÿd         5   üÿÿÿÿÿÿÿ¢         5   üÿÿÿÿÿÿÿµ         T   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ®         @   üÿÿÿÿÿÿÿÌ         I   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ9         E   üÿÿÿÿÿÿÿƒ         A   üÿÿÿÿÿÿÿ¨         W   üÿÿÿÿÿÿÿ¯         (   üÿÿÿÿÿÿÿº         X   üÿÿÿÿÿÿÿÁ      *   Z   üÿÿÿÿÿÿÿÈ         [   üÿÿÿÿÿÿÿĞ         \   üÿÿÿÿÿÿÿÚ         W   üÿÿÿÿÿÿÿá         )   üÿÿÿÿÿÿÿì         X   üÿÿÿÿÿÿÿı         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿN          W   üÿÿÿÿÿÿÿU          0   üÿÿÿÿÿÿÿ`          X   üÿÿÿÿÿÿÿg       *   Z   üÿÿÿÿÿÿÿn          [   üÿÿÿÿÿÿÿv          \   üÿÿÿÿÿÿÿ€          W   üÿÿÿÿÿÿÿ‡          2   üÿÿÿÿÿÿÿ’          X   üÿÿÿÿÿÿÿ£          ]   üÿÿÿÿÿÿÿ«          ^   üÿÿÿÿÿÿÿÃ         J   üÿÿÿÿÿÿÿÈ         S   üÿÿÿÿÿÿÿÏ         5   üÿÿÿÿÿÿÿÖ         5   üÿÿÿÿÿÿÿ         T   üÿÿÿÿÿÿÿ         U   üÿÿÿÿÿÿÿ%         &   üÿÿÿÿÿÿÿ0         '   üÿÿÿÿÿÿÿ5         V   üÿÿÿÿÿÿÿØ         K   üÿÿÿÿÿÿÿİ         S   üÿÿÿÿÿÿÿä         5   üÿÿÿÿÿÿÿë         5   üÿÿÿÿÿÿÿ!         T   üÿÿÿÿÿÿÿv         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ7         K   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿè         	   üÿÿÿÿÿÿÿ‚         @   üÿÿÿÿÿÿÿ          J   üÿÿÿÿÿÿÿê         A   üÿÿÿÿÿÿÿ         W   üÿÿÿÿÿÿÿ         (   üÿÿÿÿÿÿÿ"         X   üÿÿÿÿÿÿÿ)      *   Z   üÿÿÿÿÿÿÿ0         [   üÿÿÿÿÿÿÿ8         \   üÿÿÿÿÿÿÿB         W   üÿÿÿÿÿÿÿI         )   üÿÿÿÿÿÿÿT         X   üÿÿÿÿÿÿÿe         ]   üÿÿÿÿÿÿÿm         ^   üÿÿÿÿÿÿÿN          W   üÿÿÿÿÿÿÿU          0   üÿÿÿÿÿÿÿ`          X   üÿÿÿÿÿÿÿg       *   Z   üÿÿÿÿÿÿÿn          [   üÿÿÿÿÿÿÿv          \   üÿÿÿÿÿÿÿ€          W   üÿÿÿÿÿÿÿ‡          2   üÿÿÿÿÿÿÿ’          X   üÿÿÿÿÿÿÿ£          ]   üÿÿÿÿÿÿÿ«          ^   üÿÿÿÿÿÿÿ¹         T   üÿÿÿÿÿÿÿÆ         U   üÿÿÿÿÿÿÿÒ         &   üÿÿÿÿÿÿÿŞ         '   üÿÿÿÿÿÿÿã         V   üÿÿÿÿÿÿÿd         5   üÿÿÿÿÿÿÿ¢         5   üÿÿÿÿÿÿÿµ         T   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ®         @   üÿÿÿÿÿÿÿÌ         G   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ9         L   üÿÿÿÿÿÿÿƒ         A   üÿÿÿÿÿÿÿ¨         W   üÿÿÿÿÿÿÿ¯         (   üÿÿÿÿÿÿÿº         X   üÿÿÿÿÿÿÿÁ      *   Z   üÿÿÿÿÿÿÿÈ         [   üÿÿÿÿÿÿÿĞ         \   üÿÿÿÿÿÿÿÚ         W   üÿÿÿÿÿÿÿá         )   üÿÿÿÿÿÿÿì         X   üÿÿÿÿÿÿÿı         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿN          W   üÿÿÿÿÿÿÿU          0   üÿÿÿÿÿÿÿ`          X   üÿÿÿÿÿÿÿg       *   Z   üÿÿÿÿÿÿÿn          [   üÿÿÿÿÿÿÿv          \   üÿÿÿÿÿÿÿ€          W   üÿÿÿÿÿÿÿ‡          2   üÿÿÿÿÿÿÿ’          X   üÿÿÿÿÿÿÿ£          ]   üÿÿÿÿÿÿÿ«          ^   üÿÿÿÿÿÿÿ¹         T   üÿÿÿÿÿÿÿÆ         U   üÿÿÿÿÿÿÿÒ         &   üÿÿÿÿÿÿÿŞ         '   üÿÿÿÿÿÿÿã         V   üÿÿÿÿÿÿÿd         %   üÿÿÿÿÿÿÿ¢         %   üÿÿÿÿÿÿÿµ         T   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ®         @   üÿÿÿÿÿÿÿÌ         F   üÿÿÿÿÿÿÿ         A   üÿÿÿÿÿÿÿ         	   üÿÿÿÿÿÿÿ         @   üÿÿÿÿÿÿÿ9         H   üÿÿÿÿÿÿÿƒ         A   üÿÿÿÿÿÿÿ¨         W   üÿÿÿÿÿÿÿ¯         (   üÿÿÿÿÿÿÿº         X   üÿÿÿÿÿÿÿÁ      *   Z   üÿÿÿÿÿÿÿÈ         [   üÿÿÿÿÿÿÿĞ         \   üÿÿÿÿÿÿÿÚ         W   üÿÿÿÿÿÿÿá         )   üÿÿÿÿÿÿÿì         X   üÿÿÿÿÿÿÿı         ]   üÿÿÿÿÿÿÿ         ^   üÿÿÿÿÿÿÿ                                _                                 4                     `          
           Œ                     ¸                     ä                                         <                    h                    ”                    À                    ì                                        D                             R           4         $           =         *           ¨         +           ±         ,                              %         .           \         -           e         .   
       x         3                    .   J       ¨         4           ±         .   b                6           %         .   ‚       L         7           U         .   š       À         8           É         .   º       ğ         9           ù         .   Ò       d         :           m         .   ò       ”         ;                    .   
                                  .   *      \         -         e         .   3       .symtab .strtab .shstrtab .rela.text .data .bss .nv_fatbin .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS6_0ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb0ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rela.text._ZN6ninfer3ops6detail7unified19bf16_a16_mma_kernelINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELb1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueELi1EEEvPK13__nv_bfloat16SG_T1_T2_iiii .rodata.str1.8 .rela.text.startup .rela.init_array .rodata._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_.str1.8 .rodata._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_.str1.1 .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .gcc_except_table._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi256ELi16ELi8ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS7_0ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .gcc_except_table._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi32ELi32ELi192ELi16ELi8ELi2ELi2ELNS0_5CacheE1ELS7_0ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.text.unlikely .gcc_except_table .rela.text._ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi32ELi64ELi32ELi16ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.text._ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi64ELi128ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.text._ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi64ELi64ELi32ELi32ELi3ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.text._ZN6ninfer3ops6detail7unified22validate_bf16_operandsINS2_20Bf16ScheduleInstanceINS2_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS6_1ELNS2_23Bf16MmaFragmentPipelineE1ELNS2_13Bf16MmaRasterE0ELNS2_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEEEEvRKNS2_15Bf16A16OperandsE .rela.text._ZN6ninfer3ops6detail20for_each_token_sliceIZNS1_7unified26launch_bf16_mma_partitionsINS3_20Bf16ScheduleInstanceINS3_18Bf16A16MmaScheduleILi64ELi128ELi64ELi32ELi32ELi2ELi1ELNS0_5CacheE1ELS7_1ELNS3_23Bf16MmaFragmentPipelineE1ELNS3_13Bf16MmaRasterE0ELNS3_14Bf16MmaSwizzleE1ELi1EEELi6144ELi0ELb0EEELi1ENS1_16LinearBf16OutputENS1_25LinearResidualAddEpilogueEEEvRKNS3_15Bf16A16OperandsET1_T2_P11CUstream_stEUliiE_EEviiOT_ .rela.nvFatBinSegment .rodata.cst8 .rela.data.rel.local.DW.ref.__gxx_personality_v0 .comment .note.GNU-stack .rela.eh_frame .group                                                                     Å'                     @              ^   ?                 Å'                     L              ^   B                 Å'                     X              ^   C                 Å'                     d              ^   D                 Å'                     p              ^   E                 Å'                     |              ^   F                 Å'                     ˆ              ^   G                 Å'                     ”              ^   H                 Å'                                    ^   I                 Å'                     ¬              ^   J                 Å'                     ¸              ^   K                 Å'                     Ä              ^   L                 Å'                     Ğ              ^   Q                 Å'                     à              ^   `                 Å'                     ğ              ^   b                 Å'                     ü              ^   c                 Å'                                  ^   d                 Å'                                  ^   e                 Å'                                   ^   f                 Å'                     ,             ^   g                 Å'                     8             ^   h                 Å'                     D             ^   i                 Å'                     P             ^   R                                       `      4                                   @               xÅ     è      ^                    &                     ”                                     ,                     ˜                                    1                     ˜      ğ:                            A                    @     /                             <      @              `È     `       ^                    °                   ÀA     /                             «     @              ÀÈ     `       ^                                       ğB     /                                  @               É     `       ^   !                                     D     /                             ‰     @              €É     `       ^   #                 ı                   PE     /                             ø     @              àÉ     `       ^   %                 l                   €F     /                             g     @              @Ê     `       ^   '                 Ü                   °G     /                             ×     @               Ê     `       ^   )                 K
                   àH     /                             F
     @               Ë     `       ^   +                 »                   J     /                             ¶     @              `Ë     `       ^   -                 *                   @K     /                             %     @              ÀË     `       ^   /                 š                   pL     /                             •     @               Ì     `       ^   1                 
                    M     /                                  @              €Ì     `       ^   3                 t     2               ĞN     †                            ˆ                    ``     X                             ƒ     @               àÌ           ^   6                 ›                    ¸b                                  –     @               èĞ            ^   8                 §     2               Àb                                  V     2               Oc                                  
                   pc     q                                  @               Ñ           ^   <                 °                   ái                                    g                   j     	                             b     @              Ô     ˆ      ^   ?                                    p                                    Ä                    9p     ²                             ¿     @                Ö     €      ^   B                 Ó                    ër     ]                             ê                   Pt     ¯                              å     @               Ş           ^   E                                     u     	                                  @              (ß     ˆ      ^   G                 Â                   {     ¯                              ½     @              °á           ^   I                 ğ                   À{     q                             ë     @              ¸â           ^   K                 œ!                   @‚     ¯                              —!     @              Ğå           ^   M                 É"                   ğ‚     	                             Ä"     @              Øæ     ˆ      ^   O                 t$                    ‰     ¯                              o$     @              `é           ^   Q                 ¢%                   °‰     	                             %     @              hê     ˆ      ^   S                 N'                    À                                   I'     @               ğì            ^   U                 _'                    Ø                                  q'                   ğ                                   l'     @              í            ^   X                 '     0               ø     (                             ¦'                                                          »'                          p                             ¶'     @                í           ^   \                                       —     
      _   >                 	                      ˜¡     ß#                                                   (ñ     Ì'                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                                        