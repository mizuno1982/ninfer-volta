// The monitor feed's contract: what the page's Recent requests table and Model log render, from
// both feed sources -- the live request chokepoints and the JSONL startup seed. The rows and
// lines it checks are the user-visible shapes (cells, chips, "—" for what an event cannot
// provide), not the private rendering details.

#include "serve/monitor_feed.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <regex>
#include <string>
#include <vector>

namespace {

using namespace ninfer::serve;
using Json = nlohmann::json;

int check(bool condition, const char* message) {
    if (condition) { return 0; }
    std::cerr << message << '\n';
    return 1;
}

// One request_done record in the JSONL shape the server writes.
Json done_record(std::uint64_t id, const std::string& finish, long long prompt,
                 long long completion, long long cache_hit, bool with_timings,
                 bool with_mtp, long long drafted = 0, long long accepted = 0) {
    Json result{{"finish_reason", finish},
                {"prompt_tokens", prompt},
                {"completion_tokens", completion},
                {"prefix_cache_hit_tokens", cache_hit}};
    if (with_timings) {
        result["computed_prefill_tokens"] = prompt - cache_hit;
    }
    Json record{{"artifact_type", "ninfer_serve_request_log"},
                {"schema_version", 30},
                {"event", "request_done"},
                {"timestamp_unix_ms", 1766400000000ULL + id * 1000},
                {"request", {{"request_id", id}, {"protocol", "openai"}}},
                {"result", result}};
    if (with_timings) {
        record["timings_seconds"] = {{"ttft", 0.5}, {"decode", 1.0}, {"prefill", 0.25}};
    }
    if (with_mtp) {
        record["speculative"] = {{"drafted_tokens", drafted}, {"accepted_tokens", accepted}};
    }
    return record;
}

} // namespace

int main() {
    int failures = 0;

    // ---- The startup seed: a JSONL tail with one record of each kind the feeds ingest, plus
    // the record kinds they ignore. The error sits before the dones on purpose: the seed keeps
    // file order, so the table must not cluster rejections or errors at its newest end.
    {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / "ninfer_monitor_feed_seed_test.jsonl";
        {
            std::ofstream out(path, std::ios::binary);
            out << R"({"event":"request_start","timestamp_unix_ms":1766400000000)"
                << R"(,"request":{"request_id":99,"protocol":"openai"}})" << '\n';
            out << R"({"event":"request_error","timestamp_unix_ms":1766400001000)"
                << R"(,"request":{"request_id":1,"protocol":"anthropic"})"
                << R"(,"error":{"message":"boom"}})" << '\n';
            out << done_record(2, "stop_token", 1000, 200, 500, true, false).dump() << '\n';
            // No computed_prefill, no timings, no speculative prefill tokens: the feed falls
            // back to the prompt for prefill tokens and dashes the rates.
            out << done_record(3, "output_limit", 10, 5, 0, false, true, 10, 8).dump() << '\n';
            out << R"({"event":"request_rejected","timestamp_unix_ms":1766400004000)"
                << R"(,"request":{"request_id":4,"protocol":"openai"})"
                << R"(,"error":{"status":401,"message":"bad key"}})" << '\n';
            out << R"({"event":"throughput","timestamp_unix_ms":1766400005000})" << '\n';
        }

        MonitorFeed feed;
        feed.seed_from_jsonl_tail(path.string());

        const Json requests = Json::parse(feed.requests_json(20));
        failures += check(requests["columns"].size() == 10, "columns: ten columns");
        failures += check(requests["rows"].size() == 4, "rows: the four ingested events");
        failures += check(requests["kept"] == 3, "kept: done and error only, not the rejection");
        failures += check(requests["totals"].get<std::string>().find("showing 4 of 3") !=
                              std::string::npos,
                          "totals: showing 4 of 3");
        // Newest first, and the seeded error stays older than the dones that follow it.
        const Json& newest = requests["rows"][0];
        failures += check(newest[1] == 4, "rows: newest first (req 4)");
        failures += check(newest[2]["t"] == "rejected" && newest[2]["c"] == "muted",
                          "rows: rejected chip");
        failures += check(newest[3] == "—", "rows: rejection dashes the figures");
        const Json& fallback_row = requests["rows"][1];
        failures += check(fallback_row[1] == 3, "rows: second newest (req 3)");
        failures += check(fallback_row[2]["t"] == "limit" && fallback_row[2]["c"] == "warn",
                          "rows: output_limit renders the warn chip");
        failures += check(fallback_row[6] == "—", "rows: missing ttft dashes");
        failures += check(fallback_row[7] == "—", "rows: zero decode seconds dashes");
        failures += check(fallback_row[9] == "80%", "rows: MTP accept percent");
        const Json& done_row = requests["rows"][2];
        failures += check(done_row[1] == 2, "rows: the full done (req 2)");
        failures += check(done_row[2]["t"] == "ok" && done_row[2]["c"] == "accent2",
                          "rows: stop_token renders the ok chip");
        failures += check(done_row[3] == "1,000", "rows: prompt grouping");
        failures += check(done_row[5] == "500 (50%)", "rows: cache cell with percent");
        failures += check(done_row[6] == "0.50 s", "rows: ttft cell");
        failures += check(done_row[7] == "200.0", "rows: decode rate cell");
        failures += check(done_row[8] == "2000", "rows: prefill rate cell");
        failures += check(done_row[9] == "—", "rows: no MTP dashes the accept cell");
        const Json& error_row = requests["rows"][3];
        failures += check(error_row[1] == 1, "rows: the seeded error stays oldest");
        failures += check(error_row[2]["t"] == "error" && error_row[2]["c"] == "err",
                          "rows: error chip");
        const std::regex time_shape(R"(^\d{2}:\d{2}:\d{2}$)");
        failures += check(std::regex_match(done_row[0].get<std::string>(), time_shape),
                          "rows: the time cell is server-local HH:MM:SS");

        const Json log = Json::parse(feed.log_json(200));
        failures += check(log["lines"].size() == 4, "log: one line per ingested event");
        failures += check(log["lines"][0]["text"].get<std::string>().find("[ERROR] req#1 failed") !=
                              std::string::npos,
                          "log: the error line stays oldest");
        failures += check(log["lines"][0]["text"].get<std::string>().find("boom") !=
                              std::string::npos,
                          "log: the error line carries the message");
        failures += check(log["lines"][1]["text"].get<std::string>().find("req#2 done") !=
                              std::string::npos,
                          "log: oldest done second");
        failures += check(log["lines"][3]["text"].get<std::string>().find("req#4 rejected") !=
                              std::string::npos,
                          "log: the rejected line stays newest");
        failures += check(log["lines"][3]["text"].get<std::string>().find("bad key") !=
                              std::string::npos,
                          "log: the rejected line carries the ApiError message");
        failures += check(log["lines"][0]["seq"] == 1 && log["lines"][3]["seq"] == 4,
                          "log: seq counts every entry, seeded included");
        // The done line carries every segment the event provides.
        const std::string done_line = log["lines"][1]["text"].get<std::string>();
        failures += check(done_line.find("prompt 1,000 | output 200") != std::string::npos,
                          "log: prompt and output segments");
        failures += check(done_line.find("cache 500 (50%)") != std::string::npos,
                          "log: cache segment");
        failures += check(done_line.find("decode 200.0 tok/s") != std::string::npos,
                          "log: decode segment");
        failures += check(done_line.find("mtp ") == std::string::npos,
                          "log: no MTP segment when the event has none");

        std::filesystem::remove(path);
    }

    // ---- A window that cut the file mid-line drops the torn first record and keeps the tail.
    {
        const std::filesystem::path path =
            std::filesystem::temp_directory_path() / "ninfer_monitor_feed_torn_test.jsonl";
        {
            std::ofstream out(path, std::ios::binary);
            // Over two megabytes of one unparsable line: the seed window starts inside it, so
            // the torn remainder and the valid records after it are what the seed sees.
            out << std::string(3 * 1024 * 1024, 'x') << '\n';
            out << done_record(7, "stop_token", 100, 50, 0, true, false).dump() << '\n';
        }
        MonitorFeed feed;
        feed.seed_from_jsonl_tail(path.string());
        const Json requests = Json::parse(feed.requests_json(20));
        failures += check(requests["rows"].size() == 1, "torn: only the intact record seeds");
        failures += check(requests["rows"].size() == 1 && requests["rows"][0][1] == 7, "torn: the intact record is req 7");
        std::filesystem::remove(path);
    }

    // ---- The live chokepoints render through the same path as the seed.
    {
        MonitorFeed feed;
        RequestLogContext context;
        context.id       = 7;
        context.protocol = "openai";
        GenerationOutcome outcome;
        outcome.prompt_tokens           = 100;
        outcome.completion_tokens       = 50;
        outcome.finish_reason           = ninfer::FinishReason::StopToken;
        outcome.metrics.prefix_cache_hit_tokens = 40;
        outcome.metrics.ttft_seconds             = 0.5;
        outcome.metrics.decode_seconds           = 0.25;
        outcome.metrics.prefill_seconds          = 0.1;
        outcome.metrics.speculative_draft_tokens = 10;
        outcome.metrics.speculative_accepted_tokens = 8;
        feed.record_done(context, outcome);

        RequestLogContext failed_context = context;
        failed_context.id = 8;
        feed.record_error(failed_context, "stream broke");
        RequestRejectionLogContext rejected;
        rejected.id       = 9;
        rejected.protocol = "openai";
        rejected.error.message = "bad key";
        feed.record_rejected(rejected);

        const Json requests = Json::parse(feed.requests_json(20));
        failures += check(requests["rows"].size() == 3, "live: three events, three rows");
        failures += check(requests["kept"] == 2, "live: kept counts done and error only");
        const Json& done_row = requests["rows"][2];
        failures += check(done_row[5] == "40 (40%)", "live: cache cell");
        failures += check(done_row[7] == "200.0", "live: decode rate");
        failures += check(done_row[8] == "600", "live: prefill rate over computed tokens");
        failures += check(done_row[9] == "80%", "live: MTP accept");
        const std::string line =
            Json::parse(feed.log_json(200))["lines"][0]["text"].get<std::string>();
        failures += check(line.find("req#7 done | openai | stop_token") != std::string::npos,
                          "live: the done line matches the seed shape");
        failures += check(line.find("mtp 8/10 (80%)") != std::string::npos,
                          "live: the MTP segment");

        // ---- Bounds: the ring holds the larger card's cap, and limits clamp.
        MonitorFeed big;
        for (int i = 0; i < 1200; ++i) {
            RequestLogContext loop_context;
            loop_context.id = static_cast<std::uint64_t>(i);
            GenerationOutcome loop_outcome;
            loop_outcome.prompt_tokens = 10;
            big.record_done(loop_context, loop_outcome);
        }
        failures += check(Json::parse(big.requests_json(200))["rows"].size() == 200,
                          "bounds: the requests limit caps at 200");
        failures += check(Json::parse(big.requests_json(200))["kept"] == 1200,
                          "bounds: kept counts every done event");
        failures += check(Json::parse(big.log_json(1000))["lines"].size() == 1000,
                          "bounds: the log ring holds 1000 lines");
        failures += check(Json::parse(big.requests_json(0))["rows"].size() == 20,
                          "bounds: a limit below one reads the default");
    }

    if (failures == 0) {
        std::cout << "monitor feed test passed\n";
        return 0;
    }
    std::cerr << failures << " monitor feed check(s) failed\n";
    return 1;
}