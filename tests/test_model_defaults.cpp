// POST /ninfer/model/defaults: the launcher's control plane. The route is registered only when
// NINFER_LAUNCHER_TOKEN is set, every request must carry that token, and only the mutable
// serving defaults are accepted; the rest still need a restart.
#include "serve/http_server.h"

#include <nlohmann/json.hpp>

#include <iostream>
#include <string>

namespace {

using Json = nlohmann::json;

int failures = 0;

void check(bool condition, const char* message) {
    if (condition) { return; }
    std::cerr << message << '\n';
    ++failures;
}

// A request with the given body and the given launcher token header.
httplib::Request request_with(const std::string& body, const std::string& header) {
    httplib::Request request;
    request.method = "POST";
    request.body   = body;
    if (!header.empty()) { request.set_header("X-NInfer-Launcher", header); }
    return request;
}

} // namespace

int main() {
    using ninfer::serve::model_defaults_update;
    using ninfer::serve::ServeOptions;

    const std::string token = "launcher-token";
    ServeOptions base;
    base.default_max_tokens = 16384;
    base.allow_prefix_reuse = true;

    // The launcher token is required, and a wrong one is refused without a body.
    {
        httplib::Request request = request_with("[]", "");
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "a request without the launcher token must be refused");
        check(response.status == 403, "a request without the launcher token must answer 403");
        check(response.body.empty(), "a refused request must not carry a body");
    }
    {
        httplib::Request request = request_with("[]", "other-token");
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "a request with a wrong launcher token must be refused");
        check(response.status == 403, "a request with a wrong launcher token must answer 403");
    }

    // The body is a JSON array of options.
    {
        httplib::Request request = request_with("not json", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "a body that is not JSON must be refused");
        check(response.status == 400, "a body that is not JSON must answer 400");
        check(Json::parse(response.body).at("error").get<std::string>().size() > 0,
              "a refused body must carry the reason");
    }
    {
        httplib::Request request = request_with(R"({"option":8})", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "a body that is not an array must be refused");
        check(response.status == 400, "a body that is not an array must answer 400");
    }

    // An option outside the mutable set needs a restart.
    {
        httplib::Request request = request_with(R"(["--max-context","1024"])", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "an option that needs a restart must be refused");
        check(response.status == 400, "an option that needs a restart must answer 400");
        check(Json::parse(response.body).at("error") == "Option requires restart",
              "an option that needs a restart must say so");
    }
    {
        // The upstream spelling of the thinking budget is not this server's option.
        httplib::Request request = request_with(R"(["--thinking-budget","8"])", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "an unknown option must be refused");
        check(response.status == 400, "an unknown option must answer 400");
    }
    {
        httplib::Request request = request_with(R"(["--default-max-tokens"])", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "an option without its value must be refused");
        check(response.status == 400, "an option without its value must answer 400");
    }

    // More than 24 options are refused.
    {
        std::string body = "[";
        for (int index = 0; index < 13; ++index) {
            if (index != 0) { body += ","; }
            body += R"("--seed","1")";
        }
        body += "]";
        httplib::Request request = request_with(body, token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "more than 24 options must be refused");
        check(response.status == 400, "more than 24 options must answer 400");
        check(Json::parse(response.body).at("error") == "Too many default options",
              "more than 24 options must say so");
    }

    // The mutable set is accepted, and the new defaults carry it.
    {
        httplib::Request request = request_with(
            R"(["--default-max-tokens","8","--default-thinking-budget","64",)"
            R"("--no-thinking","--preserve-thinking","--no-prefix-reuse","--greedy",)"
            R"("--temperature","0.5","--top-p","0.9","--top-k","40","--min-p","0.05",)"
            R"("--presence-penalty","0.1","--frequency-penalty","0.2","--seed","42"])",
            token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(static_cast<bool>(next), "the mutable set must be accepted");
        // The route leaves the status to httplib, which answers 200 for a handler that set none.
        check(response.status < 400, "an accepted request must not carry an error status");
        check(response.body == "{}", "an accepted request must answer an empty object");
        if (!next) {
            std::cerr << "accepted request refused: " << response.status << ' ' << response.body
                      << '\n';
        }
        if (next) {
            check(next->default_max_tokens.value_or(-1) == 8,
                  "the new defaults must carry the requested token cap");
            check(next->default_thinking_budget.value_or(0) == 64,
                  "the new defaults must carry the requested thinking budget");
            check(next->enable_thinking == false, "the new defaults must turn thinking off");
            check(next->preserve_thinking == true, "the new defaults must keep thinking");
            check(next->allow_prefix_reuse == false, "the new defaults must turn prefix reuse off");
            check(next->greedy, "the new defaults must be greedy");
            check(next->sampling_overrides.temperature.value_or(-1.0F) == 0.5F,
                  "the new defaults must carry the requested temperature");
            check(next->sampling_overrides.top_p.value_or(-1.0F) == 0.9F,
                  "the new defaults must carry the requested top_p");
            check(next->sampling_overrides.top_k.value_or(-1) == 40,
                  "the new defaults must carry the requested top_k");
            check(next->sampling_overrides.min_p.value_or(-1.0F) == 0.05F,
                  "the new defaults must carry the requested min_p");
            check(next->sampling_overrides.presence_penalty.value_or(-1.0F) == 0.1F,
                  "the new defaults must carry the requested presence penalty");
            check(next->sampling_overrides.frequency_penalty.value_or(-1.0F) == 0.2F,
                  "the new defaults must carry the requested frequency penalty");
            check(next->sampling_overrides.seed.value_or(0) == 42,
                  "the new defaults must carry the requested seed");
            // The options the endpoint does not own keep the startup value.
            check(next->max_context == base.max_context,
                  "the options outside the mutable set must keep their startup value");
        }
    }

    // An argument that is not an option is not one of the mutable defaults: the serving parser
    // refuses it, and its own message says so.
    {
        httplib::Request request = request_with(R"(["model.ninfer","--seed","7"])", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(!next, "an argument that is not an option must be refused");
        check(response.status == 400, "an argument that is not an option must answer 400");
        check(Json::parse(response.body).at("error").get<std::string>().find("unknown argument") !=
                  std::string::npos,
              "an argument that is not an option must say the parser refused it");
    }

    // An empty list resets the mutable fields to the parser's defaults.
    {
        httplib::Request request = request_with("[]", token);
        httplib::Response response;
        const auto next = model_defaults_update(base, token, request, response);
        check(static_cast<bool>(next), "an empty list must be accepted");
        if (next) {
            check(!next->default_max_tokens.has_value(),
                  "an empty list must leave the token cap unset");
            check(next->allow_prefix_reuse,
                  "an empty list must leave the prefix reuse on");
        }
    }

    if (failures == 0) { std::cout << "model defaults: all checks passed\n"; }
    return failures == 0 ? 0 : 1;
}