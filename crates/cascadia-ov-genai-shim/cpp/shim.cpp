// C++ implementation of the C ABI declared in shim.h. Links against
// openvino-genai (libopenvino_genai) and openvino (libopenvino). All C++
// exceptions are caught and translated to int32_t error codes; the most
// recent message is stashed in a thread-local static buffer.

#include "shim.h"

#include "gemv_offload.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <unordered_map>
#include <vector>

#include <openvino/openvino.hpp>
#include <openvino/runtime/exception.hpp>
#include <openvino/runtime/infer_request.hpp>
#include <openvino/runtime/variable_state.hpp>
#include <openvino/genai/llm_pipeline.hpp>
#include <openvino/genai/generation_config.hpp>
#include <openvino/genai/tokenizer.hpp>
#include <openvino/genai/streamer_base.hpp>
#include <openvino/genai/visual_language/pipeline.hpp>
#include <openvino/genai/continuous_batching_pipeline.hpp>
#include <openvino/genai/scheduler_config.hpp>
#include <openvino/genai/chat_history.hpp>
#include <openvino/genai/version.hpp>
#include <openvino/core/version.hpp>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {

thread_local std::string g_last_error;
// Machine-readable class of the last error, alongside the message: 0 = none,
// 1 = generic, 2 = resource exhaustion (EAGAIN / ENOMEM — e.g. the GPU plugin
// failing thread creation or allocation under memory pressure, which surfaces
// as "resource unavailable try again"). Classified HERE, once, so Rust callers
// don't sniff message strings. thread_local like the message, so reading it
// right after a failed call on the same thread is race-free.
thread_local int32_t g_last_error_code = 0;

void set_last_error(const char* msg) {
    g_last_error = msg ? msg : "(null)";
    g_last_error_code = 1;
}

void set_last_error(const std::exception& e) {
    g_last_error = e.what();
    g_last_error_code = 1;
    // Typed first: EAGAIN/ENOMEM system_errors (thread creation / allocation
    // failure inside a plugin). Message sniff second: OV usually flattens the
    // cause into an ov::Exception string by the time it reaches us.
    if (const auto* se = dynamic_cast<const std::system_error*>(&e)) {
        const auto c = se->code();
        if (c == std::errc::resource_unavailable_try_again ||
            c == std::errc::not_enough_memory) {
            g_last_error_code = 2;
            return;
        }
    }
    if (g_last_error.find("resource unavailable") != std::string::npos ||
        g_last_error.find("not enough memory") != std::string::npos) {
        g_last_error_code = 2;
    }
}

// Hard cap on plugin property pairs. OpenVINO plugin configs never
// exceed a few dozen keys in practice; this caps allocation at ~4 KB
// even if the caller passes a poisoned count.
static constexpr size_t MAX_PROPERTY_PAIRS = 256;

ov::AnyMap collect_properties(const char* const* kv, size_t count) {
    ov::AnyMap props;
    if (!kv) return props;
    if (count > MAX_PROPERTY_PAIRS) {
        set_last_error("properties_count exceeds MAX_PROPERTY_PAIRS=256");
        return props;
    }
    for (size_t i = 0; i < count; ++i) {
        const char* key = kv[2 * i];
        const char* val = kv[2 * i + 1];
        if (!key || !val) {
            continue;
        }
        std::string k(key);
        // A few properties are consumed by ov::genai's own pipeline code
        // (NPU static-LLM path), not the plugin config parser. genai reads
        // them via Any::as<int64_t>() and throws on a string Any
        // ("Failed to extract MAX_PROMPT_LEN. Type mismatch: expected int").
        // The Rust side sends every value as a string, so coerce these known
        // integer keys to int64_t here. Plugin-parsed properties (CACHE_DIR,
        // PERFORMANCE_HINT, INFERENCE_PRECISION_HINT, NUM_STREAMS, …) accept
        // strings fine and stay strings.
        if (k == "MAX_PROMPT_LEN" || k == "MIN_RESPONSE_LEN" ||
            k == "NPUW_LLM_PREFILL_CHUNK_SIZE") {
            try {
                // Require the WHOLE value to be an integer: std::stoll parses a
                // leading numeric prefix and silently drops the rest ("512abc"
                // -> 512), which would hand OV a wrong-but-valid int. Check pos
                // reached the end; otherwise fall through to the string branch
                // and let OV report the bad value.
                const std::string s(val);
                size_t pos = 0;
                long long parsed = std::stoll(s, &pos);
                if (pos != s.size()) {
                    throw std::invalid_argument("trailing chars after integer");
                }
                props[k] = static_cast<int64_t>(parsed);
            } catch (...) {
                // Not an integer — let OV report it against the string value.
                props[k] = std::string(val);
            }
        } else {
            props[k] = std::string(val);
        }
    }
    return props;
}

// Hard caps for input-tensor sanity. set_input is called with
// caller-supplied (rank, shape, data_size); validate they're sane to
// avoid wild reads on `shape`/`data` and gigantic allocations.
// MAX_TENSOR_BYTES is sized to the largest input the decision heads pass:
// the Clef-27B joint head's `hidden` at its 16,384-token max_length,
// [16384, 5120] f32 = exactly 320 MiB (pipeline stage inputs are 256-token
// prefill chunks, a few MiB). Mirrored as MAX_HEAD_INPUT_BYTES in
// crates/cascadia-types/src/decision.rs, whose test parses this line.
static constexpr size_t MAX_TENSOR_RANK = 16;
static constexpr size_t MAX_TENSOR_BYTES = 320 * 1024 * 1024; // 320 MiB

// Cap returned text size from generate(). At 4 bytes/UTF-8 char and
// 4096 max_new_tokens, even a UTF-8-heavy alphabet tops out around
// 16 KiB. 64 MiB is a generous overshoot but blocks OOM-by-model.
static constexpr size_t MAX_GENERATED_TEXT_BYTES = 64 * 1024 * 1024;

// Convert dtype code to OV element type. Throws on unknown codes so
// the caller's try/catch turns it into a typed error rather than
// silently using the wrong dtype (which would produce garbage output).
ov::element::Type dtype_from_code(uint32_t code) {
    switch (code) {
        case CASCADIA_DTYPE_F32:  return ov::element::f32;
        case CASCADIA_DTYPE_F16:  return ov::element::f16;
        case CASCADIA_DTYPE_I8:   return ov::element::i8;
        case CASCADIA_DTYPE_I32:  return ov::element::i32;
        case CASCADIA_DTYPE_I64:  return ov::element::i64;
        case CASCADIA_DTYPE_BF16: return ov::element::bf16;
        default:
            throw std::invalid_argument(
                "unknown dtype code in dtype_from_code");
    }
}

uint32_t code_from_dtype(const ov::element::Type& t) {
    if (t == ov::element::f16)  return CASCADIA_DTYPE_F16;
    if (t == ov::element::i8)   return CASCADIA_DTYPE_I8;
    if (t == ov::element::i32)  return CASCADIA_DTYPE_I32;
    if (t == ov::element::i64)  return CASCADIA_DTYPE_I64;
    if (t == ov::element::bf16) return CASCADIA_DTYPE_BF16;
    return CASCADIA_DTYPE_F32;
}

int32_t copy_name_to_buf(const std::string& name, char* out_buf,
                         size_t out_cap, size_t* out_len) {
    if (out_len) *out_len = name.size();
    if (out_cap == 0 || out_buf == nullptr) return 0;
    size_t copy_len = std::min(out_cap - 1, name.size());
    std::memcpy(out_buf, name.data(), copy_len);
    out_buf[copy_len] = 0;
    return 0;
}

// Join all aliases of a port with '\n' so Rust can split on the
// delimiter. OV node names can't legally contain newlines (per IR
// spec), so this is unambiguous. Templated since OV returns
// std::unordered_set<std::string> at 2026.1 but the API may move
// to std::set in future releases.
template <typename Set>
std::string join_port_names(const Set& names) {
    std::string out;
    for (const auto& n : names) {
        if (!out.empty()) out.push_back('\n');
        out += n;
    }
    return out;
}

}  // namespace

struct cascadia_pipeline_t {
    // Exactly one of `pipe` / `vlm` is set; generate / get_tokenizer
    // dispatch on which. VLM handles are text-only (no image inputs
    // through this ABI).
    std::unique_ptr<ov::genai::LLMPipeline> pipe;
    std::unique_ptr<ov::genai::VLMPipeline> vlm;
};
struct cascadia_genconfig_t {
    ov::genai::GenerationConfig cfg;
};

namespace {
// The CASCADIA_CB_FINISH_* code of a GenAI finish reason.
int32_t finish_code(ov::genai::GenerationFinishReason reason) {
    switch (reason) {
        case ov::genai::GenerationFinishReason::STOP:
        // A tool call is a normal stop as far as the wire format goes.
        case ov::genai::GenerationFinishReason::TOOL_CALL:
            return CASCADIA_CB_FINISH_STOP;
        case ov::genai::GenerationFinishReason::LENGTH:
            return CASCADIA_CB_FINISH_LENGTH;
        default:
            return CASCADIA_CB_FINISH_NONE;
    }
}

// The code of the first (only) sequence of a generate() result.
int32_t first_finish_code(const std::vector<ov::genai::GenerationFinishReason>& reasons) {
    return reasons.empty() ? CASCADIA_CB_FINISH_NONE : finish_code(reasons[0]);
}

// The request's own config (unchanged behaviour), plus only the model's stop
// tokens from generation_config.json, so a multi-EOS model (e.g. Qwen3.6
// [248046, 248044]) stops on every EOS. Sampling defaults in that file
// (top_k, repetition_penalty, min_p, ...) are deliberately not inherited:
// they would change every request that leaves them unset.
ov::genai::GenerationConfig merge_genconfig(
    const ov::genai::GenerationConfig& model, const cascadia_genconfig_t* req) {
    if (!req) return model;
    ov::genai::GenerationConfig out = req->cfg;
    out.eos_token_id = model.eos_token_id;
    out.stop_token_ids = model.stop_token_ids;
    return out;
}

// A prompt the API rendered through the model's chat template starts with the
// template's `{{ bos_token }}` text. GenAI's string overloads encode it with
// add_special_tokens=true, which prepends a second BOS (gemma-2b: 16 prompt
// tokens starting [2, 2, 106] where GenAI's own template path gives 15). Such
// a prompt is encoded here without special tokens and the caller generates
// from the ids. Any other prompt — raw /v1/completions text, a template that
// never emits the BOS text (Qwen: its tokenizer names `<|endoftext|>` but
// neither the template nor encode() puts it first), a model whose tokenizer
// names no BOS — returns nullopt and keeps the string overload, which adds
// BOS exactly once if the tokenizer adds one at all. Only for prompts the
// engine does not template itself: GenAI's own template path already encodes
// without special tokens.
std::optional<ov::genai::TokenizedInputs> encode_bos_rendered(
    ov::genai::Tokenizer& tok, const std::string& prompt) {
    std::string bos;
    try {
        bos = tok.get_bos_token();
    } catch (...) {
        return std::nullopt;  // no BOS text known: today's string path
    }
    if (bos.empty() || prompt.compare(0, bos.size(), bos) != 0) return std::nullopt;
    return tok.encode(prompt, ov::AnyMap{{"add_special_tokens", false}});
}

// Whether GenAI applies the chat template itself for this config — the same
// test its string overloads use, and the CB path's below.
bool engine_templates(const ov::genai::GenerationConfig& cfg, const ov::genai::Tokenizer& tok) {
    return cfg.apply_chat_template && !tok.get_chat_template().empty();
}

// The prompt-token count the generate paths feed: see encode_bos_rendered.
uint32_t prompt_token_count(ov::genai::Tokenizer& tok, const std::string& text) {
    auto enc = encode_bos_rendered(tok, text);
    const auto& ids = enc ? enc->input_ids : tok.encode(text).input_ids;
    const auto& shape = ids.get_shape();
    return shape.empty() ? 0 : static_cast<uint32_t>(shape.back());
}

// The ids cascadia_cb_add_request hands the CB pipeline for `prompt`, or
// nullopt when it uses the string overload (which encodes with special tokens).
// cascadia_cb_count_request_tokens counts through this too, so the engine's
// prompt limit sees exactly the tokens the scheduler will.
//
// ContinuousBatchingPipeline's string add_request() overload does NOT honour
// GenerationConfig::apply_chat_template — verified on OV GenAI 2026.2 by an A/B
// against LLMPipeline, where the same flag through the same GenerationConfig
// changes the output and here it changed nothing. So when the caller asked for
// templating it is rendered here; otherwise the untouched string overload keeps
// its exact behaviour.
std::string render_single_turn_template(
    ov::genai::Tokenizer& tok, const std::string& prompt, bool apply_chat_template) {
    if (apply_chat_template && !tok.get_chat_template().empty()) {
        ov::genai::ChatHistory history(std::vector<ov::AnyMap>{
            {{"role", std::string("user")}, {"content", prompt}}});
        return tok.apply_chat_template(history, /*add_generation_prompt=*/true);
    }
    return prompt;
}

std::optional<ov::genai::TokenizedInputs> cb_request_inputs(
    ov::genai::Tokenizer& tok, const std::string& prompt, bool apply_chat_template) {
    if (apply_chat_template && !tok.get_chat_template().empty()) {
        const std::string rendered =
            render_single_turn_template(tok, prompt, /*apply_chat_template=*/true);
        // The rendered template already carries BOS. Encoding it again with
        // special tokens would prepend a second one — a silently degraded
        // prompt, invisible in the output unless compared side by side.
        return tok.encode(rendered, ov::AnyMap{{"add_special_tokens", false}});
    }
    // The API rendered the template: its BOS text is already there.
    return encode_bos_rendered(tok, prompt);
}
}  // namespace
struct cascadia_tokenizer_t {
    ov::genai::Tokenizer tok;
    // From a VLM handle: its generate still takes the string overload (VLM
    // has no encoded-input one), so its count keeps the plain encode.
    bool vlm = false;
};

struct cascadia_runtime_t {
    ov::Core core;
    std::shared_ptr<ov::CompiledModel> compiled;
    std::shared_ptr<ov::InferRequest> request;
    std::vector<std::string> input_names;     // first/any name per port
    std::vector<std::string> output_names;
    std::vector<std::string> input_aliases;   // ALL aliases joined by '\n'
    std::vector<std::string> output_aliases;
    // Runtime element type per VariableState name, learned from materialized reads
    // (get_state_blob capture, or a successful probe in set_state_blob). Needed because
    // querying a DYNAMIC state's tensor before any forward pass throws ("Cannot get length
    // of dynamic dimension") — a fresh recipient's attention KV states on a cross-chain
    // restore are exactly that. Deliberately survives recreate_request: the CompiledModel
    // (and thus the plugin's KV precision) is retained, so the types cannot change.
    std::unordered_map<std::string, ov::element::Type> state_dtypes;
    // The request's states hold KV: set by an inference or a restore, cleared by reset_state and
    // recreate_request. A new request starts without. set_state_blob reads it to prime an empty
    // GPU request (see prime_empty_gpu_request).
    bool state_live = false;
};

// ───── A request a failed infer left busy ─────
//
// OpenVINO's `ov::IAsyncInferRequest` (src/inference/src/dev/iasync_infer_request.cpp, 2026.0)
// keeps an IDLE/BUSY/CANCELLED/STOP state under its own mutex, and every request method checks it
// first: `query_state`, `set_tensor`, `get_tensor` throw `ov::Busy` ("Infer Request is busy") or
// `ov::Cancelled` without touching the plugin. Its destructor calls `stop_and_wait()`, which waits
// on every outstanding future with no timeout. So a request whose state stayed BUSY, with a
// promise nobody will ever set, blocks forever in its destructor: releasing it in
// `recreate_request` (or `destroy`) hangs the caller. On the GPU after `unknown C++ exception in
// infer` (on an Arc 140V box) `reset_state` reported busy and the next `recreate_request` never
// returned. The calls below let the engine find out without blocking, try OpenVINO's own way back
// to idle (`cancel()`, bounded `wait_for`), and abandon a request that never gets there instead of
// destroying it.

enum : int32_t {
    CASCADIA_REQ_IDLE = 0,
    CASCADIA_REQ_BUSY = 1,
    CASCADIA_REQ_CANCELLED = 2,
    CASCADIA_REQ_NONE = 3,
};

// The request's state, without blocking: `query_state()` runs the base class `check_state()` under
// the request mutex before it reaches the plugin. Any other exception came from past that check,
// so the request itself is not busy.
static int32_t request_state_of(const std::shared_ptr<ov::InferRequest>& req) {
    if (!req) return CASCADIA_REQ_NONE;
    try {
        (void)req->query_state();
        return CASCADIA_REQ_IDLE;
    } catch (const ov::Busy&) {
        return CASCADIA_REQ_BUSY;
    } catch (const ov::Cancelled&) {
        return CASCADIA_REQ_CANCELLED;
    } catch (...) {
        return CASCADIA_REQ_IDLE;
    }
}

// Never destroy a request that is not idle (its destructor can wait forever): keep it alive on
// purpose. A heap holder that is never freed, rather than a static container, so process exit
// does not run its destructor either.
// False only when the holder cannot be allocated: the request is then left in place, untouched.
// Never throws, so no exception crosses the extern "C" boundary.
// Every request leaked this way in this process: `cascadia_runtime_leaked_requests`.
static std::atomic<uint64_t> g_leaked_requests{0};

static bool abandon_request(std::shared_ptr<ov::InferRequest>& req) noexcept {
    if (!req) return true;
    auto* holder = new (std::nothrow) std::shared_ptr<ov::InferRequest>();
    if (!holder) return false;
    *holder = std::move(req);  // intentionally leaked
    req.reset();
    g_leaked_requests.fetch_add(1, std::memory_order_relaxed);
    return true;
}

extern "C" {

int32_t cascadia_last_error_code() {
    return g_last_error_code;
}

const char* cascadia_last_error_message() {
    return g_last_error.c_str();
}

// Test-only introspection over collect_properties(): run it on `properties_kv`
// / `properties_count` and report how `key` landed in the resulting AnyMap.
// Returns 1 and writes *out_i64 if stored as int64_t, 0 if stored as a string,
// -1 if absent. Lets the Rust test pin the string->int64 coercion of the NPU
// LLM keys (which ov::genai reads via Any::as<int64_t>()) without a real model.
int32_t cascadia_debug_property_int64_kind(
    const char* const* properties_kv, size_t properties_count,
    const char* key, int64_t* out_i64) {
    if (!key) return -1;
    auto props = collect_properties(properties_kv, properties_count);
    auto it = props.find(std::string(key));
    if (it == props.end()) return -1;
    if (it->second.is<int64_t>()) {
        if (out_i64) *out_i64 = it->second.as<int64_t>();
        return 1;
    }
    return 0;
}

// ===================== LLMPipeline (genai) =====================

// A `scheduler_config` property replaces GenAI's whole latency-oriented default
// (max_num_batched_tokens = SIZE_MAX, enable_prefix_caching = true). A bare SchedulerConfig has
// max_num_batched_tokens = 256, which cuts a long prefill into 256-token steps, so set the
// unlimited value again. The draft pipeline copies this config.
// Prefix caching is off because GenAI's draft-model and prompt-lookup pipelines assert
// `!enable_prefix_caching` for a model with a linear-attention cache (Qwen3.5/3.6) when a request
// has candidate tokens, and the pipeline then fails for good. 2026.5 relaxes the assertion for
// greedy requests only.
static ov::genai::SchedulerConfig speculative_scheduler_config() {
    ov::genai::SchedulerConfig sched;
    sched.max_num_batched_tokens = std::numeric_limits<size_t>::max();
    sched.enable_prefix_caching = false;
    return sched;
}

int32_t cascadia_pipeline_create(
    const char* model_path, const char* device,
    const char* const* properties_kv, size_t properties_count,
    cascadia_pipeline_t** out_handle) {
    if (!model_path || !device || !out_handle) {
        set_last_error("null arg in pipeline_create"); return 1;
    }
    try {
        auto props = collect_properties(properties_kv, properties_count);
        auto pipe = std::make_unique<ov::genai::LLMPipeline>(
            std::filesystem::path(model_path), std::string(device), props);
        *out_handle = new cascadia_pipeline_t{std::move(pipe)};
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in pipeline_create"); return 1;
    }
}

int32_t cascadia_pipeline_create_with_draft(
    const char* model_path, const char* device,
    const char* draft_model_path, const char* draft_device,
    int32_t disable_prefix_caching,
    const char* const* properties_kv, size_t properties_count,
    cascadia_pipeline_t** out_handle) {
    if (!model_path || !device || !draft_model_path || !out_handle) {
        set_last_error("null arg in pipeline_create_with_draft"); return 1;
    }
    try {
        auto props = collect_properties(properties_kv, properties_count);
        const std::string draft_dev =
            (draft_device && *draft_device) ? std::string(draft_device)
                                            : std::string(device);
        auto draft_kv = ov::genai::draft_model(
            std::filesystem::path(draft_model_path), draft_dev);
        props.emplace(draft_kv.first, draft_kv.second);
        if (disable_prefix_caching) {
            props[ov::genai::scheduler_config.name()] = speculative_scheduler_config();
        }
        auto pipe = std::make_unique<ov::genai::LLMPipeline>(
            std::filesystem::path(model_path), std::string(device), props);
        *out_handle = new cascadia_pipeline_t{std::move(pipe)};
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in pipeline_create_with_draft");
        return 1;
    }
}

int32_t cascadia_pipeline_create_with_prompt_lookup(
    const char* model_path, const char* device, int32_t disable_prefix_caching,
    const char* const* properties_kv, size_t properties_count,
    cascadia_pipeline_t** out_handle) {
    if (!model_path || !device || !out_handle) {
        set_last_error("null arg in pipeline_create_with_prompt_lookup"); return 1;
    }
    try {
        auto props = collect_properties(properties_kv, properties_count);
        props[ov::genai::prompt_lookup.name()] = true;
        if (disable_prefix_caching) {
            props[ov::genai::scheduler_config.name()] = speculative_scheduler_config();
        }
        auto pipe = std::make_unique<ov::genai::LLMPipeline>(
            std::filesystem::path(model_path), std::string(device), props);
        *out_handle = new cascadia_pipeline_t{std::move(pipe)};
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in pipeline_create_with_prompt_lookup");
        return 1;
    }
}

int32_t cascadia_pipeline_create_vlm(
    const char* model_path, const char* device, int32_t enable_prompt_lookup,
    int32_t disable_prefix_caching,
    const char* const* properties_kv, size_t properties_count,
    cascadia_pipeline_t** out_handle) {
    if (!model_path || !device || !out_handle) {
        set_last_error("null arg in pipeline_create_vlm"); return 1;
    }
    try {
        auto props = collect_properties(properties_kv, properties_count);
        if (enable_prompt_lookup) {
            props[ov::genai::prompt_lookup.name()] = true;
            // Same GenAI assertion as the LLM path.
            if (disable_prefix_caching) {
                props[ov::genai::scheduler_config.name()] = speculative_scheduler_config();
            }
        }
        auto vlm = std::make_unique<ov::genai::VLMPipeline>(
            std::filesystem::path(model_path), std::string(device), props);
        auto* h = new cascadia_pipeline_t{};
        h->vlm = std::move(vlm);
        *out_handle = h;
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in pipeline_create_vlm");
        return 1;
    }
}

void cascadia_pipeline_destroy(cascadia_pipeline_t* handle) { delete handle; }

cascadia_genconfig_t* cascadia_genconfig_new() {
    try { return new cascadia_genconfig_t{ov::genai::GenerationConfig{}}; }
    catch (...) { return nullptr; }
}
void cascadia_genconfig_destroy(cascadia_genconfig_t* cfg) { delete cfg; }
void cascadia_genconfig_set_max_new_tokens(cascadia_genconfig_t* cfg, uint32_t v) {
    if (cfg) cfg->cfg.max_new_tokens = v;
}
void cascadia_genconfig_set_temperature(cascadia_genconfig_t* cfg, float v) {
    if (cfg) cfg->cfg.temperature = v;
}
void cascadia_genconfig_set_do_sample(cascadia_genconfig_t* cfg, int32_t enabled) {
    if (cfg) cfg->cfg.do_sample = enabled != 0;
}
void cascadia_genconfig_set_num_assistant_tokens(cascadia_genconfig_t* cfg, uint32_t v) {
    if (cfg) cfg->cfg.num_assistant_tokens = v;
}
void cascadia_genconfig_set_max_ngram_size(cascadia_genconfig_t* cfg, uint32_t v) {
    if (cfg) cfg->cfg.max_ngram_size = v;
}
void cascadia_genconfig_set_apply_chat_template(cascadia_genconfig_t* cfg, int32_t enabled) {
    if (cfg) cfg->cfg.apply_chat_template = enabled != 0;
}
// OpenAI-compatible sampling knobs (#14). All map to standard public fields
// of ov::genai::GenerationConfig; trivial assignments that cannot throw.
void cascadia_genconfig_set_top_p(cascadia_genconfig_t* cfg, float v) {
    if (cfg) cfg->cfg.top_p = v;
}
void cascadia_genconfig_set_top_k(cascadia_genconfig_t* cfg, uint32_t v) {
    if (cfg) cfg->cfg.top_k = static_cast<size_t>(v);
}
void cascadia_genconfig_set_frequency_penalty(cascadia_genconfig_t* cfg, float v) {
    if (cfg) cfg->cfg.frequency_penalty = v;
}
void cascadia_genconfig_set_presence_penalty(cascadia_genconfig_t* cfg, float v) {
    if (cfg) cfg->cfg.presence_penalty = v;
}
void cascadia_genconfig_set_rng_seed(cascadia_genconfig_t* cfg, uint64_t v) {
    if (cfg) cfg->cfg.rng_seed = static_cast<size_t>(v);
}

}  // extern "C" (reopened below: the streamer is C++ and internal)

namespace {

// Streamer behind cascadia_pipeline_generate_polled. It keeps every generated
// id. On each write it polls Rust once with the write's token count and, when
// `tail_tokens` > 0, a fresh decode of the last `tail_tokens` ids (a suffix
// decode: a substring of the full decode apart from a dropped leading space
// or U+FFFD at the window start). With `tail_tokens` 0 it decodes nothing and
// passes len 0. The answer maps to a StreamingStatus. end() polls once more
// with n_tokens 0 and len 0, also after a STOP/CANCEL; that answer is ignored.
//
// No TextStreamer: its pieces are not guaranteed to concatenate to the
// returned decode, so text checked against them could disagree with
// the answer.
//
// The decode passes no detokenization params (tokenizer.hpp:198,
// `decode(tokens, detokenization_params = {})`): the same default
// detokenization params as ov-genai's TextStreamer (text_streamer.hpp:30).
// Whether the pipeline's own result decode passes other params is unverified
// and is checked on hardware.
//
// Only a window's worth of ids is kept: none when `tail_tokens` is 0, else the
// buffer is cut back to the last `tail_tokens` ids once it passes twice that.
//
// Every entry point holds `m_mu`, and close() (called by the shim when
// generate returns or throws) sets `m_closed` under it: after close() no call
// reaches `m_poll`, so the Rust `ctx` may live on the caller's stack even if
// ov-genai drives this streamer from a worker thread (ThreadedStreamerWrapper
// on the continuous-batching based pipelines) or keeps a reference to it.
class PolledStreamer final : public ov::genai::StreamerBase {
public:
    PolledStreamer(const ov::genai::Tokenizer& tokenizer, size_t tail_tokens,
                   cascadia_poll_fn poll, void* ctx)
        : m_tokenizer(tokenizer), m_tail_tokens(tail_tokens), m_poll(poll), m_ctx(ctx) {}

    ov::genai::StreamingStatus write(int64_t token) override {
        return feed_and_poll([&] { keep_ids(&token, &token + 1); }, 1);
    }

    ov::genai::StreamingStatus write(const std::vector<int64_t>& tokens) override {
        return feed_and_poll([&] { keep_ids(tokens.data(), tokens.data() + tokens.size()); },
                             tokens.size());
    }

    void end() override {
        std::lock_guard<std::mutex> lock(m_mu);
        if (m_closed || m_ended || m_poisoned) return;
        m_ended = true;
        call_poll_locked(nullptr, 0, 0);
    }

    // No poll after this returns. Idempotent.
    void close() {
        std::lock_guard<std::mutex> lock(m_mu);
        m_closed = true;
    }

    // An exception the tail decode threw (it was turned into a CANCEL rather
    // than let loose on an ov-genai worker thread). Read after close().
    std::string error() {
        std::lock_guard<std::mutex> lock(m_mu);
        return m_error;
    }

private:
    // Appends ids for the tail decode; with m_mu held.
    void keep_ids(const int64_t* first, const int64_t* last) {
        if (m_tail_tokens == 0) return;
        m_ids.insert(m_ids.end(), first, last);
        if (m_ids.size() > 2 * m_tail_tokens) {
            m_ids.erase(m_ids.begin(),
                        m_ids.end() - static_cast<std::ptrdiff_t>(m_tail_tokens));
        }
    }

    template <typename Feed>
    ov::genai::StreamingStatus feed_and_poll(Feed&& feed, size_t n_tokens) {
        std::lock_guard<std::mutex> lock(m_mu);
        if (m_closed || m_poisoned) return ov::genai::StreamingStatus::CANCEL;
        // Once Rust said STOP / CANCEL, keep saying it without polling again
        // (a threaded wrapper may still drain queued tokens).
        if (m_status != ov::genai::StreamingStatus::RUNNING) return m_status;
        std::string tail;
        try {
            feed();
            if (m_tail_tokens > 0 && n_tokens > 0) {
                const size_t n = std::min(m_tail_tokens, m_ids.size());
                const std::vector<int64_t> window(m_ids.end() - static_cast<std::ptrdiff_t>(n),
                                                  m_ids.end());
                tail = m_tokenizer.decode(window);
            }
        } catch (const std::exception& e) {
            record_error_locked(e.what());
            return ov::genai::StreamingStatus::CANCEL;
        } catch (...) {
            record_error_locked("unknown C++ exception in the streamer's tail decode");
            return ov::genai::StreamingStatus::CANCEL;
        }
        return call_poll_locked(tail.data(), tail.size(), n_tokens);
    }

    ov::genai::StreamingStatus call_poll_locked(const char* ptr, size_t len, size_t n_tokens) {
        const int32_t rc = m_poll(m_ctx, ptr, len, n_tokens);
        ov::genai::StreamingStatus status;
        switch (rc) {
            case CASCADIA_POLL_RUNNING: status = ov::genai::StreamingStatus::RUNNING; break;
            case CASCADIA_POLL_STOP: status = ov::genai::StreamingStatus::STOP; break;
            default: status = ov::genai::StreamingStatus::CANCEL; break;
        }
        if (status != ov::genai::StreamingStatus::RUNNING) m_status = status;
        return status;
    }

    void record_error_locked(const char* msg) {
        m_poisoned = true;
        if (m_error.empty()) m_error = msg ? msg : "(null)";
    }

    std::mutex m_mu;
    ov::genai::Tokenizer m_tokenizer;
    const size_t m_tail_tokens;
    cascadia_poll_fn m_poll;
    void* m_ctx;
    std::vector<int64_t> m_ids;
    ov::genai::StreamingStatus m_status = ov::genai::StreamingStatus::RUNNING;
    bool m_closed = false;
    bool m_ended = false;
    bool m_poisoned = false;
    std::string m_error;
};

// Closes the streamer when generate returns or unwinds.
struct PolledStreamerCloser {
    std::shared_ptr<PolledStreamer>& streamer;
    ~PolledStreamerCloser() {
        if (streamer) streamer->close();
    }
};

// One body for cascadia_pipeline_generate (poll == NULL: no streamer, exactly
// as before) and cascadia_pipeline_generate_polled.
int32_t pipeline_generate_impl(
    cascadia_pipeline_t* handle, const char* prompt, const cascadia_genconfig_t* cfg,
    size_t tail_tokens, cascadia_poll_fn poll, void* ctx, char** out_text,
    uint32_t* out_token_count, int32_t* out_finish_reason, const char* fn_name) {
    if (!handle || (!handle->pipe && !handle->vlm) || !prompt || !out_text) {
        set_last_error((std::string("null arg in ") + fn_name).c_str()); return 1;
    }
    try {
        std::shared_ptr<PolledStreamer> polled;
        PolledStreamerCloser closer{polled};
        // StreamerVariant{} default-constructs its FIRST alternative — an
        // empty std::function — which fast-fails (0xc0000409) when invoked.
        // Pass monostate explicitly: "no streamer".
        ov::genai::StreamerVariant streamer{std::monostate{}};
        if (poll) {
            polled = std::make_shared<PolledStreamer>(
                handle->vlm ? handle->vlm->get_tokenizer() : handle->pipe->get_tokenizer(),
                tail_tokens, poll, ctx);
            streamer = std::static_pointer_cast<ov::genai::StreamerBase>(polled);
        }
        std::string text;
        uint32_t generated = 0;
        int32_t finish = CASCADIA_CB_FINISH_NONE;
        if (handle->vlm) {
            // Text-only generate on a VLM-layout export; no image tensors.
            // Keep the model's multi-EOS stop tokens (see merge_genconfig).
            ov::genai::GenerationConfig gen_cfg =
                merge_genconfig(handle->vlm->get_generation_config(), cfg);
            ov::genai::VLMDecodedResults results = handle->vlm->generate(
                std::string(prompt), std::vector<ov::Tensor>{}, gen_cfg, streamer);
            text = results.texts.empty() ? std::string{} : results.texts[0];
            finish = first_finish_code(results.finish_reasons);
            try {
                generated = static_cast<uint32_t>(
                    results.perf_metrics.get_num_generated_tokens());
            } catch (...) { generated = 0; }
        } else {
            ov::genai::GenerationConfig gen_cfg =
                merge_genconfig(handle->pipe->get_generation_config(), cfg);
            ov::genai::Tokenizer tok = handle->pipe->get_tokenizer();
            const std::string p(prompt);
            std::optional<ov::genai::TokenizedInputs> enc;
            if (!engine_templates(gen_cfg, tok)) enc = encode_bos_rendered(tok, p);
            if (enc) {
                // Already-rendered prompt: generate from its ids so BOS is not
                // added twice, and decode the way the string overload does.
                ov::genai::EncodedResults results =
                    handle->pipe->generate(*enc, gen_cfg, streamer);
                text = results.tokens.empty() ? std::string{} : tok.decode(results.tokens[0]);
                finish = first_finish_code(results.finish_reasons);
                try {
                    generated = static_cast<uint32_t>(
                        results.perf_metrics.get_num_generated_tokens());
                } catch (...) { generated = 0; }
            } else {
                ov::genai::DecodedResults results = handle->pipe->generate(p, gen_cfg, streamer);
                text = results;
                finish = first_finish_code(results.finish_reasons);
                try {
                    generated = static_cast<uint32_t>(
                        results.perf_metrics.get_num_generated_tokens());
                } catch (...) { generated = 0; }
            }
        }
        if (polled) {
            polled->close();
            const std::string streamer_error = polled->error();
            if (!streamer_error.empty()) {
                set_last_error(("streamer failed: " + streamer_error).c_str());
                return 1;
            }
        }
        if (text.size() > MAX_GENERATED_TEXT_BYTES) {
            set_last_error(
                "generate produced text larger than MAX_GENERATED_TEXT_BYTES "
                "(64 MiB) — refusing to allocate");
            return 1;
        }
        char* buf = static_cast<char*>(std::malloc(text.size() + 1));
        if (!buf) { set_last_error("malloc failure for output text"); return 1; }
        std::memcpy(buf, text.data(), text.size());
        buf[text.size()] = 0;
        *out_text = buf;
        if (out_token_count) {
            *out_token_count = generated;
        }
        if (out_finish_reason) {
            *out_finish_reason = finish;
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error((std::string("unknown C++ exception in ") + fn_name).c_str()); return 1;
    }
}

}  // namespace

extern "C" {

int32_t cascadia_pipeline_generate(
    cascadia_pipeline_t* handle, const char* prompt, const cascadia_genconfig_t* cfg,
    char** out_text, uint32_t* out_token_count, int32_t* out_finish_reason) {
    return pipeline_generate_impl(handle, prompt, cfg, 0, nullptr, nullptr, out_text,
                                  out_token_count, out_finish_reason, "pipeline_generate");
}

int32_t cascadia_pipeline_generate_polled(
    cascadia_pipeline_t* handle, const char* prompt, const cascadia_genconfig_t* cfg,
    size_t tail_tokens, cascadia_poll_fn poll, void* ctx, char** out_text,
    uint32_t* out_token_count, int32_t* out_finish_reason) {
    return pipeline_generate_impl(handle, prompt, cfg, tail_tokens, poll, ctx, out_text,
                                  out_token_count, out_finish_reason,
                                  "pipeline_generate_polled");
}

void cascadia_free_string(char* s) { std::free(s); }

// ---- Continuous batching (issue #20) ---------------------------------------

}  // extern "C"

// Detect structural reasoning/tool tags registered as special tokens that
// Tokenizer::decode()'s default skip_special_tokens=true would strip (e.g.
// Qwen4 registers <think>, </think>, <tool_call>, </tool_call> as special).
// Returns only those tags that encode to a single token and decode to empty
// under skip_special_tokens=true, leaving all other models untouched.
static std::unordered_map<int64_t, std::string> detect_stripped_structural_tokens(
    ov::genai::Tokenizer& tok) {
    std::unordered_map<int64_t, std::string> out;
    static const char* const kTags[] = {
        "<think>", "</think>", "<tool_call>", "</tool_call>",
    };
    for (const char* tag : kTags) {
        const std::string tag_str(tag);
        const auto enc = tok.encode(tag_str, ov::AnyMap{{"add_special_tokens", false}});
        const auto& ids = enc.input_ids;
        if (ids.get_size() != 1) continue;
        const int64_t id = ids.data<int64_t>()[0];
        const std::vector<int64_t> single{id};
        if (tok.decode(single).empty() &&
            tok.decode(single, ov::AnyMap{{"skip_special_tokens", false}}) == tag_str) {
            out.emplace(id, tag_str);
        }
    }
    return out;
}

// Decode `ids` with skip_special_tokens=true (suppressing EOS/BOS/PAD and all
// other model control tokens), while splicing back any structural tags from
// `preserved` (e.g. Qwen4's </think>, <tool_call>, </tool_call>).
static std::string decode_preserving_structural_tokens(
    ov::genai::Tokenizer& tok, const std::vector<int64_t>& ids,
    const std::unordered_map<int64_t, std::string>& preserved) {
    if (preserved.empty() || ids.empty()) {
        return tok.decode(ids);
    }
    std::string out;
    std::vector<int64_t> run;
    run.reserve(ids.size());
    for (int64_t id : ids) {
        auto it = preserved.find(id);
        if (it != preserved.end()) {
            if (!run.empty()) {
                out.append(tok.decode(run));
                run.clear();
            }
            out.append(it->second);
        } else {
            run.push_back(id);
        }
    }
    if (!run.empty()) {
        out.append(tok.decode(run));
    }
    return out;
}

struct cascadia_cb_pipeline_t {
    std::unique_ptr<ov::genai::ContinuousBatchingPipeline> pipe;
    std::unique_ptr<ov::genai::Tokenizer> tok;
    // VLM-layout export (openvino_language_model.xml without openvino_model.xml).
    // ContinuousBatchingPipeline treats these as ModelInputType::EMBEDDINGS, where
    // add_request(id, ov::Tensor input_ids, cfg) bypasses InputsEmbedder and crashes
    // (openvinotoolkit/openvino.genai#5239). Route through the string overload instead.
    bool is_vlm_layout = false;
    // Structural reasoning/tool tags stripped by default skip_special_tokens=true.
    std::unordered_map<int64_t, std::string> preserved_special_tokens;
};

// Self-verified O(1) incremental decode for continuous batching: decodes only
// the uncommitted tail and advances `committed_ids` once a cut point satisfies
// `decode(A) + decode(B) == decode(A ++ B)` byte-for-byte. That invariant
// guarantees exact equivalence across multi-byte UTF-8 boundaries and
// SentencePiece leading-space stripping while eliminating O(N^2) re-decoding
// on long or highly concurrent streams.
static constexpr size_t CB_DECODE_WINDOW_TRIGGER = 32;
static constexpr size_t CB_DECODE_LOOKBACK_TOKENS = 8;

static bool ends_with_utf8_replacement(const std::string& s) {
    return s.size() >= 3 &&
           static_cast<unsigned char>(s[s.size() - 3]) == 0xEF &&
           static_cast<unsigned char>(s[s.size() - 2]) == 0xBF &&
           static_cast<unsigned char>(s[s.size() - 1]) == 0xBD;
}

struct cascadia_cb_handle_t {
    ov::genai::GenerationHandle handle;
    // Accumulated token ids. Only the uncommitted suffix `[committed_ids..]` is
    // decoded on each step; verified prefixes are appended to `committed_text`.
    // The FULL decode (`committed_text + tail_text`) is returned so the caller
    // retains its monotonic-prefix invariant.
    std::vector<int64_t> acc_ids;
    size_t committed_ids = 0;
    size_t next_compact_tail_size = CB_DECODE_WINDOW_TRIGGER;
    std::string committed_text;
    std::string last_decoded;
    // Latched from GenerationOutput. The terminal read can return no new
    // output at all (the last tokens were consumed by an earlier read, and an
    // evicted request produces none), so the reason has to be remembered when
    // it appears rather than looked for at the end.
    ov::genai::GenerationFinishReason finish_reason =
        ov::genai::GenerationFinishReason::NONE;
};

static std::string incremental_decode_cb(
    ov::genai::Tokenizer& tok,
    cascadia_cb_handle_t& h,
    const std::unordered_map<int64_t, std::string>& preserved) {
    if (h.acc_ids.empty()) {
        return {};
    }
    std::vector<int64_t> tail_ids(
        h.acc_ids.begin() + static_cast<std::ptrdiff_t>(h.committed_ids),
        h.acc_ids.end());
    std::string tail_text = decode_preserving_structural_tokens(tok, tail_ids, preserved);

    // Try committing a verified prefix when the uncommitted tail reaches the
    // trigger threshold. Check up to 4 adjacent cut points (max UTF-8 codepoint
    // span) so a split multi-byte sequence on the default cut still compacts;
    // if no cut verifies (e.g. consecutive SentencePiece leading-space tokens),
    // defer the next attempt by CB_DECODE_WINDOW_TRIGGER tokens instead of
    // retrying on every step.
    if (tail_ids.size() >= h.next_compact_tail_size &&
        tail_ids.size() > CB_DECODE_LOOKBACK_TOKENS) {
        const size_t max_cut = tail_ids.size() - CB_DECODE_LOOKBACK_TOKENS;
        const size_t min_cut = max_cut > 3 ? max_cut - 3 : 1;
        bool compacted = false;
        for (size_t cut_rel = max_cut; cut_rel >= min_cut; --cut_rel) {
            std::vector<int64_t> prefix_ids(
                tail_ids.begin(),
                tail_ids.begin() + static_cast<std::ptrdiff_t>(cut_rel));
            std::vector<int64_t> suffix_ids(
                tail_ids.begin() + static_cast<std::ptrdiff_t>(cut_rel),
                tail_ids.end());
            std::string prefix_text =
                decode_preserving_structural_tokens(tok, prefix_ids, preserved);
            if (prefix_text.empty() || ends_with_utf8_replacement(prefix_text)) {
                continue;
            }
            std::string suffix_text =
                decode_preserving_structural_tokens(tok, suffix_ids, preserved);
            if (!suffix_text.empty() &&
                prefix_text.size() + suffix_text.size() == tail_text.size() &&
                tail_text.compare(0, prefix_text.size(), prefix_text) == 0 &&
                tail_text.compare(prefix_text.size(), suffix_text.size(), suffix_text) == 0) {
                h.committed_text.append(prefix_text);
                h.committed_ids += cut_rel;
                h.next_compact_tail_size = CB_DECODE_WINDOW_TRIGGER;
                tail_text.swap(suffix_text);
                compacted = true;
                break;
            }
        }
        if (!compacted) {
            h.next_compact_tail_size = tail_ids.size() + CB_DECODE_WINDOW_TRIGGER;
        }
    }

    std::string full;
    full.reserve(h.committed_text.size() + tail_text.size());
    full.append(h.committed_text);
    full.append(tail_text);
    return full;
}

extern "C" {

int32_t cascadia_cb_pipeline_create(
    const char* model_path, const char* device, uint64_t cache_size_gb,
    uint64_t max_num_seqs, uint64_t max_num_batched_tokens,
    int32_t dynamic_split_fuse, int32_t enable_prefix_caching,
    const char* const* properties_kv, size_t properties_count,
    cascadia_cb_pipeline_t** out_handle) {
    if (!model_path || !device || !out_handle) {
        set_last_error("null arg in cb_pipeline_create");
        return 1;
    }
    try {
        ov::genai::SchedulerConfig sched;
        if (cache_size_gb > 0) sched.cache_size = static_cast<size_t>(cache_size_gb);
        if (max_num_seqs > 0) sched.max_num_seqs = static_cast<size_t>(max_num_seqs);
        if (max_num_batched_tokens > 0)
            sched.max_num_batched_tokens = static_cast<size_t>(max_num_batched_tokens);
        if (dynamic_split_fuse >= 0) sched.dynamic_split_fuse = dynamic_split_fuse != 0;
        if (enable_prefix_caching >= 0)
            sched.enable_prefix_caching = enable_prefix_caching != 0;

        ov::AnyMap props = collect_properties(properties_kv, properties_count);
        const std::filesystem::path dir(model_path);
        auto p = std::make_unique<cascadia_cb_pipeline_t>();
        p->is_vlm_layout = std::filesystem::exists(dir / "openvino_language_model.xml") &&
                           !std::filesystem::exists(dir / "openvino_model.xml");
        p->pipe = std::make_unique<ov::genai::ContinuousBatchingPipeline>(
            dir, sched, std::string(device), props);
        p->tok = std::make_unique<ov::genai::Tokenizer>(p->pipe->get_tokenizer());
        p->preserved_special_tokens = detect_stripped_structural_tokens(*p->tok);
        *out_handle = p.release();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_pipeline_create");
        return 1;
    }
}

void cascadia_cb_pipeline_destroy(cascadia_cb_pipeline_t* handle) { delete handle; }

int32_t cascadia_cb_add_request(
    cascadia_cb_pipeline_t* handle, uint64_t request_id, const char* prompt,
    const cascadia_genconfig_t* cfg, cascadia_cb_handle_t** out_handle) {
    if (!handle || !handle->pipe || !prompt || !cfg || !out_handle) {
        set_last_error("null arg in cb_add_request");
        return 1;
    }
    try {
        auto h = std::make_unique<cascadia_cb_handle_t>();
        // The request's config plus the model's stop tokens (see merge_genconfig).
        const auto eff_cfg = merge_genconfig(handle->pipe->get_config(), cfg);
        if (handle->is_vlm_layout) {
            const std::string req_prompt = render_single_turn_template(
                *handle->tok, std::string(prompt), eff_cfg.apply_chat_template);
            // Clear apply_chat_template so OV GenAI never double-templates the
            // already-rendered string if a future release honours the flag here.
            auto req_cfg = eff_cfg;
            req_cfg.apply_chat_template = false;
            h->handle = handle->pipe->add_request(request_id, req_prompt, req_cfg);
        } else if (auto enc = cb_request_inputs(
                       *handle->tok, std::string(prompt), eff_cfg.apply_chat_template)) {
            h->handle = handle->pipe->add_request(request_id, enc->input_ids, eff_cfg);
        } else {
            h->handle =
                handle->pipe->add_request(request_id, std::string(prompt), eff_cfg);
        }
        *out_handle = h.release();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_add_request");
        return 1;
    }
}

int32_t cascadia_cb_step(cascadia_cb_pipeline_t* handle) {
    if (!handle || !handle->pipe) {
        set_last_error("null arg in cb_step");
        return 1;
    }
    try {
        if (handle->pipe->has_non_finished_requests()) {
            handle->pipe->step();
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_step");
        return 1;
    }
}

int32_t cascadia_cb_handle_read(
    cascadia_cb_pipeline_t* pipeline, cascadia_cb_handle_t* handle,
    char** out_text, size_t* out_text_len, uint32_t* out_new_tokens,
    int32_t* out_status, int32_t* out_finish_reason) {
    if (!pipeline || !pipeline->tok || !handle || !handle->handle || !out_text ||
        !out_text_len || !out_new_tokens || !out_status || !out_finish_reason) {
        set_last_error("null arg in cb_handle_read");
        return 1;
    }
    try {
        const size_t before = handle->acc_ids.size();
        // can_read() first: read() asserts on a stopped/cancelled handle, and
        // pulling from an empty stream would block.
        if (handle->handle->can_read()) {
            // read() surfaces tokens generated since the previous read().
            // Single sequence per request (n / best_of are not exposed), so
            // take the first (only) sequence output.
            ov::genai::GenerationOutputs outs = handle->handle->read();
            if (!outs.empty()) {
                const auto& out = outs.begin()->second;
                handle->acc_ids.insert(
                    handle->acc_ids.end(), out.generated_ids.begin(), out.generated_ids.end());
                if (out.finish_reason != ov::genai::GenerationFinishReason::NONE) {
                    handle->finish_reason = out.finish_reason;
                }
            }
        }

        const auto status = handle->handle->get_status();
#if OPENVINO_GENAI_VERSION_MAJOR > 2026 || \
    (OPENVINO_GENAI_VERSION_MAJOR == 2026 && OPENVINO_GENAI_VERSION_MINOR >= 5)
        // FAILED (GenAI 2026.5+) is a request error, not KV-cache exhaustion.
        // read() rethrows the stored failure only once the queued output is
        // drained, so drain it here: the catch below then reports GenAI's own
        // message. The generic one covers a failure with nothing stored.
        if (status == ov::genai::GenerationStatus::FAILED) {
            while (handle->handle->can_read()) {
                (void)handle->handle->read();
            }
            set_last_error("ov-genai continuous-batching request failed");
            return 1;
        }
#endif
        // IGNORED is kept distinct from a normal finish: it means the request
        // ran out of KV cache and could not be continued, which the caller must
        // report as a failure rather than as a completed answer. STOP (early
        // stop, output kept) is a normal completion.
        switch (status) {
            case ov::genai::GenerationStatus::RUNNING:
                *out_status = CASCADIA_CB_STATUS_RUNNING;
                break;
            case ov::genai::GenerationStatus::FINISHED:
            case ov::genai::GenerationStatus::STOP:
                *out_status = CASCADIA_CB_STATUS_FINISHED;
                break;
            case ov::genai::GenerationStatus::CANCEL:
                *out_status = CASCADIA_CB_STATUS_CANCELLED;
                break;
            default:
                *out_status = CASCADIA_CB_STATUS_IGNORED;
                break;
        }
        *out_finish_reason = finish_code(handle->finish_reason);

        // Return the whole decode, not a delta. The caller diffs it against
        // what it has already emitted, which lets it notice a non-monotonic
        // re-decode instead of silently slicing at a stale offset.
        // Only re-decode when new tokens arrived; preserve structural tags
        // (e.g. Qwen4's </think>, <tool_call>, </tool_call>) while keeping
        // skip_special_tokens=true for all other special/control tokens.
        if (handle->acc_ids.size() != before) {
            handle->last_decoded = incremental_decode_cb(
                *pipeline->tok, *handle, pipeline->preserved_special_tokens);
        }
        const std::string& full = handle->last_decoded;
        if (full.size() > MAX_GENERATED_TEXT_BYTES) {
            set_last_error("cb decoded text exceeds MAX_GENERATED_TEXT_BYTES");
            return 1;
        }
        char* buf = static_cast<char*>(std::malloc(full.size() + 1));
        if (!buf) {
            set_last_error("malloc failure for cb text");
            return 1;
        }
        std::memcpy(buf, full.data(), full.size());
        buf[full.size()] = 0;
        // Length is explicit: a byte-level vocabulary can decode a token to
        // 0x00, and a NUL-terminated read would truncate there for the rest of
        // the request.
        *out_text = buf;
        *out_text_len = full.size();
        *out_new_tokens = static_cast<uint32_t>(handle->acc_ids.size() - before);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_handle_read");
        return 1;
    }
}

int32_t cascadia_cb_handle_cancel(cascadia_cb_handle_t* handle) {
    if (!handle || !handle->handle) {
        set_last_error("null arg in cb_handle_cancel");
        return 1;
    }
    try {
        // cancel() vs stop(): both end the request and let the scheduler
        // reclaim its KV blocks. The difference is what is kept — STOP retains
        // the output produced so far, CANCEL discards it (and drops the turn
        // from chat history). Discarding is right for a client that went away.
        // Verified against OV GenAI 2026.2, where GenerationHandle::drop() was
        // replaced by cancel().
        handle->handle->cancel();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_handle_cancel");
        return 1;
    }
}

void cascadia_cb_handle_destroy(cascadia_cb_handle_t* handle) { delete handle; }

int32_t cascadia_cb_count_tokens(
    cascadia_cb_pipeline_t* handle, const char* text, uint32_t* out_count) {
    if (!handle || !handle->tok || !text || !out_count) {
        set_last_error("null arg in cb_count_tokens");
        return 1;
    }
    try {
        if (handle->is_vlm_layout) {
            const auto& shape = handle->tok->encode(std::string(text)).input_ids.get_shape();
            *out_count = shape.empty() ? 0 : static_cast<uint32_t>(shape.back());
        } else {
            *out_count = prompt_token_count(*handle->tok, std::string(text));
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_count_tokens");
        return 1;
    }
}

int32_t cascadia_cb_count_request_tokens(
    cascadia_cb_pipeline_t* handle, const char* text, int32_t apply_chat_template,
    uint32_t* out_count) {
    if (!handle || !handle->tok || !text || !out_count) {
        set_last_error("null arg in cb_count_request_tokens");
        return 1;
    }
    try {
        const std::string prompt(text);
        ov::Tensor ids;
        if (handle->is_vlm_layout) {
            const std::string rendered = render_single_turn_template(
                *handle->tok, prompt, apply_chat_template != 0);
            ids = handle->tok->encode(rendered).input_ids;
        } else {
            auto enc = cb_request_inputs(*handle->tok, prompt, apply_chat_template != 0);
            // nullopt: add_request takes the string overload, which encodes like this.
            ids = enc ? enc->input_ids : handle->tok->encode(prompt).input_ids;
        }
        const auto& shape = ids.get_shape();
        *out_count = shape.empty() ? 0 : static_cast<uint32_t>(shape.back());
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e);
        return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in cb_count_request_tokens");
        return 1;
    }
}

// Tokenizer ownership: the returned handle is heap-allocated and the
// caller MUST free it via cascadia_tokenizer_destroy() before destroying
// the parent pipeline. The Tokenizer object inside is a refcount on
// model resources; outliving the pipeline triggers UB.
cascadia_tokenizer_t* cascadia_pipeline_get_tokenizer(cascadia_pipeline_t* handle) {
    if (!handle || (!handle->pipe && !handle->vlm)) return nullptr;
    try {
        return handle->vlm
            ? new cascadia_tokenizer_t{handle->vlm->get_tokenizer(), true}
            : new cascadia_tokenizer_t{handle->pipe->get_tokenizer(), false};
    } catch (const std::exception& e) {
        set_last_error(e); return nullptr;
    } catch (...) {
        set_last_error("unknown C++ exception in pipeline_get_tokenizer");
        return nullptr;
    }
}

void cascadia_tokenizer_destroy(cascadia_tokenizer_t* tok) { delete tok; }

int32_t cascadia_tokenizer_count_tokens(
    cascadia_tokenizer_t* tok, const char* text, uint32_t* out_count) {
    if (!tok || !text || !out_count) {
        set_last_error("null arg in tokenizer_count_tokens"); return 1;
    }
    try {
        if (tok->vlm) {
            const auto& shape = tok->tok.encode(std::string(text)).input_ids.get_shape();
            *out_count = shape.empty() ? 0 : static_cast<uint32_t>(shape.back());
        } else {
            *out_count = prompt_token_count(tok->tok, std::string(text));
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in tokenizer_count_tokens");
        return 1;
    }
}

// ===================== ov-runtime (Core/CompiledModel/InferRequest) =====================

// Replace every Constant of a model read from an IR with a fresh in-memory
// copy: the IR reader's constants are file-backed (mmap) and carry the
// weightless-cache attribute, and OpenVINO 2026.3.1's GPU plugin cannot
// build its fused MoE op from such constants ("Node which is about to be
// added in between two other nodes should not have any existing
// dependencies ... postponed_decompression") unless its offload path is on.
// A copied constant has neither the mapping nor the attribute, and compiles
// like a graph built in memory. Costs one extra copy of the weights while
// compiling. Requested with the pseudo-property CASCADIA_MATERIALIZE_CONSTANTS=1,
// which never reaches the plugin.
static void materialize_constants(const std::shared_ptr<ov::Model>& model) {
    for (const auto& op : model->get_ops()) {
        auto c = std::dynamic_pointer_cast<ov::op::v0::Constant>(op);
        if (!c) continue;
        auto nc = std::make_shared<ov::op::v0::Constant>(
            c->get_element_type(), c->get_shape(), c->get_data_ptr());
        nc->set_friendly_name(c->get_friendly_name());
        ov::replace_node(c, nc);
    }
}

int32_t cascadia_runtime_compile(
    const char* model_xml_path, const char* device,
    const char* const* properties_kv, size_t properties_count,
    cascadia_runtime_t** out_handle) {
    if (!model_xml_path || !device || !out_handle) {
        set_last_error("null arg in runtime_compile"); return 1;
    }
    try {
        auto handle = std::make_unique<cascadia_runtime_t>();
        auto props = collect_properties(properties_kv, properties_count);
        bool materialize = false;
        {
            auto it = props.find("CASCADIA_MATERIALIZE_CONSTANTS");
            if (it != props.end()) {
                materialize = it->second.as<std::string>() == "1";
                props.erase(it);
            }
        }
        ov::CompiledModel compiled;
        if (materialize) {
            auto model = handle->core.read_model(std::string(model_xml_path));
            materialize_constants(model);
            compiled = handle->core.compile_model(model, std::string(device), props);
        } else {
            compiled = handle->core.compile_model(
                std::string(model_xml_path), std::string(device), props);
        }
        handle->compiled = std::make_shared<ov::CompiledModel>(std::move(compiled));
        handle->request = std::make_shared<ov::InferRequest>(
            handle->compiled->create_infer_request());

        for (const auto& port : handle->compiled->inputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->input_aliases.push_back(join_port_names(port.get_names()));
            handle->input_names.push_back(std::move(name));
        }
        for (const auto& port : handle->compiled->outputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->output_aliases.push_back(join_port_names(port.get_names()));
            handle->output_names.push_back(std::move(name));
        }

        *out_handle = handle.release();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_compile"); return 1;
    }
}

void cascadia_runtime_destroy(cascadia_runtime_t* handle) {
    if (!handle) return;
    // A busy request would block this delete forever: leak it instead. The Rust
    // `Drop` logs the leak. Out of memory for the holder: leak the whole handle, never block.
    if (request_state_of(handle->request) != CASCADIA_REQ_IDLE &&
        !abandon_request(handle->request)) {
        return;
    }
    delete handle;
}

int32_t cascadia_runtime_import_blob(
    const char* blob_path, const char* device,
    const char* const* properties_kv, size_t properties_count,
    cascadia_runtime_t** out_handle) {
    if (!blob_path || !device || !out_handle) {
        set_last_error("null arg in runtime_import_blob"); return 1;
    }
    try {
        auto handle = std::make_unique<cascadia_runtime_t>();
        auto props = collect_properties(properties_kv, properties_count);

        std::ifstream f(blob_path, std::ios::binary | std::ios::ate);
        if (!f) {
            set_last_error((std::string("cannot open blob: ") + blob_path).c_str());
            return 1;
        }
        const auto pos = f.tellg();
        if (pos < 0 || pos == std::ifstream::pos_type(0)) {
            set_last_error(
                (std::string("cannot size blob (empty or unreadable): ") + blob_path).c_str());
            return 1;
        }
        const auto size = static_cast<size_t>(pos);
        f.seekg(0);
        ov::Tensor blob(ov::element::u8, ov::Shape{size});
        if (!f.read(reinterpret_cast<char*>(blob.data()),
                    static_cast<std::streamsize>(size))) {
            set_last_error((std::string("short read on blob: ") + blob_path).c_str());
            return 1;
        }
        f.close();

        auto compiled =
            handle->core.import_model(blob, std::string(device), props);
        handle->compiled = std::make_shared<ov::CompiledModel>(std::move(compiled));
        handle->request = std::make_shared<ov::InferRequest>(
            handle->compiled->create_infer_request());

        for (const auto& port : handle->compiled->inputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->input_aliases.push_back(join_port_names(port.get_names()));
            handle->input_names.push_back(std::move(name));
        }
        for (const auto& port : handle->compiled->outputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->output_aliases.push_back(join_port_names(port.get_names()));
            handle->output_names.push_back(std::move(name));
        }

        *out_handle = handle.release();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_import_blob"); return 1;
    }
}

int32_t cascadia_runtime_compile_gemv_offload(
    const char* model_xml_path, const char* device,
    const char* const* properties_kv, size_t properties_count,
    uint32_t* out_offloaded,
    cascadia_runtime_t** out_handle) {
    if (!model_xml_path || !device || !out_handle) {
        set_last_error("null arg in runtime_compile_gemv_offload"); return 1;
    }
    try {
        auto handle = std::make_unique<cascadia_runtime_t>();
        auto props = collect_properties(properties_kv, properties_count);
        // read_model keeps the .bin mmapped; the offload pass moves the
        // sym-INT4 weight constants into CascadiaInt4Gemv op members so the
        // plugin compile below never repacks them into a resident copy.
        auto model = handle->core.read_model(std::string(model_xml_path));
        const uint32_t offloaded = cascadia_gemv::offload_int4_gemv(handle->core, model);
        if (out_offloaded) *out_offloaded = offloaded;
        auto compiled = handle->core.compile_model(model, std::string(device), props);
        handle->compiled = std::make_shared<ov::CompiledModel>(std::move(compiled));
        handle->request = std::make_shared<ov::InferRequest>(
            handle->compiled->create_infer_request());
        for (const auto& port : handle->compiled->inputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->input_aliases.push_back(join_port_names(port.get_names()));
            handle->input_names.push_back(std::move(name));
        }
        for (const auto& port : handle->compiled->outputs()) {
            std::string name;
            try {
                name = port.get_any_name();
            } catch (...) {
                const auto& names = port.get_names();
                name = names.empty() ? std::string{} : *names.begin();
            }
            handle->output_aliases.push_back(join_port_names(port.get_names()));
            handle->output_names.push_back(std::move(name));
        }
        *out_handle = handle.release();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_compile_gemv_offload"); return 1;
    }
}

int32_t cascadia_runtime_reset_state(cascadia_runtime_t* handle) {
    if (!handle || !handle->request) {
        set_last_error("null runtime handle"); return 1;
    }
    try {
        // OV C++ API: query each variable_state and reset it. Equivalent
        // to InferRequest::reset_state() (which is sugar over this loop).
        // Cleared first: a throw partway leaves the request neither empty nor whole, and a
        // needless prime is harmless where a skipped one is not.
        handle->state_live = false;
        for (auto& state : handle->request->query_state()) {
            state.reset();
        }
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_reset_state"); return 1;
    }
}

int32_t cascadia_runtime_profiling(
    cascadia_runtime_t* handle, char* out_buf, size_t buf_cap, size_t* out_len) {
    if (!handle || !handle->request || !out_buf || !out_len) {
        set_last_error("null arg in runtime_profiling"); return 1;
    }
    try {
        std::string acc;
        for (const auto& pi : handle->request->get_profiling_info()) {
            acc += pi.node_name;
            acc += '\t';
            acc += pi.node_type;
            acc += '\t';
            acc += pi.exec_type;
            acc += '\t';
            acc += std::to_string(pi.real_time.count());
            acc += '\t';
            acc += std::to_string(pi.cpu_time.count());
            acc += '\n';
        }
        const size_t len = acc.size() < buf_cap ? acc.size() : buf_cap;
        std::memcpy(out_buf, acc.data(), len);
        *out_len = len;
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_profiling"); return 1;
    }
}

// Drop the InferRequest and build a fresh one off the retained CompiledModel. `reset_state` only
// calls VariableState::reset(), which is not enough after a `set_state_blob`: a restarted process
// (fresh request) provably clears the residue, this does the same without the restart or a recompile.
int32_t cascadia_runtime_recreate_request(cascadia_runtime_t* handle) {
    if (!handle || !handle->compiled) {
        set_last_error("null runtime handle"); return 1;
    }
    try {
        // Releasing a request that is not idle can block forever in its destructor.
        // Refuse instead; the engine makes it idle first (`cascadia_runtime_cancel` + `wait_for`).
        const int32_t st = request_state_of(handle->request);
        if (st == CASCADIA_REQ_BUSY || st == CASCADIA_REQ_CANCELLED) {
            set_last_error(st == CASCADIA_REQ_BUSY
                               ? "recreate_request: Infer Request is busy; not releasing it"
                               : "recreate_request: Infer Request was canceled and is not idle; "
                                 "not releasing it");
            return 1;
        }
        // Create first, then release the old request, which is idle here so its destructor does
        // not wait: a failed create keeps the old request, as before (other engines' scrubs
        // rely on that fallback).
        handle->request = std::make_shared<ov::InferRequest>(handle->compiled->create_infer_request());
        handle->state_live = false;
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_recreate_request"); return 1;
    }
}

int32_t cascadia_runtime_request_state(cascadia_runtime_t* handle, int32_t* out_state) {
    if (!handle || !out_state) {
        set_last_error("null arg in runtime_request_state"); return 1;
    }
    *out_state = request_state_of(handle->request);
    return 0;
}

int32_t cascadia_runtime_cancel(cascadia_runtime_t* handle) {
    if (!handle || !handle->request) {
        set_last_error("null runtime handle"); return 1;
    }
    try {
        // Base class: BUSY -> CANCELLED under the request mutex; a running pipeline still ends in
        // IDLE when its last stage completes. It never waits.
        handle->request->cancel();
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in runtime_cancel"); return 1;
    }
}

int32_t cascadia_runtime_wait_for(
    cascadia_runtime_t* handle, uint32_t timeout_ms, int32_t* out_ready) {
    if (!handle || !handle->request || !out_ready) {
        set_last_error("null arg in runtime_wait_for"); return 1;
    }
    try {
        // Bounded by `timeout_ms`. False when nothing completed (or the request never ran).
        *out_ready = handle->request->wait_for(std::chrono::milliseconds(timeout_ms)) ? 1 : 0;
        return 0;
    } catch (...) {
        // `wait_for` rethrows the failed run's exception (or `ov::Cancelled`) through the ready
        // future's get(): the run is over, which is all this asks.
        *out_ready = 1;
        return 0;
    }
}

int32_t cascadia_runtime_abandon_request(cascadia_runtime_t* handle) {
    if (!handle) {
        set_last_error("null runtime handle"); return 1;
    }
    if (!abandon_request(handle->request)) {
        set_last_error("abandon_request: out of memory; the request is left in place");
        return 1;
    }
    return 0;
}

uint64_t cascadia_runtime_leaked_requests(void) {
    return g_leaked_requests.load(std::memory_order_relaxed);
}

// ───── Issue-34: KV state export/import for warm-pull (cascadia_engine::KvCoordination on OV) ─────
//
// A stateful OV LLM keeps its KV cache as `VariableState`s on the InferRequest. We serialize them all
// into ONE self-describing, opaque blob (the consumer restores via set_state, never interprets the
// tensors — fingerprint + layout_version upstream guarantee same model). Blob layout (little-endian):
//   u32 count
//   per state: u32 name_len, name[name_len], u8 dtype_code, u8 rank, u64 dims[rank], u64 nbytes, data[nbytes]

static uint8_t ov_type_to_code(const ov::element::Type& t) {
    if (t == ov::element::f32)  return 0;
    if (t == ov::element::f16)  return 1;
    if (t == ov::element::bf16) return 2;
    if (t == ov::element::i64)  return 3;
    if (t == ov::element::i32)  return 4;
    if (t == ov::element::u8)   return 5;
    if (t == ov::element::i8)   return 6;
    if (t == ov::element::f64)  return 7;
    return 255;
}
static ov::element::Type code_to_ov_type(uint8_t c) {
    switch (c) {
        case 0: return ov::element::f32;
        case 1: return ov::element::f16;
        case 2: return ov::element::bf16;
        case 3: return ov::element::i64;
        case 4: return ov::element::i32;
        case 5: return ov::element::u8;
        case 6: return ov::element::i8;
        case 7: return ov::element::f64;
        default: return ov::element::dynamic;
    }
}

// Parse a KV VariableState name of the form "past_key_values.<layer>.<key|value>" into a canonical
// ordinal (layer*2 + [is_value]). get/set_state_blob use this to align a donor blob to the recipient's
// states by KV IDENTITY rather than by OV's query_state() ORDER or by the raw state NAME — neither of
// which is stable across two independently-compiled instances of the same IR (a cross-chain warm-pull:
// the donor engine on chain A and our engine on chain B are separate compilations). Returns false for
// any name that isn't exactly this shape, and the caller then keeps the plain positional path
// (behavior-identical for same-instance round-trips and for models that don't use this KV naming).
static bool kv_canonical_key(const std::string& name, uint64_t* out_key) {
    // Family A — llama/genai stateful KV: "past_key_values.<layer>.<key|value>". A KV VariableState fuses
    // the past_key_values input + present output tensors, and a separate compilation can surface
    // get_name() as the two aliases JOINED — in EITHER order ("past_key_values.1.valuepresent.1.value"
    // or present-first), so SEARCH for the past.* alias like Family B does rather than anchoring at
    // position 0 (an anchored match parsed non-canonical on a present-first compilation, silently
    // dropping the identity guard into positional mode). The kv token is likewise matched as a PREFIX
    // of the suffix, not the whole remainder (exact-suffix rejected the donor form ⇒ applied 0 of N ⇒
    // cold). key = layer*2 + {key:0, value:1}.
    {
        static const char PFX[] = "past_key_values.";
        const size_t L = sizeof(PFX) - 1;
        size_t at = name.find(PFX);
        if (at != std::string::npos) {
            const size_t lstart = at + L;
            size_t dot = name.find('.', lstart);
            if (dot != std::string::npos && dot != lstart) {
                bool digits = true;
                uint64_t layer = 0;
                for (size_t i = lstart; i < dot; ++i) {
                    char c = name[i];
                    if (c < '0' || c > '9') { digits = false; break; }
                    layer = layer * 10 + static_cast<uint64_t>(c - '0');
                }
                if (digits) {
                    if (name.compare(dot + 1, 5, "value") == 0) { *out_key = layer * 2 + 1; return true; }
                    if (name.compare(dot + 1, 3, "key") == 0)   { *out_key = layer * 2 + 0; return true; }
                }
            }
        }
    }
    // Family B — qwen36 hybrid (full-attention + DeltaNet/SSM) stateful KV. The compiled query_state()
    // name is "cache_params.past.<kind>.<idx>" (kind ∈ {key,value,conv,ssm}; idx = the per-kind layer
    // index), typically FUSED with the "cache_params.present.<kind>.<idx>" output alias joined onto the
    // end (get_name() concatenates the ReadValue input + Assign output tensor names). Parse the past.*
    // identity and ignore any trailing alias. key = idx*4 + {key:0, value:1, conv:2, ssm:3}: four disjoint
    // mod-4 lanes so the kinds never collide and each kind's indices stay ordered. A model uses ONE family,
    // so this never overlaps Family A. Without this, qwen36 states parse non-canonical ⇒ positional restore
    // ⇒ cross-instance slot scramble ⇒ DIVERGE.
    {
        static const char PFX[] = "cache_params.past.";
        const size_t L = sizeof(PFX) - 1;
        // SEARCH (not anchor): get_name() fuses the past + present aliases and a separate compilation may
        // order them either way ("cache_params.past.…cache_params.present.…" or present-first), so locate
        // the past.* alias wherever it sits and parse its (kind, idx).
        size_t at = name.find(PFX);
        if (at != std::string::npos) {
            const size_t kstart = at + L;
            size_t dot = name.find('.', kstart);
            if (dot != std::string::npos && dot != kstart) {
                const std::string kind = name.substr(kstart, dot - kstart);
                uint64_t koff;
                if (kind == "key") koff = 0;
                else if (kind == "value") koff = 1;
                else if (kind == "conv") koff = 2;
                else if (kind == "ssm") koff = 3;
                else return false;
                size_t s = dot + 1, e = s;
                while (e < name.size() && name[e] >= '0' && name[e] <= '9') ++e;
                if (e == s) return false;                            // need a numeric index
                uint64_t idx = 0;
                for (size_t i = s; i < e; ++i) idx = idx * 10 + static_cast<uint64_t>(name[i] - '0');
                *out_key = idx * 4 + koff;                            // other alias ignored
                return true;
            }
        }
    }
    return false;
}

// Two-call: pass buf=nullptr/cap=0 to learn the size in *len_out, then call again with a buffer of
// that size. Returns 0 on success (incl. the size-query); 1 on error, including a non-null buffer
// smaller than the required size. `*len_out` is set whenever the size is known (every 0-return and
// the too-small error), not on the early null-arg or exception paths.
int32_t cascadia_runtime_get_state_blob(cascadia_runtime_t* handle, uint8_t* buf, size_t cap,
                                        size_t* len_out) {
    if (!handle || !handle->request || !len_out) {
        set_last_error("null runtime handle / len_out"); return 1;
    }
    try {
        auto states = handle->request->query_state();
        std::vector<std::pair<std::string, ov::Tensor>> snaps;
        snaps.reserve(states.size());
        size_t total = 4;
        for (auto& s : states) {
            std::string name = s.get_name();
            ov::Tensor t = s.get_state();
            // Fail the CAPTURE, not the peer's later restore: an unmappable element type (e.g.
            // compressed-KV u4/f8 states) used to export dtype code 255, report success, and then
            // fail on every consumer as "applied 0 of N" — a donor-side defect surfacing as a
            // permanent, misattributed cold fallback on the other node.
            if (ov_type_to_code(t.get_element_type()) == 255) {
                std::ostringstream oss;
                oss << "get_state_blob: unsupported element type " << t.get_element_type()
                    << " for state " << name;
                set_last_error(oss.str().c_str());
                return 1;
            }
            // Capture runs post-generation (states materialized), so this read is the
            // authoritative source for the dtype cache set_state_blob's guard consults.
            handle->state_dtypes[name] = t.get_element_type();
            total += 4 + name.size() + 1 + 1 + 8 * t.get_shape().size() + 8 + t.get_byte_size();
            snaps.emplace_back(std::move(name), t);
        }
        *len_out = total;
        if (!buf) return 0; // size query
        if (cap < total) {
            // A non-null under-sized buffer is an error, not a silent size query: the caller's
            // two-call dance would otherwise treat its untouched (zero-filled) buffer as a valid
            // snapshot if the state grew between the size query and the fill call.
            std::ostringstream oss;
            oss << "get_state_blob: buffer of " << cap << " bytes < required " << total;
            set_last_error(oss.str().c_str());
            return 1;
        }
        // Emit states in canonical (layer, key/value) order parsed from the name, so a consumer on a
        // DIFFERENTLY-compiled instance realigns by identity even when its own query_state() order or
        // raw state names differ. Non-canonical names (other models) keep query_state() order.
        {
            std::vector<uint64_t> keys(snaps.size());
            bool canonical = true;
            for (size_t i = 0; i < snaps.size(); ++i)
                if (!kv_canonical_key(snaps[i].first, &keys[i])) { canonical = false; break; }
            if (canonical) {
                std::vector<size_t> ord(snaps.size());
                for (size_t i = 0; i < snaps.size(); ++i) ord[i] = i;
                std::stable_sort(ord.begin(), ord.end(),
                                 [&](size_t a, size_t b) { return keys[a] < keys[b]; });
                std::vector<std::pair<std::string, ov::Tensor>> sorted;
                sorted.reserve(snaps.size());
                for (size_t i : ord) sorted.push_back(std::move(snaps[i]));
                snaps.swap(sorted);
            }
        }
        uint8_t* p = buf;
        auto put32 = [&](uint32_t v) { std::memcpy(p, &v, 4); p += 4; };
        auto put64 = [&](uint64_t v) { std::memcpy(p, &v, 8); p += 8; };
        put32(static_cast<uint32_t>(snaps.size()));
        for (auto& kv : snaps) {
            const std::string& name = kv.first;
            ov::Tensor& t = kv.second;
            put32(static_cast<uint32_t>(name.size()));
            std::memcpy(p, name.data(), name.size()); p += name.size();
            *p++ = ov_type_to_code(t.get_element_type());
            auto shape = t.get_shape();
            *p++ = static_cast<uint8_t>(shape.size());
            for (size_t d : shape) put64(static_cast<uint64_t>(d));
            size_t nb = t.get_byte_size();
            put64(static_cast<uint64_t>(nb));
            std::memcpy(p, t.data(), nb); p += nb;
        }
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown C++ exception in get_state_blob"); return 1; }
}

// Test-only: true when the environment variable `name` is "1". The prime tests use these
// to run the prime on CPU (CASCADIA_SHIM_FORCE_PRIME) and to make it fail
// (CASCADIA_SHIM_FAIL_PRIME). Do not set them in production.
// On Windows, std::getenv reads the CRT copy of the environment from process start.
// That copy does not see Rust `std::env::set_var`, which calls SetEnvironmentVariableW.
// Thus Windows reads the process environment directly with GetEnvironmentVariableA.
static bool test_env_set(const char* name) {
#ifdef _WIN32
    char buf[8];
    DWORD n = GetEnvironmentVariableA(name, buf, sizeof buf);
    return n == 1 && buf[0] == '1';
#else
    const char* v = std::getenv(name);
    return v && std::strcmp(v, "1") == 0;
#endif
}

// True when the compiled model executes on a GPU (`GPU`, `GPU.0`, or under AUTO/HETERO).
static bool runs_on_gpu(const ov::CompiledModel& compiled) {
    if (test_env_set("CASCADIA_SHIM_FORCE_PRIME")) return true;
    try {
        for (const auto& d : compiled.get_property(ov::execution_devices))
            if (d.find("GPU") != std::string::npos) return true;
    } catch (...) {
        // Fail safe: a needless prime is harmless, a skipped one is not.
        std::fprintf(stderr,
                     "[cascadia-shim] set_state_blob: cannot read execution devices; "
                     "priming the empty request\n");
        return true;
    }
    return false;
}

// The GPU plugin (seen on 2026.2 and 2026.4.1) mishandles set_state into a request whose states
// are empty: the restore succeeds and a 1-token step after it runs, but the first step of two or
// more tokens fails with "opset1::Add ... Argument shapes are inconsistent". set_state over live
// state of any length works and gives exactly the logits of an unrestored run. So before a restore
// into an empty GPU request, run one throwaway 1-token inference: every input zero-filled, every
// dynamic dim 1. It leaves one token of junk in each state, which the restore below overwrites (it
// fails unless every state is applied). The caller's input tensors are put back afterwards.
// Returns false when the prime fails, which must fail the restore: without the prime a restore can
// be silently discarded, so it would report success and the next step would serve wrong tokens.
static bool prime_empty_gpu_request(cascadia_runtime_t* handle) {
    if (handle->state_live || handle->request->query_state().empty() ||
        !runs_on_gpu(*handle->compiled))
        return true;
    bool primed = false;
    std::vector<std::pair<ov::Output<const ov::Node>, ov::Tensor>> saved;
    try {
        for (const auto& port : handle->compiled->inputs()) {
            try {
                saved.emplace_back(port, handle->request->get_tensor(port));
            } catch (const std::exception&) {
            }
            ov::Shape shape;
            for (const auto& d : port.get_partial_shape())
                shape.push_back(d.is_static() ? static_cast<size_t>(d.get_length()) : 1);
            ov::Tensor t(port.get_element_type(), shape);
            std::memset(t.data(), 0, t.get_byte_size());
            // One attended token: an all-zero mask would leave the softmax nothing to attend.
            if (port.get_names().count("attention_mask")) {
                if (t.get_element_type() == ov::element::i64) {
                    std::fill_n(t.data<int64_t>(), t.get_size(), int64_t{1});
                } else if (t.get_element_type() == ov::element::i32) {
                    std::fill_n(t.data<int32_t>(), t.get_size(), int32_t{1});
                }
            }
            handle->request->set_tensor(port, t);
        }
        if (test_env_set("CASCADIA_SHIM_FAIL_PRIME"))
            throw std::runtime_error("forced by CASCADIA_SHIM_FAIL_PRIME");
        handle->request->infer();
        handle->state_live = true;
        primed = true;
    } catch (const std::exception& e) {
        // stderr too: some callers keep only the restore's pass or fail, not its last error.
        std::fprintf(stderr,
                     "[cascadia-shim] set_state_blob: GPU prime of an empty request failed (%s); "
                     "failing the restore\n",
                     e.what());
        std::ostringstream oss;
        oss << "set_state_blob: GPU prime of an empty request failed: " << e.what();
        set_last_error(oss.str().c_str());
    }
    for (auto& [port, t] : saved) {
        try {
            handle->request->set_tensor(port, t);
        } catch (const std::exception&) {
        }
    }
    return primed;
}

int32_t cascadia_runtime_set_state_blob(cascadia_runtime_t* handle, const uint8_t* buf, size_t len) {
    if (!handle || !handle->request) { set_last_error("null runtime handle"); return 1; }
    if (!buf || len < 4) { set_last_error("set_state_blob: short buffer"); return 1; }
    try {
        if (!prime_empty_gpu_request(handle)) return 1;
        // Canonical restore keyed by KV IDENTITY (layer, key/value) parsed from each VariableState
        // name. get_state_blob emits states in this same canonical order, so blob slot i maps to the
        // model state that shares its identity — independent of OV's per-INSTANCE query_state() ORDER
        // and of instance-specific state NAMES. A cross-chain warm-pull restores a slice captured on a
        // separately-compiled donor engine: neither its state order (plain positional ⇒ states land in
        // the WRONG slots ⇒ garbage) nor its raw names (name-keyed ⇒ "applied 0 of N" ⇒ always cold)
        // are guaranteed equal to ours. Sorting BOTH ends by the identity parsed from the name (and
        // asserting the identities agree per slot) is the only cross-instance-stable alignment — it is
        // what OvMoe achieves by restoring per layer ordinal. Non-canonical names fall back to
        // positional, which is only accepted when each blob name equals the destination state's name
        // verbatim (a same-instance round-trip; other models unaffected). Byte-size + count + identity
        // guards degrade any genuine mismatch to an all-or-nothing cold reprefill.
        auto states = handle->request->query_state();
        std::vector<size_t> order(states.size());
        for (size_t i = 0; i < states.size(); ++i) order[i] = i;
        std::vector<uint64_t> mkeys(states.size());
        bool canonical = true;
        for (size_t i = 0; i < states.size(); ++i)
            if (!kv_canonical_key(states[i].get_name(), &mkeys[i])) { canonical = false; break; }
        if (canonical) {
            std::stable_sort(order.begin(), order.end(),
                             [&](size_t a, size_t b) { return mkeys[a] < mkeys[b]; });
        }
        const uint8_t* p = buf;
        const uint8_t* end = buf + len;
        auto need = [&](size_t n) { if (static_cast<size_t>(end - p) < n) throw std::runtime_error("set_state_blob: truncated"); };
        auto get32 = [&]() { need(4); uint32_t v; std::memcpy(&v, p, 4); p += 4; return v; };
        auto get64 = [&]() { need(8); uint64_t v; std::memcpy(&v, p, 8); p += 8; return v; };
        uint32_t count = get32();
        if (count != states.size()) {
            std::ostringstream oss;
            oss << "set_state_blob: blob has " << count << " states, model has " << states.size();
            set_last_error(oss.str().c_str());
            return 1;
        }
        uint32_t applied = 0;
        uint32_t dtype_unverified = 0; // states applied without a destination-dtype check
        std::string dbg_b0, dbg_blast; // diagnostic: first/last blob state names
        for (uint32_t i = 0; i < count; ++i) {
            uint32_t nl = get32(); need(nl);
            std::string bname(reinterpret_cast<const char*>(p), nl); p += nl;
            if (i == 0) dbg_b0 = bname;
            if (i + 1 == count) dbg_blast = bname;
            need(1); uint8_t dcode = *p++;
            need(1); uint8_t rank = *p++;
            ov::Shape shape; shape.reserve(rank);
            for (uint8_t r = 0; r < rank; ++r) shape.push_back(static_cast<size_t>(get64()));
            uint64_t nb = get64(); need(nb);
            const size_t dst = order[i];
            // In canonical mode the donor's slot identity must equal the destination's — a divergent
            // set (wrong rank/model, or a donor that couldn't emit canonically) leaves applied<count ⇒
            // the all-or-nothing cold fallback below, never a silent mis-map. In positional mode the
            // blob name must equal the destination state's name verbatim: positional order is only
            // sound for a same-instance round-trip (where names are identical). Without this, a
            // canonically-SORTED donor blob restored on a recipient whose names fail to parse would
            // apply positionally — every KV entry shares a byte size, so the scramble passed the size
            // guard and returned rc=0.
            bool identity_ok;
            if (canonical) {
                uint64_t bkey;
                identity_ok = kv_canonical_key(bname, &bkey) && bkey == mkeys[dst];
            } else {
                identity_ok = (bname == states[dst].get_name());
            }
            // Validate the declared dtype + dims against nb BEFORE constructing the tensor:
            // ov::Tensor allocates from the declared shape, so a corrupt/hostile blob declaring
            // dims like [1,1,1,2^50] would drive a multi-TB allocation attempt ahead of the old
            // post-construction byte-size guard (the wire-level frame bound cannot see inside an
            // opaque blob). Overflow-checked product; any disagreement skips the entry, and
            // applied<count fails the whole restore below.
            const ov::element::Type etype = code_to_ov_type(dcode);
            bool size_ok = etype != ov::element::dynamic;
            if (size_ok) {
                const uint64_t esz = etype.size(); // bytes/element; every supported code is byte-aligned
                uint64_t elems = 1;
                for (size_t d : shape) {
                    if (d != 0 && elems > UINT64_MAX / d) { size_ok = false; break; }
                    elems *= static_cast<uint64_t>(d);
                }
                size_ok = size_ok && esz != 0 && elems <= UINT64_MAX / esz && elems * esz == nb;
            }
            bool apply_ok = identity_ok && size_ok;
            if (apply_ok) {
                // Donor↔destination dtype guard: f16 vs bf16 share a byte size, so a size-only
                // guard lets the payload be read with the wrong exponent/mantissa split —
                // KV_CACHE_PRECISION is a per-node knob, so two nodes serving the same model can
                // legitimately differ. The destination's RUNTIME dtype is only observable via
                // get_state(), but on a FRESH request the attention KV states of a dynamic-in-T
                // model (qwen36) have an unmaterialized dynamic dim and get_state() throws
                // "Cannot get length of dynamic dimension" — which is precisely the cross-chain
                // recipient's situation, and threw every such restore to cold. (set_state itself
                // materializes the dim, which is why the pre-guard code never hit this.) So:
                // compare against the dtype cached from a prior MATERIALIZED read (capture, or an
                // earlier successful probe), probing-and-caching here when get_state() works; a
                // state that is dynamic and has never materialized is unverifiable this call —
                // apply it on the size + identity guards and say so below.
                const std::string dname = states[dst].get_name();
                auto cached = handle->state_dtypes.find(dname);
                if (cached == handle->state_dtypes.end()) {
                    try {
                        const ov::element::Type live =
                            states[dst].get_state().get_element_type();
                        cached = handle->state_dtypes.emplace(dname, live).first;
                    } catch (const std::exception&) {
                        // dynamic + unmaterialized — fall through to the unverified path
                    }
                }
                if (cached != handle->state_dtypes.end()) {
                    apply_ok = cached->second == etype;
                } else {
                    ++dtype_unverified;
                }
            }
            if (apply_ok) {
                ov::Tensor t(etype, shape);
                std::memcpy(t.data(), p, nb);
                states[dst].set_state(t);
                ++applied;
            }
            p += nb;
        }
        if (dtype_unverified > 0) {
            // The shim has no logging facility (set_last_error is error-only), and this is a
            // successful-but-weaker apply the operator should be able to see: these states were
            // restored on the size + identity guards alone, because their destination dtype
            // could not be read without materializing a dynamic state.
            std::fprintf(stderr,
                         "[cascadia-shim] set_state_blob: destination dtype unverifiable for %u "
                         "of %u states (dynamic, never materialized); applied on size+identity\n",
                         dtype_unverified, count);
        }
        // A skipped state (byte-size mismatch) leaves that variable at its CURRENT value while its
        // siblings carry the donor's — a silent half-restore the caller then treats as a good warm
        // resume. Fail instead so the engine falls back to a cold reprefill.
        // A partial apply is scrubbed by the caller (recreate_request clears the flag again).
        if (applied > 0) handle->state_live = true;
        if (applied != count) {
            std::ostringstream oss;
            oss << "set_state_blob: applied " << applied << " of " << count << " states"
                << " (canonical=" << (canonical ? 1 : 0)
                << " model0=" << (states.empty() ? "" : states[order[0]].get_name())
                << " modelN=" << (states.empty() ? "" : states[order[states.size() - 1]].get_name())
                << " blob0=" << dbg_b0 << " blobN=" << dbg_blast << ")";
            set_last_error(oss.str().c_str());
            return 1;
        }
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown C++ exception in set_state_blob"); return 1; }
}

size_t cascadia_runtime_input_count(cascadia_runtime_t* handle) {
    return handle ? handle->input_names.size() : 0;
}
size_t cascadia_runtime_output_count(cascadia_runtime_t* handle) {
    return handle ? handle->output_names.size() : 0;
}

int32_t cascadia_runtime_input_name(
    cascadia_runtime_t* handle, size_t idx,
    char* out_buf, size_t out_cap, size_t* out_len) {
    if (!handle || idx >= handle->input_names.size()) {
        set_last_error("input idx out of range"); return 1;
    }
    return copy_name_to_buf(handle->input_names[idx], out_buf, out_cap, out_len);
}

int32_t cascadia_runtime_output_name(
    cascadia_runtime_t* handle, size_t idx,
    char* out_buf, size_t out_cap, size_t* out_len) {
    if (!handle || idx >= handle->output_names.size()) {
        set_last_error("output idx out of range"); return 1;
    }
    return copy_name_to_buf(handle->output_names[idx], out_buf, out_cap, out_len);
}

int32_t cascadia_runtime_input_name_all(
    cascadia_runtime_t* handle, size_t idx,
    char* out_buf, size_t out_cap, size_t* out_len) {
    if (!handle || idx >= handle->input_aliases.size()) {
        set_last_error("input idx out of range"); return 1;
    }
    return copy_name_to_buf(handle->input_aliases[idx], out_buf, out_cap, out_len);
}

int32_t cascadia_runtime_output_name_all(
    cascadia_runtime_t* handle, size_t idx,
    char* out_buf, size_t out_cap, size_t* out_len) {
    if (!handle || idx >= handle->output_aliases.size()) {
        set_last_error("output idx out of range"); return 1;
    }
    return copy_name_to_buf(handle->output_aliases[idx], out_buf, out_cap, out_len);
}

int32_t cascadia_runtime_set_input(
    cascadia_runtime_t* handle, const char* tensor_name,
    uint32_t dtype, const size_t* shape, size_t rank,
    const void* data, size_t data_size) {
    if (!handle || !handle->request || !tensor_name) {
        set_last_error("null arg in set_input"); return 1;
    }
    if (rank > MAX_TENSOR_RANK) {
        set_last_error("set_input: rank exceeds MAX_TENSOR_RANK=16"); return 1;
    }
    if (rank > 0 && !shape) {
        set_last_error("set_input: null shape with rank>0"); return 1;
    }
    if (data_size > 0 && !data) {
        set_last_error("set_input: null data with data_size>0"); return 1;
    }
    if (data_size > MAX_TENSOR_BYTES) {
        set_last_error("set_input: data_size exceeds MAX_TENSOR_BYTES=320MiB");
        return 1;
    }
    // Bound the shape product so we don't construct a tensor that
    // would attempt a multi-terabyte allocation.
    size_t total_elems = 1;
    for (size_t i = 0; i < rank; ++i) {
        if (shape[i] == 0) { total_elems = 0; break; }
        if (total_elems > SIZE_MAX / shape[i]) {
            set_last_error("set_input: shape product overflows size_t");
            return 1;
        }
        total_elems *= shape[i];
    }
    try {
        ov::Shape ov_shape(shape, shape + rank);
        ov::element::Type elem = dtype_from_code(dtype);
        // Allocate a Tensor and copy the bytes in. Using void-cast allocate
        // is the safe path (no aliasing of caller buffer beyond the call).
        ov::Tensor tensor(elem, ov_shape);
        if (data_size != tensor.get_byte_size()) {
            set_last_error("data_size does not match tensor.get_byte_size()");
            return 1;
        }
        std::memcpy(tensor.data(), data, data_size);
        handle->request->set_tensor(std::string(tensor_name), tensor);
        return 0;
    } catch (const std::exception& e) {
        set_last_error(e); return 1;
    } catch (...) {
        set_last_error("unknown C++ exception in set_input"); return 1;
    }
}

int32_t cascadia_runtime_infer(cascadia_runtime_t* handle) {
    if (!handle || !handle->request) { set_last_error("null runtime"); return 1; }
    try {
        handle->request->infer();
        handle->state_live = true;
        return 0;
    }
    catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) {
        set_last_error("unknown C++ exception in infer"); return 1;
    }
}

int32_t cascadia_runtime_output_rank(
    cascadia_runtime_t* handle, size_t output_idx, size_t* out_rank) {
    if (!handle || !handle->request || !out_rank) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_output_tensor(output_idx);
        *out_rank = t.get_shape().size();
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in output_rank"); return 1; }
}

int32_t cascadia_runtime_output_shape(
    cascadia_runtime_t* handle, size_t output_idx,
    size_t* out_shape, size_t shape_cap) {
    if (!handle || !handle->request || (shape_cap > 0 && !out_shape)) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_output_tensor(output_idx);
        auto shp = t.get_shape();
        if (shape_cap < shp.size()) {
            set_last_error("shape_cap too small"); return 1;
        }
        for (size_t i = 0; i < shp.size(); ++i) out_shape[i] = shp[i];
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in output_shape"); return 1; }
}

int32_t cascadia_runtime_output_dtype(
    cascadia_runtime_t* handle, size_t output_idx, uint32_t* out_dtype) {
    if (!handle || !handle->request || !out_dtype) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_output_tensor(output_idx);
        *out_dtype = code_from_dtype(t.get_element_type());
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in output_dtype"); return 1; }
}

// Input introspection — mirrors the output_* getters but over
// get_input_tensor. The pre-allocated input tensor carries the compiled
// model's shape, so these report concrete dims for a static (NPU-export)
// model; on a dynamic model a dim may be reported as 0.
int32_t cascadia_runtime_input_rank(
    cascadia_runtime_t* handle, size_t input_idx, size_t* out_rank) {
    if (!handle || !handle->request || !out_rank) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_input_tensor(input_idx);
        *out_rank = t.get_shape().size();
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in input_rank"); return 1; }
}

int32_t cascadia_runtime_input_shape(
    cascadia_runtime_t* handle, size_t input_idx,
    size_t* out_shape, size_t shape_cap) {
    if (!handle || !handle->request || (shape_cap > 0 && !out_shape)) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_input_tensor(input_idx);
        auto shp = t.get_shape();
        if (shape_cap < shp.size()) {
            set_last_error("shape_cap too small"); return 1;
        }
        for (size_t i = 0; i < shp.size(); ++i) out_shape[i] = shp[i];
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in input_shape"); return 1; }
}

int32_t cascadia_runtime_input_dtype(
    cascadia_runtime_t* handle, size_t input_idx, uint32_t* out_dtype) {
    if (!handle || !handle->request || !out_dtype) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_input_tensor(input_idx);
        *out_dtype = code_from_dtype(t.get_element_type());
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in input_dtype"); return 1; }
}

int32_t cascadia_runtime_output_byte_size(
    cascadia_runtime_t* handle, size_t output_idx, size_t* out_byte_size) {
    if (!handle || !handle->request || !out_byte_size) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_output_tensor(output_idx);
        *out_byte_size = t.get_byte_size();
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in output_byte_size"); return 1; }
}

int32_t cascadia_runtime_output_copy(
    cascadia_runtime_t* handle, size_t output_idx,
    void* out_buf, size_t out_buf_size) {
    if (!handle || !handle->request || !out_buf) {
        set_last_error("null arg"); return 1;
    }
    try {
        auto t = handle->request->get_output_tensor(output_idx);
        if (out_buf_size != t.get_byte_size()) {
            set_last_error("out_buf_size != tensor.get_byte_size()"); return 1;
        }
        std::memcpy(out_buf, t.data(), out_buf_size);
        return 0;
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in output_copy"); return 1; }
}

// ===================== Core enumeration =====================

int32_t cascadia_core_list_devices(
    char* out_buf, size_t out_cap, size_t* out_len) {
    try {
        ov::Core core;
        std::string joined;
        for (const auto& d : core.get_available_devices()) {
            if (!joined.empty()) joined.push_back('\n');
            joined += d;
        }
        return copy_name_to_buf(joined, out_buf, out_cap, out_len);
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in list_devices"); return 1; }
}

int32_t cascadia_core_get_property(
    const char* device, const char* property,
    char* out_buf, size_t out_cap, size_t* out_len) {
    if (!device || !property) { set_last_error("null arg in get_property"); return 1; }
    try {
        ov::Core core;
        // OV returns ov::Any; serialise via the stream operator into a
        // std::string. Works for all built-in property value types
        // (string, int, enum, vector<*>, ov::PropertyName).
        ov::Any v = core.get_property(std::string(device), std::string(property));
        std::ostringstream oss;
        v.print(oss);
        return copy_name_to_buf(oss.str(), out_buf, out_cap, out_len);
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in get_property"); return 1; }
}

#define CASCADIA_STR2(x) #x
#define CASCADIA_STR(x) CASCADIA_STR2(x)

int32_t cascadia_ov_version(char* out_buf, size_t out_cap, size_t* out_len) {
    try {
        std::string joined;
        joined += CASCADIA_STR(OPENVINO_GENAI_VERSION_MAJOR) "."
                  CASCADIA_STR(OPENVINO_GENAI_VERSION_MINOR) "."
                  CASCADIA_STR(OPENVINO_GENAI_VERSION_PATCH);
        joined.push_back('\n');
        joined += CASCADIA_STR(OPENVINO_VERSION_MAJOR) "."
                  CASCADIA_STR(OPENVINO_VERSION_MINOR) "."
                  CASCADIA_STR(OPENVINO_VERSION_PATCH);
        joined.push_back('\n');
        // buildNumber looks like "2026.4.1.0-20466-7bb2e7f0e2b-releases/2026/4";
        // keep it whole — the hash is what Intel asks for in bug reports.
        const ov::Version genai = ov::genai::get_version();
        joined += genai.buildNumber ? genai.buildNumber : "unknown";
        joined.push_back('\n');
        const ov::Version core = ov::get_openvino_version();
        joined += core.buildNumber ? core.buildNumber : "unknown";
        return copy_name_to_buf(joined, out_buf, out_cap, out_len);
    } catch (const std::exception& e) { set_last_error(e); return 1; }
    catch (...) { set_last_error("unknown exception in ov_version"); return 1; }
}

}  // extern "C"
