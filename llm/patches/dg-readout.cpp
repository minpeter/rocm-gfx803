// dg-readout: one-step canvas logit readout for DiffusionGemma (block diffusion) over JSON lines.
//
// Each stdin line is a JSON request; each stdout line is the JSON reply. llama/ggml logs go to stderr.
//   {"op":"meta"}                                   -> canvas_length, eos, bos, n_vocab, n_ctx, n_ubatch
//   {"op":"tokenize","text":"...","special":false}  -> {"ids":[...]}
//   {"op":"detokenize","ids":[...]}                 -> {"text":"..."}
//   {"op":"template","messages":[{"role":"user","content":"..."}]} -> {"prompt":"...","ids":[...]}
//   {"op":"forward","prompt":[ids],"canvas":[ids],"queries":[[pos,[tok,...]],...]}
//       -> {"logits":[[...],...],"argmax":[...],"n_input":N,"ms":t}
//   forward runs ONE unified non-causal pass over [prompt | canvas] (prompt causal over itself, canvas
//   bidirectional; same mask as the entropy-bound step 0 with self-conditioning gated off) and returns the
//   raw canvas logits at the queried positions restricted to the queried token ids.

#include "arg.h"
#include "chat.h"
#include "common.h"
#include "llama.h"
#include "log.h"

#include <nlohmann/json.hpp>

#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

using json = nlohmann::ordered_json;

static void stderr_log(ggml_log_level, const char * text, void *) {
    fputs(text, stderr);
    fflush(stderr);
}

static void reply(const json & j) {
    const std::string s = j.dump();
    fwrite(s.data(), 1, s.size(), stdout);
    fputc('\n', stdout);
    fflush(stdout);
}

int main(int argc, char ** argv) {
    common_params params;
    params.n_ctx    = 12288;
    params.n_batch  = 12288;
    params.n_ubatch = 12288;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_DIFFUSION)) {
        return 1;
    }
    llama_log_set(stderr_log, nullptr);
    common_log_pause(common_log_main());

    llama_backend_init();

    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers       = params.n_gpu_layers;
    model_params.devices            = params.devices.data();
    model_params.load_mode          = params.load_mode;
    model_params.check_tensors      = params.check_tensors;
    if (params.tensor_buft_overrides.empty()) {
        model_params.tensor_buft_overrides = nullptr;
    } else {
        GGML_ASSERT(params.tensor_buft_overrides.back().pattern == nullptr);
        model_params.tensor_buft_overrides = params.tensor_buft_overrides.data();
    }

    llama_model * model = llama_model_load_from_file(params.model.path.c_str(), model_params);
    if (!model) {
        fprintf(stderr, "error: failed to load model '%s'\n", params.model.path.c_str());
        return 1;
    }
    char canvas_str[32];
    int32_t canvas_length = 0;
    if (llama_model_meta_val_str(model, "diffusion.canvas_length", canvas_str, sizeof(canvas_str)) >= 0) {
        canvas_length = (int32_t) strtol(canvas_str, nullptr, 10);
    }
    if (canvas_length <= 0) {
        fprintf(stderr, "error: model has no diffusion.canvas_length (not a DiffusionGemma canvas model)\n");
        return 1;
    }

    llama_context_params ctx_params = llama_context_default_params();
    ctx_params.n_ctx                = params.n_ctx;
    ctx_params.n_batch              = params.n_batch;
    ctx_params.n_ubatch             = params.n_ubatch;
    ctx_params.flash_attn_type      = params.flash_attn_type;
    ctx_params.no_perf              = params.no_perf;
    ctx_params.type_k               = params.cache_type_k;
    ctx_params.type_v               = params.cache_type_v;
    llama_context * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        fprintf(stderr, "error: failed to create context\n");
        return 1;
    }
    llama_set_n_threads(ctx, params.cpuparams.n_threads, params.cpuparams_batch.n_threads);
    llama_set_causal_attn(ctx, false);
    // step-0 state of the entropy-bound sampler: unified phase, self-conditioning gated off (zero-SC)
    llama_diffusion_set_phase(model, /*UNIFIED*/ 0, 0, 0);
    llama_diffusion_set_device_sc(model, false);
    llama_diffusion_set_sc(model, nullptr, 0.0f, 1.0f, false);

    const llama_vocab * vocab   = llama_model_get_vocab(model);
    const int32_t       n_vocab = llama_vocab_n_tokens(vocab);
    const int32_t       n_ub    = (int32_t) llama_n_ubatch(ctx);
    auto                tmpls   = common_chat_templates_init(model, "");

    llama_batch batch = llama_batch_init(n_ub, 0, 1);

    fprintf(stderr, "dg-readout ready: canvas_length=%d n_vocab=%d n_ctx=%d n_ubatch=%d\n",
            canvas_length, n_vocab, (int) llama_n_ctx(ctx), n_ub);
    reply({{"ready", true}, {"canvas_length", canvas_length}, {"n_vocab", n_vocab}});

    std::string line;
    while (std::getline(std::cin, line)) {
        if (line.empty()) {
            continue;
        }
        json req;
        try {
            req = json::parse(line);
        } catch (const std::exception & e) {
            reply({{"error", std::string("bad json: ") + e.what()}});
            continue;
        }
        const std::string op = req.value("op", "");
        try {
            if (op == "meta") {
                reply({{"canvas_length", canvas_length},
                       {"eos", llama_vocab_eos(vocab)},
                       {"bos", llama_vocab_bos(vocab)},
                       {"n_vocab", n_vocab},
                       {"n_ctx", (int) llama_n_ctx(ctx)},
                       {"n_ubatch", n_ub}});
            } else if (op == "tokenize") {
                const bool special = req.value("special", false);
                auto ids = common_tokenize(vocab, req.at("text").get<std::string>(), /*add_special*/ special, /*parse_special*/ special);
                reply({{"ids", ids}});
            } else if (op == "detokenize") {
                auto ids = req.at("ids").get<std::vector<llama_token>>();
                reply({{"text", common_detokenize(vocab, ids, /*special*/ false)}});
            } else if (op == "template") {
                common_chat_templates_inputs inputs;
                for (const auto & m : req.at("messages")) {
                    common_chat_msg msg;
                    msg.role    = m.at("role").get<std::string>();
                    msg.content = m.at("content").get<std::string>();
                    inputs.messages.push_back(msg);
                }
                inputs.add_generation_prompt = req.value("add_generation_prompt", true);
                const std::string prompt = common_chat_templates_apply(tmpls.get(), inputs).prompt.str();
                auto ids = common_tokenize(vocab, prompt, /*add_special*/ true, /*parse_special*/ true);
                reply({{"prompt", prompt}, {"ids", ids}});
            } else if (op == "forward") {
                auto prompt = req.at("prompt").get<std::vector<llama_token>>();
                auto canvas = req.at("canvas").get<std::vector<llama_token>>();
                const int32_t n_input = (int32_t) prompt.size();
                const int32_t C       = (int32_t) canvas.size();
                if (C != canvas_length) {
                    reply({{"error", "canvas must have exactly canvas_length tokens"}});
                    continue;
                }
                // mode: "unified" (one [prompt|canvas] pass; needs n_input + C <= n_ubatch), "pkv" (chunked causal
                // PREFILL of the prompt into the prompt-KV store, then a canvas-only DECODE; needs n_input < n_ctx),
                // or "auto" (unified when it fits, else pkv)
                std::string mode = req.value("mode", "auto");
                if (mode == "auto") {
                    mode = (n_input + C <= n_ub) ? "unified" : "pkv";
                }
                if (mode == "unified" && n_input + C > n_ub) {
                    reply({{"error", "too many tokens: prompt " + std::to_string(n_input) + " + canvas " +
                                         std::to_string(C) + " exceeds the n_ubatch=" + std::to_string(n_ub) +
                                         " context window"}});
                    continue;
                }
                if (mode == "pkv" && (C > n_ub || n_input + C > (int32_t) llama_n_ctx(ctx))) {
                    reply({{"error", "too many tokens: prompt " + std::to_string(n_input) + " + canvas " +
                                         std::to_string(C) + " exceeds the n_ctx=" + std::to_string(llama_n_ctx(ctx)) +
                                         " context window"}});
                    continue;
                }
                for (auto t : prompt) {
                    if (t < 0 || t >= n_vocab) { throw std::runtime_error("prompt token out of range"); }
                }
                for (auto t : canvas) {
                    if (t < 0 || t >= n_vocab) { throw std::runtime_error("canvas token out of range"); }
                }
                const int64_t t0 = ggml_time_us();
                llama_diffusion_set_sc(model, nullptr, 0.0f, 1.0f, false);
                int32_t logit_off = n_input;
                bool    ok        = true;
                if (mode == "pkv") {
                    // chunked causal PREFILL (mirrors diffusion_generate_entropy_bound's kv_cache path)
                    for (int32_t s = 0; s < n_input && ok; s += n_ub) {
                        const int32_t u = std::min(n_ub, n_input - s);
                        llama_diffusion_set_phase(model, /*PKV_PREFILL*/ 1, n_input, /*off*/ s);
                        batch.n_tokens = u;
                        for (int32_t i = 0; i < u; i++) {
                            batch.token[i]     = prompt[s + i];
                            batch.pos[i]       = s + i;
                            batch.n_seq_id[i]  = 1;
                            batch.seq_id[i][0] = 0;
                            batch.logits[i]    = (i == u - 1) ? 1 : 0;
                        }
                        if (llama_decode(ctx, batch) != 0) {
                            ok = false;
                        }
                    }
                    if (ok) {
                        llama_diffusion_set_phase(model, /*PKV_DECODE*/ 2, n_input, 0);
                        batch.n_tokens = C;
                        for (int32_t i = 0; i < C; i++) {
                            batch.token[i]     = canvas[i];
                            batch.pos[i]       = n_input + i;
                            batch.n_seq_id[i]  = 1;
                            batch.seq_id[i][0] = 0;
                            batch.logits[i]    = 1;
                        }
                        ok = llama_decode(ctx, batch) == 0;
                    }
                    logit_off = 0;
                    llama_diffusion_set_phase(model, /*UNIFIED*/ 0, 0, 0);
                } else {
                    batch.n_tokens = n_input + C;
                    for (int32_t i = 0; i < n_input + C; i++) {
                        batch.token[i]     = i < n_input ? prompt[i] : canvas[i - n_input];
                        batch.pos[i]       = i;
                        batch.n_seq_id[i]  = 1;
                        batch.seq_id[i][0] = 0;
                        batch.logits[i]    = i >= n_input ? 1 : 0;
                    }
                    llama_diffusion_set_phase(model, 0, 0, 0);
                    ok = llama_decode(ctx, batch) == 0;
                }
                if (!ok) {
                    reply({{"error", "llama_decode failed (" + mode + ")"}});
                    continue;
                }
                json logits_out = json::array();
                json argmax_out = json::array();
                for (const auto & q : req.at("queries")) {
                    const int32_t pos = q.at(0).get<int32_t>();
                    if (pos < 0 || pos >= C) { throw std::runtime_error("query position out of canvas"); }
                    const float * row = llama_get_logits_ith(ctx, logit_off + pos);
                    if (!row) { throw std::runtime_error("no logits for canvas row"); }
                    json vals = json::array();
                    for (const auto & t : q.at(1)) {
                        const int32_t tok = t.get<int32_t>();
                        if (tok < 0 || tok >= n_vocab) { throw std::runtime_error("query token out of range"); }
                        vals.push_back(row[tok]);
                    }
                    logits_out.push_back(vals);
                    int32_t am = 0;
                    for (int32_t v = 1; v < n_vocab; v++) {
                        if (row[v] > row[am]) { am = v; }
                    }
                    argmax_out.push_back(am);
                }
                reply({{"logits", logits_out},
                       {"argmax", argmax_out},
                       {"n_input", n_input},
                       {"mode", mode},
                       {"ms", (ggml_time_us() - t0) / 1000.0}});
            } else if (op == "quit") {
                break;
            } else {
                reply({{"error", "unknown op '" + op + "'"}});
            }
        } catch (const std::exception & e) {
            reply({{"error", e.what()}});
        }
    }

    llama_batch_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
