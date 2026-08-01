#include "llama.h"
#include "llama-ext.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;
std::once_flag g_backend_init_once;

void quiet_log(ggml_log_level, const char *, void *) {
}

int fail(const std::string & message) {
    g_last_error = message;
    return -1;
}

void ensure_backend(bool quiet) {
    if (quiet) {
        llama_log_set(quiet_log, nullptr);
    }
    std::call_once(g_backend_init_once, []() {
        llama_backend_init();
    });
}

struct project01_llama_teacher {
    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t hidden_size = 0;
    int32_t vocab_size = 0;
    int32_t n_layers = 0;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
    std::vector<uint8_t> enabled_layer_inp;

    ~project01_llama_teacher() {
        if (ctx != nullptr) {
            llama_free(ctx);
            ctx = nullptr;
        }
        if (model != nullptr) {
            llama_model_free(model);
            model = nullptr;
        }
    }
};

void validate_teacher(project01_llama_teacher * teacher) {
    if (teacher == nullptr || teacher->model == nullptr || teacher->ctx == nullptr) {
        throw std::runtime_error("teacher handle is not initialized");
    }
}

void configure_capture_layers(
        project01_llama_teacher * teacher,
        const int32_t * hidden_layers,
        int32_t n_hidden_layers) {
    std::vector<uint8_t> want((size_t) teacher->n_layers + 1, 0);
    bool want_final = false;

    for (int32_t i = 0; i < n_hidden_layers; ++i) {
        const int32_t layer = hidden_layers[i];
        if (layer <= 0 || layer > teacher->n_layers) {
            throw std::runtime_error("hidden layer number is out of range");
        }
        if (layer == teacher->n_layers) {
            want_final = true;
        } else {
            want[(size_t) layer] = 1;
        }
    }

    if (teacher->enabled_layer_inp.size() != want.size()) {
        teacher->enabled_layer_inp.assign(want.size(), 0);
    }
    for (int32_t lid = 1; lid < teacher->n_layers; ++lid) {
        const size_t idx = (size_t) lid;
        if (teacher->enabled_layer_inp[idx] != want[idx]) {
            llama_set_embeddings_layer_inp(teacher->ctx, (uint32_t) lid, want[idx] != 0);
            teacher->enabled_layer_inp[idx] = want[idx];
        }
    }

    llama_set_embeddings_nextn(teacher->ctx, want_final, true);
}

llama_batch make_prefill_batch(const int32_t * tokens, int32_t n_tokens, int32_t vocab_size) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t token = tokens[i];
        if (token < 0 || token >= vocab_size) {
            llama_batch_free(batch);
            throw std::runtime_error("input token id is out of range");
        }
        batch.token[i] = token;
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = 1;
    }
    return batch;
}

llama_batch make_decode_batch(int32_t token, int32_t position, int32_t vocab_size) {
    if (token < 0 || token >= vocab_size) {
        throw std::runtime_error("decode token id is out of range");
    }
    llama_batch batch = llama_batch_init(1, 0, 1);
    batch.n_tokens = 1;
    batch.token[0] = token;
    batch.pos[0] = position;
    batch.n_seq_id[0] = 1;
    batch.seq_id[0][0] = 0;
    batch.logits[0] = 1;
    return batch;
}

void disable_capture_layers(project01_llama_teacher * teacher) {
    if (teacher->enabled_layer_inp.empty()) {
        teacher->enabled_layer_inp.assign((size_t) teacher->n_layers + 1, 0);
    }
    for (int32_t lid = 1; lid < teacher->n_layers; ++lid) {
        const size_t idx = (size_t) lid;
        if (teacher->enabled_layer_inp[idx] != 0) {
            llama_set_embeddings_layer_inp(teacher->ctx, (uint32_t) lid, false);
            teacher->enabled_layer_inp[idx] = 0;
        }
    }
    llama_set_embeddings_nextn(teacher->ctx, false, true);
}

int32_t greedy_argmax(const float * logits, int32_t vocab_size) {
    int32_t best_id = 0;
    float best_value = -std::numeric_limits<float>::infinity();
    for (int32_t token_id = 0; token_id < vocab_size; ++token_id) {
        const float value = logits[token_id];
        if (value > best_value || (value == best_value && token_id < best_id)) {
            best_value = value;
            best_id = token_id;
        }
    }
    return best_id;
}

void top_k_logits(
        const float * logits,
        int32_t vocab_size,
        int32_t top_k,
        int32_t * top_token_ids_out,
        float * top_logits_out) {
    std::vector<int32_t> ids((size_t) top_k, -1);
    std::vector<float> values((size_t) top_k, -std::numeric_limits<float>::infinity());

    for (int32_t token_id = 0; token_id < vocab_size; ++token_id) {
        const float value = logits[token_id];
        for (int32_t slot = 0; slot < top_k; ++slot) {
            if (value > values[(size_t) slot]
                    || (value == values[(size_t) slot] && token_id < ids[(size_t) slot])) {
                for (int32_t move = top_k - 1; move > slot; --move) {
                    ids[(size_t) move] = ids[(size_t) move - 1];
                    values[(size_t) move] = values[(size_t) move - 1];
                }
                ids[(size_t) slot] = token_id;
                values[(size_t) slot] = value;
                break;
            }
        }
    }

    for (int32_t slot = 0; slot < top_k; ++slot) {
        top_token_ids_out[slot] = ids[(size_t) slot];
        top_logits_out[slot] = values[(size_t) slot];
    }
}

double elapsed_ms(
        const std::chrono::steady_clock::time_point start,
        const std::chrono::steady_clock::time_point end) {
    return std::chrono::duration<double, std::milli>(end - start).count();
}

void copy_hidden_outputs(
        project01_llama_teacher * teacher,
        const int32_t * hidden_layers,
        int32_t n_hidden_layers,
        int32_t n_tokens,
        float * hidden_out) {
    const int64_t row_stride = (int64_t) n_tokens * teacher->hidden_size;
    for (int32_t i = 0; i < n_hidden_layers; ++i) {
        const int32_t layer = hidden_layers[i];
        const float * src = nullptr;
        if (layer == teacher->n_layers) {
            src = llama_get_embeddings_nextn(teacher->ctx);
        } else {
            src = llama_get_embeddings_layer_inp(teacher->ctx, (uint32_t) layer);
        }
        if (src == nullptr) {
            throw std::runtime_error("llama.cpp returned null hidden-state buffer");
        }
        std::memcpy(
            hidden_out + (int64_t) i * row_stride,
            src,
            (size_t) row_stride * sizeof(float));
    }
}

void gather_logits(
        project01_llama_teacher * teacher,
        const int32_t * logit_token_ids,
        int32_t n_logit_token_ids,
        int32_t n_tokens,
        float * logits_out) {
    for (int32_t j = 0; j < n_logit_token_ids; ++j) {
        const int32_t token_id = logit_token_ids[j];
        if (token_id < 0 || token_id >= teacher->vocab_size) {
            throw std::runtime_error("logit token id is out of range");
        }
    }

    for (int32_t row = 0; row < n_tokens; ++row) {
        const float * logits = llama_get_logits_ith(teacher->ctx, row);
        if (logits == nullptr) {
            throw std::runtime_error("llama.cpp returned null logits row");
        }
        float * dst = logits_out + (int64_t) row * n_logit_token_ids;
        for (int32_t j = 0; j < n_logit_token_ids; ++j) {
            dst[j] = logits[logit_token_ids[j]];
        }
    }
}

} // namespace

extern "C" {

struct project01_llama_teacher_options {
    const char * model_path;
    int32_t n_ctx;
    int32_t n_batch;
    int32_t n_ubatch;
    int32_t n_threads;
    int32_t n_threads_batch;
    int32_t n_gpu_layers;
    bool use_mmap;
    bool quiet;
};

struct project01_llama_teacher_info {
    int32_t hidden_size;
    int32_t vocab_size;
    int32_t n_layers;
};

struct project01_llama_teacher_gate_metrics {
    double prompt_ms;
    double decode_ms;
    double prompt_tokens_per_second;
    double decode_tokens_per_second;
    int32_t prompt_tokens;
    int32_t decode_tokens;
};

void project01_llama_teacher_default_options(project01_llama_teacher_options * options) {
    if (options == nullptr) {
        return;
    }
    options->model_path = nullptr;
    options->n_ctx = 2048;
    options->n_batch = 2048;
    options->n_ubatch = 2048;
    options->n_threads = 16;
    options->n_threads_batch = 16;
    options->n_gpu_layers = 0;
    options->use_mmap = true;
    options->quiet = true;
}

const char * project01_llama_teacher_last_error() {
    return g_last_error.c_str();
}

int32_t project01_llama_teacher_create(
        const project01_llama_teacher_options * options,
        project01_llama_teacher ** out_teacher,
        project01_llama_teacher_info * out_info) {
    try {
        g_last_error.clear();
        if (options == nullptr || out_teacher == nullptr) {
            return fail("options and out_teacher must be non-null");
        }
        if (options->model_path == nullptr || options->model_path[0] == '\0') {
            return fail("model_path must be set");
        }

        ensure_backend(options->quiet);

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = options->n_gpu_layers;
        model_params.use_mmap = options->use_mmap;

        project01_llama_teacher * teacher = new project01_llama_teacher();
        teacher->model = llama_model_load_from_file(options->model_path, model_params);
        if (teacher->model == nullptr) {
            delete teacher;
            return fail("failed to load llama.cpp model");
        }

        teacher->vocab = llama_model_get_vocab(teacher->model);
        teacher->hidden_size = llama_model_n_embd_out(teacher->model);
        teacher->vocab_size = llama_vocab_n_tokens(teacher->vocab);
        teacher->n_layers = llama_model_n_layer(teacher->model);

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = (uint32_t) options->n_ctx;
        ctx_params.n_batch = (uint32_t) options->n_batch;
        ctx_params.n_ubatch = (uint32_t) options->n_ubatch;
        ctx_params.n_outputs_max = (uint32_t) options->n_batch;
        ctx_params.n_threads = options->n_threads;
        ctx_params.n_threads_batch = options->n_threads_batch;
        ctx_params.no_perf = true;
        ctx_params.embeddings = false;

        teacher->ctx = llama_init_from_model(teacher->model, ctx_params);
        if (teacher->ctx == nullptr) {
            delete teacher;
            return fail("failed to create llama.cpp context");
        }

        teacher->n_ctx = (int32_t) llama_n_ctx(teacher->ctx);
        teacher->n_batch = (int32_t) llama_n_batch(teacher->ctx);
        teacher->enabled_layer_inp.assign((size_t) teacher->n_layers + 1, 0);

        if (out_info != nullptr) {
            out_info->hidden_size = teacher->hidden_size;
            out_info->vocab_size = teacher->vocab_size;
            out_info->n_layers = teacher->n_layers;
        }
        *out_teacher = teacher;
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown exception while creating llama.cpp teacher");
    }
}

void project01_llama_teacher_free(project01_llama_teacher * teacher) {
    delete teacher;
}

int32_t project01_llama_teacher_distillation_prefill(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        const int32_t * hidden_layers,
        int32_t n_hidden_layers,
        const int32_t * logit_token_ids,
        int32_t n_logit_token_ids,
        float * hidden_out,
        float * logits_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0) {
            return fail("tokens must be non-null and non-empty");
        }
        if (n_tokens > teacher->n_ctx || n_tokens > teacher->n_batch) {
            return fail("token count exceeds llama.cpp context or batch capacity");
        }
        if (hidden_layers == nullptr || n_hidden_layers <= 0 || hidden_out == nullptr) {
            return fail("hidden layer request and output buffer must be non-empty");
        }
        if (logit_token_ids == nullptr || n_logit_token_ids <= 0 || logits_out == nullptr) {
            return fail("logit token request and output buffer must be non-empty");
        }

        configure_capture_layers(teacher, hidden_layers, n_hidden_layers);
        llama_memory_clear(llama_get_memory(teacher->ctx), true);

        llama_batch batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        const int32_t rc = llama_decode(teacher->ctx, batch);
        llama_batch_free(batch);
        if (rc != 0) {
            return fail("llama_decode failed with code " + std::to_string(rc));
        }

        copy_hidden_outputs(teacher, hidden_layers, n_hidden_layers, n_tokens, hidden_out);
        gather_logits(teacher, logit_token_ids, n_logit_token_ids, n_tokens, logits_out);
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown exception during llama.cpp prefill");
    }
}

int32_t project01_llama_teacher_generation_gate(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t n_generate,
        int32_t top_k,
        int32_t * top_token_ids_out,
        float * top_logits_out,
        int32_t * generated_token_ids_out,
        project01_llama_teacher_gate_metrics * metrics_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0) {
            return fail("tokens must be non-null and non-empty");
        }
        if (n_generate <= 0) {
            return fail("n_generate must be positive");
        }
        if (top_k <= 0 || top_k > teacher->vocab_size) {
            return fail("top_k must be positive and no larger than vocab size");
        }
        if (top_token_ids_out == nullptr || top_logits_out == nullptr
                || generated_token_ids_out == nullptr || metrics_out == nullptr) {
            return fail("gate output buffers must be non-null");
        }
        if (n_tokens > teacher->n_ctx || n_tokens > teacher->n_batch) {
            return fail("token count exceeds llama.cpp context or batch capacity");
        }
        if ((int64_t) n_tokens + n_generate > teacher->n_ctx) {
            return fail("prompt plus generated token count exceeds llama.cpp context capacity");
        }

        disable_capture_layers(teacher);
        llama_memory_clear(llama_get_memory(teacher->ctx), true);

        llama_batch prompt_batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        const auto prompt_start = std::chrono::steady_clock::now();
        const int32_t prompt_rc = llama_decode(teacher->ctx, prompt_batch);
        llama_synchronize(teacher->ctx);
        const auto prompt_end = std::chrono::steady_clock::now();
        llama_batch_free(prompt_batch);
        if (prompt_rc != 0) {
            return fail("prompt llama_decode failed with code " + std::to_string(prompt_rc));
        }

        const float * logits = llama_get_logits_ith(teacher->ctx, n_tokens - 1);
        if (logits == nullptr) {
            return fail("llama.cpp returned null final prompt logits row");
        }
        top_k_logits(logits, teacher->vocab_size, top_k, top_token_ids_out, top_logits_out);

        double decode_ms_total = 0.0;
        for (int32_t step = 0; step < n_generate; ++step) {
            const int32_t token_id = greedy_argmax(logits, teacher->vocab_size);
            generated_token_ids_out[step] = token_id;

            llama_batch decode_batch = make_decode_batch(
                token_id,
                n_tokens + step,
                teacher->vocab_size);
            const auto decode_start = std::chrono::steady_clock::now();
            const int32_t decode_rc = llama_decode(teacher->ctx, decode_batch);
            llama_synchronize(teacher->ctx);
            const auto decode_end = std::chrono::steady_clock::now();
            llama_batch_free(decode_batch);
            if (decode_rc != 0) {
                return fail("decode llama_decode failed with code " + std::to_string(decode_rc));
            }
            decode_ms_total += elapsed_ms(decode_start, decode_end);

            logits = llama_get_logits_ith(teacher->ctx, 0);
            if (logits == nullptr) {
                return fail("llama.cpp returned null decode logits row");
            }
        }

        const double prompt_ms = elapsed_ms(prompt_start, prompt_end);
        metrics_out->prompt_ms = prompt_ms;
        metrics_out->decode_ms = decode_ms_total;
        metrics_out->prompt_tokens_per_second =
            prompt_ms > 0.0 ? (1000.0 * (double) n_tokens / prompt_ms) : 0.0;
        metrics_out->decode_tokens_per_second =
            decode_ms_total > 0.0 ? (1000.0 * (double) n_generate / decode_ms_total) : 0.0;
        metrics_out->prompt_tokens = n_tokens;
        metrics_out->decode_tokens = n_generate;
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown exception during llama.cpp generation gate");
    }
}

} // extern "C"
