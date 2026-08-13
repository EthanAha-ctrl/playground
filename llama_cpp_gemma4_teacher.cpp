#include "llama.h"
#include "llama-ext.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

thread_local std::string g_last_error;
std::once_flag g_backend_init_once;
constexpr int32_t router_input_capture_id_base = 1000;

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
    struct hidden_target {
        int32_t layer_number = 0;
        void * cuda_output = nullptr;
        int32_t copied_tokens = 0;
    };

    struct hidden_capture_state {
        bool active = false;
        int32_t expected_tokens = 0;
        std::vector<hidden_target> targets;
        std::string error;
    } hidden_capture;

    struct hidden_injection_state {
        bool active = false;
        const void * cuda_input = nullptr;
        int32_t expected_tokens = 0;
        int32_t copied_tokens = 0;
        std::string error;
    } hidden_injection;

    llama_model * model = nullptr;
    llama_context * ctx = nullptr;
    const llama_vocab * vocab = nullptr;
    int32_t hidden_size = 0;
    int32_t vocab_size = 0;
    int32_t n_layers = 0;
    int32_t n_ctx = 0;
    int32_t n_batch = 0;
    int32_t n_ubatch = 0;
    int32_t n_seq_max = 0;
    bool hidden_stream_active = false;
    int32_t hidden_next_position = 0;
    bool hidden_batch_stream_active = false;
    std::vector<int32_t> hidden_batch_next_positions;
    bool hybrid_stream_active = false;
    int32_t hybrid_next_position = 0;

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

int32_t hidden_layer_number_for_tensor(
        const project01_llama_teacher * teacher,
        const char * name) {
    if (name == nullptr) {
        return 0;
    }
    if (std::strcmp(name, "inp_scaled") == 0) {
        return 1;
    }
    if (std::strcmp(name, "h_nextn") == 0) {
        return teacher->n_layers + 1;
    }
    constexpr const char * output_prefix = "l_out-";
    constexpr size_t output_prefix_length = 6;
    constexpr const char * router_prefix = "attn_out-";
    constexpr size_t router_prefix_length = 9;
    const bool is_output = std::strncmp(name, output_prefix, output_prefix_length) == 0;
    const bool is_router_input = std::strncmp(name, router_prefix, router_prefix_length) == 0;
    if (!is_output && !is_router_input) {
        return 0;
    }
    const size_t prefix_length = is_output ? output_prefix_length : router_prefix_length;
    char * end = nullptr;
    const long zero_based_layer = std::strtol(name + prefix_length, &end, 10);
    if (end == name + prefix_length || *end != '\0') {
        return 0;
    }
    const long layer_number = zero_based_layer + 1;
    if (layer_number < 1 || layer_number > teacher->n_layers) {
        return 0;
    }
    return is_router_input
        ? router_input_capture_id_base + (int32_t) layer_number
        : (int32_t) layer_number;
}

bool hidden_capture_fail(project01_llama_teacher * teacher, const std::string & message) {
    teacher->hidden_capture.error = message;
    return false;
}

bool hidden_injection_fail(project01_llama_teacher * teacher, const std::string & message) {
    teacher->hidden_injection.error = message;
    return false;
}

bool hidden_eval_callback(ggml_tensor * tensor, bool ask, void * user_data) {
    auto * teacher = static_cast<project01_llama_teacher *>(user_data);
    if (teacher == nullptr) {
        return false;
    }

    const int32_t layer_number = hidden_layer_number_for_tensor(teacher, tensor->name);
    const bool inject = teacher->hidden_injection.active && layer_number == 28;
    auto target_it = std::find_if(
        teacher->hidden_capture.targets.begin(),
        teacher->hidden_capture.targets.end(),
        [layer_number](const project01_llama_teacher::hidden_target & target) {
            return target.layer_number == layer_number;
        });
    const bool capture = teacher->hidden_capture.active
        && target_it != teacher->hidden_capture.targets.end();
    if (!inject && !capture) {
        return false;
    }
    if (ask) {
        return true;
    }
    if (inject) {
        auto & injection = teacher->hidden_injection;
        if (!injection.error.empty()) {
            return false;
        }
        if (tensor->type != GGML_TYPE_F32) {
            return hidden_injection_fail(
                teacher,
                "teacher layer 28 injection tensor must be F32, got "
                    + std::string(ggml_type_name(tensor->type)));
        }
        if (!ggml_is_contiguous(tensor)) {
            return hidden_injection_fail(teacher, "teacher layer 28 injection tensor is not contiguous");
        }
        if (tensor->ne[0] != teacher->hidden_size || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
            return hidden_injection_fail(teacher, "teacher layer 28 injection tensor has unexpected shape");
        }
        if (tensor->buffer == nullptr || tensor->data == nullptr) {
            return hidden_injection_fail(teacher, "teacher layer 28 injection tensor has no backend buffer");
        }
        const int64_t rows = tensor->ne[1];
        if (rows <= 0 || injection.copied_tokens + rows > injection.expected_tokens) {
            return hidden_injection_fail(teacher, "teacher layer 28 injection rows exceed supplied input");
        }
        const size_t row_bytes = (size_t) teacher->hidden_size * sizeof(float);
        const char * source = static_cast<const char *>(injection.cuda_input)
            + (size_t) injection.copied_tokens * row_bytes;
        cudaPointerAttributes source_attributes{};
        cudaPointerAttributes destination_attributes{};
        cudaError_t cuda_status = cudaPointerGetAttributes(&source_attributes, source);
        if (cuda_status != cudaSuccess || source_attributes.type != cudaMemoryTypeDevice) {
            return hidden_injection_fail(
                teacher,
                "student layer 14 injection source is not CUDA device memory: "
                    + std::string(cudaGetErrorString(cuda_status)));
        }
        cuda_status = cudaPointerGetAttributes(&destination_attributes, tensor->data);
        if (cuda_status != cudaSuccess || destination_attributes.type != cudaMemoryTypeDevice) {
            return hidden_injection_fail(
                teacher,
                "teacher layer 28 injection destination is not CUDA device memory: "
                    + std::string(cudaGetErrorString(cuda_status)));
        }
        if (source_attributes.device != destination_attributes.device) {
            return hidden_injection_fail(
                teacher,
                "student layer 14 and teacher layer 28 injection use different CUDA devices");
        }
        cuda_status = cudaMemcpy(
            tensor->data,
            source,
            (size_t) rows * row_bytes,
            cudaMemcpyDeviceToDevice);
        if (cuda_status != cudaSuccess) {
            return hidden_injection_fail(
                teacher,
                "student-to-teacher layer 28 CUDA copy failed: "
                    + std::string(cudaGetErrorString(cuda_status)));
        }
        injection.copied_tokens += (int32_t) rows;
        return true;
    }
    if (!teacher->hidden_capture.error.empty()) {
        return false;
    }
    if (tensor->type != GGML_TYPE_F32) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor for layer " + std::to_string(layer_number)
                + " must be F32, got " + ggml_type_name(tensor->type));
    }
    if (!ggml_is_contiguous(tensor)) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor for layer " + std::to_string(layer_number)
                + " is not contiguous");
    }
    if (tensor->ne[0] != teacher->hidden_size || tensor->ne[2] != 1 || tensor->ne[3] != 1) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor for layer " + std::to_string(layer_number)
                + " has unexpected shape");
    }
    if (tensor->buffer == nullptr || tensor->data == nullptr) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor for layer " + std::to_string(layer_number)
                + " has no backend buffer");
    }
    const ggml_backend_buffer_type_t buffer_type = ggml_backend_buffer_get_type(tensor->buffer);
    const ggml_backend_dev_t device = ggml_backend_buft_get_device(buffer_type);
    if (device == nullptr || ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_GPU) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor for layer " + std::to_string(layer_number)
                + " is not on a discrete GPU backend");
    }

    const int64_t rows = tensor->ne[1];
    if (rows <= 0 || target_it->copied_tokens + rows > teacher->hidden_capture.expected_tokens) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden tensor rows exceed the CUDA output capacity for layer "
                + std::to_string(layer_number));
    }
    const size_t row_bytes = (size_t) teacher->hidden_size * sizeof(float);
    char * destination = static_cast<char *>(target_it->cuda_output)
        + (size_t) target_it->copied_tokens * row_bytes;

    cudaPointerAttributes source_attributes{};
    cudaPointerAttributes destination_attributes{};
    cudaError_t cuda_status = cudaPointerGetAttributes(&source_attributes, tensor->data);
    if (cuda_status != cudaSuccess || source_attributes.type != cudaMemoryTypeDevice) {
        return hidden_capture_fail(
            teacher,
            "llama.cpp hidden source is not CUDA device memory for layer "
                + std::to_string(layer_number) + ": " + cudaGetErrorString(cuda_status));
    }
    cuda_status = cudaPointerGetAttributes(&destination_attributes, destination);
    if (cuda_status != cudaSuccess || destination_attributes.type != cudaMemoryTypeDevice) {
        return hidden_capture_fail(
            teacher,
            "PyTorch hidden destination is not CUDA device memory for layer "
                + std::to_string(layer_number) + ": " + cudaGetErrorString(cuda_status));
    }
    if (source_attributes.device != destination_attributes.device) {
        return hidden_capture_fail(
            teacher,
            "teacher hidden source and PyTorch destination use different CUDA devices for layer "
                + std::to_string(layer_number));
    }
    cuda_status = cudaMemcpy(
        destination,
        tensor->data,
        (size_t) rows * row_bytes,
        cudaMemcpyDeviceToDevice);
    if (cuda_status != cudaSuccess) {
        return hidden_capture_fail(
            teacher,
            "CUDA device-to-device hidden copy failed for layer "
                + std::to_string(layer_number) + ": " + cudaGetErrorString(cuda_status));
    }
    target_it->copied_tokens += (int32_t) rows;
    return true;
}

void validate_teacher(project01_llama_teacher * teacher) {
    if (teacher == nullptr || teacher->model == nullptr || teacher->ctx == nullptr) {
        throw std::runtime_error("teacher handle is not initialized");
    }
}

llama_batch make_prefill_batch(
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t vocab_size,
        int32_t position_start = 0) {
    llama_batch batch = llama_batch_init(n_tokens, 0, 1);
    batch.n_tokens = n_tokens;
    for (int32_t i = 0; i < n_tokens; ++i) {
        const int32_t token = tokens[i];
        if (token < 0 || token >= vocab_size) {
            llama_batch_free(batch);
            throw std::runtime_error("input token id is out of range");
        }
        batch.token[i] = token;
        batch.pos[i] = position_start + i;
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

int32_t execute_hidden_batch(
        project01_llama_teacher * teacher,
        llama_batch batch,
        bool clear_kv,
        const int32_t * layer_numbers,
        void * const * cuda_outputs,
        int32_t n_layer_numbers) {
    struct batch_scope {
        llama_batch & batch;
        ~batch_scope() {
            llama_batch_free(batch);
        }
    } batch_guard{batch};

    auto & capture = teacher->hidden_capture;
    teacher->hybrid_stream_active = false;
    if (capture.active) {
        return fail("a teacher hidden capture is already active");
    }
    capture.expected_tokens = batch.n_tokens;
    capture.targets.clear();
    capture.error.clear();
    capture.targets.reserve((size_t) n_layer_numbers);
    for (int32_t index = 0; index < n_layer_numbers; ++index) {
        const int32_t layer_number = layer_numbers[index];
        const bool public_capture = layer_number >= 1 && layer_number <= teacher->n_layers + 1;
        const bool router_capture =
            layer_number >= router_input_capture_id_base + 1
            && layer_number <= router_input_capture_id_base + teacher->n_layers;
        if (!public_capture && !router_capture) {
            return fail(
                "hidden capture ID is outside the public-layer and router-input ranges: "
                    + std::to_string(layer_number));
        }
        if (cuda_outputs[index] == nullptr) {
            return fail("CUDA output pointer is null for layer " + std::to_string(layer_number));
        }
        const bool duplicate = std::any_of(
            capture.targets.begin(),
            capture.targets.end(),
            [layer_number](const project01_llama_teacher::hidden_target & target) {
                return target.layer_number == layer_number;
            });
        if (duplicate) {
            return fail("duplicate hidden layer number: " + std::to_string(layer_number));
        }
        capture.targets.push_back({layer_number, cuda_outputs[index], 0});
    }

    struct capture_scope {
        project01_llama_teacher::hidden_capture_state & state;
        ~capture_scope() {
            state.active = false;
        }
    } capture_guard{capture};

    if (clear_kv) {
        llama_memory_clear(llama_get_memory(teacher->ctx), true);
    }
    capture.active = true;
    const int32_t decode_rc = llama_decode(teacher->ctx, batch);
    llama_synchronize(teacher->ctx);
    if (!capture.error.empty()) {
        return fail(capture.error);
    }
    if (decode_rc != 0) {
        return fail("hidden prefill llama_decode failed with code " + std::to_string(decode_rc));
    }
    for (const auto & target : capture.targets) {
        if (target.copied_tokens != batch.n_tokens) {
            return fail(
                "teacher hidden capture for layer " + std::to_string(target.layer_number)
                    + " copied " + std::to_string(target.copied_tokens)
                    + " of " + std::to_string(batch.n_tokens) + " tokens");
        }
    }
    return 0;
}

int32_t execute_hybrid_batch(
        project01_llama_teacher * teacher,
        llama_batch batch,
        bool clear_kv,
        const void * cuda_layer28_input) {
    struct batch_scope {
        llama_batch & batch;
        ~batch_scope() {
            llama_batch_free(batch);
        }
    } batch_guard{batch};

    if (teacher->hidden_capture.active || teacher->hidden_injection.active) {
        return fail("a teacher hidden callback operation is already active");
    }
    if (cuda_layer28_input == nullptr) {
        return fail("student layer 14 CUDA injection pointer is null");
    }
    auto & injection = teacher->hidden_injection;
    injection.active = true;
    injection.cuda_input = cuda_layer28_input;
    injection.expected_tokens = batch.n_tokens;
    injection.copied_tokens = 0;
    injection.error.clear();
    struct injection_scope {
        project01_llama_teacher::hidden_injection_state & state;
        ~injection_scope() {
            state.active = false;
            state.cuda_input = nullptr;
        }
    } injection_guard{injection};

    if (clear_kv) {
        llama_memory_clear(llama_get_memory(teacher->ctx), true);
    }
    const int32_t decode_rc = llama_decode(teacher->ctx, batch);
    llama_synchronize(teacher->ctx);
    if (!injection.error.empty()) {
        return fail(injection.error);
    }
    if (decode_rc != 0) {
        return fail("hybrid llama_decode failed with code " + std::to_string(decode_rc));
    }
    if (injection.copied_tokens != injection.expected_tokens) {
        return fail(
            "hybrid layer 28 injection copied " + std::to_string(injection.copied_tokens)
                + " of " + std::to_string(injection.expected_tokens) + " tokens");
    }
    return 0;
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

} // namespace

extern "C" {

struct project01_llama_teacher_options {
    const char * model_path;
    int32_t n_ctx;
    int32_t n_batch;
    int32_t n_ubatch;
    int32_t n_seq_max;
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
    options->n_seq_max = 1;
    options->n_threads = 16;
    options->n_threads_batch = 16;
    options->n_gpu_layers = -1;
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
        if (options->n_gpu_layers != -1) {
            return fail("Project01 teacher requires n_gpu_layers=-1");
        }
        if (options->n_seq_max <= 0 || options->n_seq_max > options->n_batch) {
            return fail("n_seq_max must be positive and no greater than n_batch");
        }

        ensure_backend(options->quiet);
        if (!llama_supports_gpu_offload()) {
            return fail("llama.cpp runtime does not support GPU offload");
        }

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = options->n_gpu_layers;
        model_params.use_mmap = options->use_mmap;

        project01_llama_teacher * teacher = new project01_llama_teacher();
        teacher->model = llama_model_load_from_file(options->model_path, model_params);
        if (teacher->model == nullptr) {
            delete teacher;
            return fail("failed to load llama.cpp model");
        }
        if (llama_model_n_devices(teacher->model) <= 0) {
            delete teacher;
            return fail("llama.cpp found no GPU device for the teacher model");
        }

        teacher->vocab = llama_model_get_vocab(teacher->model);
        teacher->hidden_size = llama_model_n_embd_out(teacher->model);
        teacher->vocab_size = llama_vocab_n_tokens(teacher->vocab);
        teacher->n_layers = llama_model_n_layer(teacher->model);

        llama_context_params ctx_params = llama_context_default_params();
        ctx_params.n_ctx = (uint32_t) options->n_ctx;
        ctx_params.n_batch = (uint32_t) options->n_batch;
        ctx_params.n_ubatch = (uint32_t) options->n_ubatch;
        ctx_params.n_seq_max = (uint32_t) options->n_seq_max;
        ctx_params.n_outputs_max = (uint32_t) options->n_batch;
        ctx_params.n_threads = options->n_threads;
        ctx_params.n_threads_batch = options->n_threads_batch;
        ctx_params.no_perf = true;
        ctx_params.embeddings = false;
        ctx_params.cb_eval = hidden_eval_callback;
        ctx_params.cb_eval_user_data = teacher;

        teacher->ctx = llama_init_from_model(teacher->model, ctx_params);
        if (teacher->ctx == nullptr) {
            delete teacher;
            return fail("failed to create llama.cpp context");
        }

        teacher->n_ctx = (int32_t) llama_n_ctx(teacher->ctx);
        teacher->n_batch = (int32_t) llama_n_batch(teacher->ctx);
        teacher->n_ubatch = (int32_t) llama_n_ubatch(teacher->ctx);
        teacher->n_seq_max = (int32_t) llama_n_seq_max(teacher->ctx);
        teacher->hidden_batch_next_positions.assign((size_t) teacher->n_seq_max, -1);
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

int32_t project01_llama_teacher_hidden_cuda_chunk(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t position_start,
        bool clear_kv,
        const int32_t * layer_numbers,
        void * const * cuda_outputs,
        int32_t n_layer_numbers) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0) {
            return fail("tokens must be non-null and non-empty");
        }
        if (layer_numbers == nullptr || cuda_outputs == nullptr || n_layer_numbers <= 0) {
            return fail("hidden layer numbers and CUDA outputs must be non-null and non-empty");
        }
        if (position_start < 0) {
            return fail("hidden chunk position_start must be nonnegative");
        }
        if (n_tokens > teacher->n_batch || (int64_t) position_start + n_tokens > teacher->n_ctx) {
            return fail("hidden chunk exceeds llama.cpp context or batch capacity");
        }
        if (clear_kv != (position_start == 0)) {
            return fail("clear_kv must be true exactly for the position-zero hidden chunk");
        }
        if (!clear_kv && (!teacher->hidden_stream_active
                || position_start != teacher->hidden_next_position)) {
            return fail(
                "hidden chunk position is not contiguous with the retained KV context: expected "
                    + std::to_string(teacher->hidden_next_position)
                    + ", got " + std::to_string(position_start));
        }

        llama_batch batch = make_prefill_batch(
            tokens,
            n_tokens,
            teacher->vocab_size,
            position_start);
        for (int32_t index = 0; index < n_tokens; ++index) {
            batch.logits[index] = index == n_tokens - 1 ? 1 : 0;
        }
        const int32_t rc = execute_hidden_batch(
            teacher,
            batch,
            clear_kv,
            layer_numbers,
            cuda_outputs,
            n_layer_numbers);
        if (rc != 0) {
            teacher->hidden_stream_active = false;
            teacher->hidden_batch_stream_active = false;
            return rc;
        }
        teacher->hidden_stream_active = true;
        teacher->hidden_next_position = position_start + n_tokens;
        teacher->hidden_batch_stream_active = false;
        return 0;
    } catch (const std::exception & ex) {
        if (teacher != nullptr) {
            teacher->hidden_capture.active = false;
            teacher->hidden_stream_active = false;
        }
        return fail(ex.what());
    } catch (...) {
        if (teacher != nullptr) {
            teacher->hidden_capture.active = false;
            teacher->hidden_stream_active = false;
        }
        return fail("unknown exception during chunked CUDA teacher hidden capture");
    }
}

int32_t project01_llama_teacher_hidden_cuda(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        const int32_t * layer_numbers,
        void * const * cuda_outputs,
        int32_t n_layer_numbers) {
    return project01_llama_teacher_hidden_cuda_chunk(
        teacher,
        tokens,
        n_tokens,
        0,
        true,
        layer_numbers,
        cuda_outputs,
        n_layer_numbers);
}

int32_t project01_llama_teacher_hidden_cuda_batch_chunk(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        const int32_t * positions,
        const int32_t * sequence_ids,
        int32_t n_tokens,
        bool clear_kv,
        const int32_t * layer_numbers,
        void * const * cuda_outputs,
        int32_t n_layer_numbers) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || positions == nullptr || sequence_ids == nullptr || n_tokens <= 0) {
            return fail("packed tokens, positions, and sequence_ids must be non-null and non-empty");
        }
        if (layer_numbers == nullptr || cuda_outputs == nullptr || n_layer_numbers <= 0) {
            return fail("hidden layer numbers and CUDA outputs must be non-null and non-empty");
        }
        if (n_tokens > teacher->n_ubatch || n_tokens > teacher->n_batch) {
            return fail("packed hidden chunk exceeds llama.cpp ubatch or batch capacity");
        }
        if (!clear_kv && !teacher->hidden_batch_stream_active) {
            return fail("packed hidden continuation has no active retained KV context");
        }

        std::vector<int32_t> next_positions = clear_kv
            ? std::vector<int32_t>((size_t) teacher->n_seq_max, -1)
            : teacher->hidden_batch_next_positions;
        llama_batch batch = llama_batch_init(n_tokens, 0, teacher->n_seq_max);
        batch.n_tokens = n_tokens;
        for (int32_t index = 0; index < n_tokens; ++index) {
            const int32_t token = tokens[index];
            const int32_t position = positions[index];
            const int32_t sequence_id = sequence_ids[index];
            if (token < 0 || token >= teacher->vocab_size) {
                llama_batch_free(batch);
                return fail("packed input token id is out of range");
            }
            if (sequence_id < 0 || sequence_id >= teacher->n_seq_max) {
                llama_batch_free(batch);
                return fail("packed sequence id is out of range");
            }
            const int32_t expected_position = next_positions[(size_t) sequence_id] < 0
                ? 0
                : next_positions[(size_t) sequence_id];
            if (position != expected_position || position >= teacher->n_ctx) {
                llama_batch_free(batch);
                return fail(
                    "packed sequence position is discontinuous: seq="
                        + std::to_string(sequence_id) + ", expected="
                        + std::to_string(expected_position) + ", got="
                        + std::to_string(position));
            }
            next_positions[(size_t) sequence_id] = position + 1;
            batch.token[index] = token;
            batch.pos[index] = position;
            batch.n_seq_id[index] = 1;
            batch.seq_id[index][0] = sequence_id;
            batch.logits[index] = index == n_tokens - 1 ? 1 : 0;
        }

        const int32_t rc = execute_hidden_batch(
            teacher,
            batch,
            clear_kv,
            layer_numbers,
            cuda_outputs,
            n_layer_numbers);
        if (rc != 0) {
            teacher->hidden_stream_active = false;
            teacher->hidden_batch_stream_active = false;
            return rc;
        }
        teacher->hidden_batch_next_positions = std::move(next_positions);
        teacher->hidden_batch_stream_active = true;
        teacher->hidden_stream_active = false;
        return 0;
    } catch (const std::exception & ex) {
        if (teacher != nullptr) {
            teacher->hidden_capture.active = false;
            teacher->hidden_stream_active = false;
            teacher->hidden_batch_stream_active = false;
        }
        return fail(ex.what());
    } catch (...) {
        if (teacher != nullptr) {
            teacher->hidden_capture.active = false;
            teacher->hidden_stream_active = false;
            teacher->hidden_batch_stream_active = false;
        }
        return fail("unknown exception during packed CUDA teacher hidden capture");
    }
}

int32_t project01_llama_teacher_hybrid_prefill_argmax(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        const void * cuda_layer28_input,
        int32_t * next_token_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0) {
            return fail("hybrid prefill tokens must be non-null and non-empty");
        }
        if (cuda_layer28_input == nullptr || next_token_out == nullptr) {
            return fail("hybrid prefill injection and output pointers must be non-null");
        }
        if (n_tokens > teacher->n_ctx || n_tokens > teacher->n_batch) {
            return fail("hybrid prefill token count exceeds llama.cpp context or batch capacity");
        }
        teacher->hidden_stream_active = false;
        teacher->hidden_batch_stream_active = false;
        teacher->hybrid_stream_active = false;
        llama_batch batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        for (int32_t index = 0; index < n_tokens; ++index) {
            batch.logits[index] = index == n_tokens - 1 ? 1 : 0;
        }
        const int32_t rc = execute_hybrid_batch(
            teacher,
            batch,
            true,
            cuda_layer28_input);
        if (rc != 0) {
            teacher->hybrid_stream_active = false;
            return rc;
        }
        const float * logits = llama_get_logits_ith(teacher->ctx, n_tokens - 1);
        if (logits == nullptr) {
            return fail("hybrid prefill returned null final logits");
        }
        *next_token_out = greedy_argmax(logits, teacher->vocab_size);
        teacher->hybrid_stream_active = true;
        teacher->hybrid_next_position = n_tokens;
        return 0;
    } catch (const std::exception & ex) {
        if (teacher != nullptr) {
            teacher->hidden_injection.active = false;
            teacher->hybrid_stream_active = false;
        }
        return fail(ex.what());
    } catch (...) {
        if (teacher != nullptr) {
            teacher->hidden_injection.active = false;
            teacher->hybrid_stream_active = false;
        }
        return fail("unknown exception during hybrid prefill");
    }
}

int32_t project01_llama_teacher_hybrid_decode_argmax(
        project01_llama_teacher * teacher,
        int32_t token,
        int32_t position,
        const void * cuda_layer28_input,
        int32_t * next_token_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (token < 0 || token >= teacher->vocab_size) {
            return fail("hybrid decode token id is out of range");
        }
        if (cuda_layer28_input == nullptr || next_token_out == nullptr) {
            return fail("hybrid decode injection and output pointers must be non-null");
        }
        if (!teacher->hybrid_stream_active) {
            return fail("hybrid decode has no active prefill KV stream");
        }
        if (position != teacher->hybrid_next_position || position >= teacher->n_ctx) {
            return fail(
                "hybrid decode position is discontinuous: expected "
                    + std::to_string(teacher->hybrid_next_position)
                    + ", got " + std::to_string(position));
        }
        llama_batch batch = make_decode_batch(token, position, teacher->vocab_size);
        const int32_t rc = execute_hybrid_batch(
            teacher,
            batch,
            false,
            cuda_layer28_input);
        if (rc != 0) {
            teacher->hybrid_stream_active = false;
            return rc;
        }
        const float * logits = llama_get_logits_ith(teacher->ctx, 0);
        if (logits == nullptr) {
            return fail("hybrid decode returned null logits");
        }
        *next_token_out = greedy_argmax(logits, teacher->vocab_size);
        teacher->hybrid_next_position = position + 1;
        return 0;
    } catch (const std::exception & ex) {
        if (teacher != nullptr) {
            teacher->hidden_injection.active = false;
            teacher->hybrid_stream_active = false;
        }
        return fail(ex.what());
    } catch (...) {
        if (teacher != nullptr) {
            teacher->hidden_injection.active = false;
            teacher->hybrid_stream_active = false;
        }
        return fail("unknown exception during hybrid decode");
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

        teacher->hidden_stream_active = false;
        teacher->hybrid_stream_active = false;
        llama_memory_clear(llama_get_memory(teacher->ctx), true);

        llama_batch prompt_batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        for (int32_t index = 0; index < n_tokens; ++index) {
            prompt_batch.logits[index] = index == n_tokens - 1 ? 1 : 0;
        }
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

int32_t project01_llama_teacher_prefill_argmax_all(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t * token_ids_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0 || token_ids_out == nullptr) {
            return fail("tokens and all-position argmax output must be non-null and non-empty");
        }
        if (n_tokens > teacher->n_ctx || n_tokens > teacher->n_batch) {
            return fail("all-position prefill token count exceeds llama.cpp context or batch capacity");
        }

        teacher->hidden_stream_active = false;
        teacher->hidden_batch_stream_active = false;
        teacher->hybrid_stream_active = false;
        llama_memory_clear(llama_get_memory(teacher->ctx), true);

        llama_batch batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        const int32_t decode_rc = llama_decode(teacher->ctx, batch);
        llama_synchronize(teacher->ctx);
        llama_batch_free(batch);
        if (decode_rc != 0) {
            return fail("all-position prefill llama_decode failed with code " + std::to_string(decode_rc));
        }
        for (int32_t index = 0; index < n_tokens; ++index) {
            const float * logits = llama_get_logits_ith(teacher->ctx, index);
            if (logits == nullptr) {
                return fail(
                    "llama.cpp returned null all-position logits row " + std::to_string(index));
            }
            token_ids_out[index] = greedy_argmax(logits, teacher->vocab_size);
        }
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown exception during all-position prefill argmax");
    }
}

int32_t project01_llama_teacher_generate(
        project01_llama_teacher * teacher,
        const int32_t * tokens,
        int32_t n_tokens,
        int32_t max_new_tokens,
        int32_t top_k,
        float top_p,
        float temperature,
        uint32_t seed,
        int32_t * generated_token_ids_out,
        int32_t * generated_count_out,
        bool * stopped_on_eog_out,
        project01_llama_teacher_gate_metrics * metrics_out) {
    try {
        g_last_error.clear();
        validate_teacher(teacher);
        if (tokens == nullptr || n_tokens <= 0) {
            return fail("tokens must be non-null and non-empty");
        }
        if (max_new_tokens <= 0) {
            return fail("max_new_tokens must be positive");
        }
        if (top_k <= 0 || top_k > teacher->vocab_size) {
            return fail("top_k must be positive and no larger than vocab size");
        }
        if (!(top_p > 0.0f && top_p <= 1.0f)) {
            return fail("top_p must be in (0, 1]");
        }
        if (!(temperature > 0.0f)) {
            return fail("temperature must be positive");
        }
        if (generated_token_ids_out == nullptr || generated_count_out == nullptr
                || stopped_on_eog_out == nullptr || metrics_out == nullptr) {
            return fail("generation output buffers must be non-null");
        }
        if (n_tokens > teacher->n_ctx || n_tokens > teacher->n_batch) {
            return fail("token count exceeds llama.cpp context or batch capacity");
        }
        if ((int64_t) n_tokens + max_new_tokens > teacher->n_ctx) {
            return fail("prompt plus maximum generated token count exceeds llama.cpp context capacity");
        }

        *generated_count_out = 0;
        *stopped_on_eog_out = false;
        teacher->hidden_stream_active = false;
        teacher->hybrid_stream_active = false;
        llama_memory_clear(llama_get_memory(teacher->ctx), true);

        llama_batch prompt_batch = make_prefill_batch(tokens, n_tokens, teacher->vocab_size);
        for (int32_t index = 0; index < n_tokens; ++index) {
            prompt_batch.logits[index] = index == n_tokens - 1 ? 1 : 0;
        }
        const auto prompt_start = std::chrono::steady_clock::now();
        const int32_t prompt_rc = llama_decode(teacher->ctx, prompt_batch);
        llama_synchronize(teacher->ctx);
        const auto prompt_end = std::chrono::steady_clock::now();
        llama_batch_free(prompt_batch);
        if (prompt_rc != 0) {
            return fail("prompt llama_decode failed with code " + std::to_string(prompt_rc));
        }

        llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
        if (sampler == nullptr) {
            return fail("failed to create llama.cpp sampler chain");
        }
        struct sampler_scope {
            llama_sampler * sampler;
            ~sampler_scope() { llama_sampler_free(sampler); }
        } sampler_guard{sampler};
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(top_k));
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(top_p, 1));
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature));
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed));

        double decode_ms_total = 0.0;
        for (int32_t step = 0; step < max_new_tokens; ++step) {
            const int32_t logits_index = step == 0 ? n_tokens - 1 : 0;
            const llama_token token_id = llama_sampler_sample(sampler, teacher->ctx, logits_index);
            generated_token_ids_out[step] = token_id;
            *generated_count_out = step + 1;
            if (llama_vocab_is_eog(teacher->vocab, token_id)) {
                *stopped_on_eog_out = true;
                break;
            }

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
        }

        const double prompt_ms = elapsed_ms(prompt_start, prompt_end);
        metrics_out->prompt_ms = prompt_ms;
        metrics_out->decode_ms = decode_ms_total;
        metrics_out->prompt_tokens_per_second =
            prompt_ms > 0.0 ? (1000.0 * (double) n_tokens / prompt_ms) : 0.0;
        metrics_out->decode_tokens_per_second =
            decode_ms_total > 0.0
                ? (1000.0 * (double) *generated_count_out / decode_ms_total)
                : 0.0;
        metrics_out->prompt_tokens = n_tokens;
        metrics_out->decode_tokens = *generated_count_out;
        return 0;
    } catch (const std::exception & ex) {
        return fail(ex.what());
    } catch (...) {
        return fail("unknown exception during sampled llama.cpp generation");
    }
}

} // extern "C"
