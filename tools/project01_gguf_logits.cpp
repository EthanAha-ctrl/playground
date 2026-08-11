#include "ggml-backend.h"
#include "llama.h"

#include <cerrno>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr char kMagic[] = "P01LOGIT";

int parse_int(const char * text, const char * label) {
    if (text == nullptr || *text == '\0') {
        throw std::invalid_argument(std::string(label) + " is empty");
    }
    errno = 0;
    char * end = nullptr;
    const long value = std::strtol(text, &end, 10);
    if (errno != 0 || end == text || *end != '\0' || value < INT_MIN || value > INT_MAX) {
        throw std::invalid_argument(std::string(label) + " is not a valid int32: " + text);
    }
    return static_cast<int>(value);
}

void write_u64_little_endian(std::ostream & output, std::uint64_t value) {
    unsigned char bytes[8];
    for (int index = 0; index < 8; ++index) {
        bytes[index] = static_cast<unsigned char>((value >> (8 * index)) & 0xffu);
    }
    output.write(reinterpret_cast<const char *>(bytes), sizeof(bytes));
}

bool host_is_little_endian() {
    const std::uint16_t value = 1;
    return *reinterpret_cast<const unsigned char *>(&value) == 1;
}

}  // namespace

int main(int argc, char ** argv) {
    bool backend_initialized = false;
    try {
        if (argc < 6) {
            throw std::invalid_argument(
                "usage: project01-gguf-logits MODEL.gguf OUTPUT.bin GPU_LAYERS TOKEN_ID [TOKEN_ID ...]"
            );
        }
        if (!host_is_little_endian()) {
            throw std::runtime_error("Project01 logits probe requires a little-endian host");
        }
        const std::filesystem::path model_path(argv[1]);
        const std::filesystem::path output_path(argv[2]);
        const int gpu_layers = parse_int(argv[3], "GPU_LAYERS");
        if (gpu_layers < 0) {
            throw std::invalid_argument("GPU_LAYERS must be nonnegative");
        }
        if (!std::filesystem::is_regular_file(model_path)) {
            throw std::runtime_error("GGUF model is missing: " + model_path.string());
        }
        if (std::filesystem::exists(output_path)) {
            throw std::runtime_error("refusing to overwrite logits output: " + output_path.string());
        }
        const std::filesystem::path temporary(output_path.string() + ".tmp");
        if (std::filesystem::exists(temporary)) {
            throw std::runtime_error("stale logits temporary file exists: " + temporary.string());
        }

        llama_backend_init();
        backend_initialized = true;
        ggml_backend_load_all();
        using ModelPtr = std::unique_ptr<llama_model, decltype(&llama_model_free)>;
        using ContextPtr = std::unique_ptr<llama_context, decltype(&llama_free)>;

        llama_model_params model_params = llama_model_default_params();
        model_params.n_gpu_layers = gpu_layers;
        ModelPtr model(
            llama_model_load_from_file(model_path.string().c_str(), model_params),
            llama_model_free
        );
        if (!model) {
            throw std::runtime_error("llama.cpp failed to load the GGUF model");
        }
        const llama_vocab * vocab = llama_model_get_vocab(model.get());
        if (vocab == nullptr) {
            throw std::runtime_error("llama.cpp model exposes no vocabulary");
        }
        const int32_t vocab_size = llama_vocab_n_tokens(vocab);
        if (vocab_size <= 0) {
            throw std::runtime_error("llama.cpp model exposes an invalid vocabulary size");
        }

        std::vector<llama_token> tokens;
        tokens.reserve(static_cast<std::size_t>(argc - 4));
        for (int index = 4; index < argc; ++index) {
            const int token = parse_int(argv[index], "TOKEN_ID");
            if (token < 0 || token >= vocab_size) {
                throw std::out_of_range(
                    "TOKEN_ID is outside the model vocabulary: " + std::to_string(token)
                );
            }
            tokens.push_back(static_cast<llama_token>(token));
        }
        if (tokens.size() > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max())) {
            throw std::length_error("token sequence is too long for llama.cpp context parameters");
        }

        llama_context_params context_params = llama_context_default_params();
        context_params.n_ctx = static_cast<std::uint32_t>(std::max<std::size_t>(32, tokens.size()));
        context_params.n_batch = static_cast<std::uint32_t>(tokens.size());
        context_params.n_ubatch = static_cast<std::uint32_t>(tokens.size());
        context_params.no_perf = true;
        ContextPtr context(llama_init_from_model(model.get(), context_params), llama_free);
        if (!context) {
            throw std::runtime_error("llama.cpp failed to create the evaluation context");
        }

        llama_batch batch = llama_batch_get_one(tokens.data(), static_cast<int32_t>(tokens.size()));
        const int decode_status = llama_decode(context.get(), batch);
        if (decode_status != 0) {
            throw std::runtime_error(
                "llama_decode failed with status " + std::to_string(decode_status)
            );
        }
        const float * logits = llama_get_logits_ith(context.get(), -1);
        if (logits == nullptr) {
            throw std::runtime_error("llama.cpp returned no final-position logits");
        }

        if (!output_path.parent_path().empty()) {
            std::filesystem::create_directories(output_path.parent_path());
        }
        {
            std::ofstream output(temporary, std::ios::binary | std::ios::out | std::ios::trunc);
            if (!output) {
                throw std::runtime_error("failed to open logits temporary file: " + temporary.string());
            }
            output.write(kMagic, sizeof(kMagic) - 1);
            write_u64_little_endian(output, static_cast<std::uint64_t>(vocab_size));
            output.write(
                reinterpret_cast<const char *>(logits),
                static_cast<std::streamsize>(vocab_size) * static_cast<std::streamsize>(sizeof(float))
            );
            output.flush();
            if (!output) {
                throw std::runtime_error("failed while writing complete logits payload");
            }
        }
        std::filesystem::rename(temporary, output_path);
        context.reset();
        model.reset();
        llama_backend_free();
        backend_initialized = false;
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "fatal: " << error.what() << '\n';
        if (backend_initialized) {
            llama_backend_free();
        }
        return 1;
    }
}
