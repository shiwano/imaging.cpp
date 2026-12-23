#pragma once
#include "core/internal.hpp"
#include <unordered_map>

namespace siglip {
struct Tower {
    int dim, mlp, layers, heads;
};

struct Config {
    Tower vision, text;
    std::optional<LogitParams> logit_params;
    int size, patch;
    std::unordered_map<std::string, int> symbols;
    std::unordered_map<std::string, std::string> lower;
    std::map<char, std::vector<std::pair<std::string, int>>> added;
    struct Merge {
        int rank, token;
    };
    std::unordered_map<uint64_t, Merge> merges;
    std::array<int, 256> bytes;
};

void load_tokenizer(Config &, const gguf_context *);
}
