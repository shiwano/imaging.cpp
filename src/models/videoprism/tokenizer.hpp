#pragma once
#include "core/internal.hpp"
#include <unordered_map>
#include <unordered_set>

namespace videoprism {
struct Tokenizer {
    struct Piece {
        int id;
        float score;
    };
    std::unordered_map<std::string, Piece> vocab;
    std::unordered_map<std::string, std::string> canonical, normalize;
    std::unordered_set<std::string> cased, ignorable;
    float unknown = 0;
    size_t longest = 0, max_rule = 0;
    Tokenizer(const gguf_context *);
    std::vector<int32_t> encode(const std::string &) const;
};
}
