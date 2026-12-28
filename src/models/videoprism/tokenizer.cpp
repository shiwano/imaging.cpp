#include "tokenizer.hpp"
#include "io/utf8.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>

namespace videoprism {
Tokenizer::Tokenizer(const gguf_context *file) {
    auto array = [&](const char *name, gguf_type type = GGUF_TYPE_STRING) {
        auto id = gguf_find_key(file, name);
        if (id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(file, id) != type)
            throw std::runtime_error("missing VideoPrism tokenizer metadata");
        return id;
    };
    auto tokens = array("videoprism.tokens");
    auto scores = array("videoprism.scores", GGUF_TYPE_UINT32);
    if (gguf_get_arr_n(file, tokens) != 32000 || gguf_get_arr_n(file, scores) != 32000)
        throw std::runtime_error("invalid c4_en vocabulary");
    auto data = static_cast<const uint32_t *>(gguf_get_arr_data(file, scores));
    for (int i = 259; i < 32000; ++i) {
        std::string token = gguf_get_arr_str(file, tokens, i);
        float score;
        std::memcpy(&score, data + i, sizeof(score));
        if (token.empty() || token.size() > 256 || !std::isfinite(score) || score > 0 || score < -100 ||
            !vocab.emplace(token, Piece{i, score}).second)
            throw std::runtime_error("invalid c4_en token");
        unknown = std::min(unknown, score - 10);
        longest = std::max(longest, token.size());
    }
    auto load_set = [&](const char *name, auto &set) {
        auto id = array(name);
        for (size_t i = 0; i < gguf_get_arr_n(file, id); ++i) set.emplace(gguf_get_arr_str(file, id, i));
    };
    load_set("videoprism.cased", cased);
    load_set("videoprism.ignorable", ignorable);
    auto lower = array("videoprism.canonical");
    for (size_t i = 0; i < gguf_get_arr_n(file, lower); ++i) {
        std::string s = gguf_get_arr_str(file, lower, i);
        if (s.empty()) throw std::runtime_error("invalid canonicalization rule");
        auto n = imaging::character_size(s, 0);
        canonical.emplace(s.substr(0, n), s.substr(n));
    }
    auto from = array("videoprism.source"), to = array("videoprism.target");
    if (gguf_get_arr_n(file, from) != gguf_get_arr_n(file, to)) throw std::runtime_error("invalid normalization table");
    for (size_t i = 0; i < gguf_get_arr_n(file, from); ++i) {
        std::string key = gguf_get_arr_str(file, from, i);
        if (key.empty() || key.size() > 32) throw std::runtime_error("invalid normalization rule");
        normalize.emplace(key, gguf_get_arr_str(file, to, i));
        max_rule = std::max(max_rule, key.size());
    }
}

std::vector<int32_t> Tokenizer::encode(const std::string &text) const {
    std::string lower;
    bool space = false, after_cased = false;
    for (size_t i = 0; i < text.size();) {
        auto s = text.substr(i, imaging::character_size(text, i));
        i += s.size();
        bool final_sigma = after_cased && s == "\xce\xa3";
        if (final_sigma) {
            for (size_t j = i; j < text.size();) {
                auto next = text.substr(j, imaging::character_size(text, j));
                if (!ignorable.count(next)) {
                    final_sigma = !cased.count(next);
                    break;
                }
                j += next.size();
            }
        }
        if (!ignorable.count(s)) after_cased = cased.count(s);
        auto it = canonical.find(s);
        if (final_sigma)
            s = "\xcf\x82";
        else if (it != canonical.end())
            s = it->second;
        if (s == " ") {
            space = !lower.empty();
            continue;
        }
        if (space) lower += ' ';
        space = false;
        lower += s;
    }
    lower += '.';
    std::string normalized;
    space = true;
    for (size_t i = 0; i < lower.size();) {
        size_t n = std::min(max_rule, lower.size() - i);
        auto it = normalize.end();
        while (n && (it = normalize.find(lower.substr(i, n))) == normalize.end()) --n;
        if (!n) n = imaging::character_size(lower, i);
        auto s = it == normalize.end() ? lower.substr(i, n) : it->second;
        i += n;
        for (char ch : s) {
            if (ch == ' ') {
                space = true;
            } else {
                if (space) normalized += "\xe2\x96\x81";
                normalized += ch;
                space = false;
            }
        }
    }
    struct Path {
        float score = -INFINITY;
        size_t prev = 0;
        int token = 0;
    };
    std::vector<Path> paths(normalized.size() + 1);
    paths[0].score = 0;
    for (size_t i = 0; i < normalized.size();) {
        size_t len = imaging::character_size(normalized, i);
        auto update = [&](size_t n, int id, float score) {
            auto &path = paths[i + n];
            float value = paths[i].score + score;
            if (value > path.score) path = {value, i, id};
        };
        bool single = false;
        for (size_t n = len; n <= std::min(longest, normalized.size() - i); ++n) {
            auto found = vocab.find(normalized.substr(i, n));
            if (found == vocab.end()) continue;
            single |= n == len;
            update(n, found->second.id, found->second.score);
        }
        if (!single) update(len, 2, unknown);
        i += len;
    }
    std::vector<int32_t> ids;
    for (size_t i = normalized.size(); i; i = paths[i].prev) {
        if (paths[i].token == 2) {
            for (size_t j = i; j > paths[i].prev; --j) ids.push_back(3 + uint8_t(normalized[j - 1]));
        } else
            ids.push_back(paths[i].token);
    }
    std::reverse(ids.begin(), ids.end());
    if (ids.size() > 64) ids.resize(64);
    return ids;
}
}
