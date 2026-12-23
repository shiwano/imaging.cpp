#include "config.hpp"
#include <algorithm>
#include <cstdio>
#include <queue>
#include <utility>

namespace siglip {
namespace {
uint64_t pair_key(int left, int right) {
    return (uint64_t(left) << 32) | uint32_t(right);
}

size_t character_size(const std::string &s, size_t i) {
    auto byte = static_cast<unsigned char>(s[i]);
    if (byte < 128) return 1;
    size_t n = byte < 224 ? 2 : byte < 240 ? 3 : 4;
    if (byte < 194 || byte > 244 || s.size() - i < n) throw std::invalid_argument("invalid UTF-8");
    auto second = static_cast<unsigned char>(s[i + 1]);
    if ((byte == 224 && second < 160) || (byte == 237 && second >= 160) || (byte == 240 && second < 144) ||
        (byte == 244 && second >= 144))
        throw std::invalid_argument("invalid UTF-8");
    for (size_t j = 1; j < n; ++j)
        if ((s[i + j] & 192) != 128) throw std::invalid_argument("invalid UTF-8");
    return n;
}

void merge(const Config &cfg, const std::vector<int> &ids, std::vector<int> &out) {
    if (ids.empty()) return;
    struct Node {
        int id;
        size_t prev, next;
    };
    std::vector<Node> nodes;
    nodes.reserve(ids.size());
    using Candidate = std::pair<int, size_t>;
    std::priority_queue<Candidate, std::vector<Candidate>, std::greater<Candidate>> queue;
    size_t end = ids.size();
    auto enqueue = [&](size_t i) {
        if (i == end || nodes[i].next == end) return;
        auto it = cfg.merges.find(pair_key(nodes[i].id, nodes[nodes[i].next].id));
        if (it != cfg.merges.end()) queue.emplace(it->second.rank, i);
    };
    for (size_t i = 0; i < end; ++i) nodes.push_back({ids[i], i ? i - 1 : end, i + 1});
    for (size_t i = 0; i < end; ++i) enqueue(i);
    while (!queue.empty()) {
        auto [rank, i] = queue.top();
        queue.pop();
        auto &left = nodes[i];
        if (left.next == end) continue;
        auto &right = nodes[left.next];
        auto it = cfg.merges.find(pair_key(left.id, right.id));
        if (it == cfg.merges.end() || it->second.rank != rank) continue;
        left.id = it->second.token;
        left.next = right.next;
        right.next = end;
        if (left.next != end) nodes[left.next].prev = i;
        enqueue(left.prev);
        enqueue(i);
    }
    for (size_t i = 0; i != end && out.size() < 63; i = nodes[i].next) out.push_back(nodes[i].id);
}
}

void load_tokenizer(Config &cfg, const gguf_context *file) {
    auto array = [&](const char *name, gguf_type type) {
        auto key = gguf_find_key(file, name);
        if (key < 0 || gguf_get_kv_type(file, key) != GGUF_TYPE_ARRAY || gguf_get_arr_type(file, key) != type ||
            !gguf_get_arr_n(file, key))
            throw std::runtime_error(std::string("invalid ") + name);
        return key;
    };
    auto vocab = array("tokenizer.ggml.tokens", GGUF_TYPE_STRING);
    if (gguf_get_arr_n(file, vocab) != 256000) throw std::runtime_error("invalid Gemma vocabulary");
    for (int i = 0; i < 256000; ++i) {
        std::string s = gguf_get_arr_str(file, vocab, i);
        if (!s.empty() && character_size(s, 0) == s.size()) cfg.symbols.emplace(s, i);
        if (s.size() == 6 && s.compare(0, 3, "<0x") == 0) cfg.symbols.emplace(s, i);
    }
    for (int i = 0; i < 256; ++i) {
        char name[7];
        std::snprintf(name, sizeof(name), "<0x%02X>", i);
        auto symbol = cfg.symbols.find(i == 9 ? "\t" : name);
        if (symbol == cfg.symbols.end()) throw std::runtime_error("missing byte fallback token");
        cfg.bytes[i] = symbol->second;
    }
    auto lower = array("siglip2.lower", GGUF_TYPE_STRING);
    for (size_t i = 0; i < gguf_get_arr_n(file, lower); ++i) {
        std::string s = gguf_get_arr_str(file, lower, i);
        if (s.empty()) throw std::runtime_error("invalid lowercase mapping");
        auto n = character_size(s, 0);
        cfg.lower.emplace(s.substr(0, n), s.substr(n));
    }
    auto added = array("siglip2.added", GGUF_TYPE_UINT32);
    auto ids = static_cast<const uint32_t *>(gguf_get_arr_data(file, added));
    for (size_t i = 0; i < gguf_get_arr_n(file, added); ++i) {
        if (ids[i] >= 256000) throw std::runtime_error("invalid added token");
        std::string s = gguf_get_arr_str(file, vocab, ids[i]);
        if (s.empty()) throw std::runtime_error("empty added token");
        cfg.added[s.front()].emplace_back(s, ids[i]);
    }
    auto merges = array("siglip2.merges", GGUF_TYPE_UINT32);
    auto data = static_cast<const uint32_t *>(gguf_get_arr_data(file, merges));
    size_t count = gguf_get_arr_n(file, merges);
    if (count % 3 || count > 3000000) throw std::runtime_error("invalid merge count");
    cfg.merges.reserve(count / 3);
    for (size_t i = 0; i < count; i += 3) {
        if (std::max({data[i], data[i + 1], data[i + 2]}) >= 256000) throw std::runtime_error("invalid merge token");
        cfg.merges.emplace(pair_key(data[i], data[i + 1]), Config::Merge{int(i / 3), int(data[i + 2])});
    }
}

std::array<int32_t, 64> tokenize(const Config &cfg, const std::string &text) {
    std::string lower;
    for (size_t i = 0; i < text.size();) {
        auto s = text.substr(i, character_size(text, i));
        auto it = cfg.lower.find(s);
        lower += it == cfg.lower.end() ? s : it->second;
        i += s.size();
    }
    std::vector<int> ids, out;
    for (size_t i = 0; i < lower.size() && out.size() < 63;) {
        auto group = cfg.added.find(lower[i]);
        size_t match = 0;
        int token = 0;
        if (group != cfg.added.end()) {
            for (const auto &[s, id] : group->second) {
                if (s.size() > match && lower.compare(i, s.size(), s) == 0) {
                    match = s.size();
                    token = id;
                }
            }
        }
        if (match) {
            merge(cfg, ids, out);
            ids.clear();
            if (out.size() < 63) out.push_back(token);
            i += match;
            continue;
        }
        auto s = lower.substr(i, character_size(lower, i));
        i += s.size();
        if (s == " ") s = "\xe2\x96\x81";
        auto it = cfg.symbols.find(s);
        if (it != cfg.symbols.end())
            ids.push_back(it->second);
        else
            for (unsigned char byte : s) ids.push_back(cfg.bytes[byte]);
    }
    merge(cfg, ids, out);
    std::array<int32_t, 64> result{};
    std::copy(out.begin(), out.end(), result.begin());
    result[out.size()] = 1;
    return result;
}
}
