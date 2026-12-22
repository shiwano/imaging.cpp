#include "core/internal.hpp"
#include <algorithm>
#include <unordered_map>

namespace sam3 {
struct Tokenizer {
    std::array<int, 188> symbols;
    struct Merge { int rank, id; };
    std::unordered_map<uint32_t, Merge> merges;
};

void load(imaging_model &model, const gguf_context *file) {
    auto cfg = std::make_shared<Tokenizer>();
    auto array = [&](const char *key, size_t n) {
        auto id = gguf_find_key(file, key);
        if (id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_ARRAY ||
            gguf_get_arr_type(file, id) != GGUF_TYPE_UINT32 || gguf_get_arr_n(file, id) != n)
            throw std::runtime_error("invalid SAM 3 tokenizer");
        auto data = static_cast<const uint32_t *>(gguf_get_arr_data(file, id));
        if (*std::max_element(data, data + n) >= 49408) throw std::runtime_error("invalid CLIP token");
        return data;
    };
    std::copy_n(array("sam3.symbols", 188), 188, cfg->symbols.begin());
    auto data = array("sam3.merges", 48894 * 3);
    for (int i = 0; i < 48894; ++i, data += 3)
        cfg->merges.emplace((data[0] << 16) | data[1], Tokenizer::Merge{i, int(data[2])});
    model.tokenizer = std::move(cfg);
}

std::vector<int32_t> tokenize(const Tokenizer &cfg, const std::string &prompt) {
    std::string text = prompt;
    for (auto &ch : text) if (ch >= 'A' && ch <= 'Z') ch += 'a' - 'A';
    std::vector<int32_t> ids{49406};
    auto group = [](char ch) {
        if (ch >= 'a' && ch <= 'z') return 1;
        if (ch >= '0' && ch <= '9') return 2;
        return ch == ' ' ? 0 : 3;
    };
    for (size_t i = 0; i < text.size();) {
        if (text[i] == ' ') { ++i; continue; }
        if (!text.compare(i, 15, "<|startoftext|>")) { ids.push_back(49406); i += 15; continue; }
        if (!text.compare(i, 13, "<|endoftext|>")) { ids.push_back(49407); i += 13; continue; }
        size_t start = i++;
        if (text[start] == '\'') {
            for (auto suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
                size_t n = std::char_traits<char>::length(suffix);
                if (!text.compare(i, n, suffix)) { i += n; break; }
            }
        }
        if (i == start + 1 && group(text[start]) != 2)
            while (i < text.size() && group(text[i]) == group(text[start])) ++i;
        std::vector<uint32_t> word;
        for (size_t j = start; j < i; ++j)
            word.push_back(cfg.symbols[text[j] - 33 + (j + 1 == i ? 94 : 0)]);
        while (word.size() > 1) {
            Tokenizer::Merge best{48894, 0};
            size_t index = 0;
            for (size_t j = 1; j < word.size(); ++j) {
                auto it = cfg.merges.find((word[j - 1] << 16) | word[j]);
                if (it != cfg.merges.end() && it->second.rank < best.rank) {
                    best = it->second;
                    index = j;
                }
            }
            if (!index) break;
            word[index - 1] = best.id;
            word.erase(word.begin() + index);
        }
        ids.insert(ids.end(), word.begin(), word.end());
    }
    if (ids.size() > 31) throw std::invalid_argument("SAM 3 accepts up to 30 prompt tokens");
    ids.push_back(49407);
    return ids;
}
}
