#include "core/internal.hpp"
#include <algorithm>
#include <unordered_map>
#include <utf8proc.h>

namespace sam3 {
struct Tokenizer {
    std::array<uint32_t, 512> symbols;
    struct Merge {
        int rank, id;
    };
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
    // GGUF stores printable ASCII only. CLIP orders visible bytes first, then the remaining bytes.
    auto ascii = array("sam3.symbols", 188);
    uint32_t visible = 0, other = 188;
    for (int b = 0; b < 256; ++b) {
        bool printable = b >= 33 && b <= 126;
        auto id = printable || (b >= 161 && b != 173) ? visible++ : other++;
        cfg->symbols[b] = printable ? ascii[b - 33] : id;
        cfg->symbols[b + 256] = printable ? ascii[b - 33 + 94] : id + 256;
    }
    auto data = array("sam3.merges", 48894 * 3);
    for (int i = 0; i < 48894; ++i, data += 3)
        cfg->merges.emplace((data[0] << 16) | data[1], Tokenizer::Merge{i, int(data[2])});
    model.tokenizer = std::move(cfg);
}

namespace {
constexpr char32_t end_token = 0x110000;
enum class Group { Space, Letter, Number, Other };

Group group(int32_t c) {
    auto category = utf8proc_category(c);
    if ((c >= 9 && c <= 13) || c == 0x85 || (category >= UTF8PROC_CATEGORY_ZS && category <= UTF8PROC_CATEGORY_ZP))
        return Group::Space;
    if (category >= UTF8PROC_CATEGORY_LU && category <= UTF8PROC_CATEGORY_LO) return Group::Letter;
    if (category >= UTF8PROC_CATEGORY_ND && category <= UTF8PROC_CATEGORY_NO) return Group::Number;
    return Group::Other;
}

std::u32string normalize(const std::string &prompt) {
    auto bytes = reinterpret_cast<const uint8_t *>(prompt.data());
    auto options = utf8proc_option_t(UTF8PROC_STABLE | UTF8PROC_COMPOSE);
    std::vector<int32_t> buffer(prompt.size());
    auto n = utf8proc_decompose(bytes, prompt.size(), buffer.data(), buffer.size(), options);
    if (n < 0) throw std::invalid_argument("invalid UTF-8");
    if (size_t(n) > buffer.size()) {
        buffer.resize(n);
        n = utf8proc_decompose(bytes, prompt.size(), buffer.data(), buffer.size(), options);
    }
    n = utf8proc_normalize_utf32(buffer.data(), n, options);
    std::u32string original(buffer.begin(), buffer.begin() + n);
    std::u32string text;
    for (size_t i = 0; i < original.size(); ++i) {
        auto c = original[i];
        // Only the end token is matched before lowercasing.
        if (c == U'<' && !original.compare(i, 13, U"<|endoftext|>")) {
            text += end_token;
            i += 12;
            continue;
        }
        // tokenizers 0.22.2 lowercases with Unicode 17 but splits with Unicode 16 categories.
        if (c == 0xa7ce || c == 0xa7d2 || c == 0xa7d4)
            text.push_back(c + 1);
        else if (c >= 0x16ea0 && c <= 0x16eb8)
            text.push_back(c + 27);
        else
            text.push_back(utf8proc_tolower(c));
        if (c == 0x130) text += U'\u0307';
    }
    return text;
}
}

bool valid_prompt(const char *text, size_t size) {
    auto bytes = reinterpret_cast<const uint8_t *>(text);
    bool content = false;
    while (size) {
        int32_t c;
        auto n = utf8proc_iterate(bytes, size, &c);
        if (n < 1 || !c) return false;
        content |= group(c) != Group::Space;
        bytes += n;
        size -= n;
    }
    return content;
}

std::vector<int32_t> tokenize(const Tokenizer &cfg, const std::string &prompt) {
    auto text = normalize(prompt);
    std::vector<int32_t> ids{49406};
    for (size_t i = 0; i < text.size();) {
        if (text[i] == end_token) {
            ids.push_back(49407);
            ++i;
            continue;
        }
        auto kind = group(text[i]);
        if (kind == Group::Space) {
            ++i;
            continue;
        }
        if (!text.compare(i, 15, U"<|startoftext|>")) {
            ids.push_back(49406);
            i += 15;
            continue;
        }
        size_t start = i++;
        if (text[start] == U'\'') {
            for (auto suffix : {U"s", U"t", U"re", U"ve", U"m", U"ll", U"d"}) {
                size_t n = std::char_traits<char32_t>::length(suffix);
                if (!text.compare(i, n, suffix)) {
                    i += n;
                    break;
                }
            }
        }
        if (i == start + 1 && kind != Group::Number)
            while (i < text.size() && text[i] != end_token && group(text[i]) == kind &&
                   text.compare(i, 15, U"<|startoftext|>"))
                ++i;
        std::vector<uint32_t> word;
        for (size_t j = start; j < i; ++j) {
            uint8_t bytes[4];
            auto n = utf8proc_encode_char(text[j], bytes);
            for (int k = 0; k < n; ++k) word.push_back(cfg.symbols[bytes[k] + (j + 1 == i && k + 1 == n ? 256 : 0)]);
        }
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
