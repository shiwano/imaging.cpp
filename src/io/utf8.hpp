#pragma once
#include <stdexcept>
#include <string>

namespace imaging {
inline size_t character_size(const std::string &s, size_t i) {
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
}
