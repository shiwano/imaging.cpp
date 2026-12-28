#pragma once
#include <string>

namespace git_caption {
inline void append(std::string &text, const std::string &piece) {
    if (!text.empty() && piece.compare(0, 2, "##") == 0) {
        text += piece.substr(2);
        return;
    }
    if (!text.empty() && piece != "." && piece != "," && piece != "!" && piece != "?") text += ' ';
    text += piece;
}

inline void clean_up(std::string &text) {
    for (size_t pos = 0; (pos = text.find(" ' ", pos)) != std::string::npos; ++pos) text.replace(pos, 3, "'");
    for (const char *suffix : {" n't", " 'm", " 's", " 've", " 're"})
        for (size_t pos = 0; (pos = text.find(suffix, pos)) != std::string::npos; ++pos) text.erase(pos, 1);
}
}
