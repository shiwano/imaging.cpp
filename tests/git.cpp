#include "models/git/wordpiece.hpp"

int main() {
    std::string caption;
    for (const char *piece : {"a", "man", "'", "s", "hat", ",", "isn", "'", "t", "it", "love", "##ly", "?"})
        git_caption::append(caption, piece);
    git_caption::clean_up(caption);
    return caption != "a man's hat, isn't it lovely?";
}
