#include "pending_files.hpp"
#include <fstream>
#include <random>

namespace fs = std::filesystem;

namespace {
void write_file(const fs::path &path, const char *content) {
    std::ofstream out(path);
    out.exceptions(std::ios::failbit | std::ios::badbit);
    out << content;
    out.close();
}

void check_content(const fs::path &path, const char *expected) {
    std::string content;
    std::ifstream in(path);
    if (!std::getline(in, content) || content != expected)
        throw std::runtime_error("unexpected output: " + path.string());
}

void check_rollback(const fs::path &dir) {
    {
        cli::PendingFiles pending(dir);
        write_file(pending.stage("mask-0.png"), "discard");
    }
    if (!fs::is_empty(dir)) throw std::runtime_error("abandoned output remains");

    auto existing = dir / "mask-1.png";
    {
        cli::PendingFiles pending(dir);
        write_file(pending.stage("mask-0.png"), "discard");
        write_file(pending.stage("mask-1.png"), "discard");
        write_file(existing, "original");
        try {
            pending.publish();
            throw std::runtime_error("publication should fail");
        } catch (const fs::filesystem_error &e) {
            if (e.path1() != existing && e.path2() != existing) throw;
        }
    }
    check_content(existing, "original");
    fs::remove(existing);
    if (!fs::is_empty(dir)) throw std::runtime_error("partial output remains");

    {
        cli::PendingFiles pending(dir);
        write_file(pending.stage("mask-0.png"), "first");
        write_file(pending.stage("mask-1.png"), "second");
        pending.publish();
    }
    check_content(dir / "mask-0.png", "first");
    check_content(existing, "second");
}
}

int main() try {
    fs::path dir = "pending-files-" + std::to_string(std::random_device{}());
    if (!fs::create_directory(dir)) throw std::runtime_error("test directory already exists");
    check_rollback(dir);
    fs::remove_all(dir);
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
