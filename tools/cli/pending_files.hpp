#pragma once
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#endif

namespace cli {
namespace fs = std::filesystem;

class PendingFiles {
    using Identity = std::pair<uint64_t, uint64_t>;

    static std::optional<Identity> identity(const fs::path &path) {
#ifdef _WIN32
        auto handle = CreateFileW(path.c_str(), 0, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE, nullptr,
                                  OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (handle == INVALID_HANDLE_VALUE) return std::nullopt;
        BY_HANDLE_FILE_INFORMATION info{};
        bool ok = GetFileInformationByHandle(handle, &info);
        CloseHandle(handle);
        if (!ok) return std::nullopt;
        return Identity{info.dwVolumeSerialNumber, (uint64_t(info.nFileIndexHigh) << 32) | info.nFileIndexLow};
#else
        struct stat info{};
        if (lstat(path.c_str(), &info)) return std::nullopt;
        return Identity{info.st_dev, info.st_ino};
#endif
    }

    static void move_new(const fs::path &from, const fs::path &to) {
#ifdef _WIN32
        if (!_wrename(from.c_str(), to.c_str())) return;
#elif defined(__APPLE__)
        if (!renamex_np(from.c_str(), to.c_str(), RENAME_EXCL)) return;
#elif defined(__linux__) && defined(RENAME_NOREPLACE)
        if (!renameat2(AT_FDCWD, from.c_str(), AT_FDCWD, to.c_str(), RENAME_NOREPLACE)) return;
#else
        fs::create_hard_link(from, to);
        return;
#endif
        throw fs::filesystem_error("cannot publish output", to, std::error_code(errno, std::generic_category()));
    }

    fs::path dir, temp;
    struct File {
        fs::path source, target;
        std::optional<Identity> moved;
    };
    std::vector<File> files;

  public:
    explicit PendingFiles(const fs::path &output) : dir(output), temp(dir / ".tracks-tmp") {
        fs::create_directories(dir);
        if (!fs::create_directory(temp)) throw std::runtime_error("temporary directory exists: " + temp.string());
    }
    PendingFiles(const PendingFiles &) = delete;
    PendingFiles &operator=(const PendingFiles &) = delete;
    ~PendingFiles() {
        std::error_code ec;
        for (auto &file : files) fs::remove(file.source, ec);
        fs::remove(temp, ec);
    }

    void require_new(const std::string &name) const {
        auto target = dir / name;
        if (fs::exists(target)) throw std::runtime_error("output exists: " + target.string());
    }

    fs::path stage(const std::string &name) {
        require_new(name);
        files.push_back({temp / name, dir / name, std::nullopt});
        return files.back().source;
    }

    void publish() {
        size_t published = 0;
        try {
            for (auto &[from, to, moved] : files) {
                std::error_code ec;
                fs::create_hard_link(from, to, ec);
                if (ec) {
                    moved = identity(from);
                    if (!moved) throw fs::filesystem_error("cannot identify staged output", from, ec);
                    move_new(from, to);
                }
                ++published;
            }
        } catch (...) {
            std::error_code ec;
            while (published) {
                auto &[from, to, moved] = files[--published];
                if (moved ? moved == identity(to) : fs::equivalent(from, to, ec)) fs::remove(to, ec);
            }
            throw;
        }
    }
};
}
