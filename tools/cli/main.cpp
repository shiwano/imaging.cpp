#include "imaging.h"
#include "pending_files.hpp"
#include <algorithm>
#include <array>
#include <charconv>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <csignal>
#include <set>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <sstream>
#include <string>
#include <vector>
#include <jpeglib.h>
#include <png.h>
#include <setjmp.h>

namespace fs = std::filesystem;
using namespace std;

namespace {
struct Image {
    int w, h;
    vector<uint8_t> data;

    void allocate(unsigned width, unsigned height) {
        if (!width || !height || width > 16384 || height > 16384) throw runtime_error("invalid image dimensions");
        w = width;
        h = height;
        data.resize(size_t(w) * h * 3);
    }
};

struct JpegError {
    jpeg_error_mgr base;
    jmp_buf jump;
    char message[JMSG_LENGTH_MAX];
};

void decode_jpeg(FILE *file, Image &img) {
    auto decoder = make_unique<jpeg_decompress_struct>();
    auto err = make_unique<JpegError>();
    auto d = decoder.get();
    d->err = jpeg_std_error(&err->base);
    err->base.error_exit = [](j_common_ptr info) {
        auto error = reinterpret_cast<JpegError *>(info->err);
        info->err->format_message(info, error->message);
        longjmp(error->jump, 1);
    };
    if (setjmp(err->jump)) {
        jpeg_destroy_decompress(d);
        throw runtime_error(err->message);
    }
    jpeg_create_decompress(d);
    jpeg_stdio_src(d, file);
    jpeg_read_header(d, TRUE);
    try {
        img.allocate(d->image_width, d->image_height);
    } catch (...) {
        jpeg_destroy_decompress(d);
        throw;
    }
    d->out_color_space = JCS_RGB;
    jpeg_start_decompress(d);
    while (d->output_scanline < d->output_height) {
        auto row = img.data.data() + d->output_scanline * img.w * 3;
        jpeg_read_scanlines(d, &row, 1);
    }
    jpeg_finish_decompress(d);
    jpeg_destroy_decompress(d);
}

Image read_image(const string &path, bool matte) {
    unique_ptr<FILE, int (*)(FILE *)> file(fopen(path.c_str(), "rb"), fclose);
    if (!file) throw runtime_error("cannot open " + path);
    Image img{};
    int marker = fgetc(file.get());
    if (fseek(file.get(), 0, SEEK_SET)) throw runtime_error("cannot seek " + path);
    if (marker == 0xff) {
        decode_jpeg(file.get(), img);
    } else {
        png_image png{};
        png.version = PNG_IMAGE_VERSION;
        unique_ptr<png_image, decltype(&png_image_free)> cleanup(&png, png_image_free);
        if (!png_image_begin_read_from_stdio(&png, file.get())) throw runtime_error(png.message);
        img.allocate(png.width, png.height);
        bool alpha = matte && (png.format & PNG_FORMAT_FLAG_ALPHA);
        png.format = alpha ? PNG_FORMAT_RGBA : PNG_FORMAT_RGB;
        if (alpha) img.data.resize(size_t(img.w) * img.h * 4);
        if (!png_image_finish_read(&png, nullptr, img.data.data(), 0, nullptr)) throw runtime_error(png.message);
    }
    return img;
}

void write_png(const fs::path &path, const Image &image, const uint8_t *pixels, int format) {
    png_image png{};
    png.version = PNG_IMAGE_VERSION;
    png.width = image.w;
    png.height = image.h;
    png.format = format;
    if (!png_image_write_to_file(&png, path.string().c_str(), 0, pixels, 0, nullptr)) throw runtime_error(png.message);
}

void write_npy(const fs::path &path, const imaging_map &map, imaging_format format = IMAGING_F32_MAP) {
    string shape = to_string(map.width) + ",";
    if (format != IMAGING_F32_VECTOR) {
        shape = to_string(map.height) + ", " + to_string(map.width);
        if (format == IMAGING_F32_MAP) shape += ", " + to_string(map.channels);
    }
    string header = "{'descr': '<f4', 'fortran_order': False, 'shape': (" + shape + "), }";
    header.append(63 - (header.size() + 10) % 64, ' ');
    header += '\n';
    ofstream file;
    file.exceptions(ios::badbit | ios::failbit);
    file.open(path, ios::binary);
    file.write("\x93NUMPY\1\0", 8);
    file.put(char(header.size()));
    file.put(char(header.size() >> 8));
    size_t bytes = size_t(map.width) * map.height * map.channels * sizeof(float);
    file << header;
    file.write(reinterpret_cast<const char *>(map.data), bytes);
    file.close();
}

void check(imaging_status status) {
    if (status != IMAGING_OK) throw runtime_error(imaging_last_error());
}

imaging_request *frame_pair(const Image &a, const Image &b, const char *task = "video.interpolate") {
    auto frame = [](const Image &img) {
        return imaging_frames{img.data.data(),    img.data.size(), size_t(img.w) * 3, img.data.size(), img.w, img.h, 1,
                              IMAGING_FRAMES_RGB8};
    };
    imaging_frames frames[] = {frame(a), frame(b)};
    imaging_request *request = nullptr;
    check(imaging_request_create_for_frames(task, frames, 2, &request));
    return request;
}

auto video_pipe(string command, const fs::path &path, const string &options, bool write = false) {
#ifdef _WIN32
    auto name = fs::absolute(path).wstring();
    if (name.find_first_of(L"\"%!\r\n") != wstring::npos) throw invalid_argument("unsupported video path");
    auto cmd = wstring(command.begin(), command.end()) + L"\"" + name + L"\"" + wstring(options.begin(), options.end());
    unique_ptr<FILE, decltype(&_pclose)> pipe(_wpopen(cmd.c_str(), write ? L"wb" : L"rb"), _pclose);
#else
    command += "'";
    for (char ch : fs::absolute(path).string()) {
        if (ch == '\'')
            command += "'\\''";
        else
            command += ch;
    }
    command += "'" + options;
    unique_ptr<FILE, int (*)(FILE *)> pipe(popen(command.c_str(), write ? "w" : "r"), pclose);
#endif
    if (!pipe) throw runtime_error("cannot start video process");
    return pipe;
}

Image read_video(const fs::path &path) {
    if (!fs::is_regular_file(path)) throw invalid_argument("expected a video file");
    auto pipe = video_pipe("ffmpeg -nostdin -v error -xerror -i ", path,
                           " -map 0:V:0 -fps_mode passthrough -s 48x27 -pix_fmt rgb24 -f rawvideo pipe:1");
    Image video{48, 27, {}};
    uint8_t block[65536];
    while (auto n = fread(block, 1, sizeof(block), pipe.get())) video.data.insert(video.data.end(), block, block + n);
    if (ferror(pipe.get()) || pipe.get_deleter()(pipe.release()) != 0 || video.data.empty() ||
        video.data.size() % 3888 || video.data.size() / 3888 > INT_MAX)
        throw runtime_error("ffmpeg failed to decode video");
    return video;
}

void write_shots(const fs::path &path, const imaging_result *result, float threshold) {
    const float *data;
    size_t count;
    check(imaging_result_get_vector(result, "probabilities", &data, &count));
    ofstream file(path);
    file.exceptions(ios::badbit | ios::failbit);
    file << setprecision(9) << "{\"threshold\":" << threshold << ",\"probabilities\":[";
    for (size_t i = 0; i < count; ++i) file << (i ? "," : "") << data[i];
    file << "],\"shots\":[";
    bool first = true, previous = false;
    auto append = [&](size_t start, size_t end) {
        file << (first ? "" : ",") << "[" << start << "," << end << "]";
        first = false;
    };
    size_t start = 0;
    for (size_t i = 0; i < count; ++i) {
        bool boundary = data[i] > threshold;
        if (previous && !boundary) start = i;
        if (!previous && boundary && i) append(start, i);
        previous = boundary;
    }
    if (!previous) append(start, count - 1);
    if (first) append(0, count - 1);
    file << "]}\n";
    file.close();
}

void write_classes(const fs::path &path, const imaging_model *model, const imaging_result *result) {
    const float *data;
    size_t count;
    check(imaging_result_get_vector(result, "class_probabilities", &data, &count));
    vector<size_t> ids(count);
    iota(ids.begin(), ids.end(), 0);
    stable_sort(ids.begin(), ids.end(), [&](size_t a, size_t b) { return data[a] > data[b]; });
    ofstream file(path);
    file.exceptions(ios::badbit | ios::failbit);
    file << setprecision(9) << "[";
    for (auto id : ids) {
        auto label = imaging_model_class_label(model, id);
        if (!label) throw runtime_error("missing class label");
        file << (id == ids.front() ? "" : ",") << "{\"class_id\":" << id << ",\"label\":" << quoted(label)
             << ",\"score\":" << data[id] << "}";
    }
    file << "]\n";
    file.close();
}

void save(const fs::path &dir, const Image &image, const imaging_model *model, const imaging_result *result,
          const string &task, float threshold) {
    fs::create_directories(dir);
    imaging_image mask_image{};
    auto mask = imaging_result_get_image(result, "mask", &mask_image) == IMAGING_OK ? mask_image.data : nullptr;
    auto require_new = [&](const char *name) {
        if (fs::exists(dir / name)) throw runtime_error("output exists: " + (dir / name).string());
    };
    if (task == "image.caption" || task == "video.caption") {
        const char *data;
        size_t size;
        check(imaging_result_get_text(result, "caption", &data, &size));
        require_new("caption.txt");
        ofstream file(dir / "caption.txt", ios::binary);
        file.write(data, size);
        file << '\n';
        file.close();
        if (!file) throw runtime_error("cannot write caption.txt");
        return;
    }
    if (task == "video.track_points" || task == "video.matte" || task == "video.reconstruct" ||
        task == "video.estimate" || task == "video.flow") {
        for (size_t i = 0; i < imaging_result_count(result); ++i)
            require_new((string(imaging_result_name(result, i)) + ".npy").c_str());
        for (size_t i = 0; i < imaging_result_count(result); ++i) {
            auto name = imaging_result_name(result, i);
            imaging_output_info info{};
            check(imaging_result_info(result, name, &info));
            if (info.format == IMAGING_F32_MATRIX) {
                imaging_matrix matrix{};
                check(imaging_result_get_matrix(result, name, &matrix));
                write_npy(dir / (string(name) + ".npy"), {matrix.data, matrix.cols, matrix.rows, 1}, info.format);
                continue;
            }
            imaging_map map{};
            check(imaging_result_get_map(result, name, &map));
            write_npy(dir / (string(name) + ".npy"), map);
        }
        return;
    }
    if (task == "video.classify") {
        require_new("classes.json");
        return write_classes(dir / "classes.json", model, result);
    }
    if (task == "video.detect_shots") {
        require_new("shots.json");
        return write_shots(dir / "shots.json", result, threshold);
    }
    if (task == "image.pose") {
        require_new("poses.json");
        require_new("openpose.png");
        imaging_map poses{};
        imaging_image canvas{};
        check(imaging_result_get_map(result, "poses", &poses));
        check(imaging_result_get_image(result, "image", &canvas));
        ofstream file(dir / "poses.json");
        file << setprecision(9) << '[';
        for (int i = 0; i < poses.height; ++i) {
            file << (i ? ",\n" : "\n") << "  {\"keypoints\":[";
            for (int j = 0; j < poses.width; ++j) {
                auto p = poses.data + 3 * (i * poses.width + j);
                file << (j ? ",[" : "[") << p[0] << ',' << p[1] << ',' << p[2] << ']';
            }
            file << "]}";
        }
        file << "\n]\n";
        file.close();
        if (!file) throw runtime_error("cannot write poses.json");
        write_png(dir / "openpose.png", image, canvas.data, PNG_FORMAT_RGB);
        return;
    }
    if (task == "image.landmark_face") {
        static constexpr const char *names[] = {
            "_neutral",         "browDownLeft",      "browDownRight",      "browInnerUp",
            "browOuterUpLeft",  "browOuterUpRight",  "cheekPuff",          "cheekSquintLeft",
            "cheekSquintRight", "eyeBlinkLeft",      "eyeBlinkRight",      "eyeLookDownLeft",
            "eyeLookDownRight", "eyeLookInLeft",     "eyeLookInRight",     "eyeLookOutLeft",
            "eyeLookOutRight",  "eyeLookUpLeft",     "eyeLookUpRight",     "eyeSquintLeft",
            "eyeSquintRight",   "eyeWideLeft",       "eyeWideRight",       "jawForward",
            "jawLeft",          "jawOpen",           "jawRight",           "mouthClose",
            "mouthDimpleLeft",  "mouthDimpleRight",  "mouthFrownLeft",     "mouthFrownRight",
            "mouthFunnel",      "mouthLeft",         "mouthLowerDownLeft", "mouthLowerDownRight",
            "mouthPressLeft",   "mouthPressRight",   "mouthPucker",        "mouthRight",
            "mouthRollLower",   "mouthRollUpper",    "mouthShrugLower",    "mouthShrugUpper",
            "mouthSmileLeft",   "mouthSmileRight",   "mouthStretchLeft",   "mouthStretchRight",
            "mouthUpperUpLeft", "mouthUpperUpRight", "noseSneerLeft",      "noseSneerRight"};
        require_new("face_landmarks.json");
        ofstream file(dir / "face_landmarks.json");
        file.exceptions(ios::badbit | ios::failbit);
        file << setprecision(9) << '[';
        if (imaging_result_count(result)) {
            imaging_matrix points{};
            const float *scores;
            size_t count;
            check(imaging_result_get_matrix(result, "landmarks", &points));
            check(imaging_result_get_vector(result, "blendshapes", &scores, &count));
            if (count != size(names)) throw runtime_error("unexpected blendshape count");
            file << R"({"landmarks":[)";
            for (int i = 0; i < points.rows; ++i) {
                auto p = points.data + 3 * i;
                file << (i ? ",[" : "[") << p[0] << ',' << p[1] << ',' << p[2] << ']';
            }
            file << R"(],"blendshapes":{)";
            for (size_t i = 0; i < count; ++i) file << (i ? "," : "") << '"' << names[i] << R"(":)" << scores[i];
            file << "}}";
        }
        file << "]\n";
        file.close();
        return;
    }
    if (task == "image.detect_face") {
        require_new("faces.json");
        const imaging_face *data;
        size_t count;
        check(imaging_result_get_faces(result, "faces", &data, &count));
        ofstream file(dir / "faces.json");
        file.exceptions(ios::badbit | ios::failbit);
        file << setprecision(9) << "[";
        for (size_t i = 0; i < count; ++i) {
            const auto &f = data[i];
            file << (i ? ",\n" : "\n") << "  {\"box\":[" << f.x0 << ',' << f.y0 << ',' << f.x1 << ',' << f.y1
                 << "],\"landmarks\":[";
            for (int j = 0; j < 5; ++j)
                file << (j ? ",[" : "[") << f.landmarks[j][0] << ',' << f.landmarks[j][1] << ']';
            file << "],\"score\":" << f.score << '}';
        }
        file << "\n]\n";
        file.close();
        return;
    }
    if (task == "image.detect" || (task == "image.segment" && !mask)) {
        require_new("detections.json");
        const imaging_detection *data;
        size_t count;
        check(imaging_result_get_detections(result, "detections", &data, &count));
        vector<string> masks;
        for (size_t i = 0; i < imaging_result_count(result); ++i) {
            string name = imaging_result_name(result, i);
            if (name == "detections") continue;
            require_new((name + ".png").c_str());
            masks.push_back(name);
        }
        ofstream file(dir / "detections.json");
        file.exceptions(ios::badbit | ios::failbit);
        file << setprecision(9) << "[";
        for (size_t i = 0; i < count; ++i) {
            const auto &d = data[i];
            file << (i ? ",\n" : "\n") << "  {\"box\":[" << d.x0 << ',' << d.y0 << ',' << d.x1 << ',' << d.y1
                 << "],\"class_id\":" << d.class_id << ",\"score\":" << d.score << '}';
        }
        file << "\n]\n";
        file.close();
        for (auto &name : masks) {
            check(imaging_result_get_image(result, name.c_str(), &mask_image));
            write_png(dir / (name + ".png"), image, mask_image.data, PNG_FORMAT_GRAY);
        }
        return;
    }
    if (task == "image.segment") {
        require_new("mask.png");
        write_png(dir / "mask.png", image, mask, PNG_FORMAT_GRAY);
        return;
    }
    if (task == "image.embed" || task == "video.embed" || task == "text.embed" || task == "image.quality") {
        string name = task == "image.quality" ? "score" : "embedding";
        auto file = name + ".npy";
        require_new(file.c_str());
        const float *data;
        size_t count;
        check(imaging_result_get_vector(result, name.c_str(), &data, &count));
        write_npy(dir / file, {data, int(count), 1, 1}, IMAGING_F32_VECTOR);
        return;
    }
    imaging_image output_image{};
    if (imaging_result_get_image(result, "image", &output_image) == IMAGING_OK) {
        require_new("image.png");
        if (mask) require_new("mask.png");
        write_png(dir / "image.png", {output_image.width, output_image.height, {}}, output_image.data,
                  output_image.format == IMAGING_GRAY8   ? PNG_FORMAT_GRAY
                  : output_image.format == IMAGING_RGBA8 ? PNG_FORMAT_RGBA
                                                         : PNG_FORMAT_RGB);
        if (mask) write_png(dir / "mask.png", image, mask, PNG_FORMAT_GRAY);
        return;
    }
    for (auto name : {"depth.npy", "depth.png", "points.npy", "intrinsics.json"}) require_new(name);
    imaging_depth_kind kind{};
    check(imaging_result_depth_kind(result, &kind));
    bool da3 = kind == IMAGING_DEPTH_RELATIVE_Z;
    if (da3) require_new("confidence.npy");
    if (mask)
        for (auto name : {"normal.npy", "mask.png", "normal.png"}) require_new(name);

    auto get = [&](const char *name) {
        imaging_map map{};
        check(imaging_result_get_map(result, name, &map));
        write_npy(dir / (string(name) + ".npy"), map);
        return map.data;
    };
    auto depth = get("depth");
    const float *normal = nullptr;
    if (mask) {
        normal = get("normal");
        write_png(dir / "mask.png", image, mask, PNG_FORMAT_GRAY);
    }
    if (da3) get("confidence");
    get("points");
    imaging_matrix intrinsics{};
    check(imaging_result_get_matrix(result, "intrinsics", &intrinsics));
    auto k = intrinsics.data;
    ofstream file;
    file.exceptions(ios::badbit | ios::failbit);
    file.open(dir / "intrinsics.json");
    file << setprecision(9) << "[";
    for (int i = 0; i < 9; i += 3) file << (i ? ",[" : "[") << k[i] << "," << k[i + 1] << "," << k[i + 2] << "]";
    file << "]\n";
    file.close();
    size_t count = size_t(image.w) * image.h;
    vector<uint8_t> gray(count), rgb(mask ? count * 3 : 0);
    float lo = INFINITY, hi = -INFINITY;
    for (size_t i = 0; i < count; ++i) {
        if ((mask && !mask[i]) || !isfinite(depth[i])) continue;
        lo = min(lo, depth[i]);
        hi = max(hi, depth[i]);
    }
    for (size_t i = 0; i < count; ++i) {
        if (mask && !mask[i]) continue;
        if (hi > lo && isfinite(depth[i])) gray[i] = lround((depth[i] - lo) / (hi - lo) * 255);
        if (!normal) continue;
        const float *n = normal + i * 3;
        if (isfinite(n[0]) && isfinite(n[1]) && isfinite(n[2]))
            for (int j = 0; j < 3; ++j) rgb[3 * i + j] = lround((clamp(n[j], -1.f, 1.f) + 1) * 127.5f);
    }
    write_png(dir / "depth.png", image, gray.data(), PNG_FORMAT_GRAY);
    if (normal) write_png(dir / "normal.png", image, rgb.data(), PNG_FORMAT_RGB);
}

int number(const string &s) {
    int n;
    auto end = s.data() + s.size();
    auto result = from_chars(s.data(), end, n);
    if (result.ec != errc() || result.ptr != end || n <= 0) throw invalid_argument("expected positive integer");
    return n;
}

template <class Process> void process_video(const fs::path &input, Process process, int limit = 0) {
    if (!fs::is_regular_file(input)) throw invalid_argument("expected a video file");
    auto stream = video_pipe("ffprobe -v error -select_streams V:0 -of csv=p=0 -show_entries "
                             "stream=width,height:stream_side_data=rotation ",
                             input, "");
    int w, h, rotation = 0;
    if (fscanf(stream.get(), "%d,%d,%d", &w, &h, &rotation) < 2 || stream.get_deleter()(stream.release()))
        throw runtime_error("invalid video dimensions");
    if (rotation % 180 == 90 || rotation % 180 == -90) swap(w, h);
    Image frame{};
    frame.allocate(w, h);
    imaging_image rgb{frame.data.data(), frame.data.size(), size_t(w) * 3, w, h, IMAGING_RGB8};
    auto decoder =
        video_pipe("ffmpeg -nostdin -v error -xerror -i ", input,
                   " -map 0:V:0 -fps_mode passthrough -s " + to_string(w) + "x" + to_string(h) +
                       (limit ? " -frames:v " + to_string(limit) : "") + " -pix_fmt rgb24 -f rawvideo pipe:1");
    int index = 0;
    while (size_t bytes = fread(frame.data.data(), 1, frame.data.size(), decoder.get())) {
        if (bytes != frame.data.size()) throw runtime_error("incomplete video frame");
        process(index++, rgb, frame);
    }
    if (ferror(decoder.get()) || decoder.get_deleter()(decoder.release()) || !index)
        throw runtime_error("ffmpeg failed to decode video");
}

imaging_frames sample_clip(const fs::path &input, Image &image, int limit = 16) {
    if (!fs::is_regular_file(input)) throw invalid_argument("expected a video file");
    auto probe = video_pipe("ffprobe -v error -select_streams V:0 -count_frames -show_entries stream=nb_read_frames "
                            "-of default=nw=1:nk=1 ",
                            input, "");
    char line[64];
    if (!fgets(line, sizeof(line), probe.get()) || probe.get_deleter()(probe.release()))
        throw runtime_error("cannot count video frames");
    int total = number(string(line, strcspn(line, "\r\n")));
    int count = min(limit, total), sampled = 0, decoded = 0;
    process_video(input, [&](int index, const imaging_image &, const Image &frame) {
        if (index >= total) throw runtime_error("video frame count changed");
        ++decoded;
        if (sampled == count || index != (2 * sampled + 1) * int64_t(total) / (2 * count)) return;
        if (!sampled) {
            image.w = frame.w;
            image.h = frame.h;
            image.data.reserve(frame.data.size() * count);
        }
        image.data.insert(image.data.end(), frame.data.begin(), frame.data.end());
        ++sampled;
    });
    if (decoded != total || sampled != count) throw runtime_error("video frame count changed");
    size_t row = size_t(image.w) * 3;
    return {image.data.data(), image.data.size(), row, row * image.h, image.w, image.h, count, IMAGING_FRAMES_RGB8};
}

imaging_frames decode_frames(const fs::path &input, Image &image, int limit = 0) {
    int count = 0;
    process_video(
        input,
        [&](int, const imaging_image &, const Image &frame) {
            image.w = frame.w;
            image.h = frame.h;
            image.data.insert(image.data.end(), frame.data.begin(), frame.data.end());
            ++count;
        },
        limit);
    size_t row = size_t(image.w) * 3;
    return {image.data.data(), image.data.size(), row, row * image.h, image.w, image.h, count, IMAGING_FRAMES_RGB8};
}

void segment_text(imaging_session *session, const fs::path &input, const fs::path &dir, const string &text, int limit,
                  int batch, int history, optional<float> threshold) {
    Image image{};
    auto frames = decode_frames(input, image, limit);
    int count = frames.count;
    imaging_request *req = nullptr;
    check(imaging_request_create_for_frames("video.segment", &frames, 1, &req));
    unique_ptr<imaging_request, decltype(&imaging_request_free)> request(req, imaging_request_free);
    check(imaging_request_set_text(req, text.data(), text.size()));
    check(imaging_request_set_int(req, "indexed_masks", 1));
    if (threshold) check(imaging_request_set_score_threshold(req, *threshold));
    if (batch) check(imaging_request_set_int(req, "grounding_batch", batch));
    if (history) {
        check(imaging_request_set_int(req, "pointer_history", history));
        check(imaging_request_set_int(req, "memory_history", min(7, history)));
    }
    cli::PendingFiles pending(dir);
    pending.require_new("tracks.json");
    imaging_result *r = nullptr;
    auto start = chrono::steady_clock::now();
    check(imaging_session_run(session, req, &r));
    double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
    unique_ptr<imaging_result, decltype(&imaging_result_free)> result(r, imaging_result_free);
    const imaging_mask_track *tracks;
    size_t n;
    check(imaging_result_get_tracks(r, "tracks", &tracks, &n));
    size_t mask_bytes = 0;
    for (size_t i = 0; i < n; ++i)
        if (!i || tracks[i].frame_index != tracks[i - 1].frame_index) mask_bytes += tracks[i].mask.size;
    vector<uint8_t> mask;
    if (limit)
        cout << "frames=" << count << " total_ms=" << ms << " fps=" << count * 1000 / ms
             << " weights_bytes=" << imaging_session_weight_memory(session)
             << " workspace_bytes=" << imaging_session_workspace_memory(session) << " input_bytes=" << frames.size
             << " mask_bytes=" << mask_bytes << "\n";
    ostringstream json;
    json.precision(9);
    json << "[";
    size_t i = 0;
    for (int f = 0; f < count; ++f) {
        if (f) json << ",";
        json << "{\"frame\":" << f << ",\"tracks\":[";
        for (size_t first = i; i < n && tracks[i].frame_index == f; ++i) {
            const auto &t = tracks[i];
            auto name = "mask-" + to_string(f) + "-" + to_string(t.track_id) + ".png";
            mask.resize(t.mask.size);
            for (size_t k = 0; k < mask.size(); ++k) mask[k] = t.mask.data[k] == i - first + 1 ? 255 : 0;
            write_png(pending.stage(name), image, mask.data(), PNG_FORMAT_GRAY);
            if (i != first) json << ",";
            json << "{\"track_id\":" << t.track_id << ",\"score\":" << t.score << ",\"mask\":\"" << name << "\"}";
        }
        json << "]}";
    }
    ofstream file(pending.stage("tracks.json"));
    file << json.str() << "]\n";
    file.close();
    if (!file) throw runtime_error("cannot write tracks.json");
    pending.publish();
}

void segment_video(imaging_session *session, const fs::path &input, const fs::path &dir,
                   const vector<array<int, 3>> &points, const array<int, 4> *box, const vector<array<int, 5>> &boxes,
                   int limit) {
    if (points.empty() && !box) throw invalid_argument("expected a point or box on frame 0");
    cli::PendingFiles pending(dir);
    size_t next = 0, peak = 0;
    int count = 0;
    double first = 0, total = 0;
    process_video(
        input,
        [&](int index, const imaging_image &rgb, const Image &frame) {
            imaging_request *req = nullptr;
            check(imaging_request_create_for_task("video.segment", &rgb, &req));
            unique_ptr<imaging_request, decltype(&imaging_request_free)> request(req, imaging_request_free);
            if (!index) {
                for (auto p : points) check(imaging_request_add_point(req, p[0], p[1], p[2]));
                if (box) check(imaging_request_set_box(req, (*box)[0], (*box)[1], (*box)[2], (*box)[3]));
            } else if (next < boxes.size() && boxes[next][0] == index) {
                auto b = boxes[next++];
                check(imaging_request_set_box(req, b[1], b[2], b[3], b[4]));
            }
            auto path = pending.stage("mask-" + to_string(index) + ".png");
            imaging_result *r = nullptr;
            auto start = chrono::steady_clock::now();
            check(imaging_session_run(session, req, &r));
            double ms = chrono::duration<double, milli>(chrono::steady_clock::now() - start).count();
            unique_ptr<imaging_result, decltype(&imaging_result_free)> result(r, imaging_result_free);
            if (!index) first = ms;
            total += ms;
            ++count;
            peak = max(peak, imaging_session_workspace_memory(session));
            imaging_image mask;
            check(imaging_result_get_image(r, "mask", &mask));
            write_png(path, frame, mask.data, PNG_FORMAT_GRAY);
        },
        limit);
    if (next != boxes.size()) throw invalid_argument("--rebox outside video");
    pending.publish();
    if (limit)
        cout << "frames=" << count << " first_ms=" << first
             << " next_mean_ms=" << (count > 1 ? (total - first) / (count - 1) : 0) << " fps=" << count * 1000 / total
             << " peak_workspace_bytes=" << peak << "\n";
}

void track_video(imaging_session *session, const fs::path &input, const fs::path &dir) {
    if (!fs::is_regular_file(input)) throw invalid_argument("expected a video file");
    cli::PendingFiles pending(dir);
    ofstream file(pending.stage("tracks.json"));
    file.exceptions(ios::failbit | ios::badbit);
    file << setprecision(9) << "[";
    process_video(input, [&](int index, const imaging_image &rgb, const Image &) {
        imaging_request *req = nullptr;
        check(imaging_request_create_for_task("image.detect", &rgb, &req));
        unique_ptr<imaging_request, decltype(&imaging_request_free)> request(req, imaging_request_free);
        check(imaging_request_set_score_threshold(req, .1f));
        imaging_result *r = nullptr;
        check(imaging_session_run(session, req, &r));
        unique_ptr<imaging_result, decltype(&imaging_result_free)> result(r, imaging_result_free);
        const imaging_detection *data;
        const imaging_track *tracks;
        size_t count, n;
        check(imaging_result_get_detections(r, "detections", &data, &count));
        check(imaging_session_update_tracks(session, data, count, &tracks, &n));
        if (index) file << ",";
        file << "{\"frame\":" << index << ",\"tracks\":[";
        for (size_t i = 0; i < n; ++i) {
            const auto &t = tracks[i];
            if (i) file << ",";
            file << "{\"track_id\":" << t.track_id << ",\"class_id\":" << t.class_id << ",\"score\":" << t.score
                 << ",\"box\":[" << t.x0 << "," << t.y0 << "," << t.x1 << "," << t.y1 << "]}";
        }
        file << "]}";
    });
    file << "]\n";
    file.close();
    pending.publish();
}

void interpolate_video(imaging_session *session, const fs::path &input, const fs::path &dir, const set<int> &cuts) {
    if (!fs::is_regular_file(input)) throw invalid_argument("expected a video file");
    auto output = dir / "video.avi";
    if (fs::exists(output)) throw runtime_error("output exists: " + output.string());
    string probe = "ffprobe -v error -select_streams V:0 -of csv=p=0 -show_entries ";
    auto stream =
        video_pipe(probe + "stream=width,height,r_frame_rate,time_base:stream_side_data=rotation ", input, "");
    int w, h, num, den, unit, base, rotation = 0;
    if (fscanf(stream.get(), "%d,%d,%d/%d,%d/%d,%d", &w, &h, &num, &den, &unit, &base, &rotation) < 6 ||
        stream.get_deleter()(stream.release()) || num <= 0 || num > INT_MAX / 2 || den <= 0 || unit <= 0 || base <= 0)
        throw runtime_error("invalid video dimensions or frame rate");
    if (rotation % 180 == 90 || rotation % 180 == -90) swap(w, h);
    Image current{}, following{};
    current.allocate(w, h);
    following.allocate(w, h);
    auto frames = video_pipe(probe + "frame=best_effort_timestamp,duration ", input, "");
    char line[256];
    double step = double(den) * base / (double(num) * unit);
    long long start = 0;
    double low = 0, high = 0;
    int count = 0;
    while (fgets(line, sizeof(line), frames.get())) {
        long long pts, duration;
        int fields = sscanf(line, "%lld,%lld", &pts, &duration);
        if (fields < 1) continue;
        if (!count) start = pts;
        double drift = (double(pts) - start) - count * step;
        low = min(low, drift);
        high = max(high, drift);
        if (high - low > 1.000001 || (fields == 2 && duration > 0 && abs(duration - step) > 1) || count == INT_MAX)
            throw invalid_argument("video.interpolate requires constant frame rate");
        ++count;
    }
    if (frames.get_deleter()(frames.release()) || !count) throw runtime_error("cannot read video timestamps");
    if (!cuts.empty() && *cuts.rbegin() >= count) throw invalid_argument("cut outside video");
    fs::create_directories(dir);
    struct PendingVideo {
        fs::path dir;
        ~PendingVideo() {
            error_code ec;
            fs::remove(dir / "video.avi", ec);
            fs::remove(dir, ec);
        }
    };
    auto temp = dir / ".video-tmp";
    if (!fs::create_directory(temp)) throw runtime_error("temporary directory exists: " + temp.string());
    PendingVideo pending{temp};
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN);
#endif
    auto decoder = video_pipe("ffmpeg -nostdin -v error -xerror -i ", input,
                              " -map 0:V:0 -fps_mode passthrough -pix_fmt rgb24 -f rawvideo pipe:1");
    auto encoder = video_pipe("ffmpeg -nostdin -n -v error -f rawvideo -pix_fmt rgb24 -s " + to_string(w) + "x" +
                                  to_string(h) + " -framerate " + to_string(num * 2) + "/" + to_string(den) +
                                  " -i pipe:0 -c:v ffv1 -pix_fmt bgr0 ",
                              temp / "video.avi", "", true);
    auto read = [&](Image &image) {
        if (fread(image.data.data(), 1, image.data.size(), decoder.get()) != image.data.size())
            throw runtime_error("incomplete video frame");
    };
    auto write = [&](const uint8_t *pixels) {
        if (fwrite(pixels, 1, current.data.size(), encoder.get()) != current.data.size())
            throw runtime_error("failed to write video frame");
    };
    read(current);
    for (int i = 0; i < count; ++i) {
        write(current.data.data());
        if (i + 1 < count) read(following);
        if (i + 1 == count || cuts.count(i + 1)) {
            write(current.data.data());
        } else {
            unique_ptr<imaging_request, decltype(&imaging_request_free)> request(frame_pair(current, following),
                                                                                 imaging_request_free);
            imaging_result *r = nullptr;
            check(imaging_session_run(session, request.get(), &r));
            unique_ptr<imaging_result, decltype(&imaging_result_free)> result(r, imaging_result_free);
            imaging_image image{};
            check(imaging_result_get_image(r, "image", &image));
            write(image.data);
        }
        swap(current, following);
    }
    if (fgetc(decoder.get()) != EOF || ferror(decoder.get()) || decoder.get_deleter()(decoder.release()) ||
        encoder.get_deleter()(encoder.release()))
        throw runtime_error("ffmpeg video conversion failed");
    if (fs::exists(output)) throw runtime_error("output exists: " + output.string());
    fs::rename(temp / "video.avi", output);
}

template <size_t N> array<int, N> coordinates(const string &value) {
    array<int, N> point{};
    auto p = value.data(), end = p + value.size();
    for (size_t i = 0; i < N; ++i) {
        auto result = from_chars(p, end, point[i]);
        p = result.ptr;
        if (result.ec != errc() || point[i] < 0 || (i + 1 < N ? p == end || *p != ',' : p != end))
            throw invalid_argument("invalid coordinates");
        if (i + 1 < N) ++p;
    }
    return point;
}

using Model = unique_ptr<imaging_model, decltype(&imaging_model_free)>;

struct Command {
    string model, input, output, mask_path, next_path, flow_path;
    optional<int> track_id;
    set<int> cuts;
    vector<array<int, 5>> boxes;
    optional<string> text;
    vector<array<int, 3>> points;
    array<int, 4> box{};
    vector<array<int, 4>> image_boxes;
    int pose_parts = 7;
    bool reconstruct = false;
    int noise_sigma = 0;
    int iterations = 0;
    int window = 0;
    int batch = 0, history = 0;
    bool has_box = false, track = false;
    bool verbose = false, fallback = false, refine = false;
    string backend = "cpu", device = "0", threads = "4";
    optional<float> threshold;
    optional<int> lower_bound, upper_bound, min_size;
    int crop_padding = -1, trimap_radius = 0, tokens = 0, refine_steps = -1, input_size = 0, benchmark = 0;

    template <class Char> bool parse(int argc, Char **argv);
    string select_task(const imaging_model *m) const;
    imaging_request *create_request(const string &task, Image &img, Image &next) const;
    void configure(const string &task, imaging_request *req, const Image &img, vector<uint8_t> &mask,
                   Model &flow_weights) const;
    void infer(const string &task, imaging_model *m, imaging_session *s, imaging_request *req, const Image &img) const;
    int run() const;
};

template <class Char> bool Command::parse(int argc, Char **argv) {
    auto argument = [&](int i) { return fs::path(argv[i]).string(); };
    for (int i = 1; i < argc; ++i) {
        string key = argument(i);
        if (key == "-h" || key == "--help") {
            cout << "imaging-cli -m model.gguf (-i video [--track [--text TEXT [--grounding-batch N] [--history N] | "
                    "--rebox INDEX,X0,Y0,X1,Y1] | --cut INDEX | --noise-sigma N | --reconstruct [--window N]] | -i "
                    "image [--next FILE] [--iterations 4|12] "
                    "[--text TEXT] | --text TEXT) "
                    "-o directory [--backend cpu|cuda|rocm|vulkan|metal] [--cpu-fallback] [--device N] [--threads N] "
                    "[--tokens N | --input-size N] [--refine-steps N] [--refine-foreground] [--point X,Y] "
                    "[--negative-point X,Y] [--box X0,Y0,X1,Y1] [--mask FILE [--trimap-radius N | --crop-padding N] | "
                    "--flow-model FILE --mask DIR [--track-id N]] "
                    "[--lower-bound N] [--upper-bound N] [--min-size N] "
                    "[--no-body] [--no-hands] [--no-face] [--score-threshold S] [--benchmark N] [--verbose]\n";
            return false;
        }
        if (key == "--no-body" || key == "--no-hands" || key == "--no-face") {
            pose_parts &= ~(key == "--no-body" ? 1 : key == "--no-hands" ? 2 : 4);
            continue;
        }
        if (key == "--reconstruct") {
            reconstruct = true;
            continue;
        }
        if (key == "--track") {
            track = true;
            continue;
        }
        if (key == "--cpu-fallback") {
            fallback = true;
            continue;
        }
        if (key == "--refine-foreground") {
            refine = true;
            continue;
        }
        if (key == "--verbose") {
            verbose = true;
            continue;
        }
        if (++i == argc) throw invalid_argument("missing value for " + key);
        if (key == "--text") {
            auto utf8 = fs::path(argv[i]).u8string();
            text.emplace(utf8.begin(), utf8.end());
            continue;
        }
        string value = argument(i);
        if (key == "-m" || key == "--model")
            model = value;
        else if (key == "-i" || key == "--input")
            input = value;
        else if (key == "-o" || key == "--output")
            output = value;
        else if (key == "--grounding-batch")
            batch = number(value);
        else if (key == "--history")
            history = number(value);
        else if (key == "--trimap-radius")
            trimap_radius = number(value);
        else if (key == "--crop-padding")
            crop_padding = value == "0" ? 0 : number(value);
        else if (key == "--rebox") {
            auto b = coordinates<5>(value);
            if (b[0] <= (boxes.empty() ? 0 : boxes.back()[0]))
                throw invalid_argument("--rebox requires increasing positive frame indices");
            boxes.push_back(b);
        } else if (key == "--cut")
            cuts.insert(number(value));
        else if (key == "--next")
            next_path = value;
        else if (key == "--flow-model")
            flow_path = value;
        else if (key == "--track-id")
            track_id = value == "0" ? 0 : number(value);
        else if (key == "--mask")
            mask_path = value;
        else if (key == "--point" || key == "--negative-point") {
            auto p = coordinates<2>(value);
            points.push_back({p[0], p[1], key == "--point"});
        } else if (key == "--box") {
            box = coordinates<4>(value);
            image_boxes.push_back(box);
            has_box = true;
        } else if (key == "--threads")
            threads = value;
        else if (key == "--refine-steps")
            refine_steps = value == "0" ? 0 : number(value);
        else if (key == "--tokens")
            tokens = number(value);
        else if (key == "--iterations")
            iterations = number(value);
        else if (key == "--noise-sigma")
            noise_sigma = number(value);
        else if (key == "--window")
            window = number(value);
        else if (key == "--input-size")
            input_size = number(value);
        else if (key == "--lower-bound")
            lower_bound = value == "0" ? 0 : number(value);
        else if (key == "--upper-bound")
            upper_bound = value == "0" ? 0 : number(value);
        else if (key == "--min-size")
            min_size = value == "0" ? 0 : number(value);
        else if (key == "--score-threshold") {
            float score;
            auto end = value.data() + value.size();
            auto parsed = from_chars(value.data(), end, score);
            if (parsed.ec != errc{} || parsed.ptr != end) throw invalid_argument("invalid score threshold");
            threshold = score;
        } else if (key == "--benchmark")
            benchmark = number(value);
        else if (key == "--backend")
            backend = value;
        else if (key == "--device")
            device = value;
        else
            throw invalid_argument("unknown option: " + key);
    }
    if (model.empty() || (input.empty() && !text) || output.empty())
        throw invalid_argument("required: -m, -i or --text, and -o");
    return true;
}

string Command::select_task(const imaging_model *m) const {
    bool pose = imaging_model_supports(m, "image.pose");
    if (!pose && (image_boxes.size() > 1 || pose_parts != 7))
        throw invalid_argument("multiple boxes and pose drawing options require image.pose");
    bool matte = imaging_model_supports(m, "video.matte");
    if (matte && input.empty()) throw invalid_argument("video.matte requires -i VIDEO");
    bool denoise = imaging_model_supports(m, "video.denoise");
    if (denoise && input.empty()) throw invalid_argument("video.denoise requires -i VIDEO");
    if (noise_sigma && !denoise) throw invalid_argument("--noise-sigma requires FastDVDnet");
    if (window && !reconstruct) throw invalid_argument("--window requires --reconstruct");
    if (reconstruct && (!imaging_model_supports(m, "video.reconstruct") || input.empty() || track))
        throw invalid_argument("--reconstruct requires DA3 Small video and -i VIDEO");
    bool inpaint = !flow_path.empty();
    if (inpaint && (!imaging_model_supports(m, "video.inpaint") || input.empty() || mask_path.empty() || track ||
                    !fs::is_directory(mask_path) || crop_padding >= 0))
        throw invalid_argument("video.inpaint requires LaMa or FGT, -i VIDEO, --flow-model FILE and --mask DIR");
    if (!inpaint && (track_id || string(imaging_model_architecture(m)) == "fgt-lafc"))
        throw invalid_argument("video.inpaint requires --flow-model");
    bool interpolate = imaging_model_supports(m, "video.interpolate");
    bool flow = imaging_model_supports(m, "video.flow");
    if (flow && (input.empty() || next_path.empty())) throw invalid_argument("video.flow requires -i and --next");
    if (!flow && !interpolate && !next_path.empty())
        throw invalid_argument("--next requires video.interpolate or video.flow");
    if (!cuts.empty() && (!interpolate || !next_path.empty()))
        throw invalid_argument("--cut requires video input for RIFE");
    bool segment = track && imaging_model_supports(m, "video.segment");
    if ((batch || history) && (!segment || string(imaging_model_architecture(m)) != "sam3.1-video"))
        throw invalid_argument("--grounding-batch and --history require SAM 3.1 --track");
    if (!segment && !boxes.empty()) throw invalid_argument("--rebox requires video.segment");
    if (track && !segment && !imaging_model_supports(m, "image.detect"))
        throw invalid_argument("--track requires RF-DETR or a SAM video model");
    if (track || (interpolate && next_path.empty())) {
        bool multiplex = segment && string(imaging_model_architecture(m)) == "sam3.1-video";
        if (multiplex && (input.empty() || !text || has_box || !points.empty() || !boxes.empty()))
            throw invalid_argument("SAM 3.1 --track requires only --text");
        if ((text && !multiplex) || (!segment && (has_box || !points.empty() || benchmark)) || !mask_path.empty() ||
            (threshold && !multiplex) || crop_padding >= 0 || trimap_radius || refine || refine_steps >= 0 || tokens ||
            input_size || lower_bound || upper_bound || min_size)
            throw invalid_argument("incompatible video options");
        return segment ? "video.segment" : track ? "image.detect" : "video.interpolate";
    }
    if (imaging_model_supports(m, "image.segment") && !text && !has_box && points.empty())
        throw invalid_argument("expected a point, box or text prompt");
    bool vitmatte = string(imaging_model_architecture(m)) == "vitmatte-small-composition-1k";
    if ((inpaint || imaging_model_supports(m, "image.inpaint") || vitmatte || matte) != !mask_path.empty())
        throw invalid_argument("--mask is required exclusively for LaMa, ViTMatte and MatAnyone2");
    string arch = imaging_model_architecture(m);
    bool moge = arch == "moge-2-vitl-normal" || arch == "moge-3-vitl";
    if (refine_steps >= 0 && arch != "moge-3-vitl") throw invalid_argument("--refine-steps requires MoGe-3");
    if ((moge && input_size) || (!moge && tokens)) throw invalid_argument("incompatible model parameter");
    if (reconstruct) return "video.reconstruct";
    if (inpaint) return "video.inpaint";
    if (input.empty()) return "text.embed";
    for (auto name :
         {"video.matte",    "video.denoise",       "video.interpolate",  "video.flow",     "video.caption",
          "video.classify", "video.embed",         "video.track_points", "video.estimate", "video.detect_shots",
          "image.caption",  "image.segment",       "image.inpaint",      "image.embed",    "image.matte",
          "image.pose",     "image.landmark_face", "image.detect_face",  "image.detect",   "image.lineart",
          "image.denoise",  "image.quality",       "image.dejpeg",       "image.colorize", "image.deblur",
          "image.upscale",  "image.estimate"})
        if (imaging_model_supports(m, name)) return name;
    throw invalid_argument("unsupported task");
}

imaging_request *Command::create_request(const string &task, Image &img, Image &next) const {
    imaging_request *req = nullptr;
    if (task == "video.interpolate" || task == "video.flow") {
        img = read_image(input, false);
        next = read_image(next_path, false);
        return frame_pair(img, next, task.c_str());
    }
    if (task == "text.embed") {
        if (!text) throw invalid_argument("text.embed requires --text");
        check(imaging_request_create_for_text(task.c_str(), text->data(), text->size(), &req));
    } else if (task.rfind("video.", 0) == 0) {
        imaging_frames frames{};
        if (task == "video.detect_shots") {
            if (threshold && !(*threshold >= 0 && *threshold <= 1)) throw invalid_argument("invalid score threshold");
            img = read_video(input);
            frames = {img.data.data(),    img.data.size(), 144, 3888, 48, 27, int(img.data.size() / 3888),
                      IMAGING_FRAMES_RGB8};
        } else if (task == "video.caption" || task == "video.embed") {
            frames = sample_clip(input, img, task == "video.caption" ? 6 : 16);
        } else {
            if (task == "video.track_points" && points.empty())
                throw invalid_argument("video.track_points requires --point X,Y");
            frames = decode_frames(input, img, task == "video.classify" ? 61 : 0);
        }
        check(imaging_request_create_for_frames(task.c_str(), &frames, 1, &req));
    } else {
        img = read_image(input, task == "image.matte");
        auto stride = img.data.size() / img.h;
        imaging_image rgb{img.data.data(), img.data.size(), stride,
                          img.w,           img.h,           stride == size_t(img.w) * 4 ? IMAGING_RGBA8 : IMAGING_RGB8};
        check(imaging_request_create_for_task(task.c_str(), &rgb, &req));
    }
    return req;
}

void Command::configure(const string &task, imaging_request *req, const Image &img, vector<uint8_t> &mask,
                        Model &flow_weights) const {
    if (iterations) check(imaging_request_set_int(req, "iterations", iterations));
    if (noise_sigma) check(imaging_request_set_int(req, "noise_sigma", noise_sigma));
    if (window) check(imaging_request_set_int(req, "window", window));
    if (!input.empty() && text) check(imaging_request_set_text(req, text->data(), text->size()));
    for (auto p : points)
        if (imaging_request_add_point(req, p[0], p[1], p[2])) throw invalid_argument(imaging_last_error());
    if (task == "image.pose") {
        check(imaging_request_set_int(req, "pose_parts", pose_parts));
        for (auto b : image_boxes) check(imaging_request_add_pose_box(req, b[0], b[1], b[2], b[3]));
    } else if (has_box && imaging_request_set_box(req, box[0], box[1], box[2], box[3]))
        throw invalid_argument(imaging_last_error());
    bool inpaint = task == "video.inpaint";
    if (inpaint || task == "video.denoise") {
        size_t size = size_t(img.w) * img.h;
        int count = int(img.data.size() / (3 * size));
        for (int i = 0; i < count; ++i) {
            auto path = fs::path(output) / ("frame-" + to_string(i) + ".png");
            if (fs::exists(path)) throw runtime_error("output exists: " + path.string());
        }
    }
    if (inpaint) {
        size_t size = size_t(img.w) * img.h;
        int count = int(img.data.size() / (3 * size));
        mask.resize(size * count);
        int found = 0;
        string suffix = track_id ? "-" + to_string(*track_id) + ".png" : ".png";
        for (int i = 0; i < count; ++i) {
            auto path = fs::path(mask_path) / ("mask-" + to_string(i) + suffix);
            if (track_id && !fs::exists(path)) continue;
            auto pixels = read_image(path.string(), false);
            if (pixels.w != img.w || pixels.h != img.h) throw invalid_argument("mask dimensions differ from video");
            for (size_t j = 0; j < size; ++j) {
                auto rgb = pixels.data.data() + 3 * j;
                if (rgb[0] != rgb[1] || rgb[0] != rgb[2]) throw invalid_argument("expected grayscale masks");
                mask[i * size + j] = rgb[0];
            }
            ++found;
        }
        if (!found) throw invalid_argument("track ID not found");
        if (fs::exists(fs::path(mask_path) / ("mask-" + to_string(count) + suffix)))
            throw invalid_argument("extra mask frames");
        imaging_frames masks{mask.data(), mask.size(), size_t(img.w), size, img.w, img.h, count, IMAGING_FRAMES_GRAY8};
        check(imaging_request_set_masks(req, &masks, 1));
        imaging_model *aux;
        check(imaging_model_load(flow_path.c_str(), &aux));
        flow_weights.reset(aux);
    } else if (!mask_path.empty()) {
        auto pixels = read_image(mask_path, false);
        mask.resize(size_t(pixels.w) * pixels.h);
        for (size_t i = 0; i < mask.size(); ++i) {
            auto p = pixels.data.data() + i * 3;
            if (p[0] != p[1] || p[1] != p[2]) throw invalid_argument("expected a grayscale mask");
            mask[i] = p[0];
        }
        imaging_image gray{mask.data(), mask.size(), size_t(pixels.w), pixels.w, pixels.h, IMAGING_GRAY8};
        if (imaging_request_set_mask(req, &gray)) throw invalid_argument(imaging_last_error());
    }
    if ((task != "video.detect_shots" && threshold && imaging_request_set_score_threshold(req, *threshold)) ||
        (crop_padding >= 0 && imaging_request_set_int(req, "crop_padding", crop_padding)) ||
        (trimap_radius && imaging_request_set_int(req, "trimap_radius", trimap_radius)) ||
        (refine && imaging_request_set_int(req, "refine_foreground", 1)) ||
        (refine_steps >= 0 && imaging_request_set_int(req, "refine_steps", refine_steps)) ||
        (tokens && imaging_request_set_int(req, "tokens", tokens)) ||
        (lower_bound && imaging_request_set_int(req, "lower_bound", *lower_bound)) ||
        (upper_bound && imaging_request_set_int(req, "upper_bound", *upper_bound)) ||
        (min_size && imaging_request_set_int(req, "min_size", *min_size)) ||
        (input_size && imaging_request_set_int(req, "input_size", input_size)))
        throw invalid_argument(imaging_last_error());
}

void Command::infer(const string &task, imaging_model *m, imaging_session *s, imaging_request *req,
                    const Image &img) const {
    bool denoise = task == "video.denoise", matte = task == "video.matte";
    bool inpaint = task == "video.inpaint", flow = task == "video.flow";
    vector<double> times;
    struct FrameTiming {
        chrono::steady_clock::time_point start;
        float fraction;
        double ms = 0;
    } timing{};
    if ((denoise || matte) && benchmark) {
        timing.fraction = 1.f / (img.data.size() / (size_t(img.w) * img.h * 3));
        check(imaging_request_set_progress_callback(
            req,
            [](float fraction, void *data) {
                auto &t = *static_cast<FrameTiming *>(data);
                if (fraction >= t.fraction && !t.ms)
                    t.ms = chrono::duration<double, milli>(chrono::steady_clock::now() - t.start).count();
            },
            &timing));
    }
    double first_ms = 0;
    for (int i = 0;; ++i) {
        imaging_result *r = nullptr;
        auto start = chrono::steady_clock::now();
        timing.start = start;
        check(imaging_session_run(s, req, &r));
        auto end = chrono::steady_clock::now();
        unique_ptr<imaging_result, decltype(&imaging_result_free)> result(r, imaging_result_free);
        double ms = chrono::duration<double, milli>(end - start).count();
        if (i == 0)
            first_ms = ms;
        else
            times.push_back(ms);
        if (i == benchmark) {
            if (inpaint || denoise) {
                imaging_frames frames{};
                check(imaging_result_get_frames(r, "frames", &frames));
                fs::create_directories(output);
                for (int j = 0; j < frames.count; ++j) {
                    auto path = fs::path(output) / ("frame-" + to_string(j) + ".png");
                    write_png(path, img, frames.data + j * frames.frame_stride, PNG_FORMAT_RGB);
                }
            } else
                save(output, img, m, r, task, threshold.value_or(.5f));
            break;
        }
    }
    if (benchmark) {
        sort(times.begin(), times.end());
        double median = (times[(benchmark - 1) / 2] + times[benchmark / 2]) / 2;
        if (denoise || matte) cout << "first_frame_ms=" << timing.ms << " ";
        if (flow) cout << "first_ms=" << first_ms << " pairs_per_second=" << 1000 / median << " ";
        if (task.rfind("video.", 0) == 0 && !flow && task != "video.detect_shots" && task != "video.interpolate") {
            size_t count = img.data.size() / (size_t(img.w) * img.h * 3);
            if (task == "video.classify") count = (count + 3) / 4;
            cout << "frames=" << count << " first_ms=" << first_ms << " fps=" << count * 1000 / median << " ";
        }
        cout << backend << " device=" << device << " " << img.w << "x" << img.h << " runs=" << benchmark
             << " min/mean/max_ms=" << times.front() << "/" << accumulate(times.begin(), times.end(), 0.) / benchmark
             << "/" << times.back() << " median_ms=" << median << " weights_bytes=" << imaging_session_weight_memory(s)
             << " workspace_bytes=" << imaging_session_workspace_memory(s) << "\n";
    }
}

int Command::run() const {
    unique_ptr<imaging_options, decltype(&imaging_options_free)> opts(imaging_options_create(), imaging_options_free);
    if (!opts) throw bad_alloc();
    if (imaging_options_set(opts.get(), "backend", backend.c_str()) ||
        imaging_options_set(opts.get(), "threads", threads.c_str()) ||
        imaging_options_set(opts.get(), "device", device.c_str()) || tokens > 3600)
        throw invalid_argument("invalid backend, device, threads or tokens");
    check(imaging_options_set(opts.get(), "cpu_fallback", fallback ? "true" : "false"));
    if (verbose) {
        imaging_log_set([](int, const char *message, void *) { fputs(message, stderr); }, nullptr);
        cerr << "backend=" << backend << " device=" << device << '\n';
    }
    imaging_model *m = nullptr;
    check(imaging_model_load(model.c_str(), &m));
    unique_ptr<imaging_model, decltype(&imaging_model_free)> weights(m, imaging_model_free);
    auto task = select_task(m);
    if (track || (task == "video.interpolate" && next_path.empty())) {
        imaging_session *session = nullptr;
        check(imaging_session_create(m, opts.get(), &session));
        unique_ptr<imaging_session, decltype(&imaging_session_free)> owner(session, imaging_session_free);
        if (task == "video.segment" && text)
            segment_text(session, input, output, *text, benchmark, batch, history, threshold);
        else if (task == "video.segment")
            segment_video(session, input, output, points, has_box ? &box : nullptr, boxes, benchmark);
        else if (track)
            track_video(session, input, output);
        else
            interpolate_video(session, input, output, cuts);
        return 0;
    }
    Image img{}, next{};
    vector<uint8_t> mask;
    Model flow_weights(nullptr, imaging_model_free);
    auto req = create_request(task, img, next);
    unique_ptr<imaging_request, decltype(&imaging_request_free)> request(req, imaging_request_free);
    configure(task, req, img, mask, flow_weights);
    if (verbose) cerr << "architecture=" << imaging_model_architecture(m) << '\n';
    imaging_session *s = nullptr;
    check(imaging_session_create(m, opts.get(), &s));
    unique_ptr<imaging_session, decltype(&imaging_session_free)> session(s, imaging_session_free);
    if (flow_weights) check(imaging_session_set_flow_model(s, flow_weights.get()));
    infer(task, m, s, req, img);
    return 0;
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t **argv) try {
#else
int main(int argc, char **argv) try {
#endif
    Command command;
    return command.parse(argc, argv) ? command.run() : 0;
} catch (const invalid_argument &e) {
    cerr << e.what() << '\n';
    return 2;
} catch (const exception &e) {
    cerr << e.what() << '\n';
    return 1;
}
