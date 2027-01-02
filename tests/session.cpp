#include "imaging.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <thread>
#include <vector>

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (!(condition)) {                                                                                            \
            std::fprintf(stderr, "%s: %s\n", #condition, imaging_last_error());                                        \
            return 1;                                                                                                  \
        }                                                                                                              \
    } while (0)

struct Progress {
    imaging_request *request;
    float stop, last = -1;
    bool valid = true, intermediate = false, half = false;

    static void update(float fraction, void *data) {
        auto &p = *static_cast<Progress *>(data);
        p.valid &= fraction > p.last && fraction <= 1 && (p.last >= 0 || fraction == 0);
        p.last = fraction;
        p.intermediate |= fraction > .1f && fraction < .9f;
        p.half |= fraction == .5f;
        if (fraction >= p.stop) {
            std::thread cancel(imaging_request_cancel, p.request);
            cancel.join();
        }
    }
};

static int compare(const imaging_result *a, const imaging_result *b) {
    CHECK(imaging_result_count(a) == imaging_result_count(b));
    for (size_t i = 0; i < imaging_result_count(a); ++i) {
        const char *name = imaging_result_name(a, i);
        CHECK(!std::strcmp(name, imaging_result_name(b, i)));
        imaging_output_info x, y;
        CHECK(imaging_result_info(a, name, &x) == IMAGING_OK);
        CHECK(imaging_result_info(b, name, &y) == IMAGING_OK);
        CHECK(x.format == y.format && x.width == y.width && x.height == y.height && x.channels == y.channels);
        if (x.format == IMAGING_UTF8) {
            const char *m, *n;
            size_t u, v;
            CHECK(!std::strcmp(name, "caption"));
            CHECK(imaging_result_get_text(a, "image", &m, &u) == IMAGING_ERR_NOT_AVAILABLE);
            CHECK(imaging_result_get_text(a, name, &m, &u) == IMAGING_OK);
            CHECK(imaging_result_get_text(b, name, &n, &v) == IMAGING_OK);
            CHECK(u == v && u == size_t(x.width) && std::strlen(m) == u && !std::memcmp(m, n, u + 1));
        } else if (x.format == IMAGING_FRAMES_RGB8) {
            imaging_frames u, v;
            CHECK(imaging_result_get_frames(a, name, &u) == IMAGING_OK);
            CHECK(imaging_result_get_frames(b, name, &v) == IMAGING_OK);
            CHECK(u.count == v.count && u.size == v.size && !std::memcmp(u.data, v.data, u.size));
        } else if (x.format == IMAGING_TRACKS) {
            const imaging_mask_track *m, *n;
            size_t u, v;
            CHECK(imaging_result_get_tracks(a, name, &m, &u) == IMAGING_OK);
            CHECK(imaging_result_get_tracks(b, name, &n, &v) == IMAGING_OK);
            CHECK(u == v && u == size_t(x.width));
            if (!u) CHECK(!m && !n);
            for (size_t j = 0; j < u; ++j) {
                CHECK(m[j].frame_index == n[j].frame_index && m[j].track_id == n[j].track_id &&
                      m[j].score == n[j].score);
                CHECK(m[j].mask.size == n[j].mask.size && !std::memcmp(m[j].mask.data, n[j].mask.data, m[j].mask.size));
            }
        } else if (x.format == IMAGING_FACES) {
            const imaging_face *m, *n;
            size_t u, v;
            CHECK(imaging_result_get_faces(a, name, &m, &u) == IMAGING_OK);
            CHECK(imaging_result_get_faces(b, name, &n, &v) == IMAGING_OK);
            CHECK(u == v && u == size_t(x.width) && u > 0 && !std::memcmp(m, n, u * sizeof(*m)));
        } else if (x.format == IMAGING_DETECTIONS) {
            const imaging_detection *m, *n;
            size_t u, v;
            CHECK(imaging_result_get_detections(a, name, &m, &u) == IMAGING_OK);
            CHECK(imaging_result_get_detections(b, name, &n, &v) == IMAGING_OK);
            CHECK(u == v && u == size_t(x.width) && u > 0 && !std::memcmp(m, n, u * sizeof(*m)));
        } else if (x.format == IMAGING_F32_MAP) {
            imaging_map m, n;
            CHECK(imaging_result_get_map(a, name, &m) == IMAGING_OK);
            CHECK(imaging_result_get_map(b, name, &n) == IMAGING_OK);
            CHECK(m.width == x.width && m.height == x.height && m.channels == x.channels);
            CHECK(n.width == y.width && n.height == y.height && n.channels == y.channels);
            CHECK(!std::memcmp(m.data, n.data, size_t(x.width) * x.height * x.channels * sizeof(float)));
        } else if (x.format == IMAGING_F32_VECTOR) {
            float scale, bias, other_scale, other_bias;
            CHECK(imaging_result_get_logit_params(a, nullptr, &bias) == IMAGING_ERR_INVALID_ARGUMENT);
            CHECK(imaging_result_get_logit_params(a, &scale, nullptr) == IMAGING_ERR_INVALID_ARGUMENT);
            auto status = imaging_result_get_logit_params(a, &scale, &bias);
            CHECK(status == IMAGING_OK || status == IMAGING_ERR_NOT_AVAILABLE);
            CHECK(imaging_result_get_logit_params(b, &other_scale, &other_bias) == status);
            if (status == IMAGING_OK) CHECK(scale == other_scale && bias == other_bias);
            const float *m, *n;
            size_t u, v;
            CHECK(imaging_result_get_vector(a, name, &m, &u) == IMAGING_OK);
            CHECK(imaging_result_get_vector(b, name, &n, &v) == IMAGING_OK);
            CHECK(u == v && u == size_t(x.width) && !std::memcmp(m, n, u * sizeof(float)));
        } else if (x.format == IMAGING_F32_MATRIX) {
            imaging_matrix m, n;
            CHECK(imaging_result_get_matrix(a, name, &m) == IMAGING_OK);
            CHECK(imaging_result_get_matrix(b, name, &n) == IMAGING_OK);
            CHECK(m.rows == x.height && m.cols == x.width && n.rows == x.height && n.cols == x.width);
            CHECK(!std::memcmp(m.data, n.data, m.rows * m.cols * sizeof(float)));
        } else {
            float scale, bias;
            CHECK(imaging_result_get_logit_params(a, &scale, &bias) == IMAGING_ERR_NOT_AVAILABLE);
            imaging_image m, n;
            CHECK(imaging_result_get_image(a, name, &m) == IMAGING_OK);
            CHECK(imaging_result_get_image(b, name, &n) == IMAGING_OK);
            CHECK(m.format == x.format && m.width == x.width && m.height == x.height);
            CHECK(n.format == y.format && n.width == y.width && n.height == y.height);
            CHECK(m.stride == size_t(x.width) * x.channels && n.stride == m.stride);
            CHECK(m.size == m.stride * m.height);
            CHECK(m.size == n.size && !std::memcmp(m.data, n.data, m.size));
        }
    }
    return 0;
}

static int lifecycle(const char *path, imaging_options *options, imaging_model *&model, imaging_session *&session,
                     imaging_request *request, bool cpu, bool tiled, imaging_model *flow = nullptr) {
    imaging_result *result = nullptr;
    imaging_request_cancel(request);
    CHECK(imaging_session_run(session, request, &result) == IMAGING_ERR_CANCELLED && !result);
    imaging_request_reset_cancel(request);
    bool halfway = tiled || !std::strcmp(imaging_model_architecture(model), "moge-3-vitl");
    Progress progress{request, halfway ? .5f : .11f};
    CHECK(imaging_request_set_progress_callback(request, Progress::update, &progress) == IMAGING_OK);
    CHECK(imaging_session_run(session, request, &result) == IMAGING_ERR_CANCELLED && !result);
    CHECK(progress.valid && progress.last < 1 && (!halfway || progress.half));
    if (cpu && !tiled) CHECK(progress.intermediate && progress.last < .9f);
    CHECK(imaging_session_run(session, request, &result) == IMAGING_ERR_CANCELLED && !result);
    imaging_request_reset_cancel(request);
    progress = {request, 2};
    imaging_result *reference = nullptr;
    CHECK(imaging_session_run(session, request, &reference) == IMAGING_OK);
    CHECK(progress.valid && progress.last == 1 && (!halfway || progress.half));
    CHECK(imaging_request_set_progress_callback(request, nullptr, nullptr) == IMAGING_OK);
    for (int i = 0; i < 3; ++i) {
        if (i != 0) {
            imaging_session_free(session);
            if (i == 2) {
                imaging_model_free(model);
                CHECK(imaging_model_load(path, &model) == IMAGING_OK);
            }
            CHECK(imaging_session_create(model, options, &session) == IMAGING_OK);
            if (flow) CHECK(imaging_session_set_flow_model(session, flow) == IMAGING_OK);
        }
        CHECK(imaging_session_run(session, request, &result) == IMAGING_OK);
        CHECK(compare(reference, result) == 0);
        imaging_result_free(result);
    }
    imaging_result_free(reference);
    return 0;
}

int main(int argc, char **argv) {
    CHECK(argc >= 2 && argc <= 6);
    std::unique_ptr<imaging_options, decltype(&imaging_options_free)> options(imaging_options_create(),
                                                                              imaging_options_free);
    CHECK(options);
    if (argc > 2) CHECK(imaging_options_set(options.get(), "backend", argv[2]) == IMAGING_OK);
    if (argc > 3) CHECK(imaging_options_set(options.get(), "device", argv[3]) == IMAGING_OK);
    imaging_model *model = nullptr;
    CHECK(imaging_model_load(argv[1], &model) == IMAGING_OK);
    imaging_session *session = nullptr;
    CHECK(imaging_session_create(model, options.get(), &session) == IMAGING_OK);
    if (!imaging_model_supports(model, "image.detect"))
        CHECK(imaging_session_set_track_params(session, .5f, 30) == IMAGING_ERR_INVALID_ARGUMENT);
    auto verify = [&](imaging_request *request, bool tiled = false) {
        bool cpu = argc < 3 || !std::strcmp(argv[2], "cpu");
        return lifecycle(argv[1], options.get(), model, session, request, cpu, tiled);
    };
    if (imaging_model_supports(model, "video.inpaint") &&
        (argc == 5 || !imaging_model_supports(model, "image.inpaint"))) {
        CHECK(argc == 5);
        imaging_model *flow = nullptr;
        CHECK(imaging_model_load(argv[4], &flow) == IMAGING_OK);
        constexpr int w = 25, h = 17, row = 80, stride = row * h + 3, plane = 29 * h + 1;
        std::vector<uint8_t> pixels(2 * stride), holes(2 * plane);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 37);
        holes[29 * 8 + 12] = holes[plane + 29 * 8 + 12] = 255;
        imaging_frames rgb{pixels.data(), pixels.size(), row, stride, w, h, 2, IMAGING_FRAMES_RGB8};
        imaging_frames masks{holes.data(), holes.size(), 29, plane, w, h, 2, IMAGING_FRAMES_GRAY8};
        imaging_request *req;
        CHECK(imaging_request_create_for_frames("video.inpaint", &rgb, 1, &req) == IMAGING_OK);
        imaging_result *a, *b;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_ERR_INVALID_ARGUMENT && !a);
        CHECK(imaging_request_set_masks(req, &masks, 1) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &a) == IMAGING_ERR_INVALID_ARGUMENT && !a);
        CHECK(imaging_session_set_flow_model(session, model) == IMAGING_ERR_INVALID_ARGUMENT);
        CHECK(imaging_session_set_flow_model(session, flow) == IMAGING_OK);
        CHECK(lifecycle(argv[1], options.get(), model, session, req, false, false, flow) == 0);
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        imaging_request_free(req);
        imaging_frames split[] = {rgb, rgb}, ms[] = {masks, masks};
        split[0].count = split[1].count = ms[0].count = ms[1].count = 1;
        split[1].data += stride;
        split[1].size -= stride;
        ms[1].data += plane;
        ms[1].size -= plane;
        CHECK(imaging_request_create_for_frames("video.inpaint", split, 2, &req) == IMAGING_OK);
        CHECK(imaging_request_set_masks(req, ms, 2) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(compare(a, b) == 0);
        imaging_result_free(b);
        std::fill(holes.begin(), holes.end(), 0);
        CHECK(imaging_request_set_int(req, "iterations", 4) == IMAGING_OK);
        if (!std::strcmp(imaging_model_architecture(flow), "raft-small")) {
            CHECK(imaging_session_run(session, req, &b) == IMAGING_ERR_INVALID_ARGUMENT && !b);
            CHECK(imaging_request_set_int(req, "iterations", 12) == IMAGING_OK);
        }
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        imaging_request_free(req);
        if (!std::strcmp(imaging_model_architecture(model), "fgt-lafc")) {
            constexpr int cols = 864, lines = 96, count = 3, size = cols * lines;
            std::vector<uint8_t> scene(size * 3), clip, occluder(size * count);
            uint32_t seed = 1;
            for (int y = 0; y < lines; ++y)
                for (int x = 0; x < cols * 3; ++x) {
                    int cell = y / 4 * 4 * cols * 3 + x / 12 * 12 + x % 3;
                    if (y % 4 == 0 && x / 3 % 4 == 0) seed = seed * 1664525 + 1013904223;
                    scene[y * cols * 3 + x] =
                        y * cols * 3 + x == cell ? uint8_t(104 + (seed >> (24 - 8 * (x % 3))) % 48) : scene[cell];
                }
            for (int t = 0; t < count; ++t) {
                clip.insert(clip.end(), scene.begin(), scene.end());
                for (int y = 28; y < 68; ++y)
                    for (int x = 0; x < 40; ++x) {
                        int i = (t * lines + y) * cols + 120 + t * 160 + x;
                        occluder[i] = 1;
                        std::fill_n(clip.begin() + 3 * i, 3, uint8_t(255));
                    }
            }
            imaging_frames moving{clip.data(), clip.size(), cols * 3, size * 3,
                                  cols,        lines,       count,    IMAGING_FRAMES_RGB8};
            imaging_frames hole{occluder.data(), occluder.size(), cols, size, cols, lines, count, IMAGING_FRAMES_GRAY8};
            CHECK(imaging_request_create_for_frames("video.inpaint", &moving, 1, &req) == IMAGING_OK);
            CHECK(imaging_request_set_masks(req, &hole, 1) == IMAGING_OK);
            imaging_result *restored;
            CHECK(imaging_session_run(session, req, &restored) == IMAGING_OK);
            imaging_request_free(req);
            imaging_frames output;
            CHECK(imaging_result_get_frames(restored, "frames", &output) == IMAGING_OK);
            double error = 0;
            for (size_t i = 0; i < clip.size(); ++i)
                if (occluder[i / 3]) error += std::abs(output.data[i] - scene[i % scene.size()]);
            error /= 3. * 40 * 40 * count;
            std::printf("restored background MAE %.2f\n", error);
            CHECK(error < 2);
            imaging_result_free(restored);
        }
        CHECK(imaging_trim_pools(session) == IMAGING_OK);
        imaging_session_free(session);
        imaging_model_free(flow);
        imaging_model_free(model);
        imaging_frames out, empty;
        CHECK(imaging_result_get_frames(a, "frames", &out) == IMAGING_OK);
        CHECK(imaging_result_get_frames(b, "frames", &empty) == IMAGING_OK);
        CHECK(out.count == 2 && out.width == w && out.height == h && out.size == 6 * w * h);
        for (int t = 0; t < 2; ++t)
            for (int y = 0; y < h; ++y)
                for (int x = 0; x < w; ++x) {
                    auto src = pixels.data() + t * stride + y * row + 3 * x;
                    auto offset = ((t * h + y) * w + x) * 3;
                    CHECK(!std::memcmp(empty.data + offset, src, 3));
                    if (std::abs(x - 12) + std::abs(y - 8) > 4) CHECK(!std::memcmp(out.data + offset, src, 3));
                }
        imaging_result_free(a);
        imaging_result_free(b);
        return 0;
    }
    if (imaging_model_supports(model, "video.matte")) {
        constexpr int row = 199, stride = row * 49 + 7;
        std::vector<uint8_t> pixels(2 * stride), mask(70 * 49, 0);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), row, stride, 65, 49, 1, IMAGING_FRAMES_RGB8};
        imaging_frames chunks[] = {frames, frames};
        chunks[1].data += stride;
        chunks[1].size = stride;
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.matte", chunks, 2, &req) == IMAGING_OK);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_ERR_INVALID_ARGUMENT && !reference);
        imaging_image gray{mask.data(), mask.size(), 70, 65, 49, IMAGING_GRAY8};
        CHECK(imaging_request_set_mask(req, &gray) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        CHECK(imaging_result_count(reference) == 2 && !imaging_result_name(reference, 2));
        imaging_map saved{};
        CHECK(imaging_result_get_map(reference, "depth_0", &saved) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(reference, "alpha_2", &saved) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(reference, "alpha_0", &saved) == IMAGING_OK);
        CHECK(saved.width == 65 && saved.height == 49 && saved.channels == 1);
        std::vector<float> copy(saved.data, saved.data + 65 * 49);
        std::fill(mask.begin(), mask.end(), 255);
        CHECK(verify(req, true) == 0);
        imaging_result *other = nullptr;
        CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
        imaging_map changed{};
        CHECK(imaging_result_get_map(other, "alpha_0", &changed) == IMAGING_OK);
        CHECK(std::memcmp(saved.data, changed.data, copy.size() * sizeof(float)));
        CHECK(imaging_result_get_map(other, "alpha_1", &changed) == IMAGING_OK);
        imaging_result_free(other);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(copy.begin(), copy.end(), saved.data));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.denoise")) {
        constexpr int row = 61, stride = row * 13 + 7;
        std::vector<uint8_t> pixels(2 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        imaging_frames frames{pixels.data(), pixels.size(), row, stride, 19, 13, 2, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.denoise", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req, true) == 0);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        imaging_frames saved{};
        CHECK(imaging_result_get_frames(reference, "frames", &saved) == IMAGING_OK);
        CHECK(saved.count == 2 && saved.size == 2 * 19 * 13 * 3);
        std::vector<uint8_t> copy(saved.data, saved.data + saved.size);
        frames.count = 1;
        imaging_frames chunks[] = {frames, frames};
        chunks[1].data += stride;
        chunks[1].size = stride;
        CHECK(imaging_request_create_for_frames("video.denoise", chunks, 2, &req) == IMAGING_OK);
        for (int i = 0; i < 3; ++i) {
            if (i == 1) CHECK(imaging_request_set_int(req, "noise_sigma", 5) == IMAGING_OK);
            if (i == 2) {
                CHECK(imaging_request_set_int(req, "noise_sigma", 30) == IMAGING_OK);
                std::fill(pixels.begin(), pixels.end(), 0);
            }
            imaging_result *other = nullptr;
            CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
            imaging_frames out{};
            CHECK(imaging_result_get_frames(other, "frames", &out) == IMAGING_OK && out.size == saved.size);
            if (i == 0)
                CHECK(compare(reference, other) == 0);
            else
                CHECK(std::memcmp(out.data, saved.data, saved.size));
            imaging_result_free(other);
        }
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(imaging_result_count(reference) == 1 && std::equal(copy.begin(), copy.end(), saved.data));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.flow")) {
        constexpr int stride = 300 * 57 + 11;
        std::vector<uint8_t> pixels(2 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 300, stride, 99, 57, 2, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.flow", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        CHECK(imaging_result_count(reference) == 2 && !imaging_result_name(reference, 2));
        imaging_map x{};
        CHECK(imaging_result_get_map(reference, "depth", &x) == IMAGING_ERR_NOT_AVAILABLE);
        for (int i : {0, 1}) {
            auto name = i ? "flow_y" : "flow_x";
            CHECK(!std::strcmp(imaging_result_name(reference, i), name));
            imaging_output_info info{};
            CHECK(imaging_result_info(reference, name, &info) == IMAGING_OK && info.format == IMAGING_F32_MAP);
            CHECK(imaging_result_get_map(reference, name, &x) == IMAGING_OK);
            CHECK(x.width == 99 && x.height == 57 && x.channels == 1);
        }
        std::vector<float> saved(x.data, x.data + 99 * 57);
        CHECK(imaging_request_create_for_frames("video.flow", &frames, 1, &req) == IMAGING_OK);
        imaging_result *updated = nullptr;
        CHECK(imaging_request_set_int(req, "iterations", 4) == IMAGING_OK);
        if (!std::strcmp(imaging_model_architecture(model), "raft-small")) {
            CHECK(imaging_session_run(session, req, &updated) == IMAGING_ERR_INVALID_ARGUMENT && !updated);
        } else {
            CHECK(imaging_session_run(session, req, &updated) == IMAGING_OK);
            CHECK(compare(reference, updated) == 0);
            imaging_result_free(updated);
            CHECK(imaging_request_set_int(req, "iterations", 12) == IMAGING_OK);
            CHECK(imaging_session_run(session, req, &updated) == IMAGING_OK);
            imaging_map changed{};
            CHECK(imaging_result_get_map(updated, "flow_y", &changed) == IMAGING_OK);
            CHECK(std::memcmp(saved.data(), changed.data, saved.size() * sizeof(float)));
            imaging_result_free(updated);
        }
        imaging_request_free(req);
        frames.count = 1;
        imaging_frames pair[] = {frames, frames};
        for (int i : {0, 1}) {
            pair[1].data = pixels.data() + i * stride;
            pair[1].size = stride;
            CHECK(imaging_request_create_for_frames("video.flow", pair, 2, &req) == IMAGING_OK);
            imaging_result *other = nullptr;
            CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
            if (i)
                CHECK(compare(reference, other) == 0);
            else {
                imaging_map changed{};
                CHECK(imaging_result_get_map(other, "flow_y", &changed) == IMAGING_OK);
                CHECK(std::memcmp(saved.data(), changed.data, saved.size() * sizeof(float)));
            }
            imaging_request_free(req);
            imaging_result_free(other);
        }
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(saved.begin(), saved.end(), x.data));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.interpolate")) {
        constexpr int row = 300, stride = row * 57 + 11;
        std::vector<uint8_t> pixels(2 * stride);
        std::fill(pixels.begin() + stride, pixels.end(), 255);
        imaging_frames frames{pixels.data(), pixels.size(), row, stride, 99, 57, 2, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.interpolate", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        imaging_image rgb{};
        CHECK(imaging_result_get_image(reference, "image", &rgb) == IMAGING_OK);
        CHECK(rgb.width == 99 && rgb.height == 57 && rgb.format == IMAGING_RGB8);
        std::vector<uint8_t> saved(rgb.data, rgb.data + rgb.size);
        frames.count = 1;
        imaging_frames pair[] = {frames, frames};
        for (int i : {0, 1}) {
            pair[1].data = pixels.data() + i * stride;
            pair[1].size = stride;
            CHECK(imaging_request_create_for_frames("video.interpolate", pair, 2, &req) == IMAGING_OK);
            imaging_result *other = nullptr;
            CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
            if (i)
                CHECK(compare(reference, other) == 0);
            else {
                imaging_image black{};
                CHECK(imaging_result_get_image(other, "image", &black) == IMAGING_OK);
                CHECK(std::memcmp(saved.data(), black.data, black.size));
                CHECK(std::all_of(black.data, black.data + black.size, [](uint8_t v) { return !v; }));
            }
            imaging_request_free(req);
            imaging_result_free(other);
        }
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(saved.begin(), saved.end(), rgb.data));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.track_points")) {
        constexpr int stride = 80 * 17 + 5;
        std::vector<uint8_t> pixels(3 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 80, stride, 25, 17, 3, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        imaging_result *a = nullptr, *b = nullptr;
        CHECK(imaging_request_create_for_frames("video.track_points", &frames, 1, &req) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &a) == IMAGING_ERR_INVALID_ARGUMENT && !a);
        CHECK(imaging_request_add_point(req, 0, 0, 1) == IMAGING_OK);
        CHECK(imaging_request_add_point(req, 24, 16, 1) == IMAGING_OK);
        CHECK(verify(req) == 0);
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        imaging_request_free(req);
        imaging_frames chunks[] = {frames, frames};
        chunks[0].count = 1;
        chunks[0].size = stride;
        chunks[1].count = 2;
        chunks[1].size -= stride;
        chunks[1].data += stride;
        CHECK(imaging_request_create_for_frames("video.track_points", chunks, 2, &req) == IMAGING_OK);
        CHECK(imaging_request_add_point(req, 0, 0, 1) == IMAGING_OK);
        CHECK(imaging_request_add_point(req, 24, 16, 1) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(compare(a, b) == 0);
        imaging_result_free(b);
        imaging_request_free(req);
        CHECK(imaging_request_create_for_frames("video.track_points", chunks, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_add_point(req, 7, 5, 1) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        imaging_map map{};
        CHECK(imaging_result_get_map(b, "point_tracks", &map) == IMAGING_OK);
        CHECK(map.width == 1 && map.height == 1 && map.data[0] == 7 && map.data[1] == 5 && map.data[2] == 1);
        CHECK(imaging_result_get_map(a, "points", &map) == IMAGING_ERR_NOT_AVAILABLE);
        imaging_matrix matrix{};
        CHECK(imaging_result_get_matrix(a, "intrinsics", &matrix) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(a, "point_tracks", &map) == IMAGING_OK);
        CHECK(map.width == 2 && map.height == 3 && map.channels == 3 && map.data[3] == 24 && map.data[4] == 16);
        imaging_result_free(a);
        imaging_result_free(b);
        return 0;
    }
    if (imaging_model_supports(model, "video.caption") || imaging_model_supports(model, "image.caption")) {
        bool video = imaging_model_supports(model, "video.caption");
        constexpr int stride = 80 * 17 + 5;
        std::vector<uint8_t> pixels(7 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 80, stride, 25, 17, 7, IMAGING_FRAMES_RGB8};
        imaging_image image{pixels.data(), pixels.size(), 80, 25, 17, IMAGING_RGB8};
        imaging_request *req = nullptr;
        if (video) {
            CHECK(imaging_request_create_for_frames("video.caption", &frames, 1, &req) == IMAGING_OK);
        } else {
            CHECK(imaging_request_create_for_task("image.caption", &image, &req) == IMAGING_OK);
        }
        CHECK(verify(req) == 0);
        imaging_result *a = nullptr, *b = nullptr;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        std::fill(pixels.begin(), pixels.end(), 0);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        imaging_result_free(b);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        if (video) {
            imaging_request_free(req);
            imaging_frames chunks[] = {frames, frames};
            chunks[0].count = 3;
            chunks[0].size = 3 * stride;
            chunks[1].count = 4;
            chunks[1].data += 3 * stride;
            chunks[1].size -= 3 * stride;
            CHECK(imaging_request_create_for_frames("video.caption", chunks, 2, &req) == IMAGING_OK);
        }
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(compare(a, b) == 0);
        imaging_result_free(a);
        imaging_result_free(b);
        return 0;
    }
    if (imaging_model_supports(model, "video.classify")) {
        CHECK(!std::strcmp(imaging_model_class_label(model, 116), "eating spaghetti"));
        CHECK(!imaging_model_class_label(model, 400));
        constexpr int stride = 80 * 17 + 5;
        std::vector<uint8_t> pixels(7 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 80, stride, 25, 17, 7, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.classify", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *a = nullptr, *b = nullptr;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        imaging_request_free(req);
        imaging_frames chunks[] = {frames, frames};
        chunks[0].count = 3;
        chunks[0].size = 3 * stride;
        chunks[1].count = 4;
        chunks[1].size -= 3 * stride;
        chunks[1].data += 3 * stride;
        CHECK(imaging_request_create_for_frames("video.classify", chunks, 2, &req) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(compare(a, b) == 0);
        imaging_result_free(b);
        std::fill(pixels.begin() + 4 * stride, pixels.begin() + 5 * stride, 0);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        size_t n;
        const float *x, *y;
        CHECK(imaging_result_get_vector(a, "probabilities", &x, &n) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_vector(a, "class_probabilities", &x, &n) == IMAGING_OK && n == 400);
        CHECK(imaging_result_get_vector(b, "class_probabilities", &y, &n) == IMAGING_OK && n == 400);
        CHECK(std::memcmp(x, y, n * sizeof(float)));
        imaging_result_free(a);
        imaging_result_free(b);
        return 0;
    }
    if (imaging_model_supports(model, "video.embed")) {
        CHECK(imaging_model_supports(model, "text.embed") && !imaging_model_supports(model, "image.embed"));
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_text("text.embed", "dog", 3, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *text = nullptr;
        CHECK(imaging_session_run(session, req, &text) == IMAGING_OK);
        imaging_request_free(req);
        CHECK(imaging_request_create_for_text("text.embed", "two cats", 8, &req) == IMAGING_OK);
        imaging_result *other = nullptr;
        CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
        const float *a, *b;
        size_t n;
        CHECK(imaging_result_get_vector(text, "embedding", &a, &n) == IMAGING_OK && n == 768);
        CHECK(imaging_result_get_vector(other, "embedding", &b, &n) == IMAGING_OK && n == 768);
        CHECK(std::memcmp(a, b, n * sizeof(float)));
        imaging_result_free(other);
        imaging_result_free(text);
        imaging_request_free(req);
        constexpr int stride = 80 * 17 + 5;
        std::vector<uint8_t> pixels(3 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 80, stride, 25, 17, 3, IMAGING_FRAMES_RGB8};
        CHECK(imaging_request_create_for_frames("video.embed", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        imaging_frames chunks[] = {frames, frames};
        chunks[0].count = 1;
        chunks[0].size = stride;
        chunks[1].count = 2;
        chunks[1].size -= stride;
        chunks[1].data += stride;
        CHECK(imaging_request_create_for_frames("video.embed", chunks, 2, &req) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
        CHECK(compare(reference, other) == 0);
        imaging_request_free(req);
        imaging_result_free(other);
        CHECK(imaging_result_get_vector(reference, "embedding", &a, &n) == IMAGING_OK && n == 768);
        std::vector<float> saved(a, a + n);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(saved.begin(), saved.end(), a));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.estimate")) {
        constexpr int stride = 80 * 17 + 5, count = 34;
        std::vector<uint8_t> pixels(count * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 80, stride, 25, 17, count, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.estimate", &frames, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 28) == IMAGING_OK);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        imaging_depth_kind kind;
        bool metric = !std::strcmp(imaging_model_architecture(model), "metric-video-depth-anything-small");
        CHECK(imaging_result_depth_kind(reference, &kind) == IMAGING_OK);
        CHECK(kind == (metric ? IMAGING_DEPTH_METRIC_Z : IMAGING_DEPTH_RELATIVE_INVERSE));
        CHECK(imaging_result_count(reference) == count && !imaging_result_name(reference, count));
        imaging_map map;
        CHECK(imaging_result_get_map(reference, "depth", &map) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(reference, "depth_34", &map) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(reference, "depth_33", &map) == IMAGING_OK);
        CHECK(map.width == 25 && map.height == 17 && map.channels == 1);
        std::vector<float> saved(map.data, map.data + 25 * 17);
        frames.count = metric ? 26 : 2;
        CHECK(imaging_request_create_for_frames("video.estimate", &frames, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 42) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_request_free(req);
        imaging_frames chunks[] = {frames, frames};
        chunks[0].count = 23;
        chunks[0].size = 23 * stride;
        chunks[1].count = count - 23;
        chunks[1].data += 23 * stride;
        chunks[1].size -= 23 * stride;
        CHECK(imaging_request_create_for_frames("video.estimate", chunks, 2, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 28) == IMAGING_OK);
        imaging_result *other = nullptr;
        CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
        CHECK(compare(reference, other) == 0);
        imaging_result_free(other);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(saved.begin(), saved.end(), map.data));
        imaging_result_free(reference);
        return 0;
    }
    if (imaging_model_supports(model, "video.detect_shots")) {
        constexpr int stride = 4000, count = 101;
        std::vector<uint8_t> pixels(count * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31 + i / 113);
        imaging_frames frames{pixels.data(), pixels.size(), 147, stride, 48, 27, count, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.detect_shots", &frames, 1, &req) == IMAGING_OK);
        imaging_result *reference = nullptr;
        CHECK(imaging_session_run(session, req, &reference) == IMAGING_OK);
        imaging_request_free(req);
        const float *scores;
        size_t n;
        CHECK(imaging_result_get_vector(reference, "probabilities", &scores, &n) == IMAGING_OK && n == count);
        std::vector<float> saved(scores, scores + n);
        for (int split : {1, 49, 50, 76}) {
            imaging_frames chunks[] = {frames, frames};
            chunks[0].count = split;
            chunks[0].size = split * stride;
            chunks[1].count -= split;
            chunks[1].data += split * stride;
            chunks[1].size -= split * stride;
            CHECK(imaging_request_create_for_frames("video.detect_shots", chunks, 2, &req) == IMAGING_OK);
            imaging_result *other = nullptr;
            CHECK(imaging_session_run(session, req, &other) == IMAGING_OK);
            CHECK(compare(reference, other) == 0);
            imaging_result_free(other);
            imaging_request_free(req);
        }
        frames.count = 1;
        CHECK(imaging_request_create_for_frames("video.detect_shots", &frames, 1, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(std::equal(saved.begin(), saved.end(), scores));
        imaging_result_free(reference);
        return 0;
    }
    if (!std::strcmp(imaging_model_architecture(model), "sam3.1-video")) {
        int width = argc >= 5 ? 1008 : 23, height = argc >= 5 ? 1008 : 17;
        size_t row = width * 3 + 3, stride = row * height + 3;
        std::vector<uint8_t> pixels(3 * stride);
        if (argc >= 5) {
            std::unique_ptr<std::FILE, int (*)(std::FILE *)> file(std::fopen(argv[4], "rb"), std::fclose);
            CHECK(file);
            for (int i = 0; i < 3; ++i)
                for (int y = 0; y < height; ++y)
                    CHECK(std::fread(pixels.data() + i * stride + y * row, 3, width, file.get()) == size_t(width));
        }
        imaging_frames chunks[] = {
            {pixels.data(), stride, row, stride, width, height, 1, IMAGING_FRAMES_RGB8},
            {pixels.data() + stride, 2 * stride, row, stride, width, height, 2, IMAGING_FRAMES_RGB8}};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.segment", chunks, 2, &req) == IMAGING_OK);
        imaging_result *a = nullptr, *b = nullptr;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_ERR_INVALID_ARGUMENT && !a);
        CHECK(imaging_request_set_text(req, "car", 3) == IMAGING_OK);
        CHECK(verify(req) == 0);
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        imaging_request_free(req);
        const imaging_mask_track *tracks = nullptr;
        size_t count = 0;
        CHECK(imaging_result_get_tracks(a, "tracks", &tracks, &count) == IMAGING_OK);
        size_t per_frame = argc == 6 ? std::strtoul(argv[5], nullptr, 10) : 1;
        CHECK(per_frame >= 1 && per_frame <= 32);
        CHECK(argc >= 5 ? count == 3 * per_frame : count == 0 && !tracks);
        for (size_t i = 0; i < count; ++i) CHECK(tracks[i].frame_index == int(i / per_frame));
        chunks[0].size = pixels.size();
        chunks[0].count = 3;
        CHECK(imaging_request_create_for_frames("video.segment", chunks, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_set_text(req, "car", 3) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "grounding_batch", 2) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "indexed_masks", 1) == IMAGING_OK);
        imaging_result *indexed = nullptr;
        CHECK(imaging_session_run(session, req, &indexed) == IMAGING_OK);
        if (count) {
            CHECK(imaging_request_set_score_threshold(req, 1) == IMAGING_OK);
            imaging_result *filtered = nullptr;
            CHECK(imaging_session_run(session, req, &filtered) == IMAGING_OK);
            const imaging_mask_track *empty = nullptr;
            size_t remaining = 0;
            CHECK(imaging_result_get_tracks(filtered, "tracks", &empty, &remaining) == IMAGING_OK);
            CHECK(!remaining && !empty);
            imaging_result_free(filtered);
        }
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(compare(a, b) == 0);
        const imaging_mask_track *labels = nullptr;
        size_t n = 0;
        CHECK(imaging_result_get_tracks(indexed, "tracks", &labels, &n) == IMAGING_OK);
        CHECK(n == count && (n || !labels));
        for (size_t i = 0, first = 0; i < n; ++i) {
            if (labels[i].frame_index != labels[first].frame_index) first = i;
            CHECK(labels[i].frame_index == tracks[i].frame_index && labels[i].track_id == tracks[i].track_id);
            CHECK(labels[i].score == tracks[i].score && labels[i].mask.size == tracks[i].mask.size);
            CHECK(labels[i].mask.data == labels[first].mask.data);
            for (size_t k = 0; k < labels[i].mask.size; ++k)
                CHECK(tracks[i].mask.data[k] == (labels[i].mask.data[k] == i - first + 1 ? 255 : 0));
        }
        imaging_result_free(indexed);
        imaging_result_free(a);
        imaging_result_free(b);
        return 0;
    }
    if (imaging_model_supports(model, "video.segment")) {
        CHECK(imaging_model_supports(model, "image.segment"));
        std::vector<uint8_t> pixels(17 * 72);
        for (int y = 4; y < 14; ++y) std::fill_n(pixels.data() + y * 72 + 15, 33, 255);
        imaging_image frame{pixels.data(), pixels.size(), 72, 23, 17, IMAGING_RGB8};
        imaging_request *start = nullptr, *next = nullptr, *changed = nullptr;
        CHECK(imaging_request_create_for_task("video.segment", &frame, &start) == IMAGING_OK);
        CHECK(imaging_request_set_box(start, 5, 4, 16, 14) == IMAGING_OK);
        CHECK(imaging_request_create_for_task("video.segment", &frame, &next) == IMAGING_OK);
        frame.width--;
        CHECK(imaging_request_create_for_task("video.segment", &frame, &changed) == IMAGING_OK);
        imaging_result *reference = nullptr, *r = nullptr;
        for (int i = 0; i < 4; ++i) {
            if (i == 1) CHECK(imaging_session_reset_tracks(session) == IMAGING_OK);
            if (i >= 2) {
                imaging_session_free(session);
                if (i == 3) {
                    imaging_model_free(model);
                    CHECK(imaging_model_load(argv[1], &model) == IMAGING_OK);
                }
                CHECK(imaging_session_create(model, options.get(), &session) == IMAGING_OK);
            }
            CHECK(imaging_session_run(session, next, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            CHECK(imaging_session_run(session, start, &r) == IMAGING_OK);
            imaging_result_free(r);
            CHECK(imaging_session_run(session, changed, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            if (i == 1) {
                Progress stop{next, .9f};
                CHECK(imaging_request_set_progress_callback(next, Progress::update, &stop) == IMAGING_OK);
                CHECK(imaging_session_run(session, next, &r) == IMAGING_ERR_CANCELLED && !r);
                CHECK(imaging_request_set_progress_callback(next, nullptr, nullptr) == IMAGING_OK);
                imaging_request_reset_cancel(next);
            }
            CHECK(imaging_session_run(session, next, &r) == IMAGING_OK);
            if (!i)
                reference = r;
            else {
                CHECK(compare(reference, r) == 0);
                imaging_result_free(r);
            }
        }
        CHECK(imaging_request_add_point(changed, 10, 8, 1) == IMAGING_OK);
        CHECK(imaging_session_run(session, changed, &r) == IMAGING_OK);
        imaging_result_free(r);
        CHECK(imaging_trim_pools(session) == IMAGING_OK);
        CHECK(imaging_session_workspace_memory(session) == 0);
        CHECK(imaging_session_run(session, changed, &r) == IMAGING_OK);
        imaging_result_free(r);
        imaging_result_free(reference);
        imaging_request_free(changed);
        imaging_request_free(next);
        imaging_request_free(start);
    }
    bool segment = imaging_model_supports(model, "image.segment");
    bool inpaint = imaging_model_supports(model, "image.inpaint");
    bool embed = imaging_model_supports(model, "image.embed");
    bool denoise = imaging_model_supports(model, "image.denoise");
    bool quality = imaging_model_supports(model, "image.quality");
    bool dejpeg = imaging_model_supports(model, "image.dejpeg");
    bool colorize = imaging_model_supports(model, "image.colorize");
    bool deblur = imaging_model_supports(model, "image.deblur");
    bool lineart = imaging_model_supports(model, "image.lineart");
    if (imaging_model_supports(model, "image.pose")) {
        std::vector<uint8_t> pixels(97 * 17);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        imaging_image img{pixels.data(), pixels.size(), 97, 23, 17, IMAGING_RGBA8};
        imaging_request *req;
        CHECK(imaging_request_create_for_task("image.pose", &img, &req) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *a, *b;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK);
        imaging_map first, both;
        CHECK(imaging_result_get_map(a, "poses", &first) == IMAGING_OK);
        CHECK(first.width == 133 && first.height == 1 && first.channels == 3);
        if (!std::strcmp(imaging_model_architecture(model), "rtmw-l-384"))
            for (int i = 2; i < 399; i += 3) CHECK(first.data[i] >= 0 && first.data[i] <= 1);
        std::vector<float> saved(first.data, first.data + 399);
        CHECK(imaging_request_add_pose_box(req, 1, 2, 12, 13) == IMAGING_OK);
        CHECK(imaging_request_add_pose_box(req, 0, 0, 23, 17) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "pose_parts", 0) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(imaging_result_get_map(b, "poses", &both) == IMAGING_OK && both.height == 2);
        CHECK(std::memcmp(first.data, both.data, 399 * sizeof(float)));
        CHECK(!std::memcmp(first.data, both.data + 399, 399 * sizeof(float)));
        imaging_image canvas;
        CHECK(imaging_result_get_image(b, "image", &canvas) == IMAGING_OK && canvas.size == 23 * 17 * 3);
        for (size_t i = 0; i < canvas.size; ++i) CHECK(!canvas.data[i]);
        imaging_result_free(b);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(!std::memcmp(first.data, saved.data(), 399 * sizeof(float)));
        imaging_result_free(a);
        return 0;
    }
    if (imaging_model_supports(model, "image.landmark_face")) {
        std::vector<uint8_t> pixels(97 * 17);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        imaging_image img{pixels.data(), pixels.size(), 97, 23, 17, IMAGING_RGBA8};
        imaging_request *req;
        CHECK(imaging_request_create_for_task("image.landmark_face", &img, &req) == IMAGING_OK);
        CHECK(imaging_request_set_score_threshold(req, 0) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *a, *b;
        CHECK(imaging_session_run(session, req, &a) == IMAGING_OK && imaging_result_count(a) == 2);
        imaging_matrix points, other;
        const float *values;
        size_t n;
        CHECK(imaging_result_get_matrix(a, "landmarks", &points) == IMAGING_OK && points.rows == 478 &&
              points.cols == 3);
        CHECK(imaging_result_get_vector(a, "blendshapes", &values, &n) == IMAGING_OK && n == 52);
        std::vector<float> saved(values, values + n);
        std::fill(pixels.begin(), pixels.end(), 0);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK);
        CHECK(imaging_result_get_matrix(b, "landmarks", &other) == IMAGING_OK);
        CHECK(std::memcmp(points.data, other.data, 1434 * sizeof(float)));
        imaging_result_free(b);
        CHECK(imaging_request_set_score_threshold(req, .5f) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &b) == IMAGING_OK && !imaging_result_count(b));
        CHECK(imaging_result_get_matrix(b, "landmarks", &other) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_vector(b, "blendshapes", &values, &n) == IMAGING_ERR_NOT_AVAILABLE);
        imaging_result_free(b);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(imaging_result_get_vector(a, "blendshapes", &values, &n) == IMAGING_OK && n == 52);
        CHECK(!std::memcmp(values, saved.data(), n * sizeof(float)));
        imaging_result_free(a);
        return 0;
    }
    if (imaging_model_supports(model, "image.detect_face")) {
        std::vector<uint8_t> pixels(97 * 17);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        imaging_image img{pixels.data(), pixels.size(), 97, 23, 17, IMAGING_RGBA8};
        imaging_request *req;
        CHECK(imaging_request_create_for_task("image.detect_face", &img, &req) == IMAGING_OK);
        CHECK(imaging_request_set_score_threshold(req, 0) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *r, *changed;
        CHECK(imaging_session_run(session, req, &r) == IMAGING_OK);
        CHECK(imaging_result_count(r) == 1 && !std::strcmp(imaging_result_name(r, 0), "faces"));
        const imaging_face *faces, *other;
        size_t n, count;
        CHECK(imaging_result_get_faces(r, "detections", &faces, &n) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_faces(r, "faces", &faces, &n) == IMAGING_OK && n);
        imaging_output_info info;
        CHECK(imaging_result_info(r, "faces", &info) == IMAGING_OK && info.format == IMAGING_FACES &&
              size_t(info.width) == n);
        std::vector<imaging_face> saved(faces, faces + n);
        std::fill(pixels.begin(), pixels.end(), 0);
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(imaging_result_get_faces(changed, "faces", &other, &count) == IMAGING_OK);
        CHECK(count != n || std::memcmp(faces, other, n * sizeof(*faces)));
        imaging_result_free(changed);
        CHECK(imaging_request_set_score_threshold(req, 1) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(imaging_result_get_faces(changed, "faces", &other, &count) == IMAGING_OK && !other && !count);
        imaging_result_free(changed);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        CHECK(!std::memcmp(faces, saved.data(), n * sizeof(*faces)));
        imaging_result_free(r);
        return 0;
    }
    bool detect = imaging_model_supports(model, "image.detect");
    if (detect) {
        imaging_session *other = nullptr;
        CHECK(imaging_session_create(model, options.get(), &other) == IMAGING_OK);
        imaging_detection d{10, 10, 50, 90, 1, .9f};
        const imaging_track *tracks;
        size_t n;
        auto update = [&](imaging_session *s, size_t count) {
            return imaging_session_update_tracks(s, count ? &d : nullptr, count, &tracks, &n);
        };
        CHECK(imaging_session_update_tracks(session, nullptr, 1, &tracks, &n) == IMAGING_ERR_INVALID_ARGUMENT);
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        imaging_track first = *tracks;
        d.score = .3f;
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        CHECK(update(other, 1) == IMAGING_OK && !n && !tracks);
        for (int i = 0; i < 30; ++i) CHECK(update(session, 0) == IMAGING_OK && !n);
        d.score = .9f;
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        for (int i = 0; i < 31; ++i) CHECK(update(session, 0) == IMAGING_OK && !n);
        CHECK(update(session, 1) == IMAGING_OK && !n);
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 2);
        CHECK(imaging_session_reset_tracks(session) == IMAGING_OK);
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && !std::memcmp(&first, tracks, sizeof(first)));
        CHECK(imaging_session_set_track_params(nullptr, .5f, 30) == IMAGING_ERR_INVALID_ARGUMENT);
        CHECK(imaging_session_set_track_params(session, .1f, 0) == IMAGING_OK);
        CHECK(imaging_session_set_track_params(session, .9f, 60) == IMAGING_OK);
        CHECK(imaging_session_set_track_params(session, .3f, 0) == IMAGING_OK);
        d.score = .4f;
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        CHECK(update(other, 1) == IMAGING_OK && !n);
        CHECK(imaging_session_reset_tracks(session) == IMAGING_OK);
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        for (float score : {.09f, .91f, std::numeric_limits<float>::quiet_NaN()})
            CHECK(imaging_session_set_track_params(session, score, 30) == IMAGING_ERR_INVALID_ARGUMENT);
        CHECK(imaging_session_set_track_params(session, .7f, -1) == IMAGING_ERR_INVALID_ARGUMENT);
        d.score = .2f;
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 1);
        CHECK(update(session, 0) == IMAGING_OK && !n);
        d.score = .4f;
        CHECK(update(session, 1) == IMAGING_OK && !n);
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && tracks->track_id == 2);
        CHECK(imaging_session_set_track_params(session, .5f, 30) == IMAGING_OK);
        d.score = .9f;
        CHECK(update(session, 1) == IMAGING_OK && n == 1 && !std::memcmp(&first, tracks, sizeof(first)));
        imaging_session_free(other);
    }
    bool sam3 = !std::strcmp(imaging_model_architecture(model), "sam3");
    if (segment || inpaint || embed || quality || dejpeg || colorize || denoise || deblur || lineart || detect) {
        auto task = detect     ? "image.detect"
                    : segment  ? "image.segment"
                    : inpaint  ? "image.inpaint"
                    : embed    ? "image.embed"
                    : quality  ? "image.quality"
                    : dejpeg   ? "image.dejpeg"
                    : colorize ? "image.colorize"
                    : denoise  ? "image.denoise"
                    : lineart  ? "image.lineart"
                               : "image.deblur";
        auto name = detect || sam3 ? "detections"
                    : segment      ? "mask"
                    : quality      ? "score"
                    : embed        ? "embedding"
                                   : "image";
        std::vector<uint8_t> pixels(97 * 17), mask(25 * 17);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        mask[26] = 255;
        imaging_image img{pixels.data(), pixels.size(), 97, 23, 17, IMAGING_RGBA8};
        imaging_image gray{mask.data(), mask.size(), 25, 23, 17, IMAGING_GRAY8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_task(task, &img, &req) == IMAGING_OK);
        imaging_result *r = nullptr;
        if (detect || sam3) CHECK(imaging_request_set_score_threshold(req, 0) == IMAGING_OK);
        if (quality || dejpeg) {
            bool gpu = dejpeg && argc > 2 && (!std::strcmp(argv[2], "cuda") || !std::strcmp(argv[2], "rocm"));
            int width = gpu ? 2560 : 8192, height = gpu ? 1440 : 4096;
            std::vector<uint8_t> large(width * height);
            imaging_image image{large.data(), large.size(), size_t(width), width, height, IMAGING_GRAY8};
            imaging_request *oversized = nullptr;
            CHECK(imaging_request_create_for_task(task, &image, &oversized) == IMAGING_OK);
            CHECK(imaging_session_run(session, oversized, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            imaging_request_free(oversized);
        }
        if (lineart) CHECK(imaging_request_set_int(req, "input_size", 65) == IMAGING_OK);
        if (denoise || deblur) {
            bool sidd = std::strstr(imaging_model_architecture(model), "sidd") != nullptr;
            CHECK(denoise == sidd && deblur != sidd);
            imaging_request *wrong = nullptr;
            CHECK(imaging_request_create_for_task(sidd ? "image.deblur" : "image.denoise", &img, &wrong) == IMAGING_OK);
            CHECK(imaging_session_run(session, wrong, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            imaging_request_free(wrong);
            if (argc > 2 && (!std::strcmp(argv[2], "cuda") || !std::strcmp(argv[2], "rocm"))) {
                int width = std::strstr(imaging_model_architecture(model), "width32") ? 8191 : 4095;
                std::vector<uint8_t> large(width * 4095);
                imaging_image image{large.data(), large.size(), size_t(width), width, 4095, IMAGING_GRAY8};
                imaging_request *oversized = nullptr;
                CHECK(imaging_request_create_for_task(task, &image, &oversized) == IMAGING_OK);
                CHECK(imaging_session_run(session, oversized, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
                imaging_request_free(oversized);
            }
        }
        if (segment || inpaint) CHECK(imaging_session_run(session, req, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
        if (sam3) {
            constexpr char digits[] = "1234567890123456789012345678901";
            CHECK(imaging_request_set_text(req, digits, 31) == IMAGING_OK);
            CHECK(imaging_session_run(session, req, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            CHECK(imaging_request_set_text(req, digits, 30) == IMAGING_OK);
        } else if (segment)
            CHECK(imaging_request_set_box(req, 1, 1, 22, 16) == IMAGING_OK);
        if (inpaint) {
            CHECK(imaging_request_set_mask(req, &gray) == IMAGING_OK);
            CHECK(verify(req) == 0);
            CHECK(imaging_request_set_int(req, "crop_padding", 7) == IMAGING_OK);
        }
        CHECK(verify(req) == 0);
        if (sam3) CHECK(imaging_request_set_text(req, "cat", 3) == IMAGING_OK);
        if (embed) {
            imaging_request *text;
            CHECK(imaging_request_create_for_text("text.embed", "Cat", 3, &text) == IMAGING_OK);
            if (imaging_model_supports(model, "text.embed"))
                CHECK(verify(text) == 0);
            else
                CHECK(imaging_session_run(session, text, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
            imaging_request_free(text);
        }
        std::vector<uint8_t> saved;
        for (int i = 0; i < 2; ++i) {
            CHECK(imaging_session_run(session, req, &r) == IMAGING_OK);
            CHECK((sam3 || imaging_result_count(r) == 1) && !std::strcmp(imaging_result_name(r, 0), name));
            imaging_output_info info;
            CHECK(imaging_result_info(r, name, &info) == IMAGING_OK);
            const uint8_t *data;
            size_t bytes;
            if (detect || sam3) {
                const imaging_detection *values;
                size_t count;
                CHECK(info.format == IMAGING_DETECTIONS && info.width > 0 && info.width <= 300);
                CHECK(imaging_result_get_detections(r, "image", &values, &count) == IMAGING_ERR_NOT_AVAILABLE);
                CHECK(imaging_result_get_detections(r, name, &values, &count) == IMAGING_OK &&
                      count == size_t(info.width));
                if (sam3) CHECK(imaging_result_count(r) == count + 1);
                data = reinterpret_cast<const uint8_t *>(values);
                bytes = count * sizeof(*values);
                if (!i) {
                    auto original = pixels;
                    if (sam3)
                        CHECK(imaging_request_set_text(req, "\xe9\xbb\x92\xe3\x81\x84\xe7\x8a\xac", 9) == IMAGING_OK);
                    else
                        std::fill(pixels.begin(), pixels.end(), 0);
                    imaging_result *changed = nullptr;
                    CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
                    const imaging_detection *other;
                    size_t n;
                    CHECK(imaging_result_get_detections(changed, name, &other, &n) == IMAGING_OK);
                    CHECK(n != count || std::memcmp(data, other, bytes));
                    if (sam3) {
                        CHECK(imaging_trim_pools(session) == IMAGING_OK);
                        CHECK(imaging_session_workspace_memory(session) == 0);
                        imaging_result *fresh = nullptr;
                        CHECK(imaging_session_run(session, req, &fresh) == IMAGING_OK);
                        CHECK(compare(changed, fresh) == 0);
                        imaging_result_free(fresh);
                        imaging_result_free(changed);
                        CHECK(imaging_request_set_text(req, "cat", 3) == IMAGING_OK);
                        std::fill(pixels.begin(), pixels.end(), 0);
                        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
                        CHECK(imaging_result_get_detections(changed, name, &other, &n) == IMAGING_OK);
                        CHECK(n != count || std::memcmp(data, other, bytes));
                    }
                    imaging_result_free(changed);
                    std::copy(original.begin(), original.end(), pixels.begin());
                    CHECK(imaging_request_set_score_threshold(req, 1) == IMAGING_OK);
                    CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
                    CHECK(imaging_result_get_detections(changed, name, &other, &n) == IMAGING_OK && !other && !n);
                    CHECK(imaging_result_info(changed, name, &info) == IMAGING_OK && !info.width);
                    imaging_result_free(changed);
                    CHECK(imaging_request_set_score_threshold(req, 0) == IMAGING_OK);
                }
            } else if (embed || quality) {
                CHECK(info.format == IMAGING_F32_VECTOR && info.width > 0 && info.height == 1);
                const float *values;
                size_t count;
                CHECK(imaging_result_get_vector(r, name, &values, &count) == IMAGING_OK && count == size_t(info.width));
                data = reinterpret_cast<const uint8_t *>(values);
                bytes = count * sizeof(float);
                if (quality) {
                    CHECK(count == 1 && info.channels == 1);
                    const float *wrong;
                    size_t n;
                    CHECK(imaging_result_get_vector(r, "embedding", &wrong, &n) == IMAGING_ERR_NOT_AVAILABLE);
                } else if (!imaging_model_supports(model, "text.embed")) {
                    CHECK(count == 384);
                    float scale, bias;
                    CHECK(imaging_result_get_logit_params(r, &scale, &bias) == IMAGING_ERR_NOT_AVAILABLE);
                }
                if (!i) {
                    auto original = pixels;
                    std::fill(pixels.begin(), pixels.end(), 0);
                    imaging_result *changed = nullptr;
                    CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
                    const float *other;
                    size_t n;
                    CHECK(imaging_result_get_vector(changed, name, &other, &n) == IMAGING_OK);
                    CHECK(n == count && std::memcmp(data, other, bytes));
                    imaging_result_free(changed);
                    std::copy(original.begin(), original.end(), pixels.begin());
                }
            } else {
                CHECK(info.width == (lineart ? 88 : 23) && info.height == (lineart ? 65 : 17));
                CHECK(info.format == (segment || lineart ? IMAGING_GRAY8 : IMAGING_RGB8));
                imaging_image output;
                CHECK(imaging_result_get_image(r, name, &output) == IMAGING_OK);
                data = output.data;
                bytes = output.size;
                CHECK(info.channels == (segment || lineart ? 1 : 3));
                CHECK(output.width == info.width && output.height == info.height);
                CHECK(output.format == info.format && output.stride == size_t(info.width * info.channels));
                CHECK(bytes == output.stride * info.height);
                if (colorize && i == 0) {
                    std::vector<uint8_t> rgb(71 * 17);
                    for (int y = 0; y < 17; ++y)
                        for (int x = 0; x < 23; ++x) {
                            uint8_t v = uint8_t(11 * x + 7 * y);
                            mask[y * 25 + x] = v;
                            std::fill_n(rgb.data() + y * 71 + x * 3, 3, v);
                        }
                    imaging_image neutral{rgb.data(), rgb.size(), 71, 23, 17, IMAGING_RGB8};
                    imaging_result *results[2]{};
                    int j = 0;
                    for (auto input : {&gray, &neutral}) {
                        imaging_request *other = nullptr;
                        CHECK(imaging_request_create_for_task(task, input, &other) == IMAGING_OK);
                        CHECK(imaging_session_run(session, other, &results[j]) == IMAGING_OK);
                        imaging_request_free(other);
                        ++j;
                    }
                    CHECK(compare(results[0], results[1]) == 0);
                    imaging_image changed;
                    CHECK(imaging_result_get_image(results[0], name, &changed) == IMAGING_OK);
                    CHECK(changed.size == bytes && std::memcmp(changed.data, data, bytes));
                    for (auto result : results) imaging_result_free(result);
                }
                if (lineart && i == 0) {
                    CHECK(imaging_request_set_int(req, "upper_bound", 0) == IMAGING_OK);
                    imaging_result *filtered = nullptr;
                    CHECK(imaging_session_run(session, req, &filtered) == IMAGING_OK);
                    imaging_image base;
                    CHECK(imaging_result_get_image(filtered, name, &base) == IMAGING_OK);
                    CHECK(base.size == bytes && std::memcmp(base.data, data, bytes));
                    imaging_result_free(filtered);
                    CHECK(imaging_request_set_int(req, "upper_bound", 255) == IMAGING_OK);
                }
                if ((lineart || dejpeg) && i == 0) {
                    auto original = pixels;
                    std::fill(pixels.begin(), pixels.end(), 0);
                    imaging_result *changed = nullptr;
                    CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
                    imaging_image blank;
                    CHECK(imaging_result_get_image(changed, name, &blank) == IMAGING_OK);
                    CHECK(blank.size == bytes && std::memcmp(blank.data, data, bytes));
                    imaging_result_free(changed);
                    std::copy(original.begin(), original.end(), pixels.begin());
                }
                if (inpaint) {
                    for (int p = 0; p < 23 * 17; ++p)
                        if (p != 24) CHECK(!std::memcmp(data + p * 3, pixels.data() + p / 23 * 97 + p % 23 * 4, 3));
                }
            }
            if (i)
                CHECK(std::equal(saved.begin(), saved.end(), data));
            else
                saved.assign(data, data + bytes);
            imaging_result_free(r);
        }
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        return 0;
    }
    if (imaging_model_supports(model, "image.matte")) {
        auto arch = imaging_model_architecture(model);
        bool vitmatte = !std::strcmp(arch, "vitmatte-small-composition-1k");
        CHECK(vitmatte || !std::strcmp(arch, "ben2-base") || !std::strcmp(arch, "birefnet-lite") ||
              !std::strcmp(arch, "birefnet") || !std::strcmp(arch, "birefnet-matting"));
        CHECK(!imaging_model_supports(model, "image.estimate"));
        std::vector<uint8_t> pixels(97 * 17);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 31);
        imaging_image img{pixels.data(), pixels.size(), 97, 23, 17, IMAGING_RGBA8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_task("image.matte", &img, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 512) == IMAGING_OK);
        std::vector<uint8_t> trimap(25 * 17, 128);
        imaging_image gray{trimap.data(), trimap.size(), 25, 23, 17, IMAGING_GRAY8};
        if (vitmatte) {
            imaging_result *invalid = nullptr;
            CHECK(imaging_session_run(session, req, &invalid) == IMAGING_ERR_INVALID_ARGUMENT);
            CHECK(imaging_request_set_mask(req, &gray) == IMAGING_OK);
            trimap[0] = 1;
            CHECK(imaging_session_run(session, req, &invalid) == IMAGING_ERR_INVALID_ARGUMENT);
            trimap[0] = 0;
            trimap[25] = 255;
        }
        CHECK(verify(req) == 0);
        imaging_result *first, *next;
        CHECK(imaging_session_run(session, req, &first) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &next) == IMAGING_OK);
        CHECK(imaging_result_count(first) == 2);
        imaging_output_info info;
        CHECK(imaging_result_info(first, "mask", &info) == IMAGING_OK);
        CHECK(info.format == IMAGING_GRAY8 && info.channels == 1 && info.width == 23 && info.height == 17);
        CHECK(imaging_result_info(first, "image", &info) == IMAGING_OK);
        CHECK(info.format == IMAGING_RGBA8 && info.channels == 4);
        imaging_image output;
        CHECK(imaging_result_get_image(first, "image", &output) == IMAGING_OK);
        CHECK(output.format == IMAGING_RGBA8 && output.stride == 92 && output.size == 92 * 17);
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        imaging_image a, b;
        CHECK(imaging_result_get_image(first, "mask", &a) == IMAGING_OK);
        CHECK(imaging_result_get_image(next, "mask", &b) == IMAGING_OK);
        auto mask = a.data;
        CHECK(std::equal(mask, mask + 23 * 17, b.data));
        if (vitmatte) CHECK(mask[0] == 0 && mask[23] == 255);
        for (int i = 0; i < 23 * 17; ++i) {
            CHECK(output.data[i * 4 + 3] == mask[i]);
            CHECK(!std::memcmp(output.data + i * 4, pixels.data() + i / 23 * 97 + i % 23 * 4, 3));
        }
        imaging_result_free(first);
        imaging_result_free(next);
        return 0;
    }
    if (imaging_model_supports(model, "image.upscale")) {
        CHECK(!imaging_model_supports(model, "image.estimate"));
        auto arch = imaging_model_architecture(model);
        int scale = !std::strcmp(arch, "realesrgan-x2plus") || !std::strcmp(arch, "real-cugan-x2-conservative") ? 2 : 4;
        bool cugan = !std::strncmp(arch, "real-cugan-", 11);
        int width = cugan ? 257 : 1024 / scale + 1;
        std::vector<uint8_t> tiles(width * 3, 128);
        imaging_image tiled{tiles.data(), tiles.size(), size_t(width), width, 3, IMAGING_GRAY8};
        imaging_request *q = nullptr;
        CHECK(imaging_request_create_for_task("image.upscale", &tiled, &q) == IMAGING_OK);
        CHECK(verify(q, true) == 0);
        imaging_request_free(q);
        std::vector<uint8_t> pixels(17 * 9, 128);
        imaging_image input{pixels.data(), pixels.size(), 17, 13, 9, IMAGING_GRAY8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_task("image.estimate", &input, &req) == IMAGING_OK);
        imaging_result *r = nullptr;
        CHECK(imaging_session_run(session, req, &r) == IMAGING_ERR_INVALID_ARGUMENT && !r);
        imaging_request_free(req);
        CHECK(imaging_request_create_for_task("image.upscale", &input, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "tokens", 6) == IMAGING_ERR_INVALID_ARGUMENT);
        std::vector<uint8_t> saved;
        for (int i = 0; i < 2; ++i) {
            CHECK(imaging_session_run(session, req, &r) == IMAGING_OK);
            CHECK(imaging_result_count(r) == 1 && !std::strcmp(imaging_result_name(r, 0), "image"));
            imaging_output_info info;
            CHECK(imaging_result_info(r, "image", &info) == IMAGING_OK);
            CHECK(info.format == IMAGING_RGB8 && info.width == 13 * scale && info.height == 9 * scale &&
                  info.channels == 3);
            imaging_depth_kind kind;
            CHECK(imaging_result_depth_kind(r, &kind) == IMAGING_ERR_NOT_AVAILABLE);
            imaging_map map;
            CHECK(imaging_result_get_map(r, "depth", &map) == IMAGING_ERR_NOT_AVAILABLE);
            imaging_image output;
            CHECK(imaging_result_get_image(r, "image", &output) == IMAGING_OK);
            CHECK(output.size == size_t(info.width * info.height * 3) && output.stride == size_t(info.width * 3));
            if ((scale == 2 || cugan) && !i) {
                std::vector<uint8_t> other(14 * 10, 64);
                imaging_image even{other.data(), other.size(), 14, 14, 10, IMAGING_GRAY8};
                imaging_request *changed = nullptr;
                CHECK(imaging_request_create_for_task("image.upscale", &even, &changed) == IMAGING_OK);
                imaging_result *next = nullptr;
                CHECK(imaging_session_run(session, changed, &next) == IMAGING_OK);
                CHECK(imaging_result_info(next, "image", &info) == IMAGING_OK);
                CHECK(info.width == 14 * scale && info.height == 10 * scale);
                imaging_result_free(next);
                imaging_request_free(changed);
            } else {
                CHECK(imaging_trim_pools(session) == IMAGING_OK);
            }
            if (i)
                CHECK(std::equal(saved.begin(), saved.end(), output.data));
            else
                saved.assign(output.data, output.data + output.size);
            imaging_result_free(r);
        }
        imaging_request_free(req);
        imaging_session_free(session);
        imaging_model_free(model);
        return 0;
    }
    CHECK(imaging_model_supports(model, "image.estimate"));
    CHECK(!imaging_model_supports(model, "image.segment"));
    bool v3 = !std::strcmp(imaging_model_architecture(model), "moge-3-vitl");
    bool moge = v3 || !std::strcmp(imaging_model_architecture(model), "moge-2-vitl-normal");
    auto arch = imaging_model_architecture(model);
    bool da3 = !std::strcmp(arch, "depth-anything-3-small") || !std::strcmp(arch, "depth-anything-3-base");
    if (imaging_model_supports(model, "video.reconstruct")) {
        da3 = true;
        constexpr int row = 104, stride = row * 25 + 5;
        std::vector<uint8_t> pixels(5 * stride);
        for (size_t i = 0; i < pixels.size(); ++i) pixels[i] = uint8_t(i * 13);
        imaging_frames frames{pixels.data(), pixels.size(), row, stride, 33, 25, 5, IMAGING_FRAMES_RGB8};
        imaging_request *req = nullptr;
        CHECK(imaging_request_create_for_frames("video.reconstruct", &frames, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 42) == IMAGING_OK);
        CHECK(verify(req) == 0);
        imaging_result *original = nullptr, *changed = nullptr;
        CHECK(imaging_session_run(session, req, &original) == IMAGING_OK);
        CHECK(imaging_result_count(original) == 20);
        imaging_depth_kind kind;
        CHECK(imaging_result_depth_kind(original, &kind) == IMAGING_OK && kind == IMAGING_DEPTH_RELATIVE_Z);
        imaging_map a{}, b{};
        CHECK(imaging_result_get_map(original, "depth_0", &a) == IMAGING_OK);
        CHECK(imaging_result_get_map(original, "depth_00", &b) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(original, "depth_5", &b) == IMAGING_ERR_NOT_AVAILABLE);
        std::reverse(pixels.begin(), pixels.end());
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(imaging_result_get_map(changed, "depth_0", &b) == IMAGING_OK);
        CHECK(std::memcmp(a.data, b.data, 33 * 25 * sizeof(float)));
        imaging_result_free(changed);
        imaging_request_free(req);
        std::reverse(pixels.begin(), pixels.end());
        imaging_frames chunks[] = {frames, frames};
        chunks[0].count = 2;
        chunks[1].count = 3;
        chunks[1].data += 2 * stride;
        chunks[1].size -= 2 * stride;
        CHECK(imaging_request_create_for_frames("video.reconstruct", chunks, 2, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 42) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(compare(original, changed) == 0);
        imaging_result_free(changed);
        imaging_result_free(original);
        for (int i = 0; i < 5; ++i)
            for (int y = 0; y < 25; ++y) std::fill_n(pixels.data() + stride * i + y * row, 33 * 3, 0);
        CHECK(imaging_request_set_int(req, "window", 2) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(imaging_result_get_map(changed, "depth_0", &a) == IMAGING_OK);
        CHECK(imaging_result_get_map(changed, "depth_4", &b) == IMAGING_OK);
        CHECK(!std::memcmp(a.data, b.data, 33 * 25 * sizeof(float)));
        imaging_matrix first_pose{}, last_pose{};
        CHECK(imaging_result_get_matrix(changed, "extrinsics_0", &first_pose) == IMAGING_OK);
        CHECK(imaging_result_get_matrix(changed, "extrinsics_4", &last_pose) == IMAGING_OK);
        CHECK(!std::memcmp(first_pose.data, last_pose.data, 12 * sizeof(float)));
        imaging_result_free(changed);
        imaging_request_free(req);
        frames.count = 1;
        CHECK(imaging_request_create_for_frames("video.reconstruct", &frames, 1, &req) == IMAGING_OK);
        CHECK(imaging_request_set_int(req, "input_size", 42) == IMAGING_OK);
        CHECK(imaging_session_run(session, req, &changed) == IMAGING_OK);
        CHECK(imaging_result_count(changed) == 4);
        CHECK(imaging_result_get_matrix(changed, "extrinsics_0", &first_pose) == IMAGING_OK);
        CHECK(first_pose.rows == 3 && first_pose.cols == 4);
        for (int i = 0; i < 12; ++i) CHECK(first_pose.data[i] == (i % 5 == 0 ? 1.f : 0.f));
        CHECK(imaging_result_get_matrix(changed, "extrinsics_1", &last_pose) == IMAGING_ERR_NOT_AVAILABLE);
        imaging_result_free(changed);
        imaging_request_free(req);
    }
    CHECK(moge || da3);
    imaging_result *first = nullptr;
    imaging_map initial{};
    std::vector<float> saved;
    size_t weights = imaging_session_weight_memory(session);
    CHECK(weights > 0);
    for (auto format : {IMAGING_RGB8, IMAGING_RGBA8, IMAGING_GRAY8, IMAGING_RGB8}) {
        int width = format == IMAGING_RGB8 && first ? 24 : 33;
        int channels = format == IMAGING_RGB8 ? 3 : format == IMAGING_RGBA8 ? 4 : 1;
        size_t stride = width * channels + 7;
        std::vector<uint8_t> pixels(stride * 24, 127);
        if (channels == 4)
            for (int y = 0; y < 24; ++y)
                for (int x = 0; x < width; ++x) pixels[y * stride + x * 4 + 3] = 0;
        imaging_image image{pixels.data(), pixels.size(), stride, width, 24, format};
        imaging_request *request = nullptr;
        CHECK(imaging_request_create_for_task("image.estimate", &image, &request) == IMAGING_OK);
        CHECK(imaging_request_set_int(request, moge ? "tokens" : "input_size", moge ? 6 : 42) == IMAGING_OK);
        imaging_result *result = nullptr;
        if (!first) CHECK(verify(request) == 0);
        CHECK(imaging_session_run(session, request, &result) == IMAGING_OK);
        imaging_request_free(request);
        CHECK(imaging_session_workspace_memory(session) > 0);
        CHECK(imaging_session_memory(session) == weights + imaging_session_workspace_memory(session));
        if (format == IMAGING_RGBA8) {
            CHECK(imaging_trim_pools(session) == IMAGING_OK);
            CHECK(imaging_session_memory(session) == weights);
        }
        imaging_depth_kind kind;
        CHECK(imaging_result_depth_kind(result, &kind) == IMAGING_OK);
        CHECK(kind == (moge ? IMAGING_DEPTH_METRIC_Z : IMAGING_DEPTH_RELATIVE_Z));
        imaging_output_info info;
        CHECK(imaging_result_info(result, "depth", &info) == IMAGING_OK);
        CHECK(info.format == IMAGING_F32_MAP && info.channels == 1 && info.width == width && info.height == 24);
        CHECK(imaging_result_info(result, "points", &info) == IMAGING_OK);
        CHECK(info.format == IMAGING_F32_MAP && info.channels == 3);
        CHECK(imaging_result_info(result, "intrinsics", &info) == IMAGING_OK);
        CHECK(info.format == IMAGING_F32_MATRIX && info.width == 3 && info.height == 3);
        if (da3) {
            CHECK(imaging_result_count(result) == 4);
            CHECK(imaging_result_info(result, "confidence", &info) == IMAGING_OK);
            CHECK(info.format == IMAGING_F32_MAP && info.channels == 1);
            CHECK(imaging_result_info(result, "mask", &info) == IMAGING_ERR_NOT_AVAILABLE);
            CHECK(imaging_result_info(result, "normal", &info) == IMAGING_ERR_NOT_AVAILABLE);
        } else {
            CHECK(imaging_result_info(result, "mask", &info) == IMAGING_OK);
            CHECK(info.format == IMAGING_GRAY8 && info.width == width && info.height == 24);
            CHECK(imaging_result_count(result) == 5);
        }
        CHECK(imaging_result_name(result, 5) == nullptr);
        imaging_map map{};
        CHECK(imaging_result_get_map(result, "missing", &map) == IMAGING_ERR_NOT_AVAILABLE);
        CHECK(imaging_result_get_map(result, moge ? "normal" : "depth", &map) == IMAGING_OK);
        CHECK(map.width == width && map.height == 24 && map.channels == (moge ? 3 : 1));
        if (!first) {
            initial = map;
            saved.assign(map.data, map.data + width * 24 * map.channels);
            first = result;
        } else {
            if (width == initial.width) CHECK(std::equal(saved.begin(), saved.end(), map.data));
            imaging_result_free(result);
        }
    }
    imaging_session_free(session);
    imaging_model_free(model);
    CHECK(std::equal(saved.begin(), saved.end(), initial.data));
    imaging_result_free(first);
}
