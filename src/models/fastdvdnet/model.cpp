#include "modules/conv.hpp"
#include <algorithm>
#include <cmath>

namespace fastdvdnet {
namespace {
int reflect(int64_t i, int n) {
    if (n == 1) return 0;
    int64_t period = 2LL * (n - 1);
    auto x = std::abs(i) % period;
    return int(std::min(x, period - x));
}

struct FastDVDnet : Graph {
    ggml_tensor *rgb[5], *noise, *output;
    bool cuda;
    imaging_image frames[5];
    int left, top, x0, y0, x1, y1, index;
    float sigma;

    ggml_tensor *block(ggml_tensor **inputs, const std::string &stage) {
        auto conv = [&](ggml_tensor *x, const std::string &name, int channels, int stride = 1, bool norm = true) {
            auto y = imaging::conv2d(c, model, x, stage + name, channels, {3, stride, 1, cuda}, norm);
            return norm ? ggml_relu(c, y) : y;
        };
        auto pair = [&](ggml_tensor *x, const std::string &name, int dim) {
            auto y = conv(imaging::planar(c, x), name + "convblock.0", dim);
            return conv(imaging::planar(c, y), name + "convblock.3", dim);
        };
        ggml_tensor *features = nullptr;
        for (int i = 0; i < 3; ++i) {
            auto x = ggml_concat(c, inputs[i], noise, 2);
            auto group = conv(x, "inc.convblock.0." + std::to_string(i), 30);
            features = i ? ggml_concat(c, features, group, 0) : group;
        }
        auto x = conv(imaging::planar(c, features), "inc.convblock.3", 32);
        ggml_tensor *skip[2];
        for (int i = 0; i < 2; ++i) {
            skip[i] = x;
            auto prefix = "downc" + std::to_string(i) + ".convblock.";
            x = conv(imaging::planar(c, x), prefix + "0", 64 << i, 2);
            x = pair(x, prefix + "3.", 64 << i);
        }
        for (int i = 1; i >= 0; --i) {
            auto prefix = "upc" + std::to_string(i + 1) + ".convblock.";
            x = pair(x, prefix + "0.", 64 << i);
            x = conv(imaging::planar(c, x), prefix + "1", 128 << i, 1, false);
            x = ggml_add(c, skip[i], imaging::pixel_shuffle_2x(c, x));
        }
        x = conv(imaging::planar(c, x), "outc.convblock.0", 32);
        x = conv(imaging::planar(c, x), "outc.convblock.3", 3, 1, false);
        return ggml_sub(c, inputs[1], imaging::planar(c, x));
    }

    FastDVDnet(const Weights &weights, int cols, int rows, bool use_cuda)
        : Graph(weights, cols, rows, 0, 0), cuda(use_cuda) {
        noise = ggml_new_tensor_2d(c, GGML_TYPE_F32, width, height);
        ggml_set_input(noise);
        for (auto &t : rgb) {
            t = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
            ggml_set_input(t);
        }
        ggml_tensor *mid[3];
        for (int i = 0; i < 3; ++i) mid[i] = block(rgb + i, "temp1.");
        output = block(mid, "temp2.");
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &) override {
        int n = width * height;
        std::vector<float> data(3 * n, sigma);
        ggml_backend_tensor_set(noise, data.data(), 0, ggml_nbytes(noise));
        for (int i = 0; i < 5; ++i) {
            const auto &frame = frames[i];
            for (int y = 0; y < height; ++y) {
                auto row = frame.data + frame.stride * reflect(top + y, frame.height);
                for (int x = 0; x < width; ++x) {
                    auto pixel = row + 3 * reflect(left + x, frame.width);
                    for (int k = 0; k < 3; ++k) data[k * n + y * width + x] = pixel[k] / 255.f;
                }
            }
            ggml_backend_tensor_set(rgb[i], data.data(), 0, ggml_nbytes(rgb[i]));
        }
    }

    void read(imaging_result &result) const override {
        std::vector<float> data(3 * width * height);
        ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
        for (int y = y0; y < y1; ++y) {
            auto row = result.image.data() + (size_t(index) * result.height + y) * result.width * 3;
            for (int x = x0; x < x1; ++x)
                for (int k = 0; k < 3; ++k) {
                    float v = data[(k * height + y - top) * width + x - left];
                    row[x * 3 + k] = uint8_t(std::round(255 * std::clamp(v, 0.f, 1.f)));
                }
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &weights, int width, int height, bool cuda) {
    return std::make_unique<FastDVDnet>(weights, width, height, cuda);
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    int w = result.width, h = result.height;
    for (auto &chunk : request.chunks) result.frame_count += chunk.count;
    size_t bytes = size_t(w) * h * 3;
    if (bytes > result.image.max_size() / result.frame_count) throw std::invalid_argument("video too large");
    result.image.resize(bytes * result.frame_count);
    std::vector<imaging_image> frames;
    for (auto &chunk : request.chunks)
        for (int i = 0; i < chunk.count; ++i)
            frames.push_back({chunk.data + i * chunk.frame_stride, chunk.size - i * chunk.frame_stride,
                              chunk.row_stride, w, h, IMAGING_RGB8});

    // Keep both stride-2 grids aligned and cover both denoising stages' receptive fields.
    constexpr int core = 384, margin = 80;
    int pw = (w + 3) & ~3, ph = (h + 3) & ~3;
    session.prepare(std::min(pw, core + 2 * margin), std::min(ph, core + 2 * margin), 0, 0);
    auto &plan = static_cast<FastDVDnet &>(*session.plan);
    plan.sigma = request.noise_sigma / 255.f;
    int cols = 1 + (pw - plan.width + core - 1) / core;
    int rows = 1 + (ph - plan.height + core - 1) / core;
    size_t tile = 0, total = frames.size() * cols * rows;
    for (int t = 0; t < result.frame_count; ++t) {
        plan.index = t;
        for (int i = 0; i < 5; ++i) plan.frames[i] = frames[reflect(int64_t(t) + i - 2, result.frame_count)];
        for (int y = 0; y < rows; ++y)
            for (int x = 0; x < cols; ++x) {
                plan.left = std::min(x * core, pw - plan.width);
                plan.top = std::min(y * core, ph - plan.height);
                plan.x0 = x ? x * core + margin : 0;
                plan.y0 = y ? y * core + margin : 0;
                plan.x1 = x + 1 == cols ? w : (x + 1) * core + margin;
                plan.y1 = y + 1 == rows ? h : (y + 1) * core + margin;
                session.compute(request, frames[t], result, tile++, total);
            }
        if (t + 1 < result.frame_count) request.report(float(t + 1) / result.frame_count);
    }
}
}
