#include "blocks/dpt.hpp"
#include <algorithm>
#include <cmath>
#include <tuple>

namespace video_depth_anything {
namespace {
using namespace imaging;
constexpr int window = 32, overlap = 10, step = window - overlap;
constexpr int keys[] = {0, 12, 24, 25, 26, 27, 28, 29, 30, 31};
using Buffer = std::vector<float>;
using Features = std::array<Buffer, 4>;

struct Stage : DPT {
    using DPT::DPT;
    void populate(const Weights &, const imaging_image &) override {}
    void read(imaging_result &) const override {}

    Tensor input(int channels, int cols, int rows, int batch = 1) {
        auto x = ggml_new_tensor_4d(c, GGML_TYPE_F32, channels, cols, rows, batch);
        ggml_set_input(x);
        return x;
    }

    void output(Tensor x) {
        ggml_set_output(x);
        ggml_build_forward_expand(graph, x);
    }

    Tensor refine(Tensor x, Tensor skip, int level) {
        auto base = "head.scratch.refinenet" + std::to_string(level);
        if (skip) x = ggml_add(c, x, residual(skip, base + ".resConfUnit1"));
        x = residual(x, base + ".resConfUnit2");
        x = aligned(x, w << (4 - level), h << (4 - level));
        return conv1x1(c, model, x, base + ".out_conv", 64);
    }
};

struct Encoder : Stage {
    std::array<Tensor, 4> levels;
    Encoder(const Weights &m, int cols, int rows) : Stage(m, 14 * cols, 14 * rows, cols, rows, 384, "pretrained.") {
        // Keep the interpolated positions alive across all frames in this window.
        ggml_set_output(position);
        auto x = embed("pretrained.", rgb);
        for (int i = 0; i < 12; ++i) {
            x = transform(x, "pretrained.", i);
            if (i % 3 != 2) continue;
            int level = i / 3;
            auto patches = ggml_view_3d(c, x, dim, w, h, x->nb[1], x->nb[1] * w, x->nb[1]);
            auto y = norm(patches, "pretrained.norm");
            y = conv1x1(c, model, y, "head.projects." + std::to_string(level), 48 << level);
            if (level == 3) y = conv(y, "head.resize_layers.3", 384, 2);
            levels[level] = y;
            output(y);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        constexpr float mean[] = {.485f, .456f, .406f}, stddev[] = {.229f, .224f, .225f};
        Buffer pixels(width * height * 3);
        for (int y = 0; y < height; ++y) {
            float v = (y + .5f) * image.height / height - .5f;
            for (int x = 0; x < width; ++x) {
                float u = (x + .5f) * image.width / width - .5f;
                float color[3]{};
                for (int j = int(std::floor(v)) - 1; j <= int(std::floor(v)) + 2; ++j) {
                    auto row = image.data + std::clamp(j, 0, image.height - 1) * image.stride;
                    for (int i = int(std::floor(u)) - 1; i <= int(std::floor(u)) + 2; ++i) {
                        auto pixel = row + 3 * std::clamp(i, 0, image.width - 1);
                        float weight = cubic(u - i) * cubic(v - j);
                        for (int k = 0; k < 3; ++k) color[k] += pixel[k] * weight;
                    }
                }
                for (int k = 0; k < 3; ++k)
                    pixels[(k * height + y) * width + x] = (color[k] / 255.f - mean[k]) / stddev[k];
            }
        }
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
    }
};

struct Temporal : Stage {
    Tensor third, fourth, path;
    Temporal(const Weights &m, int cols, int rows) : Stage(m, 0, 0, cols, rows, 384, "pretrained.", true) {
        third = input(192, w, h, window);
        fourth = input(384, (w + 1) / 2, (h + 1) / 2, window);
        auto deep = conv(motion(fourth, 1), "head.scratch.layer4_rn", 64, 1, false);
        auto x = motion(refine(deep, nullptr, 4), 2);
        auto skip = conv(motion(third, 0), "head.scratch.layer3_rn", 64, 1, false);
        path = motion(refine(x, skip, 3), 3);
        output(path);
    }

    Tensor motion(Tensor src, int index) {
        int channels = src->ne[0], pixels = src->ne[1] * src->ne[2], head = channels / 8;
        auto base = "motion." + std::to_string(index) + ".";
        auto groups = ggml_reshape_2d(c, planar(c, src), channels * pixels / 32, 32 * window);
        auto x = ggml_reshape_4d(c, ggml_norm(c, groups, 1e-6f), src->ne[1], src->ne[2], channels, window);
        x = ggml_mul(c, interleaved(c, x), model.tensor(base + "norm.weight", channels));
        x = ggml_add(c, x, model.tensor(base + "norm.bias", channels));
        x = ggml_reshape_3d(c, x, channels, pixels, window);
        x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        x = linear(c, model, rows(c, x), base + "proj_in", channels);
        for (int i = 0; i < 2; ++i) {
            auto name = base + "attn." + std::to_string(i) + ".";
            auto y = norm(x, base + "norms." + std::to_string(i), 1e-5f);
            y = ggml_add(c, y, model.tensor(name + "pos_encoder.pe", channels, window));
            auto project = [&](const char *part) {
                auto z = linear(c, model, y, name + part, channels, false);
                return ggml_permute(c, ggml_reshape_4d(c, z, head, 8, window, pixels), 0, 2, 1, 3);
            };
            auto a = scaled_dot_product_attention(c, project("to_q"), project("to_k"), project("to_v"),
                                                  1.f / std::sqrt(float(head)));
            a = ggml_cont_2d(c, ggml_permute(c, a, 0, 2, 1, 3), channels, pixels * window);
            x = ggml_add(c, x, linear(c, model, a, name + "to_out.0", channels));
        }
        auto ff = linear(c, model, norm(x, base + "ff_norm", 1e-5f), base + "ff.net.0.proj", channels * 8);
        x = ggml_add(c, x, linear(c, model, ggml_geglu_erf_swapped(c, ff), base + "ff.net.2", channels));
        x = linear(c, model, x, base + "proj_out", channels);
        x = ggml_permute(c, ggml_reshape_3d(c, x, channels, window, pixels), 0, 2, 1, 3);
        return ggml_add(c, src, ggml_cont_4d(c, x, channels, src->ne[1], src->ne[2], window));
    }
};

struct Decoder : Stage {
    Tensor first, second, path, depth;
    Decoder(const Weights &m, int cols, int rows, int width, int height)
        : Stage(m, width, height, cols, rows, 384, "pretrained.", true) {
        first = input(48, w, h);
        second = input(96, w, h);
        path = input(64, w * 2, h * 2);
        auto x = path;
        for (int i : {1, 0}) {
            auto y = transpose_conv(i ? second : first, "head.resize_layers." + std::to_string(i), 48 << i, 4 >> i);
            y = conv(y, "head.scratch.layer" + std::to_string(i + 1) + "_rn", 64, 1, false);
            x = refine(x, y, i + 1);
        }
        x = aligned(conv(x, "head.scratch.output_conv1", 32), w * 14, h * 14);
        x = ggml_relu(c, conv(x, "head.scratch.output_conv2.0", 32));
        x = ggml_relu(c, conv1x1(c, model, x, "head.scratch.output_conv2.2", 1));
        depth = aligned(x, width, height);
        output(depth);
    }
};

std::pair<float, float> fit(const Buffer &current, const float *reference, size_t pixels, size_t anchor) {
    double xx = 0, xy = 0, sx = 0, sy = 0, n = 2 * pixels;
    for (size_t i = 0; i < 2 * pixels; ++i) {
        double x = current[i], y = reference[i < pixels ? i : anchor * pixels + i - pixels];
        xx += x * x;
        xy += x * y;
        sx += x;
        sy += y;
    }
    double det = xx * n - sx * sx;
    if (det <= 0) return {1, 0};
    return {(n * xy - sx * sy) / det, (xx * sy - sx * xy) / det};
}
}

void validate(const Weights &m) {
    (void)Encoder(m, 4, 4);
    (void)Temporal(m, 4, 4);
    Decoder(m, 4, 4, 56, 56);
}

void run(imaging_session &s, const imaging_request &request, imaging_result &result) {
    const Weights &m = s.device_model ? *s.device_model : static_cast<const Weights &>(*s.model);
    int width = result.width, height = result.height;
    double ratio = double(std::max(width, height)) / std::min(width, height);
    int size = request.input_size ? request.input_size : 518;
    if (ratio > 1.78) size = 14 * int(std::nearbyint(int(size * 1.777 / ratio) / 14.));
    if (!size) throw std::invalid_argument("video aspect ratio too large for input_size");
    double scale = double(size) / std::min(width, height);
    int w = int(std::nearbyint(width * scale / 14)), h = int(std::nearbyint(height * scale / 14));
    std::vector<imaging_image> frames;
    for (auto &chunk : request.chunks) {
        for (int i = 0; i < chunk.count; ++i) {
            size_t offset = i * chunk.frame_stride;
            frames.push_back({chunk.data + offset, chunk.size - offset, chunk.row_stride, width, height, IMAGING_RGB8});
        }
    }
    size_t pixels = size_t(width) * height, count = frames.size();
    if (count > result.depth.max_size() / pixels) throw std::bad_alloc();
    const bool metric = s.model->architecture == "metric-video-depth-anything-small";
    result.depth_kind = metric ? IMAGING_DEPTH_METRIC_Z : IMAGING_DEPTH_RELATIVE_INVERSE;
    result.depth.resize(count * pixels);
    for (size_t i = 0; i < count; ++i) result.frame_names.push_back("depth_" + std::to_string(i));
    std::array<Features, window> features;
    // Two anchors and the first blend frame (weight zero) add no new output.
    size_t windows = 1 + (count > 3 ? (count - 4) / step : 0);
    size_t total = count + windows, progress = 0;
    const size_t skipped = metric ? 3 : 1;
    for (size_t k = 0; k < windows; ++k) total += std::min<size_t>(window, count - k * step) - (k ? skipped : 0);
    for (size_t k = 0; k < windows; ++k) {
        size_t start = k * step;
        size_t length = std::min<size_t>(window, count - start);
        size_t first = start ? overlap : 0;
        for (size_t i = 1; i < first; ++i) features[i] = std::move(features[keys[i]]);
        if (length > first) {
            auto encoder = std::make_unique<Encoder>(m, w, h);
            auto &enc = *encoder;
            s.install(std::move(encoder));
            enc.set_position(*s.model, "pretrained.");
            for (size_t i = first; i < length; ++i) {
                s.compute(request, frames[start + i], result, progress++, total);
                for (int j = 0; j < 4; ++j) {
                    auto t = enc.levels[j];
                    features[i][j].resize(ggml_nelements(t));
                    ggml_backend_tensor_get(t, features[i][j].data(), 0, ggml_nbytes(t));
                }
            }
        }
        for (size_t i = std::max(length, first); i < window; ++i) features[i] = features[i - 1];

        auto temporal = std::make_unique<Temporal>(m, w, h);
        auto &time = *temporal;
        s.install(std::move(temporal));
        for (int i = 0; i < window; ++i) {
            for (int j : {2, 3}) {
                auto t = j == 2 ? time.third : time.fourth;
                size_t bytes = ggml_nbytes(t) / window;
                ggml_backend_tensor_set(t, features[i][j].data(), i * bytes, bytes);
            }
        }
        s.compute(request, {}, result, progress++, total);
        Buffer path(ggml_nelements(time.path));
        ggml_backend_tensor_get(time.path, path.data(), 0, ggml_nbytes(time.path));

        auto decoder = std::make_unique<Decoder>(m, w, h, width, height);
        auto &dec = *decoder;
        s.install(std::move(decoder));
        Buffer anchors(start && !metric ? 2 * pixels : 0);
        Buffer current(start ? pixels : 0);
        float gain = 1, bias = 0;
        for (size_t i = start && metric ? 3 : 0; i < length; ++i) {
            if (start && i == 2) {
                std::tie(gain, bias) = fit(anchors, result.depth.data(), pixels, start - step + keys[1]);
                continue;
            }
            ggml_backend_tensor_set(dec.first, features[i][0].data(), 0, ggml_nbytes(dec.first));
            ggml_backend_tensor_set(dec.second, features[i][1].data(), 0, ggml_nbytes(dec.second));
            ggml_backend_tensor_set(dec.path, path.data() + i * ggml_nelements(dec.path), 0, ggml_nbytes(dec.path));
            s.compute(request, {}, result, progress++, total);
            auto dest = result.depth.data() + (start + i) * pixels;
            if (!start) {
                ggml_backend_tensor_get(dec.depth, dest, 0, ggml_nbytes(dec.depth));
                continue;
            }
            if (i < 2) {
                ggml_backend_tensor_get(dec.depth, anchors.data() + i * pixels, 0, ggml_nbytes(dec.depth));
                continue;
            }
            ggml_backend_tensor_get(dec.depth, current.data(), 0, ggml_nbytes(dec.depth));
            float weight = std::min(1.f, (i - 2) / 7.f);
            for (size_t j = 0; j < pixels; ++j) {
                float value = std::max(0.f, current[j] * gain + bias);
                dest[j] = dest[j] * (1 - weight) + value * weight;
            }
        }
    }
}
}
