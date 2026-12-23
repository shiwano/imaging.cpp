#include "io/image.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include <algorithm>
#include <cmath>

namespace realesrgan {
namespace {
struct Span {
    int origin, begin, end;
};

struct Axis {
    int size;
    std::vector<Span> spans;

    Axis(int pixels, int radius, int unit) {
        int length = (pixels + unit - 1) / unit;
        constexpr int limit = 256;
        if (length <= limit) {
            size = length * unit;
            spans.push_back({0, 0, pixels});
            return;
        }
        int inner = length - 2 * radius;
        int capacity = limit - 2 * radius;
        int count = (inner + capacity - 1) / capacity;
        int step = (inner + count - 1) / count;
        size = step + 2 * radius;
        int begin = 0;
        for (int i = 0; i < count; ++i) {
            int end = i + 1 == count ? pixels : ((i + 1) * step + radius) * unit;
            spans.push_back({std::min(i * step, length - size) * unit, begin, end});
            begin = end;
        }
        size *= unit;
    }
};

struct RRDBNet : Graph {
    ggml_tensor *rgb, *output;

    ggml_tensor *conv(ggml_tensor *x, const std::string &name, int channels = 64, bool activate = true) {
        auto y = imaging::conv3x3(c, model, x, name, channels);
        if (activate) y = ggml_leaky_relu(c, y, 0.2f, false);
        return imaging::planar(c, y);
    }

    ggml_tensor *dense(ggml_tensor *x, const std::string &prefix) {
        auto features = x;
        for (int i = 1; i <= 4; ++i) {
            auto y = conv(features, prefix + std::to_string(i), 32);
            features = ggml_concat(c, features, y, 2);
        }
        auto y = conv(features, prefix + "5", 64, false);
        return ggml_add(c, x, ggml_scale(c, y, 0.2f));
    }

    RRDBNet(const Weights &model, int width, int height, Config config) : Graph(model, width, height, width, height) {
        int unit = 4 / config.scale;
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, width / unit, height / unit, 3 * unit * unit);
        ggml_set_input(rgb);
        auto first = conv(rgb, "conv_first", 64, false);
        auto x = first;
        for (int i = 0; i < config.blocks; ++i) {
            auto y = x;
            for (int j = 1; j <= 3; ++j)
                y = dense(y, "body." + std::to_string(i) + ".rdb" + std::to_string(j) + ".conv");
            x = ggml_add(c, x, ggml_scale(c, y, 0.2f));
        }
        x = ggml_add(c, first, conv(x, "conv_body", 64, false));
        x = conv(ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST), "conv_up1");
        x = conv(ggml_upscale(c, x, 2, GGML_SCALE_MODE_NEAREST), "conv_up2");
        output = imaging::conv3x3(c, model, conv(x, "conv_hr"), "conv_last", 3);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::planar_rgb(image);
        if (rgb->ne[2] == 12) {
            // Pixel-unshuffle with reflection at the right and bottom image edges.
            std::vector<float> packed(ggml_nelements(rgb));
            for (int y = 0; y < height; ++y) {
                int sy = y < image.height ? y : std::max(0, y - 2);
                for (int x = 0; x < width; ++x) {
                    int sx = x < image.width ? x : std::max(0, x - 2);
                    for (int k = 0; k < 3; ++k) {
                        int channel = 4 * k + 2 * (y % 2) + x % 2;
                        packed[(channel * (height / 2) + y / 2) * (width / 2) + x / 2] =
                            pixels[(k * image.height + sy) * image.width + sx];
                    }
                }
            }
            pixels.swap(packed);
        }
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(output));
        ggml_backend_tensor_get(output, values.data(), 0, ggml_nbytes(output));
        result.width = output->ne[1];
        result.height = output->ne[2];
        result.image.resize(values.size());
        std::transform(values.begin(), values.end(), result.image.begin(),
                       [](float v) { return uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255)); });
    }
};

struct SRVGG : Graph {
    ggml_tensor *rgb, *residual;
    std::vector<float> pixels;

    SRVGG(const Weights &model, int width, int height, int layers) : Graph(model, width, height, width, height) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
        ggml_set_input(rgb);
        auto x = rgb;
        for (int i = 0; i < layers - 1; ++i) {
            auto y = imaging::conv3x3(c, model, x, "body." + std::to_string(2 * i), 64);
            auto slope = model.tensor("body." + std::to_string(2 * i + 1) + ".weight", 64);
            auto positive = ggml_relu(c, y);
            auto activated = ggml_add(c, positive, ggml_mul(c, ggml_sub(c, y, positive), slope));
            x = imaging::planar(c, activated);
        }
        residual = imaging::conv3x3(c, model, x, "body." + std::to_string(2 * layers - 2), 48);
        ggml_set_output(residual);
        ggml_build_forward_expand(graph, residual);
    }

    void populate(const Weights &, const imaging_image &image) override {
        pixels = imaging::planar_rgb(image);
        ggml_backend_tensor_set(rgb, pixels.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(ggml_nelements(residual));
        ggml_backend_tensor_get(residual, values.data(), 0, ggml_nbytes(residual));
        result.width = width * 4;
        result.height = height * 4;
        result.image.resize(values.size());
        for (int y = 0; y < result.height; ++y) {
            for (int x = 0; x < result.width; ++x) {
                int index = (y / 4) * width + x / 4;
                int subpixel = (y % 4) * 4 + x % 4;
                for (int k = 0; k < 3; ++k) {
                    float v = pixels[k * width * height + index] + values[index * 48 + k * 16 + subpixel];
                    result.image[(y * result.width + x) * 3 + k] =
                        uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255));
                }
            }
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, Config config) {
    if (config.blocks) return std::make_unique<RRDBNet>(model, width, height, config);
    return std::make_unique<SRVGG>(model, width, height, config.layers);
}

void upscale(imaging_session &session, const imaging_request &request, imaging_result &output) {
    auto &image = request.image;
    auto config = session.model->sr;
    int scale = config.scale, unit = 4 / scale;
    int radius = config.blocks ? 64 : config.layers;
    Axis horizontal(image.width, radius, unit), vertical(image.height, radius, unit);
    int width = horizontal.size, height = vertical.size;
    session.prepare(width, height, width, height);
    if (width == image.width && height == image.height) return session.compute(request, image, output);

    output.width = image.width * scale;
    output.height = image.height * scale;
    if (size_t(output.width) > output.image.max_size() / 3 / output.height) throw std::bad_alloc();
    output.image.resize(size_t(output.width) * output.height * 3);
    int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
    imaging_result part{};
    size_t tile = 0, total = horizontal.spans.size() * vertical.spans.size();
    for (auto y : vertical.spans) {
        for (auto x : horizontal.spans) {
            size_t offset = y.origin * image.stride + x.origin * channels;
            imaging_image input{image.data + offset,
                                image.size - offset,
                                image.stride,
                                std::min(width, image.width - x.origin),
                                std::min(height, image.height - y.origin),
                                image.format};
            session.compute(request, input, part, tile, total);
            for (int row = y.begin * scale; row < y.end * scale; ++row) {
                auto src =
                    part.image.data() + ((row - scale * y.origin) * part.width + scale * (x.begin - x.origin)) * 3;
                auto dst = output.image.data() + (size_t(row) * output.width + scale * x.begin) * 3;
                std::copy_n(src, 3 * scale * (x.end - x.begin), dst);
            }
            if (++tile < total) request.report(float(tile) / total);
        }
    }
}
}
