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

    Axis(int length, int radius) {
        constexpr int limit = 256;
        if (length <= limit) {
            size = length;
            spans.push_back({0, 0, length});
            return;
        }
        // Each 3x3 convolution needs one extra pixel on either side of a seam.
        int inner = length - 2 * radius;
        int capacity = limit - 2 * radius;
        int count = (inner + capacity - 1) / capacity;
        int step = (inner + count - 1) / count;
        size = step + 2 * radius;
        int begin = 0;
        for (int i = 0; i < count; ++i) {
            int end = i + 1 == count ? length : (i + 1) * step + radius;
            spans.push_back({std::min(i * step, length - size), begin, end});
            begin = end;
        }
    }
};

struct SRVGG : Graph {
    ggml_tensor *rgb, *residual;
    std::vector<float> pixels;

    SRVGG(const Weights &model, int width, int height, int layers)
        : Graph(model, width, height, width, height) {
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

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int layers) {
    return std::make_unique<SRVGG>(model, width, height, layers);
}

void upscale(imaging_session &session, const imaging_request &request, imaging_result &output) {
    auto &image = request.image;
    Axis horizontal(image.width, session.model->layers), vertical(image.height, session.model->layers);
    int width = horizontal.size, height = vertical.size;
    session.prepare(width, height, width, height);
    if (width == image.width && height == image.height) return session.compute(request, image, output);

    output.width = image.width * 4;
    output.height = image.height * 4;
    if (size_t(output.width) > output.image.max_size() / 3 / output.height) throw std::bad_alloc();
    output.image.resize(size_t(output.width) * output.height * 3);
    int channels = image.format == IMAGING_RGB8 ? 3 : image.format == IMAGING_RGBA8 ? 4 : 1;
    imaging_result part{};
    size_t tile = 0, total = horizontal.spans.size() * vertical.spans.size();
    for (auto y : vertical.spans) {
        for (auto x : horizontal.spans) {
            size_t offset = y.origin * image.stride + x.origin * channels;
            imaging_image input{image.data + offset, image.size - offset, image.stride, width, height, image.format};
            session.compute(request, input, part, tile, total);
            for (int row = y.begin * 4; row < y.end * 4; ++row) {
                auto src = part.image.data() + ((row - 4 * y.origin) * part.width + 4 * (x.begin - x.origin)) * 3;
                auto dst = output.image.data() + (size_t(row) * output.width + 4 * x.begin) * 3;
                std::copy_n(src, 12 * (x.end - x.begin), dst);
            }
            if (++tile < total) request.report(float(tile) / total);
        }
    }
}
}
