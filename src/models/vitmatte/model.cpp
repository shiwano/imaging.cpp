// Adapted for ggml from Transformers ViTMatte and ViTDet (HUST-VL, Meta AI and Hugging Face).
#include "blocks/vitdet.hpp"
#include "io/image.hpp"
#include "modules/conv.hpp"
#include "modules/feed_forward.hpp"
#include "modules/layout.hpp"
#include "modules/linear.hpp"
#include <algorithm>

namespace vitmatte {
namespace {
using std::to_string;
using Bytes = std::vector<uint8_t>;

Bytes make_trimap(const imaging_image &mask, int radius) {
    int width = mask.width, height = mask.height;
    Bytes pixels(size_t(width) * height);
    for (int y = 0; y < height; ++y) {
        auto row = mask.data + y * mask.stride;
        for (int x = 0; x < width; ++x) {
            auto value = row[x];
            if (value != 0 && value != 255 && (radius || value != 128))
                throw std::invalid_argument(radius ? "expected binary mask (0/255)" : "expected trimap (0/128/255)");
            pixels[y * width + x] = value;
        }
    }
    if (!radius) return pixels;

    Bytes temp(pixels.size());
    auto filter = [&](const Bytes &src, Bytes &dst, int start, int step, int length) {
        int sum = 0, left = 0, right = 0;
        for (int i = 0; i < length; ++i) {
            while (right < length && right <= i + radius) sum += src[start + right++ * step];
            while (left < i - radius) sum -= src[start + left++ * step];
            dst[start + i * step] = sum == 0 ? 0 : sum == 255 * (right - left) ? 255 : 128;
        }
    };
    for (int y = 0; y < height; ++y) filter(pixels, temp, y * width, 1, width);
    for (int x = 0; x < width; ++x) filter(temp, pixels, x, width, height);
    return pixels;
}

struct ViTMatte : imaging::ViTDet {
    T input, alpha;
    Bytes original, trimap;

    T residual(T x, const string &p, int n) {
        auto y = imaging::linear(c, model, x, p + ".conv1", 192, false);
        y = ggml_gelu_erf(c, norm(y, p + ".norm1"));
        y = imaging::conv3x3(c, model, imaging::planar(c, ggml_reshape_3d(c, y, 192, n, n)), p + ".conv2", 192, 1,
                             false);
        y = ggml_gelu_erf(c, norm(ggml_reshape_2d(c, y, 192, n * n), p + ".norm2"));
        y = imaging::linear(c, model, y, p + ".conv3", 384, false);
        return ggml_add(c, x, norm(y, p + ".norm3"));
    }

    T encode(int n) {
        auto x = patch_embedding(input, "embeddings.projection", 16, 384);
        x = ggml_add(c, x, model.tensor("pos." + to_string(n), 384, n * n));
        for (int i = 0; i < 12; ++i) {
            string p = "layer." + to_string(i);
            bool global = i % 3 == 2;
            auto y = norm(x, p + ".norm1");
            if (!global) y = windows(y, n, false);
            int size = global ? n : 14;
            y = vision_attention(y, p + ".attention", size, "." + to_string(size));
            x = ggml_add(c, x, global ? y : windows(y, n, true));
            y = imaging::feed_forward(c, model, norm(x, p + ".norm2"), p + ".mlp.fc1", p + ".mlp.fc2", 1536,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, y);
            if (global) x = residual(x, p + ".residual", n);
        }
        return imaging::planar(c, ggml_reshape_3d(c, x, 384, n, n));
    }

    ViTMatte(const Weights &model, int width, int height, int size) : ViTDet(model, width, height, size, size) {
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, size, size, 4);
        ggml_set_input(input);
        T detail[4] = {input};
        for (int i = 0; i < 3; ++i) {
            auto y = imaging::conv3x3(c, model, detail[i], "stream." + to_string(i), 48 << i, 2);
            detail[i + 1] = imaging::planar(c, ggml_relu(c, y));
        }
        auto x = encode(size / 16);
        for (int i = 0; i < 4; ++i) {
            int n = size >> (3 - i);
            x = ggml_interpolate(c, x, n, n, x->ne[2], 1, GGML_SCALE_MODE_BILINEAR);
            x = ggml_concat(c, detail[3 - i], x, 2);
            x = imaging::planar(c, ggml_relu(c, imaging::conv3x3(c, model, x, "fusion." + to_string(i), 256 >> i)));
        }
        x = ggml_relu(c, imaging::conv3x3(c, model, x, "head", 16));
        x = ggml_sigmoid(c, linear(ggml_reshape_2d(c, x, 16, size * size), "alpha", 1));
        alpha = ggml_interpolate(c, ggml_reshape_2d(c, x, size, size), width, height, 1, 1, GGML_SCALE_MODE_BILINEAR);
        ggml_set_output(alpha);
        ggml_build_forward_expand(graph, alpha);
    }

    void configure(const Weights &, const imaging_request &request) override {
        trimap = make_trimap(request.mask, request.trimap_radius);
    }

    void populate(const Weights &, const imaging_image &image) override {
        original = imaging::rgb8(image);
        auto rgb = imaging::bilinear_rgb(original, width, height, w);
        std::vector<float> pixels(4 * w * h);
        for (int y = 0; y < h; ++y) {
            int sy = (2 * y + 1) * height / (2 * h);
            for (int x = 0; x < w; ++x) {
                int sx = (2 * x + 1) * width / (2 * w);
                int i = y * w + x;
                for (int k = 0; k < 3; ++k) pixels[k * w * h + i] = rgb[i * 3 + k] / 127.5f - 1;
                pixels[3 * w * h + i] = trimap[sy * width + sx] / 255.f;
            }
        }
        ggml_backend_tensor_set(input, pixels.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &result) const override {
        std::vector<float> values(trimap.size());
        ggml_backend_tensor_get(alpha, values.data(), 0, ggml_nbytes(alpha));
        result.mask.resize(values.size());
        result.image.resize(4 * values.size());
        for (size_t i = 0; i < values.size(); ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("non-finite ViTMatte output");
            std::copy_n(original.data() + i * 3, 3, result.image.data() + i * 4);
            result.image[i * 4 + 3] = result.mask[i] =
                trimap[i] == 128 ? uint8_t(std::round(values[i] * 255)) : trimap[i];
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int size) {
    return std::make_unique<ViTMatte>(model, width, height, size);
}
}
