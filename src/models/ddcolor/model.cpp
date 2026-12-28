#include "io/image.hpp"
#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>

namespace ddcolor {
namespace {
constexpr int size = 512;

float srgb(float x) {
    x = std::clamp(x, 0.f, 1.f);
    return x <= .0031308f ? 12.92f * x : 1.055f * std::pow(x, 1.f / 2.4f) - .055f;
}

float inverse_lab(float t) {
    return t > 6.f / 29 ? t * t * t : (116 * t - 16) / 903.2963f;
}

float lightness(float r, float g, float blue_value) {
    // OpenCV's float RGB-to-Lab path interpolates a 33^3 grid with four fractional bits.
    static const auto grid = [] {
        std::array<int, 33 * 33 * 33> table{};
        float linear[33];
        for (int i = 0; i <= 32; ++i) {
            float v = i / 32.f;
            linear[i] = v <= .04045f ? v / 12.92f : std::pow((v + .055f) / 1.055f, 2.4f);
        }
        int i = 0;
        for (float red : linear)
            for (float green : linear)
                for (float blue : linear) {
                    float y = .212671f * red + .715160f * green + .072169f * blue;
                    float l = y > .00885645f ? 116 * std::cbrt(y) - 16 : 903.2963f * y;
                    table[i++] = int(std::nearbyint(l * (16384.f / 100)));
                }
        return table;
    }();
    auto coord = [](float x) { return int(std::nearbyint(x * 16384)) >> 5; };
    int x = coord(r), y = coord(g), z = coord(blue_value);
    int i = std::min(x / 16, 31), j = std::min(y / 16, 31), k = std::min(z / 16, 31);
    auto mix = [](int a, int b, int t) { return (16 - t) * a + t * b; };
    auto row = [&](int a, int b) {
        auto p = grid.data() + (a * 33 + b) * 33 + k;
        return mix(p[0], p[1], z - 16 * k);
    };
    auto plane = [&](int a) { return mix(row(a, j), row(a, j + 1), y - 16 * j); };
    return ((mix(plane(i), plane(i + 1), x - 16 * i) + 2048) >> 12) * (100.f / 16384);
}

struct DDColor : Graph {
    ggml_tensor *input, *positions[3], *output;
    std::vector<uint8_t> pixels;

    ggml_tensor *encoder(ggml_tensor *x, ggml_tensor **skip) {
        const int depths[] = {3, 3, 9, 3};
        for (int i = 0; i < 4; ++i) {
            int dim = 96 << i;
            auto index = std::to_string(i);
            auto down = "downsample_layers." + index;
            if (i) x = imaging::layer_norm(c, model, x, down + ".0", 1e-6f);
            int stride = i ? 2 : 4;
            x = imaging::conv2d(c, model, imaging::planar(c, x), down + (i ? ".1" : ".0"), dim, {stride, stride, 0},
                                true);
            if (!i) x = imaging::layer_norm(c, model, x, down + ".1", 1e-6f);
            for (int j = 0; j < depths[i]; ++j) {
                auto p = "stages." + index + "." + std::to_string(j);
                auto kernel = model.matrix(p + ".dwconv.weight", 7, 7, 1, dim);
                auto y = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, x), 1, 1, 3, 3, 1, 1);
                y = ggml_add(c, imaging::interleaved(c, y), model.tensor(p + ".dwconv.bias", dim));
                y = imaging::layer_norm(c, model, y, p + ".norm", 1e-6f);
                y = imaging::linear(c, model, imaging::rows(c, y), p + ".pwconv1", 4 * dim);
                y = imaging::linear(c, model, ggml_gelu_erf(c, y), p + ".pwconv2", dim);
                y = ggml_mul(c, y, model.tensor(p + ".gamma", dim));
                x = ggml_add(c, x, ggml_reshape_3d(c, y, dim, x->ne[1], x->ne[2]));
            }
            skip[i] = imaging::layer_norm(c, model, x, "norm" + index, 1e-6f);
        }
        return skip[3];
    }

    ggml_tensor *blur(ggml_tensor *x) {
        int d = x->ne[0], n = x->ne[1];
        auto left = ggml_view_3d(c, x, d, 1, n, x->nb[1], x->nb[2], 0);
        x = ggml_concat(c, left, x, 1);
        auto top = ggml_view_3d(c, x, d, n + 1, 1, x->nb[1], x->nb[2], 0);
        x = imaging::planar(c, ggml_concat(c, top, x, 2));
        return imaging::interleaved(c, ggml_pool_2d(c, x, GGML_OP_POOL_AVG, 2, 2, 1, 1, 0, 0));
    }

    ggml_tensor *affine(ggml_tensor *x, const std::string &p) {
        auto y = ggml_mul(c, x, model.tensor(p + ".scale", x->ne[0]));
        return ggml_add(c, y, model.tensor(p + ".offset", x->ne[0]));
    }

    ggml_tensor *decode(ggml_tensor *x, ggml_tensor *skip, int i) {
        auto p = "decoder.layers." + std::to_string(i);
        int dim = i == 2 ? 256 : 512;
        x = imaging::conv1x1(c, model, x, p + ".shuf.conv.0", 4 * dim, false);
        x = affine(x, p + ".shuf.conv.1");
        x = blur(imaging::pixel_shuffle_2x(c, ggml_relu(c, x)));
        x = ggml_relu(c, ggml_concat(c, x, affine(skip, p + ".bn"), 0));
        x = imaging::conv3x3(c, model, imaging::planar(c, x), p + ".conv.0", dim, 1, false);
        return affine(ggml_relu(c, x), p + ".conv.2");
    }

    ggml_tensor *attention(ggml_tensor *x, ggml_tensor *query, ggml_tensor *memory, ggml_tensor *pos,
                           const std::string &p) {
        auto heads = [&](ggml_tensor *t, const char *suffix) {
            auto y = imaging::linear(c, model, t, p + suffix, 256);
            return ggml_permute(c, ggml_reshape_3d(c, y, 32, 8, t->ne[1]), 0, 2, 1, 3);
        };
        auto q = heads(ggml_add(c, x, query), ".q");
        auto k = heads(ggml_add(c, memory, pos), ".k");
        auto v = heads(memory, ".v");
        auto y = imaging::scaled_dot_product_attention(c, q, k, v, 1.f / std::sqrt(32.f));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 256, 100);
        y = imaging::linear(c, model, y, p + ".out_proj", 256);
        return imaging::layer_norm(c, model, ggml_add(c, x, y), p + ".norm", 1e-5f);
    }

    ggml_tensor *colors(ggml_tensor **features) {
        ggml_tensor *memory[3];
        for (int i = 0; i < 3; ++i) {
            auto index = std::to_string(i);
            auto y = imaging::conv1x1(c, model, features[i], "input_proj." + index, 256);
            memory[i] = ggml_add(c, imaging::rows(c, y), model.tensor("level." + index, 256));
            positions[i] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 256, memory[i]->ne[1]);
            ggml_set_input(positions[i]);
        }
        auto query = model.tensor("query_embed", 256, 100);
        auto x = model.tensor("query_feat", 256, 100);
        for (int i = 0; i < 9; ++i) {
            auto index = std::to_string(i);
            x = attention(x, query, memory[i % 3], positions[i % 3], "cross." + index);
            x = attention(x, query, x, query, "self." + index);
            auto p = "ffn." + index;
            auto y = imaging::linear(c, model, x, p + ".linear1", 2048);
            y = imaging::linear(c, model, ggml_relu(c, y), p + ".linear2", 256);
            x = imaging::layer_norm(c, model, ggml_add(c, x, y), p + ".norm", 1e-5f);
        }
        x = imaging::layer_norm(c, model, x, "decoder_norm", 1e-5f);
        for (int i = 0; i < 3; ++i) {
            x = imaging::linear(c, model, x, "color_embed.layers." + std::to_string(i), 256);
            if (i < 2) x = ggml_relu(c, x);
        }
        return x;
    }

    DDColor(const Weights &model, int width, int height) : Graph(model, width, height, 0, 0) {
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, 3, size, size);
        ggml_set_input(input);
        auto rgb = ggml_div(c, ggml_sub(c, input, model.tensor("mean", 3)), model.tensor("std", 3));
        ggml_tensor *skip[4], *features[3];
        auto x = encoder(rgb, skip);
        for (int i = 0; i < 3; ++i) features[i] = x = decode(x, skip[2 - i], i);
        // Contract the refinement weights with the queries before expanding to 512x512.
        auto embedding = ggml_cont(c, ggml_transpose(c, colors(features)));
        auto ab = ggml_mul_mat(c, embedding, model.tensor("refine.color", 100, 2));
        x = ggml_relu(c, imaging::conv1x1(c, model, x, "decoder.last_shuf.conv.0", 4096));
        x = imaging::interleaved(c, ggml_reshape_4d(c, x, 4, 4, 256, 128 * 128));
        x = ggml_mul_mat(c, ab, imaging::rows(c, x));
        x = ggml_reshape_4d(c, x, 8, 4, 128, 128);
        x = ggml_cont(c, ggml_permute(c, x, 0, 2, 1, 3));
        x = blur(ggml_reshape_3d(c, x, 2, size, size));
        auto residual = ggml_mul_mat(c, model.tensor("refine.rgb", 3, 2), imaging::rows(c, rgb));
        output = ggml_add(c, ggml_add(c, imaging::rows(c, x), residual), model.tensor("refine_net.0.0.bias", 2));
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &image) override {
        pixels = imaging::rgb8(image);
        std::vector<float> values(size * size * 3);
        for (int y = 0; y < size; ++y) {
            float v = std::clamp((y + .5f) * height / size - .5f, 0.f, float(height - 1));
            int y0 = int(v), y1 = std::min(y0 + 1, height - 1);
            for (int x = 0; x < size; ++x) {
                float u = std::clamp((x + .5f) * width / size - .5f, 0.f, float(width - 1));
                int x0 = int(u), x1 = std::min(x0 + 1, width - 1);
                auto channel = [&](int k) {
                    auto row = [&](int j) {
                        auto p = pixels.data() + 3 * j * width + k;
                        return p[3 * x0] / 255.f * (1 - (u - x0)) + p[3 * x1] / 255.f * (u - x0);
                    };
                    return row(y0) * (1 - (v - y0)) + row(y1) * (v - y0);
                };
                float l = lightness(channel(0), channel(1), channel(2));
                std::fill_n(values.data() + 3 * (y * size + x), 3, srgb(inverse_lab((l + 16) / 116)));
            }
        }
        ggml_backend_tensor_set(input, values.data(), 0, ggml_nbytes(input));
        for (int i = 0; i < 3; ++i) {
            int n = 32 << i;
            std::vector<float> pos(n * n * 256);
            for (int j = 0; j < n; ++j) {
                float axis[128];
                for (int k = 0; k < 128; k += 2) {
                    float angle = (j + 1) / (n + 1e-6f) * 6.2831853f / std::pow(10000.f, k / 128.f);
                    axis[k] = std::sin(angle);
                    axis[k + 1] = std::cos(angle);
                }
                for (int k = 0; k < n; ++k) {
                    std::copy_n(axis, 128, pos.data() + (j * n + k) * 256);
                    std::copy_n(axis, 128, pos.data() + (k * n + j) * 256 + 128);
                }
            }
            ggml_backend_tensor_set(positions[i], pos.data(), 0, ggml_nbytes(positions[i]));
        }
    }

    void read(imaging_result &result) const override {
        std::vector<float> ab(ggml_nelements(output));
        ggml_backend_tensor_get(output, ab.data(), 0, ggml_nbytes(output));
        result.image.resize(pixels.size());
        auto byte = [](float v) { return uint8_t(std::nearbyint(255 * srgb(v))); };
        for (int y = 0; y < height; ++y) {
            for (int x = 0; x < width; ++x) {
                int i = 3 * (y * width + x);
                int j = 2 * ((y * size / height) * size + x * size / width);
                if (!std::isfinite(ab[j]) || !std::isfinite(ab[j + 1]))
                    throw std::runtime_error("invalid DDColor output");
                float l = lightness(pixels[i] / 255.f, pixels[i + 1] / 255.f, pixels[i + 2] / 255.f);
                float fy = (l + 16) / 116;
                float X = .950456f * inverse_lab(fy + ab[j] / 500);
                float Y = inverse_lab(fy);
                float Z = 1.088754f * inverse_lab(fy - ab[j + 1] / 200);
                result.image[i] = byte(3.240479f * X - 1.537150f * Y - .498535f * Z);
                result.image[i + 1] = byte(-.969256f * X + 1.875991f * Y + .041556f * Z);
                result.image[i + 2] = byte(.055648f * X - .204043f * Y + 1.057311f * Z);
            }
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<DDColor>(model, width, height);
}
}
