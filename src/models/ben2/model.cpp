#include "blocks/swin.hpp"
#include "io/image.hpp"
#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/layout.hpp"
#include <algorithm>
#include <cmath>

namespace ben2 {
namespace {
using T = ggml_tensor *;
using std::string;
using std::to_string;
using Features = std::array<T, 5>;

struct BEN : imaging::SwinGraph {
    T rgb, alpha, prediction;
    std::vector<uint8_t> original;

    Features backbone() { return encode(ggml_concat(c, split(rgb), resize(rgb, w / 2), 3), "backbone", 128, 12, 18); }

    T batch(T x, int first, int count = 1) {
        return ggml_view_4d(c, x, x->ne[0], x->ne[1], x->ne[2], count, x->nb[1], x->nb[2], x->nb[3], first * x->nb[3]);
    }

    T split(T x) {
        int n = x->ne[1] / 2;
        auto pieces = ggml_reshape_4d(c, x, x->ne[0] * n, 2, n, 2);
        return ggml_cont_4d(c, ggml_permute(c, pieces, 0, 2, 1, 3), x->ne[0], n, n, 4);
    }

    T join(T x) {
        int n = x->ne[1];
        auto pieces = ggml_reshape_4d(c, x, x->ne[0] * n, n, 2, 2);
        return ggml_cont_3d(c, ggml_permute(c, pieces, 0, 2, 1, 3), x->ne[0], 2 * n, 2 * n);
    }

    T resize(T x, int size, bool nearest = false) {
        if (size == x->ne[1]) return x;
        auto mode = nearest ? GGML_SCALE_MODE_NEAREST : GGML_SCALE_MODE_BILINEAR;
        return imaging::interleaved(c,
                                    ggml_interpolate(c, imaging::planar(c, x), size, size, x->ne[0], x->ne[3], mode));
    }

    T pool(T x, int factor) {
        if (factor == 1) return x;
        return imaging::interleaved(
            c, ggml_pool_2d(c, imaging::planar(c, x), GGML_OP_POOL_AVG, factor, factor, factor, factor, 0, 0));
    }

    T position(int n) {
        auto p = input(GGML_TYPE_F32, 128, n * n);
        auto &values = constants[p];
        for (int y = 0; y < n; ++y)
            for (int x = 0; x < n; ++x)
                for (int a : {y, x})
                    for (int j = 0; j < 32; ++j) {
                        float t = (a + 0.5f) * 6.28318530718f / (n + 1e-6f) / std::pow(10000.f, j / 32.f);
                        values.push_back(std::sin(t));
                        values.push_back(std::cos(t));
                    }
        return p;
    }

    T attend(const string &base, int index, T q, T kv, T qpos = nullptr, T kpos = nullptr) {
        auto name = base + ".attention." + to_string(index);
        auto query = linear(qpos ? ggml_add(c, q, qpos) : q, name + ".q", 128);
        auto key = linear(kpos ? ggml_add(c, kv, kpos) : kv, name + ".k", 128);
        auto value = linear(kv, name + ".v", 128);
        auto y = imaging::scaled_dot_product_attention(c, query, key, value, 1.f / std::sqrt(128.f));
        return ggml_add(c, q, linear(y, name + ".out_proj", 128));
    }

    T feed(T x, const string &name, int index) {
        x = norm(x, name + ".norm1");
        auto y = linear(x, name + ".linear" + to_string(index), 256);
        y = linear(ggml_gelu_erf(c, y), name + ".linear" + to_string(index + 1), 128);
        return norm(ggml_add(c, x, y), name + ".norm2");
    }

    T refine(T x, int stage) {
        bool coarse = stage == 5;
        string name = coarse ? "multifieldcrossatt" : "dec_blk" + to_string(stage);
        int n = x->ne[1];
        T local = batch(x, 0, 4), global = batch(x, 4);
        if (coarse) {
            auto combined = join(local);
            T keys = nullptr, pos = nullptr;
            for (int r : {1, 4, 8}) {
                auto k = imaging::rows(c, pool(combined, 2 * r));
                auto p = position(n / r);
                keys = keys ? ggml_concat(c, keys, k, 1) : k;
                pos = pos ? ggml_concat(c, pos, p, 1) : p;
            }
            auto y = attend(name, 0, imaging::rows(c, global), keys, position(n), pos);
            global = ggml_reshape_3d(c, feed(y, name, 1), 128, n, n);
        } else {
            auto weight = model.matrix(name + ".sal_conv.weight", 1, 1, 128, 1);
            auto y = ggml_mul_mat(c, ggml_reshape_2d(c, weight, 128, 1), imaging::rows(c, global));
            y = ggml_sigmoid(c, ggml_add(c, y, model.tensor(name + ".sal_conv.bias", 1)));
            auto gate = split(resize(ggml_reshape_3d(c, y, 1, n, n), n * 2, true));
            local = ggml_mul(c, local, gate);
        }

        T patches = split(global), updated = nullptr;
        for (int i = 0; i < 4; ++i) {
            auto part = batch(patches, i);
            auto kv = imaging::rows(c, part);
            if (!coarse) {
                kv = ggml_concat(c, kv, imaging::rows(c, pool(part, 2)), 1);
                kv = ggml_concat(c, kv, imaging::rows(c, pool(part, 4)), 1);
            }
            auto y = attend(name, i + int(coarse), imaging::rows(c, batch(local, i)), kv);
            updated = updated ? ggml_concat(c, updated, y, 1) : y;
        }
        local = ggml_reshape_4d(c, feed(updated, name, 3), 128, n, n, 4);
        if (!coarse) global = ggml_add(c, global, resize(join(local), n, true));
        return ggml_concat(c, local, global, 3);
    }

    T conv(T x, const string &name, int out, bool activate = true) {
        int d = x->ne[0], n = x->ne[1], b = x->ne[3];
        T y = nullptr;
        if (n <= 256) {
            y = imaging::conv3x3(c, model, imaging::planar(c, x), name, out);
        } else {
            // Bound im2col scratch space while keeping instance normalization global.
            for (int top = 0; top < n; top += 128) {
                int start = std::max(0, top - 1), end = std::min(n, top + 129);
                auto strip = ggml_view_3d(c, x, d, n, end - start, x->nb[1], x->nb[2], start * x->nb[2]);
                auto z = imaging::conv3x3(c, model, imaging::planar(c, strip), name, out);
                z = ggml_view_3d(c, z, out, n, 128, z->nb[1], z->nb[2], (top - start) * z->nb[2]);
                y = y ? ggml_concat(c, y, z, 2) : z;
            }
        }
        if (!activate) return y;
        y = ggml_reshape_2d(c, imaging::planar(c, y), n * n, out * b);
        y = ggml_gelu_erf(c, ggml_norm(c, y, 1e-5f));
        return imaging::interleaved(c, ggml_reshape_4d(c, y, n, n, out, b));
    }

    BEN(const Weights &model, int width, int height, int size) : SwinGraph(model, width, height, size, size) {
        rgb = input(GGML_TYPE_F32, 3, size, size);
        auto pyramid = backbone();
        T x = nullptr;
        for (int i = 5; i > 0; --i) {
            auto feature = conv(pyramid[i - 1], "output" + to_string(i) + ".0", 128);
            if (x) feature = ggml_add(c, feature, resize(x, feature->ne[1]));
            x = refine(feature, i);
            if (i != 5) x = conv(x, "conv" + to_string(i) + ".0", 128);
        }
        x = ggml_add(c, join(batch(x, 0, 4)), resize(batch(x, 4), size / 4));
        x = conv(x, "insmask_head.0", 384);
        x = conv(x, "insmask_head.3", 384);
        x = conv(x, "insmask_head.6", 128, false);
        auto shallow = conv(rgb, "shallow.0", 128, false);
        x = ggml_add(c, x, resize(shallow, size / 4));
        x = conv(resize(x, size / 2, true), "upsample1.0", 128);
        x = ggml_add(c, x, resize(shallow, size / 2));
        x = conv(resize(x, size, true), "upsample2.0", 128);
        x = ggml_sigmoid(c, conv(x, "output.0", 1, false));
        prediction = imaging::planar(c, x);
        ggml_set_output(prediction);
        alpha = ggml_interpolate(c, prediction, width, height, 1, 1, GGML_SCALE_MODE_BILINEAR);
        ggml_set_output(alpha);
        ggml_build_forward_expand(graph, alpha);
    }

    void populate(const Weights &, const imaging_image &image) override {
        original = imaging::rgb8(image);
        auto resized = imaging::lanczos_rgb(original, width, height, w);
        upload_rgb(rgb, resized);
        upload_constants();
    }

    void read(imaging_result &r) const override {
        size_t count = size_t(width) * height;
        if (r.refine_foreground) {
            std::vector<float> raw(size_t(w) * h);
            ggml_backend_tensor_get(prediction, raw.data(), 0, ggml_nbytes(prediction));
            std::vector<uint8_t> mask(raw.size());
            for (size_t i = 0; i < raw.size(); ++i) {
                if (!std::isfinite(raw[i])) throw std::runtime_error("non-finite BEN2 output");
                mask[i] = uint8_t(raw[i] * 255);
            }
            r.mask = imaging::bicubic_mask(mask, w, width, height);
            r.image.resize(4 * count);
            refine_foreground(original, r.mask, width, height, r.image);
            return;
        }
        std::vector<float> values(count);
        ggml_backend_tensor_get(alpha, values.data(), 0, ggml_nbytes(alpha));
        auto [low, high] = std::minmax_element(values.begin(), values.end());
        float range = *high - *low;
        r.mask.resize(count);
        r.image.resize(4 * count);
        for (size_t i = 0; i < count; ++i) {
            if (!std::isfinite(values[i])) throw std::runtime_error("non-finite BEN2 output");
            float a = range > 0 ? (values[i] - *low) / range : 0;
            std::copy_n(original.data() + i * 3, 3, r.image.data() + i * 4);
            r.image[i * 4 + 3] = r.mask[i] = uint8_t(a * 255);
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int size) {
    return std::make_unique<BEN>(model, width, height, size);
}
}
