#include "blocks/swin.hpp"
#include "io/image.hpp"
#include "modules/layout.hpp"
#include <algorithm>

namespace birefnet {
namespace {
using std::string;
using std::to_string;

struct BiRefNet : imaging::SwinGraph {
    T rgb, prediction;
    const bool round_alpha;
    std::vector<uint8_t> original;

    T resize(T x, int n) {
        if (x->ne[1] == n) return x;
        uint32_t mode = GGML_SCALE_MODE_BILINEAR | GGML_SCALE_FLAG_ALIGN_CORNERS;
        return imaging::interleaved(c, ggml_interpolate(c, imaging::planar(c, x), n, n, x->ne[0], 1, mode));
    }

    T append(T x, T y) { return x ? ggml_concat(c, x, y, 0) : y; }

    T bn(T x, const string &name) {
        int d = x->ne[0];
        return ggml_add(c, ggml_mul(c, x, model.tensor(name + ".weight", d)), model.tensor(name + ".bias", d));
    }

    T conv(T x, const string &name, int out, int k = 3, bool bias = true) {
        int d = x->ne[0], n = x->ne[1], pad = k / 2;
        auto weight = model.matrix(name + ".weight", k, k, d, out);
        auto matrix = ggml_reshape_2d(c, weight, k * k * d, out);
        T y = nullptr;
        if (k == 1) {
            y = ggml_reshape_3d(c, ggml_mul_mat(c, matrix, imaging::rows(c, x)), out, n, n);
        } else {
            int step = n;
            while (int64_t(step) * n * k * k * d > (1 << 25)) step /= 2;
            for (int top = 0; top < n; top += step) {
                int start = std::max(0, top - pad), end = std::min(n, top + step + pad);
                auto strip = ggml_view_3d(c, x, d, n, end - start, x->nb[1], x->nb[2], start * x->nb[2]);
                auto cols = ggml_im2col(c, weight, imaging::planar(c, strip), 1, 1, pad, pad, 1, 1, true, weight->type);
                auto part = ggml_mul_mat(c, matrix, cols);
                part = ggml_view_3d(c, part, out, n, step, part->nb[1], part->nb[2], (top - start) * part->nb[2]);
                y = y ? ggml_concat(c, y, part, 2) : part;
            }
        }
        return bias ? ggml_add(c, y, model.tensor(name + ".bias", out)) : y;
    }

    T sample(T padded, T offsets, T mask, int n, int k, int start, int count) {
        int length = count * k * k;
        // Offsets are (dy, dx) pairs. The padded border supplies zero outside the image.
        auto coords = input(GGML_TYPE_F32, 2, length);
        auto &base = constants[coords];
        base.reserve(2 * length);
        for (int i = start; i < start + count; ++i)
            for (int j = 0; j < k * k; ++j) {
                base.push_back(i / n + j / k - k / 2 + 1);
                base.push_back(i % n + j % k - k / 2 + 1);
            }
        auto delta = ggml_view_2d(c, offsets, 2, length, 2 * sizeof(float), start * offsets->nb[1]);
        auto xy = ggml_clamp(c, ggml_add(c, delta, coords), 0, n + 1);
        xy = ggml_cont(c, ggml_transpose(c, xy));
        auto y = ggml_view_1d(c, xy, length, 0);
        auto x = ggml_view_1d(c, xy, length, xy->nb[1]);
        auto left = ggml_floor(c, x), top = ggml_floor(c, y);
        auto origin = ggml_add(c, ggml_scale(c, top, n + 3), left);
        auto dx = ggml_sub(c, x, left), dy = ggml_sub(c, y, top);
        auto modulation = ggml_view_1d(c, mask, length, start * mask->nb[1]);
        T result = nullptr;
        for (int j = 0; j < 4; ++j) {
            auto index = ggml_scale_bias(c, origin, 1, (j / 2) * (n + 3) + j % 2);
            auto data = ggml_get_rows(c, padded, ggml_cast(c, index, GGML_TYPE_I32));
            auto wx = j % 2 ? dx : ggml_scale_bias(c, dx, -1, 1);
            auto wy = j / 2 ? dy : ggml_scale_bias(c, dy, -1, 1);
            auto scale = ggml_mul(c, ggml_mul(c, wx, wy), modulation);
            auto part = ggml_mul(c, data, ggml_reshape_2d(c, scale, 1, length));
            result = result ? ggml_add(c, result, part) : part;
        }
        return ggml_reshape_2d(c, result, 64 * k * k, count);
    }

    T deform(T x, T padded, const string &name, int k) {
        int n = x->ne[1];
        auto offsets = conv(x, name + ".offset_conv", 2 * k * k, k);
        auto mask = ggml_scale(c, ggml_sigmoid(c, conv(x, name + ".modulator_conv", k * k, k)), 2);
        auto weight = model.matrix(name + ".regular_conv.weight", 64 * k * k, 256);
        T y = nullptr;
        int step = std::min(n * n, k == 7 ? 8192 : 32768);
        for (int i = 0; i < n * n; i += step) {
            auto columns = sample(padded, offsets, mask, n, k, i, step);
            auto part = ggml_mul_mat(c, weight, columns);
            y = y ? ggml_concat(c, y, part, 1) : part;
        }
        return ggml_relu(c, bn(ggml_reshape_3d(c, y, 256, n, n), name + ".bn"));
    }

    T block(T x, const string &name, int out) {
        x = ggml_relu(c, bn(conv(x, name + ".conv_in", 64), name + ".bn_in"));
        int n = x->ne[1];
        auto prefix = name + ".att.";
        auto padded = imaging::rows(c, ggml_pad_ext(c, x, 0, 0, 1, 2, 1, 2, 0, 0));
        auto y = deform(x, padded, prefix + "aspp1", 1);
        int branch = 0;
        for (int k : {1, 3, 7}) y = append(y, deform(x, padded, prefix + "branch." + to_string(branch++), k));
        auto avg = ggml_mean(c, ggml_reshape_2d(c, imaging::planar(c, x), n * n, 64));
        avg = conv(ggml_reshape_3d(c, avg, 64, 1, 1), prefix + "gap.1", 256, 1, false);
        avg = ggml_relu(c, bn(avg, prefix + "gap.2"));
        y = append(y, ggml_repeat_4d(c, avg, 256, n, n, 1));
        y = ggml_relu(c, bn(conv(y, prefix + "conv1", 64, 1, false), prefix + "bn1"));
        return bn(conv(y, name + ".conv_out", out), name + ".bn_out");
    }

    T patches(int n, int stage, int out) {
        int g = w / n;
        auto p = ggml_reshape_4d(c, imaging::planar(c, rgb), n, g, n, g * 3);
        p = ggml_cont_3d(c, ggml_permute(c, p, 2, 0, 3, 1), 3 * g * g, n, n);
        auto prefix = "ipt_blk" + to_string(stage);
        return conv(conv(p, prefix + ".conv1", 64), prefix + ".conv_out", out);
    }

    BiRefNet(const Weights &model, int width, int height, int size, const string &arch)
        : SwinGraph(model, width, height, size, size), round_alpha(arch == "birefnet-matting") {
        int dim = arch == "birefnet-lite" ? 96 : 192;
        rgb = input(GGML_TYPE_F32, 3, size, size);
        auto backbone = [&](T x) { return encode(x, "bb", dim, dim == 96 ? 7 : 12, dim == 96 ? 6 : 18); };
        auto features = backbone(rgb), small = backbone(resize(rgb, size / 2));
        T x = nullptr;
        for (int i = 1; i <= 4; ++i) {
            auto &f = features[i];
            f = append(f, resize(small[i], f->ne[1]));
            x = append(x, resize(f, size / 32));
        }
        x = block(x, "sq", dim * 16);
        for (int i = 4; i >= 1; --i) {
            int out = dim << (i - 1);
            auto id = to_string(i);
            auto detail = patches(x->ne[1], i + 1, i == 4 ? out / 4 : out / 2);
            x = block(append(x, detail), "dec" + id, out);
            if (i == 1) break;
            auto gate = ggml_relu(c, bn(conv(x, "gdt_convs_" + id + ".0", 16), "gdt_convs_" + id + ".1"));
            gate = ggml_sigmoid(c, conv(gate, "gdt_convs_attn_" + id + ".0", 1, 1));
            auto lateral = conv(features[i - 1], "lateral_block" + id + ".conv", out, 1);
            x = ggml_add(c, resize(ggml_mul(c, x, gate), lateral->ne[1]), lateral);
        }
        // A 1x1 projection commutes with bilinear interpolation. Upsample only the logits.
        auto weight = model.matrix("conv_out1.0.weight", 1, 1, dim + dim / 4, 1);
        auto project = [&](T feature, int first) {
            auto part = ggml_view_1d(c, weight, feature->ne[0], weight->nb[2] * first);
            return ggml_reshape_3d(c, ggml_mul_mat(c, part, imaging::rows(c, feature)), 1, feature->ne[1],
                                   feature->ne[2]);
        };
        auto coarse = resize(project(x, 0), size);
        auto detail = project(patches(size, 1, dim / 4), dim);
        auto logits = ggml_add(c, ggml_add(c, coarse, detail), model.tensor("conv_out1.0.bias", 1));
        prediction = ggml_sigmoid(c, logits);
        ggml_set_output(prediction);
        ggml_build_forward_expand(graph, prediction);
    }

    void populate(const Weights &, const imaging_image &image) override {
        original = imaging::rgb8(image);
        auto resized = imaging::bilinear_rgb(original, width, height, w);
        upload_rgb(rgb, resized);
        upload_constants();
    }

    void read(imaging_result &r) const override {
        std::vector<float> raw(size_t(w) * h);
        ggml_backend_tensor_get(prediction, raw.data(), 0, ggml_nbytes(prediction));
        std::vector<uint8_t> mask(raw.size());
        for (size_t i = 0; i < raw.size(); ++i) {
            if (!std::isfinite(raw[i])) throw std::runtime_error("non-finite BiRefNet output");
            float alpha = raw[i] * 255;
            mask[i] = uint8_t(round_alpha ? std::nearbyint(alpha) : alpha);
        }
        r.mask = imaging::bicubic_mask(mask, w, width, height);
        r.image.resize(4 * r.mask.size());
        for (size_t i = 0; i < r.mask.size(); ++i) {
            std::copy_n(original.data() + i * 3, 3, r.image.data() + i * 4);
            r.image[4 * i + 3] = r.mask[i];
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int size, const string &arch) {
    return std::make_unique<BiRefNet>(model, width, height, size, arch);
}
}
