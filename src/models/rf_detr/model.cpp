#include "blocks/dinov2.hpp"
#include <algorithm>
#include <cmath>
#include <numeric>

namespace rf_detr {
namespace {
using namespace imaging;

struct Nano : DINOv2 {
    Tensor anchors, frequencies, boxes, logits;
    float threshold = 0.5f;

    Tensor slice(Tensor x, int start, int count) {
        return ggml_cont(c, ggml_view_2d(c, x, count, x->ne[1], x->nb[1], start * sizeof(float)));
    }

    Tensor windows(Tensor x, bool partition) {
        int a = partition ? 2 : 12, b = partition ? 12 : 2;
        x = ggml_reshape_4d(c, x, dim * 12, a, b, 2);
        return ggml_cont_3d(c, ggml_permute(c, x, 0, 2, 1, 3), dim, 144, 4);
    }

    Tensor backbone() {
        auto x = patch_embedding(c, model, rgb, "patch", dim, {16, 16, 0});
        x = ggml_concat(c, model.tensor("cls", dim), x, 1);
        x = ggml_add(c, x, model.tensor("position", dim, 577));
        auto cls = ggml_repeat_4d(c, ggml_view_1d(c, x, dim, 0), dim, 1, 4, 1);
        auto patches = ggml_view_2d(c, x, dim, 576, x->nb[1], x->nb[1]);
        x = ggml_concat(c, cls, windows(patches, true), 1);
        Tensor features = nullptr;
        for (int i = 0; i < 12; ++i) {
            bool global = i == 3 || i == 6 || i == 9;
            if (global) x = ggml_reshape_2d(c, x, dim, 580);
            x = transform(x, "", i);
            if (global) x = ggml_reshape_3d(c, x, dim, 145, 4);
            if (i % 3 != 2) continue;
            auto tokens = ggml_view_3d(c, x, dim, 144, 4, x->nb[1], x->nb[2], x->nb[1]);
            auto stage = windows(ggml_cont(c, tokens), false);
            stage = norm(ggml_reshape_3d(c, stage, dim, 24, 24), "backbone_norm");
            features = features ? ggml_concat(c, features, stage, 0) : stage;
        }
        return features;
    }

    Tensor project(Tensor x) {
        auto conv = [&](Tensor input, const string &name, bool spatial) {
            auto y = spatial ? conv3x3(c, model, planar(c, input), name + ".conv", 128, 1, false)
                             : conv1x1(c, model, input, name + ".conv", 256, false);
            return ggml_silu(c, norm(y, name + ".bn", 1e-5f));
        };
        auto features = conv(x, "0.cv1", false);
        x = ggml_reshape_3d(c, slice(rows(c, features), 128, 128), 128, 24, 24);
        for (int i = 0; i < 3; ++i) {
            auto base = "0.m." + std::to_string(i);
            x = conv(conv(x, base + ".cv1", true), base + ".cv2", true);
            features = ggml_concat(c, features, x, 0);
        }
        return rows(c, norm(conv(features, "0.cv2", false), "1"));
    }

    Tensor refine(Tensor reference, Tensor delta) {
        auto size = slice(reference, 2, 2);
        auto offset = ggml_mul(c, slice(delta, 0, 2), size);
        auto center = ggml_add(c, slice(reference, 0, 2), offset);
        return ggml_concat(c, center, ggml_mul(c, size, ggml_exp(c, slice(delta, 2, 2))), 0);
    }

    Tensor predict(Tensor x, const string &base) {
        for (int i = 0; i < 2; ++i)
            x = ggml_relu(c, linear(c, model, x, base + std::to_string(i), 256));
        return linear(c, model, x, base + "2", 4);
    }

    Tensor proposals(Tensor memory) {
        auto x = norm(linear(c, model, memory, "enc_output", 256), "enc_output_norm", 1e-5f);
        auto scores = linear(c, model, x, "enc_out_class_embed", 91);
        auto best = ggml_pool_1d(c, scores, GGML_OP_POOL_MAX, 91, 91, 0);
        auto indices = ggml_argsort_top_k(c, ggml_reshape_1d(c, best, 576), 300);
        auto candidates = refine(anchors, predict(x, "enc_box."));
        return refine(ggml_get_rows(c, candidates, indices), model.tensor("reference", 4, 300));
    }

    Tensor encode(Tensor reference) {
        Tensor embedding = nullptr;
        for (int i : {1, 0, 2, 3}) {
            auto coord = slice(reference, i, 1);
            auto phase = ggml_mul_mat(c, frequencies, coord);
            auto sine = ggml_reshape_2d(c, ggml_sin(c, phase), 1, 64 * 300);
            auto cosine = ggml_reshape_2d(c, ggml_cos(c, phase), 1, 64 * 300);
            auto part = ggml_reshape_2d(c, ggml_concat(c, sine, cosine, 0), 128, 300);
            embedding = embedding ? ggml_concat(c, embedding, part, 0) : part;
        }
        auto hidden = ggml_relu(c, linear(c, model, embedding, "ref_point_head.layers.0", 256));
        return linear(c, model, hidden, "ref_point_head.layers.1", 256);
    }

    Tensor self_attention(Tensor x, Tensor pos, const string &base) {
        auto query = ggml_add(c, x, pos);
        auto heads = [&](Tensor input, const string &name) {
            auto y = linear(c, model, input, base + name, 256);
            return ggml_permute(c, ggml_reshape_3d(c, y, 32, 8, 300), 0, 2, 1, 3);
        };
        auto y = scaled_dot_product_attention(c, heads(query, "q"), heads(query, "k"), heads(x, "v"), 1.f / std::sqrt(32.f));
        y = ggml_cont_2d(c, ggml_permute(c, y, 0, 2, 1, 3), 256, 300);
        return linear(c, model, y, base + "out_proj", 256);
    }

    Tensor sample(Tensor values, Tensor locations) {
        // align_corners=false, with a zero border on all four sides.
        auto padded = ggml_pad_ext(c, ggml_reshape_3d(c, values, 256, 24, 24), 0, 0, 1, 1, 1, 1, 0, 0);
        auto heads = ggml_permute(c, ggml_reshape_3d(c, padded, 16, 16, 676), 0, 2, 1, 3);
        auto grid = ggml_clamp(c, ggml_scale_bias(c, locations, 24.f, 0.5f), 0, 25);
        auto low = ggml_clamp(c, ggml_floor(c, grid), 0, 24);
        auto frac = ggml_sub(c, grid, low);
        auto index = ggml_add(c, slice(low, 0, 1), ggml_scale(c, slice(low, 1, 1), 26));
        auto corner = [&](int offset) {
            auto idx = ggml_cast(c, ggml_scale_bias(c, index, 1, float(offset)), GGML_TYPE_I32);
            idx = ggml_reshape_3d(c, idx, 2, 16, 300);
            idx = ggml_cont_2d(c, ggml_permute(c, idx, 0, 2, 1, 3), 600, 16);
            auto pixels = ggml_get_rows(c, heads, idx);
            pixels = ggml_reshape_4d(c, pixels, 16, 2, 300, 16);
            return ggml_cont_2d(c, ggml_permute(c, pixels, 0, 1, 3, 2), 16, 9600);
        };
        auto mix = [&](Tensor a, Tensor b, int axis) {
            return ggml_add(c, a, ggml_mul(c, ggml_sub(c, b, a), slice(frac, axis, 1)));
        };
        return mix(mix(corner(0), corner(1), 0), mix(corner(26), corner(27), 0), 1);
    }

    Tensor cross_attention(Tensor query, Tensor memory, Tensor reference, const string &base) {
        auto values = linear(c, model, memory, base + "value_proj", 256);
        auto offsets = linear(c, model, query, base + "sampling_offsets", 64);
        auto size = ggml_scale(c, slice(reference, 2, 2), 0.25f);
        auto locations = ggml_add(c, ggml_mul(c, offsets, size), slice(reference, 0, 2));
        auto samples = sample(values, ggml_reshape_2d(c, locations, 2, 9600));
        auto weights = linear(c, model, query, base + "attention_weights", 32);
        weights = ggml_soft_max(c, ggml_reshape_2d(c, weights, 2, 4800));
        auto weighted = ggml_mul(c, samples, ggml_reshape_2d(c, weights, 1, 9600));
        weighted = ggml_reshape_2d(c, weighted, 32, 4800);
        auto y = ggml_add(c, slice(weighted, 0, 16), slice(weighted, 16, 16));
        return linear(c, model, ggml_reshape_2d(c, y, 256, 300), base + "output_proj", 256);
    }

    Nano(const Weights &m, int width, int height) : DINOv2(m, width, height, 384) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 384, 384, 3);
        anchors = ggml_new_tensor_2d(c, GGML_TYPE_F32, 4, 576);
        frequencies = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, 64);
        for (auto t : {rgb, anchors, frequencies}) ggml_set_input(t);

        auto memory = project(backbone());
        auto reference = proposals(memory);
        auto pos = encode(reference);
        auto x = model.tensor("query", 256, 300);
        for (int i = 0; i < 2; ++i) {
            auto base = "layers." + std::to_string(i) + ".";
            auto a = self_attention(x, pos, base + "self_attn.");
            x = norm(ggml_add(c, x, a), base + "norm1", 1e-5f);
            auto b = cross_attention(ggml_add(c, x, pos), memory, reference, base + "cross_attn.");
            x = norm(ggml_add(c, x, b), base + "norm2", 1e-5f);
            auto y = feed_forward(c, model, x, base + "linear1", base + "linear2", 2048, ggml_relu);
            x = norm(ggml_add(c, x, y), base + "norm3", 1e-5f);
        }
        x = norm(x, "norm", 1e-5f);
        boxes = refine(reference, predict(x, "bbox_embed.layers."));
        logits = linear(c, model, x, "class_embed", 91);
        for (auto t : {boxes, logits}) {
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
    }

    void configure(const Weights &, const imaging_request &request) override {
        threshold = request.score_threshold;
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = bilinear_rgb(rgb8(image), width, height, 384);
        constexpr float mean[] = {0.485f, 0.456f, 0.406f}, stddev[] = {0.229f, 0.224f, 0.225f};
        std::vector<float> input(pixels.size());
        for (int k = 0; k < 3; ++k)
            for (int i = 0; i < 384 * 384; ++i)
                input[k * 384 * 384 + i] = (pixels[3 * i + k] / 255.f - mean[k]) / stddev[k];
        ggml_backend_tensor_set(rgb, input.data(), 0, ggml_nbytes(rgb));
        std::array<std::array<float, 4>, 576> grid;
        for (int i = 0; i < 576; ++i)
            grid[i] = {(i % 24 + 0.5f) / 24, (i / 24 + 0.5f) / 24, 0.05f, 0.05f};
        ggml_backend_tensor_set(anchors, grid.data(), 0, sizeof(grid));
        float freq[64];
        for (int i = 0; i < 64; ++i) freq[i] = 6.283185307f / std::pow(10000.f, i / 64.f);
        ggml_backend_tensor_set(frequencies, freq, 0, sizeof(freq));
    }

    void read(imaging_result &result) const override {
        std::vector<float> scores(300 * 91), coords(300 * 4);
        ggml_backend_tensor_get(logits, scores.data(), 0, ggml_nbytes(logits));
        ggml_backend_tensor_get(boxes, coords.data(), 0, ggml_nbytes(boxes));
        std::vector<int> order;
        for (int i = 0; i < 300 * 91; ++i) {
            scores[i] = 1.f / (1.f + std::exp(-scores[i]));
            if (scores[i] > threshold) order.push_back(i);
        }
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return scores[a] > scores[b]; });
        if (order.size() > 300) order.resize(300);
        for (int index : order) {
            auto box = coords.data() + 4 * (index / 91);
            auto edge = [&](int axis, int extent, bool upper) {
                float pos = (box[axis] + (upper ? 0.5f : -0.5f) * box[axis + 2]) * extent;
                if (!std::isfinite(pos)) throw std::runtime_error("invalid RF-DETR box");
                pos = std::clamp(pos, 0.f, float(extent));
                return int(upper ? std::ceil(pos) : std::floor(pos));
            };
            imaging_detection d{edge(0, width, false), edge(1, height, false), edge(0, width, true),
                                edge(1, height, true), index % 91, scores[index]};
            if (d.x0 < d.x1 && d.y0 < d.y1) result.detections.push_back(d);
        }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<Nano>(model, width, height);
}
}
