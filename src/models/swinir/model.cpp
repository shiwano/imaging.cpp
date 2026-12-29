#include "blocks/swin.hpp"
#include "io/image.hpp"
#include <algorithm>
#include <limits>

namespace swinir {
namespace {
constexpr float mean[] = {0.4488f, 0.4371f, 0.4040f};

struct SwinIR : imaging::SwinGraph {
    T rgb, output;

    SwinIR(const Weights &model, int width, int height) : SwinGraph(model, width, height, 0, 0) {
        int pw = (width / 7 + 1) * 7, ph = (height / 7 + 1) * 7;
        if (int64_t(pw) * ph * 540 > std::numeric_limits<int>::max())
            throw std::invalid_argument("SwinIR QKV exceeds 32-bit indexing");
        rgb = input(GGML_TYPE_F32, 3, pw, ph);
        Windows layouts[] = {windows(pw, ph, 0, 1, 7), windows(pw, ph, 3, 1, 7)};
        auto conv = [&](T x, const std::string &name, int channels = 180) {
            return imaging::conv3x3(c, model, imaging::planar(c, x), name, channels);
        };
        auto first = conv(rgb, "conv_first");
        auto x = norm(first, "patch_embed.norm");
        for (int i = 0; i < 6; ++i) {
            auto prefix = "layers." + std::to_string(i);
            auto skip = x;
            for (int j = 0; j < 6; ++j)
                x = swin(x, prefix + ".residual_group.blocks." + std::to_string(j), layouts[j % 2], 30, 2);
            auto name = prefix + ".conv";
            // Keep the last two residual convolutions in range on backends with F16 matrix inputs.
            if (i >= 4) {
                x = imaging::planar(c, ggml_scale(c, x, 1.f / 1024));
                x = imaging::conv3x3(c, model, x, name, 180, 1, false);
                x = ggml_add(c, ggml_scale(c, x, 1024), model.tensor(name + ".bias", 180));
            } else {
                x = conv(x, name);
            }
            x = ggml_add(c, x, skip);
        }
        x = ggml_add(c, conv(norm(x, "norm"), "conv_after_body"), first);
        output = ggml_add(c, conv(x, "conv_last", 3), rgb);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        upload_constants();
        auto pixels = imaging::planar_rgb(image);
        std::vector<float> data(ggml_nelements(rgb));
        auto mirror = [](int i, int n) {
            // SwinIR applies reflect padding if the initial flip falls short of a full window.
            if (n == 1) return 0;
            if (i >= 2 * n) i = 2 * (2 * n - 1) - i;
            return std::min(i, 2 * n - 1 - i);
        };
        for (int y = 0; y < rgb->ne[2]; ++y)
            for (int x = 0; x < rgb->ne[1]; ++x)
                for (int k = 0; k < 3; ++k) {
                    float v = pixels[(k * height + mirror(y, height)) * width + mirror(x, width)];
                    data[(y * rgb->ne[1] + x) * 3 + k] = (v - mean[k]) * 255;
                }
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &result) const override {
        std::vector<float> data(ggml_nelements(output));
        ggml_backend_tensor_get(output, data.data(), 0, ggml_nbytes(output));
        result.image.resize(size_t(width) * height * 3);
        for (int y = 0; y < height; ++y)
            for (int i = 0; i < width * 3; ++i) {
                float v = data[y * output->ne[1] * 3 + i] / 255 + mean[i % 3];
                if (!std::isfinite(v)) throw std::runtime_error("non-finite SwinIR output");
                result.image[y * width * 3 + i] = uint8_t(std::nearbyint(std::clamp(v, 0.f, 1.f) * 255));
            }
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<SwinIR>(model, width, height);
}
}
