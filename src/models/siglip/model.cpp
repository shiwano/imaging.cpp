#include "blocks/transformer.hpp"
#include "io/image.hpp"

namespace siglip {
namespace {
struct Siglip : imaging::Transformer {
    T rgb, output;

    T mlp(T x, const string &name) {
        return linear(ggml_gelu(c, linear(x, name + ".fc1", 3072)), name + ".fc2", 768);
    }

    Siglip(const Weights &model, int width, int height) : Transformer(model, width, height, 0, 0) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, 224, 224, 3);
        ggml_set_input(rgb);
        auto x = ggml_add(c, patch16(rgb, "embeddings.patch_embedding"), model.tensor("position", 768, 196));
        for (int i = 0; i < 12; ++i) {
            auto name = "layers." + std::to_string(i);
            auto y = norm(x, name + ".layer_norm1");
            x = ggml_add(c, x, attention(y, y, y, name + ".self_attn", 768, 12));
            x = ggml_add(c, x, mlp(norm(x, name + ".layer_norm2"), name + ".mlp"));
        }
        x = norm(x, "post_layernorm");
        x = attention(model.tensor("head.probe", 768), x, x, "head.attention", 768, 12);
        output = ggml_add(c, x, mlp(norm(x, "head.layernorm"), "head.mlp"));
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::resize_rgb(imaging::rgb8(image), width, height, 224, 224, true);
        std::vector<float> data(pixels.size());
        for (int i = 0; i < 224 * 224; ++i)
            for (int k = 0; k < 3; ++k)
                data[k * 224 * 224 + i] = pixels[3 * i + k] / 127.5f - 1.f;
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &r) const override {
        r.embedding.resize(768);
        ggml_backend_tensor_get(output, r.embedding.data(), 0, ggml_nbytes(output));
        double sum = 0;
        for (double v : r.embedding) sum += v * v;
        if (!std::isfinite(sum) || sum == 0) throw std::runtime_error("invalid SigLIP embedding");
        for (float &v : r.embedding) v /= std::sqrt(sum);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<Siglip>(model, width, height);
}
}
