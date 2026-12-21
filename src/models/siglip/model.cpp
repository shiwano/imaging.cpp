#include "config.hpp"
#include "blocks/transformer.hpp"
#include "io/image.hpp"
#include "modules/feed_forward.hpp"

namespace siglip {
namespace {
struct Siglip : imaging::Transformer {
    const Config &cfg;
    T input, output;

    T mlp(T x, const string &name, const Tower &t) {
        return imaging::feed_forward(c, model, x, name + ".fc1", name + ".fc2", t.mlp, ggml_gelu);
    }

    T encode(T x, const string &prefix, const Tower &t) {
        x = ggml_add(c, x, model.tensor(prefix + ".position", t.dim, x->ne[1]));
        for (int i = 0; i < t.layers; ++i) {
            auto name = prefix + ".layers." + std::to_string(i);
            auto y = norm(x, name + ".layer_norm1");
            x = ggml_add(c, x, attention(y, y, y, name + ".self_attn", t.dim, t.heads));
            x = ggml_add(c, x, mlp(norm(x, name + ".layer_norm2"), name + ".mlp", t));
        }
        return x;
    }

    Siglip(const Weights &model, const Config &config, int width, int height)
        : Transformer(model, width, height, 0, 0), cfg(config) {
        if (width) {
            const auto &t = cfg.vision;
            input = ggml_new_tensor_3d(c, GGML_TYPE_F32, cfg.size, cfg.size, 3);
            auto x = patch_embedding(input, "vision.embeddings.patch_embedding", cfg.patch, t.dim);
            x = norm(encode(x, "vision", t), "vision.post_layernorm");
            x = attention(model.tensor("vision.head.probe", t.dim), x, x, "vision.head.attention", t.dim, t.heads);
            output = ggml_add(c, x, mlp(norm(x, "vision.head.layernorm"), "vision.head.mlp", t));
        } else {
            const auto &t = cfg.text;
            input = ggml_new_tensor_1d(c, GGML_TYPE_I32, 64);
            auto x = ggml_get_rows(c, model.matrix("text.embeddings.token_embedding.weight", t.dim, 256000), input);
            x = norm(encode(x, "text", t), "text.final_layer_norm");
            output = linear(ggml_view_1d(c, x, t.dim, 63 * x->nb[1]), "text.head", cfg.vision.dim);
        }
        ggml_set_input(input);
        ggml_build_forward_expand(graph, output);
    }

    void configure(const Weights &, const imaging_request &request) override {
        if (request.task == Task::TextEmbed) {
            auto ids = tokenize(cfg, request.text);
            ggml_backend_tensor_set(input, ids.data(), 0, ggml_nbytes(input));
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        if (!width) return;
        auto pixels = imaging::bilinear_rgb(imaging::rgb8(image), width, height, cfg.size);
        std::vector<float> data(pixels.size());
        int area = cfg.size * cfg.size;
        for (int i = 0; i < area; ++i)
            for (int k = 0; k < 3; ++k)
                data[k * area + i] = pixels[3 * i + k] / 127.5f - 1.f;
        ggml_backend_tensor_set(input, data.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &r) const override {
        r.logit_params = cfg.logit_params;
        r.embedding.resize(cfg.vision.dim);
        ggml_backend_tensor_get(output, r.embedding.data(), 0, ggml_nbytes(output));
        double sum = 0;
        for (double v : r.embedding) sum += v * v;
        if (!std::isfinite(sum) || sum == 0) throw std::runtime_error("invalid SigLIP 2 embedding");
        for (float &v : r.embedding) v /= std::sqrt(sum);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, const Config &cfg, int width, int height) {
    return std::make_unique<Siglip>(model, cfg, width, height);
}

void load(imaging_model &model, const gguf_context *file) {
    auto integer = [&](const std::string &key, uint32_t limit) {
        auto id = gguf_find_key(file, ("siglip2." + key).c_str());
        if (id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_UINT32)
            throw std::runtime_error("missing SigLIP 2 " + key);
        auto value = gguf_get_val_u32(file, id);
        if (!value || value > limit) throw std::runtime_error("invalid SigLIP 2 " + key);
        return int(value);
    };
    auto tower = [&](const std::string &prefix) {
        Tower t{integer(prefix + ".hidden_size", 4096), integer(prefix + ".intermediate_size", 16384),
                integer(prefix + ".num_hidden_layers", 64), integer(prefix + ".num_attention_heads", 64)};
        if (t.dim % t.heads) throw std::runtime_error("invalid attention dimensions");
        return t;
    };
    model.siglip = std::make_shared<Config>();
    auto &cfg = *model.siglip;
    auto scale = gguf_find_key(file, "siglip2.logit_scale");
    auto bias = gguf_find_key(file, "siglip2.logit_bias");
    if (scale >= 0 && bias >= 0 && gguf_get_kv_type(file, scale) == GGUF_TYPE_FLOAT32 &&
        gguf_get_kv_type(file, bias) == GGUF_TYPE_FLOAT32) {
        LogitParams params{gguf_get_val_f32(file, scale), gguf_get_val_f32(file, bias)};
        if (std::isfinite(params.scale) && std::isfinite(params.bias)) cfg.logit_params = params;
    }
    cfg.vision = tower("vision");
    cfg.text = tower("text");
    cfg.size = integer("image_size", 1024);
    cfg.patch = integer("patch_size", 32);
    if (cfg.size < cfg.patch || cfg.size / cfg.patch > 64) throw std::runtime_error("invalid patch grid");
    build(model, cfg, cfg.size, cfg.size);
    build(model, cfg, 0, 0);
    load_tokenizer(cfg, file);
}
}
