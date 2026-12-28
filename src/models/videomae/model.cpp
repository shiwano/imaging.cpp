#include "blocks/transformer.hpp"
#include "io/image.hpp"
#include "io/utf8.hpp"
#include "modules/feed_forward.hpp"
#include <algorithm>

namespace videomae {
namespace {
constexpr int classes = 400;

struct VideoMAE : imaging::Transformer {
    T input, output;

    VideoMAE(const Weights &weights, int width, int height) : Transformer(weights, width, height, 0, 0) {
        input = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1536, 1568);
        ggml_set_input(input);
        auto x = ggml_add(c, linear(input, "patch", 768), model.tensor("position", 768, 1568));
        for (int i = 0; i < 12; ++i) {
            auto name = "block." + std::to_string(i);
            auto y = norm(x, name + ".norm1", 1e-12f);
            x = ggml_add(c, x, attention(y, y, y, name + ".attn", 768, 12));
            y = imaging::feed_forward(c, model, norm(x, name + ".norm2", 1e-12f), name + ".fc1", name + ".fc2", 3072,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, y);
        }
        x = ggml_reshape_1d(c, ggml_mean(c, ggml_cont(c, ggml_transpose(c, x))), 768);
        output = ggml_soft_max(c, linear(norm(x, "fc_norm", 1e-5f), "classifier", classes));
        ggml_build_forward_expand(graph, output);
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->op == GGML_OP_MUL_MAT) ggml_prec_set_acc(node, GGML_PREC_F32);
        }
    }

    void configure(const Weights &, const imaging_request &request) override {
        constexpr float mean[] = {0.485f, 0.456f, 0.406f};
        constexpr float stddev[] = {0.229f, 0.224f, 0.225f};
        std::vector<float> patches(ggml_nelements(input));
        std::vector<uint8_t> rgb;
        auto chunk = request.chunks.begin();
        int start = 0;
        for (int t = 0; t < 16; ++t) {
            request.check_cancelled();
            int index = t * 4;
            while (chunk != request.chunks.end() && index >= start + chunk->count) {
                start += chunk->count;
                ++chunk;
            }
            if (chunk != request.chunks.end()) {
                size_t offset = (index - start) * chunk->frame_stride;
                imaging_image frame{chunk->data + offset, chunk->size - offset, chunk->row_stride, width, height,
                                    IMAGING_RGB8};
                rgb = imaging::center_crop_rgb(imaging::rgb8(frame), width, height, 224, 224, false);
            }
            for (int y = 0; y < 224; ++y)
                for (int x = 0; x < 224; ++x) {
                    int patch = (t / 2 * 14 + y / 16) * 14 + x / 16;
                    for (int k = 0; k < 3; ++k) {
                        int channel = (patch * 2 + t % 2) * 3 + k;
                        patches[(channel * 16 + y % 16) * 16 + x % 16] =
                            (rgb[(y * 224 + x) * 3 + k] / 255.f - mean[k]) / stddev[k];
                    }
                }
        }
        ggml_backend_tensor_set(input, patches.data(), 0, ggml_nbytes(input));
    }

    void populate(const Weights &, const imaging_image &) override {}

    void read(imaging_result &r) const override {
        r.probabilities.resize(classes);
        ggml_backend_tensor_get(output, r.probabilities.data(), 0, ggml_nbytes(output));
        for (float score : r.probabilities)
            if (!std::isfinite(score)) throw std::runtime_error("invalid VideoMAE probabilities");
    }
};
}

std::unique_ptr<Graph> build(const Weights &weights, int width, int height) {
    return std::make_unique<VideoMAE>(weights, width, height);
}

void load(imaging_model &model, const gguf_context *file) {
    auto id = gguf_find_key(file, "videomae.labels");
    if (id < 0 || gguf_get_kv_type(file, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(file, id) != GGUF_TYPE_STRING ||
        gguf_get_arr_n(file, id) != classes)
        throw std::runtime_error("expected 400 VideoMAE labels");
    for (int i = 0; i < classes; ++i) {
        std::string label = gguf_get_arr_str(file, id, i);
        if (label.empty()) throw std::runtime_error("empty VideoMAE label");
        for (size_t j = 0; j < label.size(); j += imaging::character_size(label, j))
            if (static_cast<unsigned char>(label[j]) < 32) throw std::runtime_error("invalid VideoMAE label");
        model.class_labels.push_back(std::move(label));
    }
    build(model, 224, 224);
}
}
