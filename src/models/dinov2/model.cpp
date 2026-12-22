#include "blocks/dinov2.hpp"

namespace dinov2 {
namespace {
struct Small : imaging::DINOv2 {
    static constexpr int size = 224;
    Tensor output;

    Small(const Weights &model, int width, int height) : DINOv2(model, width, height, 384) {
        rgb = ggml_new_tensor_3d(c, GGML_TYPE_F32, size, size, 3);
        ggml_set_input(rgb);
        position = model.tensor("pos_embed", dim, 257);
        auto x = embed("", rgb);
        for (int i = 0; i < 12; ++i) x = transform(x, "", i);
        output = norm(ggml_view_1d(c, x, dim, 0), "norm");
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &image) override {
        auto pixels = imaging::center_crop_rgb(imaging::rgb8(image), width, height, 256, size);
        constexpr float mean[] = {0.485f, 0.456f, 0.406f};
        constexpr float stddev[] = {0.229f, 0.224f, 0.225f};
        std::vector<float> data(pixels.size());
        for (int i = 0; i < size * size; ++i)
            for (int k = 0; k < 3; ++k)
                data[k * size * size + i] = (pixels[3 * i + k] / 255.f - mean[k]) / stddev[k];
        ggml_backend_tensor_set(rgb, data.data(), 0, ggml_nbytes(rgb));
    }

    void read(imaging_result &r) const override {
        r.read_embedding(output);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height) {
    return std::make_unique<Small>(model, width, height);
}
}
