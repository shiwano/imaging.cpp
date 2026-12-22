#pragma once
#include "core/internal.hpp"
#include "layout.hpp"

namespace imaging {
enum class ConvOutput { Spatial, Tokens };

struct Conv2d {
    int kernel, stride, padding;
    bool f32_columns = false;
};

inline ggml_tensor *conv2d(ggml_context *c, const Weights &model, ggml_tensor *input,
                           const std::string &name, int out, Conv2d config, bool bias,
                           ConvOutput output = ConvOutput::Spatial) {
    auto [kernel, stride, padding, f32_columns] = config;
    auto weight = model.matrix(name + ".weight", kernel, kernel, input->ne[2], out);
    auto columns = ggml_im2col(c, weight, input, stride, stride, padding, padding, 1, 1, true,
                               f32_columns ? GGML_TYPE_F32 : weight->type);
    auto matrix = ggml_reshape_2d(c, weight, columns->ne[0], out);
    if (output == ConvOutput::Tokens) columns = rows(c, columns);
    auto result = ggml_mul_mat(c, matrix, columns);
    return bias ? ggml_add(c, result, model.tensor(name + ".bias", out)) : result;
}

inline ggml_tensor *conv3x3(ggml_context *c, const Weights &model, ggml_tensor *input,
                            const std::string &name, int out, int stride = 1, bool bias = true) {
    return conv2d(c, model, input, name, out, {3, stride, 1}, bias);
}

inline ggml_tensor *patch_embedding(ggml_context *c, const Weights &model, ggml_tensor *input,
                                    const std::string &name, int dim, Conv2d config) {
    return conv2d(c, model, input, name, dim, config, true, ConvOutput::Tokens);
}

inline ggml_tensor *conv1x1(ggml_context *c, const Weights &model, ggml_tensor *x,
                            const std::string &name, int out, bool bias = true) {
    auto weight = model.matrix(name + ".weight", 1, 1, x->ne[0], out);
    auto y = ggml_mul_mat(c, ggml_reshape_2d(c, weight, x->ne[0], out), x);
    return bias ? ggml_add(c, y, model.tensor(name + ".bias", out)) : y;
}
}
