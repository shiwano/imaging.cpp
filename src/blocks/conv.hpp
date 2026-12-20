#pragma once
#include "core/internal.hpp"

namespace imaging {
inline ggml_tensor *conv3x3(ggml_context *c, const Weights &model, ggml_tensor *input,
                            const std::string &name, int out, int stride = 1, bool bias = true) {
    auto weight = model.matrix(name + ".weight", 3, 3, input->ne[2], out);
    auto columns = ggml_im2col(c, weight, input, stride, stride, 1, 1, 1, 1, true, weight->type);
    auto matrix = ggml_reshape_2d(c, weight, columns->ne[0], out);
    auto result = ggml_mul_mat(c, matrix, columns);
    return bias ? ggml_add(c, result, model.tensor(name + ".bias", out)) : result;
}
}
