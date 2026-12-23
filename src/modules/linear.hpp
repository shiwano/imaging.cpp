#pragma once
#include "core/internal.hpp"

namespace imaging {
inline ggml_tensor *linear(ggml_context *c, const Weights &model, ggml_tensor *x, const std::string &name, int out,
                           bool bias = true) {
    auto weight = model.matrix(name + ".weight", x->ne[0], out);
    auto y = ggml_mul_mat(c, weight, x);
    return bias ? ggml_add(c, y, model.tensor(name + ".bias", out)) : y;
}
}
