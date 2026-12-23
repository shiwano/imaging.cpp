#pragma once
#include "core/internal.hpp"

namespace imaging {
inline ggml_tensor *layer_norm(ggml_context *c, const Weights &model, ggml_tensor *x, const std::string &name,
                               float eps) {
    auto y = ggml_mul(c, ggml_norm(c, x, eps), model.tensor(name + ".weight", x->ne[0]));
    return ggml_add(c, y, model.tensor(name + ".bias", x->ne[0]));
}
}
