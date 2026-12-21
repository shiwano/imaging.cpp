#pragma once
#include "linear.hpp"

namespace imaging {
inline ggml_tensor *feed_forward(ggml_context *c, const Weights &model, ggml_tensor *x,
                                 const std::string &first, const std::string &second, int hidden,
                                 ggml_tensor *(*activate)(ggml_context *, ggml_tensor *)) {
    auto y = linear(c, model, x, first, hidden);
    return linear(c, model, activate(c, y), second, x->ne[0]);
}
}
