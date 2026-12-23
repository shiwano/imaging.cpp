#pragma once
#include "ggml.h"

namespace imaging {
inline ggml_tensor *scaled_dot_product_attention(ggml_context *c, ggml_tensor *q, ggml_tensor *k, ggml_tensor *v,
                                                 float scale) {
    auto scores = ggml_scale(c, ggml_mul_mat(c, k, q), scale);
    return ggml_mul_mat(c, ggml_cont(c, ggml_transpose(c, v)), ggml_soft_max(c, scores));
}
}
