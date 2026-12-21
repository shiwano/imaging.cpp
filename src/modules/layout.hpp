#pragma once
#include "ggml.h"

namespace imaging {
inline ggml_tensor *planar(ggml_context *c, ggml_tensor *x) {
    return ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
}

inline ggml_tensor *interleaved(ggml_context *c, ggml_tensor *x) {
    return ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
}

inline ggml_tensor *rows(ggml_context *c, ggml_tensor *x) {
    return ggml_reshape_2d(c, x, x->ne[0], ggml_nrows(x));
}
}
