#pragma once
#include "ggml.h"

namespace imaging {
inline ggml_tensor *planar(ggml_context *c, ggml_tensor *x) {
    return ggml_cont(c, ggml_permute(c, x, 2, 0, 1, 3));
}

inline ggml_tensor *interleaved(ggml_context *c, ggml_tensor *x) {
    return ggml_cont(c, ggml_permute(c, x, 1, 2, 0, 3));
}

inline ggml_tensor *pixel_shuffle_2x(ggml_context *c, ggml_tensor *y) {
    int dim = y->ne[0] / 4, cols = y->ne[1], rows = y->ne[2];
    // PixelShuffle maps (dx, dy, channel, pixel) to (channel, dx, x, dy, y).
    y = ggml_reshape_4d(c, y, 2, 2, dim, cols * rows);
    y = imaging::interleaved(c, y);
    y = ggml_reshape_4d(c, y, 2 * dim, 2, cols, rows);
    y = ggml_cont(c, ggml_permute(c, y, 0, 2, 1, 3));
    return ggml_reshape_3d(c, y, dim, 2 * cols, 2 * rows);
}

inline ggml_tensor *rows(ggml_context *c, ggml_tensor *x) {
    return ggml_reshape_2d(c, x, x->ne[0], ggml_nrows(x));
}
}
