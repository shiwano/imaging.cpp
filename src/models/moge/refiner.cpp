#include "core/internal.hpp"
#include <algorithm>
#include <cmath>

namespace moge {
namespace {
using T = ggml_tensor *;
using std::string;
using std::to_string;
using Indices = std::vector<int32_t>;

// Each image cell holds a linked list of occupied depth bins.
struct Grid {
    int width, height;
    Indices first, next, cell, depth;

    Grid(int w, int h) : width(w), height(h), first(w * h, -1) {}

    int insert(int pixel, int z) {
        for (int i = first[pixel]; i >= 0; i = next[i])
            if (depth[i] == z) return i;
        next.push_back(first[pixel]);
        cell.push_back(pixel);
        depth.push_back(z);
        return first[pixel] = int(depth.size()) - 1;
    }

    Indices neighbors(const imaging_request &q) const {
        int n = int(cell.size());
        Indices indices(27 * n, n);
        for (int i = 0; i < n; ++i) {
            if (i % 4096 == 0) q.check_cancelled();
            int x = cell[i] % width, y = cell[i] / width;
            for (int dy = -1; dy <= 1; ++dy) {
                if (y + dy < 0 || y + dy >= height) continue;
                for (int dx = -1; dx <= 1; ++dx) {
                    if (x + dx < 0 || x + dx >= width) continue;
                    for (int j = first[cell[i] + dy * width + dx]; j >= 0; j = next[j]) {
                        int dz = depth[j] - depth[i];
                        if (std::abs(dz) <= 1) indices[i * 27 + 13 + dy * 9 + dx * 3 + dz] = j;
                    }
                }
            }
        }
        return indices;
    }
};

struct Refiner : Graph {
    T coordinates, encoder, output;
    std::vector<std::pair<T, Indices>> indices;
    std::vector<std::pair<T, std::vector<float>>> scales;

    T index(Indices data) {
        auto t = ggml_new_tensor_1d(c, GGML_TYPE_I32, data.size());
        ggml_set_input(t);
        indices.emplace_back(t, std::move(data));
        return t;
    }

    T linear(T x, const string &name, int out) {
        auto weight = model.matrix("refiner." + name + ".weight", x->ne[0], out);
        return ggml_add(c, ggml_mul_mat(c, weight, x), model.tensor("refiner." + name + ".bias", out));
    }

    T conv(T x, T neighbors, const string &name) {
        int channels = x->ne[0], n = x->ne[1];
        auto padded = ggml_pad(c, x, 0, 1, 0, 0);
        // Bound the temporary 3x3x3 patch matrix to 128 MiB.
        int chunk = (128 << 20) / (27 * channels * sizeof(float));
        std::vector<T> pieces;
        for (int start = 0; start < n; start += chunk) {
            int count = std::min(chunk, n - start);
            auto ids = ggml_view_1d(c, neighbors, 27 * count, 27 * start * sizeof(int32_t));
            auto patches = ggml_get_rows(c, padded, ids);
            pieces.push_back(linear(ggml_reshape_2d(c, patches, 27 * channels, count), name, channels));
        }
        while (pieces.size() > 1) {
            size_t n = pieces.size();
            for (size_t i = 0; i < n; i += 2)
                pieces[i / 2] = i + 1 < n ? ggml_concat(c, pieces[i], pieces[i + 1], 1) : pieces[i];
            pieces.resize((n + 1) / 2);
        }
        return pieces.front();
    }

    T block(T x, T neighbors, const string &name) {
        auto norm = "refiner." + name + ".0.norm1.";
        auto y = ggml_mul(c, ggml_norm(c, x, 1e-6f), model.tensor(norm + "weight", x->ne[0]));
        y = ggml_add(c, y, model.tensor(norm + "bias", x->ne[0]));
        y = conv(ggml_silu(c, y), neighbors, name + ".0.conv1");
        return ggml_add(c, x, conv(ggml_silu(c, y), neighbors, name + ".0.conv2"));
    }

    T pool(T x, Grid &grid, T &parents) {
        Grid coarse(grid.width / 2, grid.height / 2);
        int n = x->ne[1], channels = x->ne[0];
        Indices parent(n);
        for (int i = 0; i < n; ++i) {
            int px = grid.cell[i] % grid.width, py = grid.cell[i] / grid.width;
            parent[i] = coarse.insert(py / 2 * coarse.width + px / 2, grid.depth[i] / 2);
        }
        int count = int(coarse.cell.size());
        Indices children(count * 8, n), sizes(count);
        for (int i = 0; i < n; ++i) children[8 * parent[i] + sizes[parent[i]]++] = i;
        grid = std::move(coarse);
        parents = index(std::move(parent));
        auto rows = ggml_get_rows(c, ggml_pad(c, x, 0, 1, 0, 0), index(std::move(children)));
        auto groups = ggml_reshape_3d(c, rows, channels, 8, count);
        auto sums = ggml_sum_rows(c, ggml_cont(c, ggml_transpose(c, groups)));
        auto factors = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, count);
        ggml_set_input(factors);
        std::vector<float> inverse(count);
        for (int i = 0; i < count; ++i) inverse[i] = 1.f / sizes[i];
        scales.emplace_back(factors, std::move(inverse));
        return ggml_mul(c, ggml_reshape_2d(c, sums, channels, count), factors);
    }

    Refiner(const Weights &model, int cols, int rows, const imaging_request &q, const imaging_result &r, bool last)
        : Graph(model, r.width, r.height, 0, 0) {
        Grid grid(cols * 16, rows * 16);
        int n = grid.width * grid.height;
        int offset = INT32_MAX;
        for (int i = 0; i < n; ++i) {
            float z = std::nearbyint(r.points[3 * i + 2] * 256.f);
            if (!(std::abs(z) < 1e9f)) throw std::runtime_error("invalid MoGe-3 log depth");
            offset = std::min(offset, int(z));
            grid.insert(i, int(z));
        }
        for (auto &z : grid.depth) z -= offset;
        coordinates = ggml_new_tensor_2d(c, GGML_TYPE_F32, 3, n);
        encoder = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1026, cols * rows);
        ggml_set_input(coordinates);
        ggml_set_input(encoder);
        auto x = linear(coordinates, "input_proj", 32);
        T skip[4], parents[4], neighbors[5];
        for (int i = 0; i < 5; ++i) {
            neighbors[i] = index(grid.neighbors(q));
            x = block(x, neighbors[i], "down_stages." + to_string(i));
            if (i == 4) break;
            skip[i] = x;
            x = linear(pool(x, grid, parents[i]), "downsample_blocks." + to_string(i) + ".linear", 64 << i);
        }
        auto features = linear(ggml_get_rows(c, encoder, index(std::move(grid.cell))), "encoder_fuse", 512);
        x = linear(ggml_concat(c, x, features, 0), "fuse_proj.0", 512);
        x = linear(ggml_silu(c, x), "fuse_proj.2", 512);
        x = block(x, neighbors[4], "bottleneck_stage");
        for (int i = 3; i >= 0; --i) {
            x = linear(x, "upsample_blocks." + to_string(3 - i) + ".linear", 32 << i);
            x = ggml_add(c, ggml_get_rows(c, x, parents[i]), skip[i]);
            x = block(x, neighbors[i], "up_stages." + to_string(3 - i));
        }
        auto delta = linear(x, "out_proj", 1);
        auto xy = ggml_view_2d(c, coordinates, 2, n, coordinates->nb[1], 0);
        auto z = ggml_view_2d(c, coordinates, 1, n, coordinates->nb[1], 2 * sizeof(float));
        output = ggml_concat(c, ggml_cont(c, xy), ggml_add(c, ggml_cont(c, z), delta), 0);
        if (last) {
            auto planes = ggml_cont(c, ggml_transpose(c, output));
            auto image = ggml_reshape_3d(c, planes, cols * 16, rows * 16, 3);
            auto resized = ggml_interpolate(c, image, width, height, 3, 1, GGML_SCALE_MODE_BILINEAR);
            output = ggml_cont(c, ggml_permute(c, resized, 1, 2, 0, 3));
        }
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void populate(const Weights &, const imaging_image &) override {
        for (auto &[t, values] : indices) ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        for (auto &[t, values] : scales) ggml_backend_tensor_set(t, values.data(), 0, ggml_nbytes(t));
        indices.clear();
        scales.clear();
    }

    void read(imaging_result &r) const override {
        r.points.resize(ggml_nelements(output));
        ggml_backend_tensor_get(output, r.points.data(), 0, ggml_nbytes(output));
    }
};
}

void validate_refiner(const Weights &model) {
    imaging_result r{};
    r.width = r.height = 16;
    r.points.resize(16 * 16 * 3);
    Refiner(model, 1, 1, imaging_request{}, r, true);
}

void refine(imaging_session &s, const imaging_request &q, imaging_result &r, int steps, int cols, int rows,
            const std::vector<float> &features) {
    const Weights &weights = s.device_model ? *s.device_model : static_cast<const Weights &>(*s.model);
    size_t total = size_t(steps) + 1;
    for (int i = 0; i < steps; ++i) {
        q.report(float(i + 1) / total);
        auto next = std::make_unique<Refiner>(weights, cols, rows, q, r, i + 1 == steps);
        auto coords = next->coordinates, encoder = next->encoder;
        s.install(std::move(next));
        ggml_backend_tensor_set(coords, r.points.data(), 0, ggml_nbytes(coords));
        ggml_backend_tensor_set(encoder, features.data(), 0, ggml_nbytes(encoder));
        s.compute(q, q.image, r, i + 1, total);
    }
}
}
