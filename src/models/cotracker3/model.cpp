#include "modules/attention.hpp"
#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <climits>
#include <cmath>

namespace cotracker3 {
namespace {
using T = ggml_tensor *;
constexpr int levels = 4, channels = 128, samples = 49, support = 36, iterations = 6;
constexpr int frame_pixels = 128 * 96 + 64 * 48 + 32 * 24 + 16 * 12;

struct Encoder : Graph {
    T input;
    std::array<T, levels> maps;

    T conv(T x, const std::string &name, int out, int k = 3, int stride = 1) {
        auto y = imaging::planar(c, imaging::conv2d(c, model, x, "fnet." + name, out, {k, stride, k / 2}, true));
        auto flat = ggml_reshape_2d(c, y, y->ne[0] * y->ne[1], out);
        return ggml_reshape_3d(c, ggml_norm(c, flat, 1e-5f), y->ne[0], y->ne[1], out);
    }

    explicit Encoder(const Weights &weights) : Graph(weights, 512, 384, 0, 0) {
        input = ggml_new_tensor_3d(c, GGML_TYPE_F32, width, height, 3);
        ggml_set_input(input);
        auto x = ggml_relu(c, conv(input, "conv1", 64, 7, 2));
        T merged = nullptr;
        auto mode = uint32_t(GGML_SCALE_MODE_BILINEAR) | GGML_SCALE_FLAG_ALIGN_CORNERS;
        for (int i = 0; i < 8; ++i) {
            int out = std::min(64 + 32 * (i / 2), 128), stride = i && !(i % 2) ? 2 : 1;
            auto key = "layer" + std::to_string(i / 2 + 1) + "." + std::to_string(i % 2) + ".";
            auto y = ggml_relu(c, conv(x, key + "conv1", out, 3, stride));
            y = ggml_relu(c, conv(y, key + "conv2", out));
            if (stride == 2) x = conv(x, key + "downsample.0", out, 1, 2);
            x = ggml_relu(c, ggml_add(c, x, y));
            if (i % 2) {
                auto part = i == 3 ? x : ggml_interpolate(c, x, 128, 96, out, 1, mode);
                merged = merged ? ggml_concat(c, merged, part, 2) : part;
            }
        }
        x = ggml_relu(c, conv(merged, "conv2", 256));
        x = imaging::conv2d(c, model, x, "fnet.conv3", channels, {1, 1, 0}, true);
        maps[0] = ggml_l2_norm(c, x, 1e-6f);
        x = imaging::planar(c, maps[0]);
        for (int i = 1; i < levels; ++i) {
            x = ggml_pool_2d(c, x, GGML_OP_POOL_AVG, 2, 2, 2, 2, 0, 0);
            maps[i] = imaging::interleaved(c, x);
        }
        for (auto map : maps) {
            ggml_set_output(map);
            ggml_build_forward_expand(graph, map);
        }
    }

    void populate(const Weights &, const imaging_image &image) override {
        std::vector<float> pixels(ggml_nelements(input));
        for (int y = 0; y < height; ++y) {
            float v = y * ((image.height - 1.f) / (height - 1));
            int top = int(v);
            auto a = image.data + top * image.stride;
            auto b = top + 1 < image.height ? a + image.stride : a;
            for (int x = 0; x < width; ++x) {
                float u = x * ((image.width - 1.f) / (width - 1));
                int left = int(u), right = std::min(left + 1, image.width - 1);
                for (int k = 0; k < 3; ++k) {
                    int l = 3 * left + k, r = 3 * right + k;
                    float p = a[l] + (u - left) * (a[r] - a[l]);
                    float q = b[l] + (u - left) * (b[r] - b[l]);
                    pixels[(k * height + y) * width + x] = (p + (v - top) * (q - p)) / 127.5f - 1;
                }
            }
        }
        ggml_backend_tensor_set(input, pixels.data(), 0, ggml_nbytes(input));
    }

    void read(imaging_result &result) const override {
        for (auto map : maps) {
            auto offset = result.embedding.size();
            result.embedding.resize(offset + ggml_nelements(map));
            ggml_backend_tensor_get(map, result.embedding.data() + offset, 0, ggml_nbytes(map));
        }
    }
};

struct State {
    float x, y, visibility = 0, confidence = 0;
};

struct Update : Graph {
    int n, frames;
    T features, motion, time, output;
    struct Grid {
        T indices[4], weights[4];
    };
    std::array<Grid, levels> grids;
    std::vector<State> initial, tracks;

    T heads(T x, int offset) {
        auto split = ggml_view_4d(c, x, 48, 8, x->ne[1], x->ne[2], 48 * sizeof(float), x->nb[1], x->nb[2],
                                  offset * sizeof(float));
        return ggml_cont(c, ggml_permute(c, split, 0, 2, 1, 3));
    }

    T block(T x, const std::string &key, T context = nullptr) {
        auto attn = key + (context ? "cross_attn." : "attn.");
        auto norm = ggml_norm(c, x, 1e-6f);
        auto source = context ? imaging::layer_norm(c, model, context, key + "norm_context", 1e-5f) : norm;
        auto q = imaging::linear(c, model, norm, attn + "to_q", 384);
        auto kv = imaging::linear(c, model, source, attn + "to_kv", 768);
        auto y =
            imaging::scaled_dot_product_attention(c, heads(q, 0), heads(kv, 0), heads(kv, 384), 1 / std::sqrt(48.f));
        y = ggml_cont_3d(c, ggml_permute(c, y, 0, 2, 1, 3), 384, x->ne[1], x->ne[2]);
        x = ggml_add(c, x, imaging::linear(c, model, y, attn + "to_out", 384));
        y = imaging::linear(c, model, ggml_norm(c, x, 1e-6f), key + "mlp.fc1", 1536);
        return ggml_add(c, x, imaging::linear(c, model, ggml_gelu(c, y), key + "mlp.fc2", 384));
    }

    T correlate(Grid &grid) {
        int count = samples * n * (frames + 1);
        // The fixed first-frame patch precedes the moving patches for all frames.
        T patches = nullptr;
        for (int j = 0; j < 4; ++j) {
            grid.indices[j] = ggml_new_tensor_1d(c, GGML_TYPE_I32, count);
            grid.weights[j] = ggml_new_tensor_2d(c, GGML_TYPE_F32, 1, count);
            ggml_set_input(grid.indices[j]);
            ggml_set_input(grid.weights[j]);
            auto part = ggml_mul(c, ggml_get_rows(c, features, grid.indices[j]), grid.weights[j]);
            patches = patches ? ggml_add(c, patches, part) : part;
        }
        size_t stride = patches->nb[1] * samples;
        auto ref = ggml_view_3d(c, patches, channels, samples, n, patches->nb[1], stride, 0);
        auto search =
            ggml_view_4d(c, patches, channels, samples, n, frames, patches->nb[1], stride, stride * n, stride * n);
        auto dots = ggml_reshape_3d(c, ggml_mul_mat(c, ref, search), samples * samples, n, frames);
        auto y = imaging::linear(c, model, dots, "corr_mlp.fc1", 384);
        return imaging::linear(c, model, ggml_gelu_erf(c, y), "corr_mlp.fc2", 256);
    }

    Update(const Weights &weights, int count, int length)
        : Graph(weights, 0, 0, count, length), n(count), frames(length) {
        features = ggml_new_tensor_2d(c, GGML_TYPE_F32, channels, frame_pixels * frames);
        motion = ggml_new_tensor_3d(c, GGML_TYPE_F32, 86, n, frames);
        time = ggml_new_tensor_3d(c, GGML_TYPE_F32, 1110, 1, frames);
        for (auto t : {features, motion, time}) ggml_set_input(t);
        ggml_set_output(features);
        ggml_set_output(time);
        T x = ggml_view_3d(c, motion, 2, n, frames, motion->nb[1], motion->nb[2], 0);
        for (auto &grid : grids) x = ggml_concat(c, x, correlate(grid), 0);
        auto flow = ggml_view_3d(c, motion, 84, n, frames, motion->nb[1], motion->nb[2], 2 * sizeof(float));
        x = ggml_add(c, ggml_concat(c, x, flow, 0), time);
        x = imaging::linear(c, model, x, "input_transform", 384);
        auto latent = ggml_reshape_2d(c, model.tensor("virual_tracks", 384, 1, 64), 384, 64);
        auto v = ggml_repeat_4d(c, latent, 384, 64, frames, 1);
        for (int i = 0; i < 3; ++i) {
            auto suffix = "_blocks." + std::to_string(i) + ".";
            auto all = ggml_cont(c, ggml_permute(c, ggml_concat(c, x, v, 1), 0, 2, 1, 3));
            all = block(all, "time" + suffix);
            all = ggml_cont(c, ggml_permute(c, all, 0, 2, 1, 3));
            x = ggml_cont(c, ggml_view_3d(c, all, 384, n, frames, all->nb[1], all->nb[2], 0));
            v = ggml_cont(c, ggml_view_3d(c, all, 384, 64, frames, all->nb[1], all->nb[2], n * all->nb[1]));
            v = block(v, "space_virtual2point" + suffix, x);
            v = block(v, "space_virtual" + suffix);
            x = block(x, "space_point2virtual" + suffix, v);
        }
        output = ggml_concat(c, imaging::linear(c, model, x, "flow_head", 2),
                             imaging::linear(c, model, x, "vis_conf_head", 2), 0);
        ggml_set_output(output);
        ggml_build_forward_expand(graph, output);
    }

    void start(const imaging_model &host, const imaging_request &request, std::vector<float> maps) {
        ggml_backend_tensor_set(features, maps.data(), 0, ggml_nbytes(features));
        auto table = static_cast<const float *>(host.tensor("time_emb", 1110, 60)->data);
        std::vector<float> positions(ggml_nelements(time));
        for (int t = 0; t < frames; ++t) {
            float u = std::clamp((t + .5f) * (60.f / frames) - .5f, 0.f, 59.f);
            int a = int(u), b = std::min(a + 1, 59);
            for (int k = 0; k < 1110; ++k)
                positions[1110 * t + k] = (1 - (u - a)) * table[1110 * a + k] + (u - a) * table[1110 * b + k];
        }
        ggml_backend_tensor_set(time, positions.data(), 0, ggml_nbytes(time));
        for (auto p : request.points)
            initial.push_back(
                {p.x * (127.75f / (request.image.width - 1)), p.y * (95.75f / (request.image.height - 1))});
        for (int i = 0; i < support; ++i) initial.push_back({2 + 24.8f * (i % 6), 2 + 18.4f * (i / 6)});
        tracks.reserve(n * frames);
        for (int i = 0; i < frames; ++i) tracks.insert(tracks.end(), initial.begin(), initial.end());
    }

    void populate(const Weights &, const imaging_image &) override {
        std::vector<float> encoding(ggml_nelements(motion));
        for (int i = 0; i < n * frames; ++i) {
            auto &p = tracks[i];
            auto &next = i + n < n * frames ? tracks[i + n] : p;
            auto &prev = i >= n ? tracks[i - n] : p;
            auto dst = encoding.data() + 86 * i;
            dst[0] = p.visibility;
            dst[1] = p.confidence;
            dst[2] = (p.x - next.x) / 128;
            dst[3] = (p.y - next.y) / 96;
            dst[4] = (p.x - prev.x) / 128;
            dst[5] = (p.y - prev.y) / 96;
            for (int j = 0; j < 40; ++j) {
                float phase = dst[2 + j % 4] * (1 << (j / 4));
                dst[6 + j] = std::sin(phase);
                dst[46 + j] = std::cos(phase);
            }
        }
        ggml_backend_tensor_set(motion, encoding.data(), 0, ggml_nbytes(motion));
        int count = samples * n * (frames + 1);
        std::vector<int32_t> indices(4 * count);
        std::vector<float> weights(4 * count);
        int offset = 0;
        for (int l = 0; l < levels; ++l) {
            int cols = 128 >> l, rows = 96 >> l;
            for (int i = 0; i < (frames + 1) * n; ++i) {
                auto &p = i < n ? initial[i] : tracks[i - n];
                int base = std::max(0, i / n - 1) * frame_pixels + offset;
                for (int k = 0; k < samples; ++k) {
                    float u = std::clamp(p.x / (1 << l) + (k / 7 - 3), 0.f, cols - 1.f);
                    float v = std::clamp(p.y / (1 << l) + (k % 7 - 3), 0.f, rows - 1.f);
                    int x = std::min(int(u), cols - 2), y = std::min(int(v), rows - 2);
                    for (int j = 0; j < 4; ++j) {
                        int index = j * count + i * samples + k;
                        indices[index] = base + (y + j / 2) * cols + x + j % 2;
                        weights[index] = (j % 2 ? u - x : 1 - (u - x)) * (j / 2 ? v - y : 1 - (v - y));
                    }
                }
            }
            for (int j = 0; j < 4; ++j) {
                auto &grid = grids[l];
                ggml_backend_tensor_set(grid.indices[j], indices.data() + j * count, 0, ggml_nbytes(grid.indices[j]));
                ggml_backend_tensor_set(grid.weights[j], weights.data() + j * count, 0, ggml_nbytes(grid.weights[j]));
            }
            offset += cols * rows;
        }
    }

    void read(imaging_result &r) const override {
        r.flow.resize(ggml_nelements(output));
        ggml_backend_tensor_get(output, r.flow.data(), 0, ggml_nbytes(output));
    }

    void advance(const std::vector<float> &delta) {
        for (int i = 0; i < frames * n; ++i) {
            auto &p = tracks[i];
            p.x += delta[4 * i];
            p.y += delta[4 * i + 1];
            p.visibility += delta[4 * i + 2];
            p.confidence += delta[4 * i + 3];
            if (!std::isfinite(p.x) || !std::isfinite(p.y) || !std::isfinite(p.visibility) ||
                !std::isfinite(p.confidence))
                throw std::runtime_error("nonfinite point track");
        }
    }
};
}

void validate(const Weights &model) {
    model.tensor("time_emb", 1110, 60);
    Encoder encoder(model);
    Update update(model, support + 1, 2);
}

void run(imaging_session &s, const imaging_request &request, imaging_result &result) {
    int points = int(request.points.size()), frames = 0;
    if (!points) throw std::invalid_argument("video.track_points requires at least one point");
    for (auto &f : request.chunks) frames += f.count;
    if (frames <= 0) throw std::invalid_argument("video.track_points requires at least one frame");
    int n = points + support;
    // Keep feature, attention and sampled patch indices within signed 32-bit range.
    if (frames > INT_MAX / (channels * frame_pixels) || frames > INT_MAX / (8 * (n + 64)) / frames ||
        frames + 1 > INT_MAX / (samples * channels * n))
        throw std::invalid_argument("clip too large for CoTracker3");
    result.width = points;
    result.height = frames;
    result.point_tracks.reserve(size_t(frames) * points * 3);
    for (auto p : request.points) result.point_tracks.insert(result.point_tracks.end(), {float(p.x), float(p.y), 1.f});
    if (frames == 1) return;

    const Weights &weights = s.device_model ? *s.device_model : static_cast<const Weights &>(*s.model);
    s.install(std::make_unique<Encoder>(weights));
    imaging_result scratch{};
    scratch.embedding.reserve(size_t(frame_pixels) * channels * frames);
    int step = 0;
    for (auto &chunk : request.chunks) {
        for (int i = 0; i < chunk.count; ++i) {
            imaging_image frame{chunk.data + i * chunk.frame_stride,
                                chunk.size - i * chunk.frame_stride,
                                chunk.row_stride,
                                chunk.width,
                                chunk.height,
                                IMAGING_RGB8};
            s.compute(request, frame, scratch, step++, frames + iterations);
        }
    }
    auto plan = std::make_unique<Update>(weights, n, frames);
    auto &update = *plan;
    s.install(std::move(plan));
    update.start(*s.model, request, std::move(scratch.embedding));
    for (int i = 0; i < iterations; ++i) {
        s.compute(request, {}, scratch, step++, frames + iterations);
        update.advance(scratch.flow);
    }
    for (int t = 1; t < frames; ++t) {
        for (int i = 0; i < points; ++i) {
            auto &p = update.tracks[t * n + i];
            result.point_tracks.insert(result.point_tracks.end(), {p.x * ((request.image.width - 1) / 127.75f),
                                                                   p.y * ((request.image.height - 1) / 95.75f),
                                                                   p.visibility > std::log(9.f) ? 1.f : 0.f});
        }
    }
}
}
