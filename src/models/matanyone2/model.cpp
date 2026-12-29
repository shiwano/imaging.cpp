#include "modules/conv.hpp"
#include "modules/linear.hpp"
#include "modules/norm.hpp"
#include <algorithm>
#include <cmath>

namespace matanyone2 {
namespace {
using T = ggml_tensor *;
using std::string;
using std::to_string;
using Buffer = std::vector<float>;

struct State {
    Buffer alpha, sensory, pixels, value, summary, mass, keys, scales, values, position;
};

struct Matting : Graph {
    bool cuda;
    mutable State state;
    T rgb, mask, sensory, position, previous = nullptr, last = nullptr, summary = nullptr;
    T keys = nullptr, scales = nullptr, values = nullptr;
    T alpha = nullptr, hidden, pixels, value, sums = nullptr, mass = nullptr, key = nullptr, scale = nullptr;

    T input(int d, int x, int y = 1) {
        auto t = ggml_new_tensor_3d(c, GGML_TYPE_F32, d, x, y);
        ggml_set_input(t);
        return t;
    }
    T add(T x, T y) { return ggml_add(c, x, y); }
    T mul(T x, T y) { return ggml_mul(c, x, y); }
    T cat(T x, T y) { return ggml_concat(c, x, y, 0); }
    T relu(T x) { return ggml_relu(c, x); }
    T complement(T x) { return ggml_scale_bias(c, x, -1, 1); }
    T flat(T x) { return imaging::rows(c, x); }
    T spatial(T x) { return ggml_reshape_3d(c, x, x->ne[0], width / 16, height / 16); }
    T transpose(T x) { return ggml_cont(c, ggml_transpose(c, x)); }
    T conv(T x, const string &name, int channels, int kernel = 3, int stride = 1, bool bias = true) {
        if (kernel == 1 && stride == 1) return imaging::conv1x1(c, model, x, name, channels, bias);
        return imaging::conv2d(c, model, imaging::planar(c, x), name, channels, {kernel, stride, kernel / 2, cuda},
                               bias);
    }
    T pool(T x, int k) {
        return imaging::interleaved(c, ggml_pool_2d(c, imaging::planar(c, x), GGML_OP_POOL_AVG, k, k, k, k, 0, 0));
    }
    T encode(T x, T *skip) {
        bool pixel = skip != nullptr;
        string prefix = pixel ? "pixel_encoder." : "mask_encoder.";
        x = relu(conv(x, prefix + "conv1", 64, 7, 2));
        if (pixel) skip[2] = x;
        x = imaging::interleaved(c, ggml_pool_2d(c, imaging::planar(c, x), GGML_OP_POOL_MAX, 3, 3, 2, 2, 1, 1));
        constexpr int blocks[] = {3, 4, 6};
        for (int i = 0; i < 3; ++i) {
            int d = 64 << i;
            for (int j = 0; j < (pixel ? blocks[i] : 2); ++j) {
                auto p = prefix + (pixel && !i ? "res2" : "layer" + to_string(i + 1)) + "." + to_string(j) + ".";
                int stride = i && !j ? 2 : 1;
                T y = x;
                if (pixel) y = relu(conv(x, p + "conv1", d, 1));
                y = relu(conv(y, p + (pixel ? "conv2" : "conv1"), d, 3, stride));
                y = pixel ? conv(y, p + "conv3", 4 * d, 1) : conv(y, p + "conv2", d);
                if (!j && (i || pixel)) x = conv(x, p + "downsample.0", y->ne[0], 1, stride);
                x = relu(add(x, y));
            }
            if (pixel && i < 2) skip[1 - i] = x;
        }
        return x;
    }

    T residual(T x, const string &p) {
        auto y = conv(relu(conv(relu(x), p + ".conv1", 256)), p + ".conv2", 256);
        auto avg = ggml_mean(c, transpose(flat(y)));
        auto line = ggml_reshape_3d(c, avg, 256, 1, 1);
        auto kernel = model.matrix(p + ".conv.weight", 5, 1, 1, 1);
        auto columns = ggml_im2col(c, kernel, line, 1, 1, 2, 0, 1, 1, true, GGML_TYPE_F32);
        auto gate = ggml_mul_mat(c, ggml_reshape_2d(c, kernel, 5, 1), columns);
        return add(x, mul(y, ggml_sigmoid(c, ggml_reshape_1d(c, gate, 256))));
    }
    T fuse(T group, const string &p) {
        auto x = conv(pixels, p + ".distributor.x_transform", 256, 1);
        auto g = conv(group, p + ".distributor.g_transform", 256, 1);
        return residual(residual(add(x, g), p + ".block1"), p + ".block2");
    }
    T update(T x, T old, const string &p) {
        auto gates = conv(cat(x, old), p + ".sensory_update.transform", 768);
        auto part = [&](int i) {
            return ggml_cont(c, ggml_view_3d(c, gates, 256, gates->ne[1], gates->ne[2], gates->nb[1], gates->nb[2],
                                             i * 256 * sizeof(float)));
        };
        auto f = ggml_sigmoid(c, part(0)), z = ggml_sigmoid(c, part(1));
        return add(mul(mul(f, old), complement(z)), mul(z, ggml_tanh(c, part(2))));
    }
    T linear(T x, const string &p, int d = 256) { return imaging::linear(c, model, x, p, d); }
    void summarize(T a) {
        auto x = add(linear(flat(value), "object_summarizer.input_proj"), position);
        auto mlp = [&](string name, int d) {
            string p = "object_summarizer." + name + "_pred.";
            return linear(relu(linear(x, p + "0")), p + "2", d);
        };
        auto weights = ggml_sigmoid(c, mlp("weights", 16));
        auto fg = flat(pool(a, 16));
        auto half = ggml_repeat_4d(c, fg, 8, fg->ne[1], 1, 1);
        weights = transpose(mul(weights, cat(half, complement(half))));
        sums = ggml_mul_mat(c, transpose(mlp("feature", 256)), weights);
        mass = ggml_sum_rows(c, weights);
    }

    T attention(T x, T y, T px, T py, const string &p, T mask_bias = nullptr) {
        auto heads = [&](T t, string part) {
            auto z = linear(t, p + "." + part);
            return ggml_permute(c, ggml_reshape_3d(c, z, 32, 8, t->ne[1]), 0, 2, 1, 3);
        };
        auto q = heads(add(x, px), "q"), k = heads(add(y, py), "k"), v = heads(y, "v");
        auto scores = ggml_scale(c, ggml_mul_mat(c, k, q), 1.f / std::sqrt(32.f));
        if (mask_bias) scores = add(scores, mask_bias);
        auto out = ggml_mul_mat(c, transpose(v), ggml_soft_max(c, scores));
        out = ggml_cont(c, ggml_permute(c, out, 0, 2, 1, 3));
        return add(x, linear(ggml_reshape_2d(c, out, 256, x->ne[1]), p + ".out_proj"));
    }
    T transform(T features) {
        auto query = add(linear(summary, "ot.summary_to_query_init"), model.tensor("ot.query_init", 256, 16));
        auto qe = add(linear(summary, "ot.summary_to_query_emb"), model.tensor("ot.query_emb", 256, 16));
        auto x = flat(conv(features, "ot.pixel_init_proj", 256, 1));
        auto pe = add(flat(conv(features, "ot.pixel_emb_proj", 256, 1)), position);
        for (int i = 0; i < 3; ++i) {
            auto p = "ot.blocks." + to_string(i) + ".";
            auto logits = conv(relu(spatial(x)), "ot.mask_pred." + to_string(i) + ".1", 1, 1);
            auto bg = ggml_step(c, ggml_neg(c, ggml_reshape_1d(c, logits, x->ne[1])));
            auto group = [&](T excluded) {
                auto valid = ggml_step(c, ggml_sum_rows(c, complement(excluded)));
                return ggml_repeat_4d(c, ggml_scale(c, mul(excluded, valid), -1e9f), x->ne[1], 8, 1, 1);
            };
            auto bias = ggml_concat(c, group(bg), group(complement(bg)), 1);
            auto norm = [&](string name) { return imaging::layer_norm(c, model, query, p + name + ".norm", 1e-5f); };
            query = attention(norm("read_from_pixel"), x, qe, pe, p + "read_from_pixel.cross_attn", bias);
            auto self = norm("self_attn");
            query = attention(self, self, qe, qe, p + "self_attn.self_attn");
            query = add(query, linear(relu(linear(norm("ffn"), p + "ffn.linear1", 2048)), p + "ffn.linear2"));
            x = attention(x, query, pe, qe, p + "read_from_query.cross_attn");
            x = flat(residual(spatial(x), p + "pixel_ffn.conv"));
        }
        return spatial(x);
    }

    T retrieve(T projection, T a) {
        int n = width * height / 256, m = n * w;
        keys = input(64, m);
        scales = input(m, 1);
        values = input(256, m);
        previous = input(256, width / 16, height / 16);
        auto q = flat(key);
        auto selection = ggml_sigmoid(c, flat(conv(projection, "key_proj.e_proj", 64)));
        auto diff = ggml_sub(c, ggml_scale(c, ggml_mul_mat(c, keys, mul(q, selection)), 2),
                             ggml_mul_mat(c, ggml_sqr(c, keys), selection));
        diff = ggml_sub(c, diff, ggml_sum_rows(c, mul(selection, ggml_sqr(c, q))));
        auto scores = ggml_scale(c, mul(diff, scales), .125f);
        int k = std::min(30, m);
        auto top = ggml_top_k(c, scores, k);
        auto selected = ggml_get_rows(c, ggml_reshape_3d(c, scores, 1, m, n), top);
        auto weights = ggml_soft_max(c, ggml_reshape_2d(c, selected, k, n));
        auto v = ggml_get_rows(c, values, ggml_reshape_1d(c, top, k * n));
        auto read = ggml_mul_mat(c, transpose(ggml_reshape_3d(c, v, 256, k, n)), ggml_reshape_3d(c, weights, k, 1, n));
        auto delta = ggml_sub(c, spatial(read), last);
        auto x = cat(cat(previous, pixels), cat(a, delta));
        x = relu(conv(x, "temp_sparity.conv1x1_v2", 64, 1));
        x = relu(conv(x, "temp_sparity.conv3x3", 32));
        auto gate = ggml_sigmoid(c, conv(x, "temp_sparity.conv3x3_out", 1, 3, 1, false));
        return add(last, mul(delta, ggml_repeat(c, gate, delta)));
    }

    void decode(T x, T *skip) {
        string p = "mask_decoder.";
        auto sensory_feature = conv(x, p + "sensory_update.g16_conv", 256, 1);
        int dims[] = {128, 128, 64, 16};
        for (int i = 0; i < 4; ++i) {
            int factor = 8 >> i;
            string block = p + "up_" + to_string(2 * factor) + "_" + to_string(factor) + ".out_conv.";
            auto lateral = conv(skip[i], p + "decoder_feat_proc.transforms." + to_string(i), x->ne[0], 1);
            auto up = ggml_upscale(c, imaging::planar(c, x), 2, GGML_SCALE_MODE_BILINEAR);
            auto z = add(lateral, imaging::interleaved(c, up));
            auto y = conv(relu(conv(relu(z), block + "conv1", dims[i])), block + "conv2", dims[i]);
            x = add(y, i == 1 ? z : conv(z, block + "downsample", dims[i], 1));
            if (i == 3) {
                auto prediction = conv(relu(x), p + "pred_mat", 1);
                alpha = ggml_clamp(c, prediction, 0, 1);
                x = cat(x, prediction);
            }
            auto low = pool(x, 2 << i);
            sensory_feature =
                add(sensory_feature, conv(low, p + "sensory_update.g" + to_string(factor) + "_conv", 256, 1));
        }
        hidden = update(sensory_feature, sensory, "mask_decoder");
    }

    Matting(const Weights &model, int cols, int rows, int memory, int deep, bool cuda)
        : Graph(model, cols, rows, memory, deep), cuda(cuda) {
        int n = width * height / 256;
        rgb = input(3, width, height);
        mask = input(1, width, height);
        sensory = input(256, width / 16, height / 16);
        position = input(256, n);
        T skip[4] = {nullptr, nullptr, nullptr, rgb};
        auto encoded = encode(rgb, skip);
        pixels = conv(encoded, "pix_feat_proj", 256, 1);
        auto projection = conv(encoded, "key_proj.pix_feat_proj", 256, 1);
        key = conv(projection, "key_proj.key_proj", 64);
        scale = ggml_scale_bias(c, ggml_sqr(c, conv(projection, "key_proj.d_proj", 1)), 1, 1);
        hidden = sensory;
        if (memory >= 0) {
            summary = input(256, 16);
            last = input(256, width / 16, height / 16);
            auto a = pool(mask, 16);
            auto v = memory ? retrieve(projection, a) : last;
            auto compressed = conv(cat(sensory, a), "pixel_fuser.sensory_compress", 256, 1);
            decode(transform(fuse(add(v, compressed), "pixel_fuser.fuser")), skip);
        }
        auto current = alpha ? alpha : mask;
        value = fuse(encode(cat(rgb, current), nullptr), "mask_encoder.fuser");
        if (deep) {
            hidden = update(value, hidden, "mask_encoder");
            summarize(current);
        }
        for (auto t : {alpha, hidden, pixels, value, sums, mass, deep ? key : nullptr, deep ? scale : nullptr}) {
            if (!t) continue;
            ggml_set_output(t);
            ggml_build_forward_expand(graph, t);
        }
    }
    void populate(const Weights &, const imaging_image &image) override {
        auto put = [](T t, const Buffer &data) {
            if (t) ggml_backend_tensor_set(t, data.data(), 0, ggml_nbytes(t));
        };
        Buffer data(3 * width * height);
        constexpr float mean[] = {.485f, .456f, .406f}, sd[] = {.229f, .224f, .225f};
        int left = (width - image.width) / 2, top = (height - image.height) / 2;
        for (int y = 0; y < height; ++y) {
            bool inside = y >= top && y < top + image.height;
            auto row = inside ? image.data + (y - top) * image.stride : nullptr;
            for (int x = 0; x < width; ++x)
                for (int j = 0; j < 3; ++j) {
                    float v = row && x >= left && x < left + image.width ? row[3 * (x - left) + j] / 255.f : 0.f;
                    data[3 * (y * width + x) + j] = (v - mean[j]) / sd[j];
                }
        }
        auto &s = state;
        put(rgb, data);
        put(position, s.position);
        put(mask, s.alpha);
        put(sensory, s.sensory);
        put(previous, s.pixels);
        put(last, s.value);
        put(keys, s.keys);
        put(scales, s.scales);
        put(values, s.values);
        if (summary) {
            data = s.summary;
            for (size_t i = 0; i < data.size(); ++i) data[i] /= s.mass[i / 256] + 1e-4f;
            put(summary, data);
        }
    }
    void read(imaging_result &) const override {
        auto get = [](T t, Buffer &data) {
            data.resize(ggml_nelements(t));
            ggml_backend_tensor_get(t, data.data(), 0, ggml_nbytes(t));
        };
        auto &s = state;
        get(hidden, s.sensory);
        get(value, s.value);
        get(pixels, s.pixels);
        if (alpha) get(alpha, s.alpha);
        if (!h) return;
        auto accumulate = [&](T t, Buffer &data) {
            Buffer next;
            get(t, next);
            if (w > 0)
                for (size_t i = 0; i < next.size(); ++i) next[i] += data[i];
            data = std::move(next);
        };
        accumulate(sums, s.summary);
        accumulate(mass, s.mass);
        auto append = [&](T t, Buffer &data) {
            size_t count = ggml_nelements(t);
            if (w <= 0) data.clear();
            // Keep the initial frame and the four most recent updates.
            if (w == 5) data.erase(data.begin() + count, data.begin() + 2 * count);
            size_t offset = data.size();
            data.resize(offset + count);
            ggml_backend_tensor_get(t, data.data() + offset, 0, ggml_nbytes(t));
        };
        append(key, s.keys);
        append(scale, s.scales);
        append(value, s.values);
    }
};
}

std::unique_ptr<Graph> build(const Weights &model, int width, int height, int memory, int update, bool cuda) {
    return std::make_unique<Matting>(model, width, height, memory, update, cuda);
}

void run(imaging_session &session, const imaging_request &request, imaging_result &result) {
    if (!request.mask.data) throw std::invalid_argument("MatAnyone2 requires an initial mask");
    int width = result.width, height = result.height;
    int pw = (width + 15) & ~15, ph = (height + 15) & ~15;
    int left = (pw - width) / 2, top = (ph - height) / 2;
    int cols = pw / 16, rows = ph / 16, n = cols * rows;
    if (int64_t(pw) * ph * 64 * 9 > INT32_MAX) throw std::invalid_argument("MatAnyone2 frame too large");
    State s;
    s.alpha.resize(pw * ph);
    s.sensory.resize(n * 256);
    s.position.resize(n * 256);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            s.alpha[(y + top) * pw + x + left] = request.mask.data[y * request.mask.stride + x] / 255.f;
    for (int i = 0; i < n; ++i)
        for (int j = 0; j < 128; ++j) {
            float pos = j < 64 ? (i % cols) / (cols - 1 + 1e-6f) : (i / cols) / (rows - 1 + 1e-6f);
            float angle = 32 * pos * std::pow(128.f, -(j % 64) / 64.f);
            s.position[256 * i + 2 * j] = std::sin(angle);
            s.position[256 * i + 2 * j + 1] = std::cos(angle);
        }
    int count = 0;
    for (auto &chunk : request.chunks) count += chunk.count;
    size_t area = size_t(width) * height;
    if (area > result.alpha.max_size() / count) throw std::invalid_argument("video too large");
    result.alpha.resize(count * area);
    int index = 0;
    for (auto &chunk : request.chunks) {
        for (int i = 0; i < chunk.count; ++i, ++index) {
            imaging_image frame{chunk.data + i * chunk.frame_stride,
                                chunk.size - i * chunk.frame_stride,
                                chunk.row_stride,
                                width,
                                height,
                                IMAGING_RGB8};
            constexpr int warmup = 10;
            for (int step = index ? warmup : 0; step <= warmup; ++step) {
                int memory = index ? int(s.scales.size() / n) : (step ? 0 : -1);
                session.prepare(pw, ph, memory, index % 5 == 0);
                auto &plan = static_cast<Matting &>(*session.plan);
                plan.state = std::move(s);
                session.compute(request, frame, result, 0, 0);
                s = std::move(plan.state);
            }
            result.frame_names.push_back("alpha_" + to_string(index));
            for (int y = 0; y < height; ++y)
                std::copy_n(s.alpha.data() + (y + top) * pw + left, width,
                            result.alpha.data() + area * index + y * width);
            if (index + 1 < count) request.report(float(index + 1) / count);
        }
    }
}
}
