// SAM 3.1 Object Multiplex adapted for ggml from Meta Platforms, Inc. and affiliates.
#include "detector.hpp"
#include "modules/feed_forward.hpp"
#include <climits>
#include <deque>

namespace sam3 {
namespace {
using T = ggml_tensor *;
using std::string, std::to_string;
using Floats = std::vector<float>;
constexpr int area = 288 * 288, spatial = 72 * 72, slots = 16, max_objects = 32;

struct Stage : Pyramid {
    explicit Stage(const Weights &m) : Pyramid(m, 0, 0, 0, 0) {}
    void populate(const Weights &, const imaging_image &) override {}
    void read(imaging_result &) const override {}

    T input(int x, int y, int z = 1, ggml_type type = GGML_TYPE_F32) {
        auto t = ggml_new_tensor_3d(c, type, x, y, z);
        ggml_set_input(t);
        return t;
    }

    T output(T t) {
        ggml_set_output(t);
        ggml_build_forward_expand(graph, t);
        return t;
    }

    T mlp(T x, const string &name, int dim) {
        x = ggml_relu(c, linear(x, name + ".layers.0", 256));
        x = ggml_relu(c, linear(x, name + ".layers.1", 256));
        return linear(x, name + ".layers.2", dim);
    }

    T decode(T k, T tokens, const string &p, bool single) {
        auto grid = model.tensor(p + "pe", 256, spatial);
        auto q = tokens;
        for (int i = 0; i < 2; ++i) {
            auto layer = p + "layers." + to_string(i);
            auto t = i ? ggml_add(c, q, tokens) : q;
            auto a = attention(t, t, q, layer + ".self_attn", 256, 8);
            q = norm(i ? ggml_add(c, q, a) : a, layer + ".norm1", 1e-5f);
            auto pos = ggml_add(c, k, grid);
            a = attention(ggml_add(c, q, tokens), pos, k, layer + ".t2i", 128, 8);
            q = norm(ggml_add(c, q, a), layer + ".norm2", 1e-5f);
            a = imaging::feed_forward(c, model, q, layer + ".mlp.lin1", layer + ".mlp.lin2", 2048, ggml_relu);
            q = norm(ggml_add(c, q, a), layer + ".norm3", 1e-5f);
            a = attention(pos, ggml_add(c, q, tokens), q, layer + ".i2t", 128, 8);
            k = norm(ggml_add(c, k, a), layer + ".norm4", 1e-5f);
        }
        auto a = attention(ggml_add(c, q, tokens), ggml_add(c, k, grid), k, p + "final", 128, 8);
        decoded = k;
        q = norm(ggml_add(c, q, a), p + "norm_final_attn", 1e-5f);
        int n = single ? 1 : slots;
        auto score = mlp(ggml_view_2d(c, q, 256, n, q->nb[1], 0), p + "pred_obj_score_head", 1);
        scores = output(score);
        auto masks = ggml_view_2d(c, q, 256, single ? 1 : 48, q->nb[1], 2 * n * q->nb[1]);
        auto ptr = mlp(masks, single ? "interactive_obj_ptr_proj" : "obj_ptr_proj", 256);
        pointers = output(ptr);
        absent = output(linear(ptr, "no_obj_ptr_linear", 256));
        return q;
    }

    T decoded{}, scores{}, pointers{}, absent{};
};

struct Initialize : Stage {
    T mask, embedding;
    explicit Initialize(const Weights &m) : Stage(m) {
        embedding = input(256, spatial);
        mask = input(288, 288);
        auto x = ggml_interpolate(c, mask, 1152, 1152, 1, 1, GGML_SCALE_MODE_BILINEAR);
        x = ggml_step(c, x);
        x = imaging::conv2d(c, model, x, "interactive_mask_downsample", 1, {4, 4, 0}, true);
        for (int i = 0; i < 2; ++i) {
            auto p = "prompt.mask_downscaling.";
            x = imaging::conv2d(c, model, imaging::planar(c, x), p + to_string(i * 3), i ? 16 : 4, {2, 2, 0}, true);
            x = ggml_gelu_erf(c, norm(x, p + to_string(i * 3 + 1)));
        }
        x = imaging::conv1x1(c, model, x, "prompt.mask_downscaling.6", 256);
        x = ggml_add(c, embedding, imaging::rows(c, x));
        x = ggml_add(c, x, model.tensor("interactivity_no_mem_embed", 256));
        auto tokens =
            ggml_concat(c, model.tensor("single.obj_score_token", 256), model.tensor("single.iou_token", 256), 1);
        tokens = ggml_concat(c, tokens, model.tensor("single.mask_tokens", 256, 4), 1);
        for (int i = 0; i < 2; ++i) tokens = ggml_concat(c, tokens, model.tensor("prompt.not_a_point_embed", 256), 1);
        decode(x, tokens, "single.", true);
    }
};

struct Neck : Stage {
    T image, initial, high[2];
    Neck(const Weights &m, T backbone, bool init) : Stage(m) {
        auto x = ggml_reshape_3d(c, backbone, 1024, 72, 72);
        image = output(imaging::rows(c, pyramid(x, 2, "prop.")));
        initial = init ? output(imaging::rows(c, pyramid(x, 2, "init."))) : nullptr;
        for (int i = 0; i < 2; ++i)
            high[i] =
                output(imaging::conv1x1(c, model, pyramid(x, i, "prop."), "multi.conv_s" + to_string(i), 32 << i));
    }
};

struct Encode : Stage {
    T image, masks, conditions, invisible, memory;
    explicit Encode(const Weights &m) : Stage(m) {
        image = input(256, 72, 72);
        masks = input(288, 288, slots);
        conditions = input(1, 1, slots);
        invisible = input(slots, 1);
        auto x = ggml_interpolate(c, masks, 1152, 1152, slots, 1, GGML_SCALE_MODE_BILINEAR);
        auto binary = ggml_scale_bias(c, ggml_step(c, x), 20, -10);
        x = ggml_add(c, x, ggml_mul(c, ggml_sub(c, binary, x), conditions));
        x = ggml_scale_bias(c, ggml_sigmoid(c, x), 2, -1);
        x = ggml_concat(c, x, ggml_repeat(c, conditions, x), 2);
        for (int i = 0; i < 4; ++i) {
            x = imaging::conv3x3(c, model, x, "down." + to_string(3 * i), 16 << (2 * i), 2);
            x = ggml_gelu_erf(c, norm(x, "down." + to_string(3 * i + 1)));
            if (i < 3) x = imaging::planar(c, x);
        }
        x = imaging::conv1x1(c, model, x, "down.12", 256);
        x = ggml_add(c, x, imaging::conv1x1(c, model, image, "mem.pix_feat_proj", 256));
        for (int i = 0; i < 2; ++i) {
            auto p = "mem.fuser.layers." + to_string(i);
            auto kernel = model.matrix(p + ".dwconv.weight", 7, 7, 1, 256);
            auto y = ggml_conv_2d_dw_direct(c, kernel, imaging::planar(c, x), 1, 1, 3, 3, 1, 1);
            y = ggml_add(c, imaging::interleaved(c, y), model.tensor(p + ".dwconv.bias", 256));
            y = imaging::feed_forward(c, model, norm(y, p + ".norm"), p + ".pwconv1", p + ".pwconv2", 1024,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, ggml_mul(c, y, model.tensor(p + ".gamma", 256)));
        }
        auto absent = ggml_cont(c, ggml_transpose(c, model.tensor("no_obj_embed_spatial", 256, slots)));
        memory = output(ggml_add(c, x, ggml_mul_mat(c, absent, invisible)));
    }
};

struct Propagate : Stage {
    T image, high[2], positions, memory, previous, ptr, distances, offsets, valid, masks[3], iou;

    T rotary(T x, int count) {
        auto pixels = ggml_view_3d(c, x, 16, 1, count * 16, 64, 64, 0);
        auto pos = ggml_view_1d(c, positions, count * 16, 0);
        auto y = ggml_reshape_2d(c, ggml_rope(c, pixels, pos, 16, 0), 256, count);
        if (count == x->ne[1]) return y;
        return ggml_concat(c, y, ggml_view_2d(c, x, 256, x->ne[1] - count, x->nb[1], count * x->nb[1]), 1);
    }

    T attend(T x, T values, const string &layer, int count, T images = nullptr, T pos = nullptr) {
        auto p = layer + (images ? "cross_attn_" : "self_attn_");
        auto q = linear(x, p + "q_proj", 256);
        auto k = linear(values, p + "k_proj", 256);
        auto v = linear(values, p + "v_proj", 256);
        if (images) {
            q = ggml_add(c, q, linear(image, layer + "image_cross_attn_q_proj", 256));
            k = ggml_add(c, k, linear(images, layer + "image_cross_attn_k_proj", 256));
            k = ggml_add(c, k, pos);
        }
        q = rotary(q, spatial);
        k = rotary(k, count);
        T result = nullptr;
        for (int i = 0; i < 8; ++i) {
            auto head = [&](T a) { return ggml_view_2d(c, a, 32, a->ne[1], a->nb[1], i * 32 * sizeof(float)); };
            auto y = imaging::scaled_dot_product_attention(c, head(q), head(k), head(v), 1.f / std::sqrt(32.f));
            result = i ? ggml_concat(c, result, y, 0) : y;
        }
        return linear(result, p + "out_proj", 256);
    }

    Propagate(const Weights &m, int n, int np) : Stage(m) {
        image = input(256, spatial);
        positions = input(spatial * 16 * n, 1, 1, GGML_TYPE_I32);
        memory = input(256, spatial * n);
        previous = input(256, spatial * n);
        ptr = input(256, slots * np);
        distances = input(256, np);
        offsets = input(n, 1, 1, GGML_TYPE_I32);
        valid = input(1, slots);
        auto temporal =
            ggml_get_rows(c, ggml_reshape_2d(c, model.tensor("maskmem_tpos_enc", 256, 1, 1, 7), 256, 7), offsets);
        auto grid = model.tensor("pos", 256, spatial);
        auto pos = ggml_repeat(c, grid, memory);
        pos = ggml_add(c, ggml_reshape_3d(c, pos, 256, spatial, n), ggml_reshape_3d(c, temporal, 256, 1, n));
        auto times = ggml_reshape_3d(c, linear(distances, "obj_ptr_tpos_proj", 256), 256, 1, np);
        times = ggml_repeat(c, times, ggml_reshape_3d(c, ptr, 256, slots, np));
        pos = ggml_concat(c, imaging::rows(c, pos), imaging::rows(c, times), 1);
        auto values = ggml_concat(c, memory, ptr, 1);
        auto images = ggml_pad(c, previous, 0, slots * np, 0, 0);
        auto x = ggml_add(c, image, ggml_scale(c, grid, .1f));
        for (int i = 0; i < 4; ++i) {
            auto p = "memory.layers." + to_string(i) + ".";
            auto y = norm(x, p + "norm1", 1e-5f);
            x = ggml_add(c, x, attend(y, y, p, spatial));
            y = norm(x, p + "norm2", 1e-5f);
            x = ggml_add(c, x, attend(y, values, p, n * spatial, images, pos));
            y = imaging::feed_forward(c, model, norm(x, p + "norm3", 1e-5f), p + "linear1", p + "linear2", 2048,
                                      ggml_gelu_erf);
            x = ggml_add(c, x, y);
        }
        x = norm(x, "memory.norm", 1e-5f);
        auto tokens = ggml_concat(c, model.tensor("multi.obj_score_token", 256, slots),
                                  model.tensor("multi.iou_token", 256, slots), 1);
        auto yes = model.tensor("output_valid_embed", 256, slots),
             no = model.tensor("output_invalid_embed", 256, slots);
        auto extra = ggml_add(c, no, ggml_mul(c, ggml_sub(c, yes, no), valid));
        auto mt = ggml_reshape_3d(c, model.tensor("multi.mask_tokens", 256, 48), 256, 3, slots);
        mt = ggml_add(c, mt, ggml_reshape_3d(c, extra, 256, 1, slots));
        auto q = decode(x, ggml_concat(c, tokens, imaging::rows(c, mt), 1), "multi.", false);
        iou = output(mlp(ggml_view_2d(c, q, 256, slots, q->nb[1], slots * q->nb[1]), "multi.iou_prediction_head", 3));
        x = ggml_reshape_3d(c, decoded, 256, 72, 72);
        for (int i = 0; i < 2; ++i) {
            int dim = 64 >> i;
            auto name = "multi.output_upscaling." + to_string(i * 3);
            x = imaging::linear(c, model, x, name, dim * 4, false);
            x = ggml_add(c, imaging::pixel_shuffle_2x(c, x), model.tensor(name + ".bias", dim));
            high[1 - i] = input(dim, 144 << i, 144 << i);
            x = ggml_add(c, x, high[1 - i]);
            if (!i) x = norm(x, "multi.output_upscaling.1");
            x = ggml_gelu_erf(c, x);
        }
        for (int i = 0; i < 3; ++i) {
            auto token = ggml_view_2d(c, q, 256, slots, 3 * q->nb[1], (32 + i) * q->nb[1]);
            auto weights = mlp(token, "multi.hyper." + to_string(i), 32);
            masks[i] = output(ggml_mul_mat(c, imaging::rows(c, x), weights));
        }
    }
};
}

void validate_video(const Weights &m) {
    Stage stage(m);
    (void)Neck(m, stage.input(1024, spatial), true);
    (void)Initialize{m};
    (void)Encode{m};
    Propagate(m, 2, 2);
}

namespace {
Floats read_values(T t) {
    Floats values(ggml_nelements(t));
    ggml_backend_tensor_get(t, values.data(), 0, ggml_nbytes(t));
    return values;
}

void write_values(T t, const Floats &values, size_t index = 0) {
    size_t bytes = values.size() * sizeof(float);
    ggml_backend_tensor_set(t, values.data(), bytes * index, bytes);
}

struct Object {
    int id = -1, birth = 0, consecutive = 0, missed = 0, alive = 0, occluded = -1, lost = 0;
    float score = 0, confidence = 0;
    bool condition = false, hidden = false;
    Floats mask, previous, pointer;
    std::map<int, int> duplicates;
};

struct Memory {
    int frame;
    Floats image, memory, pointers;
};

struct Bucket {
    std::array<Object, slots> objects;
    std::deque<Memory> anchors, history;
    bool empty() const {
        for (auto &o : objects)
            if (o.id >= 0) return false;
        return true;
    }
};

float overlap_ratio(const Floats &a, const Floats &b, bool use_min = true) {
    int na = 0, nb = 0, both = 0;
    for (int i = 0; i < area; ++i) {
        na += a[i] > 0;
        nb += b[i] > 0;
        both += a[i] > 0 && b[i] > 0;
    }
    return float(both) / std::max(1, use_min ? std::min(na, nb) : na + nb - both);
}

struct Pending {
    int frame, id;
    float score, confidence;
    Floats mask;
};

struct Video {
    imaging_session &session;
    const imaging_request &request;
    imaging_result &result;
    const Weights &model;
    int frame = 0, count = 0, next_id = 0;
    std::deque<Bucket> buckets;
    std::deque<Pending> pending;
    std::map<int, int> confirmed;
    Floats image, initial, high[2];

    Video(imaging_session &s, const imaging_request &r, imaging_result &out)
        : session(s), request(r), result(out),
          model(s.device_model ? *s.device_model : static_cast<const Weights &>(*s.model)) {
        for (auto &chunk : request.chunks) count += chunk.count;
    }

    template <class G, class... Args> G &install(Args... args) {
        auto graph = std::make_unique<G>(model, args...);
        auto &ref = *graph;
        session.install(std::move(graph));
        return ref;
    }

    void compute() { session.compute(request, {}, result, 0, 0); }

    void propagate(Bucket &bucket) {
        std::vector<const Memory *> history, pointers;
        for (auto &anchor : bucket.anchors) {
            history.push_back(&anchor);
            pointers.push_back(&anchor);
        }
        for (auto &past : bucket.history)
            if (!past.memory.empty()) history.push_back(&past);
        for (auto it = bucket.history.rbegin(); it != bucket.history.rend(); ++it) pointers.push_back(&*it);
        int np = int(pointers.size()), n = int(history.size());
        auto &g = install<Propagate>(n, np);
        write_values(g.image, image);
        for (int i = 0; i < 2; ++i) write_values(g.high[i], high[i]);
        Floats valid(slots), times(256 * np);
        for (int i = 0; i < slots; ++i) valid[i] = bucket.objects[i].id >= 0;
        write_values(g.valid, valid);
        std::vector<int32_t> positions(spatial * 16 * n), offsets(n);
        for (int i = 0; i < n; ++i) {
            const auto &past = *history[i];
            write_values(g.memory, past.memory, i);
            write_values(g.previous, past.image, i);
            int age = frame - past.frame;
            offsets[i] = size_t(i) < bucket.anchors.size() ? (age < 7 ? 6 - age : 6) : age - 1;
        }
        for (size_t i = 0; i < positions.size(); ++i) positions[i] = int(i / 16 % spatial) / (i % 2 ? 72 : 1) % 72;
        ggml_backend_tensor_set(g.positions, positions.data(), 0, ggml_nbytes(g.positions));
        ggml_backend_tensor_set(g.offsets, offsets.data(), 0, ggml_nbytes(g.offsets));
        for (int i = 0; i < np; ++i) {
            const auto &past = *pointers[i];
            write_values(g.ptr, past.pointers, i);
            float distance = float(frame - past.frame) / (std::min(count, 16) - 1);
            for (int j = 0; j < 128; ++j) {
                float angle = distance / std::pow(10000.f, float(j / 2) / 64);
                times[256 * i + j] = std::sin(angle);
                times[256 * i + 128 + j] = std::cos(angle);
            }
        }
        write_values(g.distances, times);
        compute();
        auto scores = read_values(g.scores), ious = read_values(g.iou);
        for (int i = 0; i < slots; ++i) {
            auto &o = bucket.objects[i];
            if (o.id < 0) continue;
            o.previous = o.mask;
            o.condition = false;
            o.confidence = scores[i];
            auto first = ious.begin() + 3 * i;
            int best = int(std::max_element(first, first + 3) - first);
            ggml_backend_tensor_get(scores[i] > 0 ? g.pointers : g.absent, o.pointer.data(),
                                    (3 * i + best) * 256 * sizeof(float), 256 * sizeof(float));
            if (scores[i] > 0)
                ggml_backend_tensor_get(g.masks[best], o.mask.data(), i * area * sizeof(float), area * sizeof(float));
            else
                std::fill(o.mask.begin(), o.mask.end(), -1024.f);
        }
    }

    void encode(Bucket &bucket) {
        auto &g = install<Encode>();
        write_values(g.image, image);
        Floats invisible(slots, 1), conditions(slots), masks(slots * area), ptr(slots * 256);
        for (int i = 0; i < slots; ++i) {
            auto &o = bucket.objects[i];
            if (o.id < 0) continue;
            conditions[i] = o.condition;
            std::copy(o.mask.begin(), o.mask.end(), masks.begin() + i * area);
            invisible[i] = *std::max_element(o.mask.begin(), o.mask.end()) <= 0;
            std::copy(o.pointer.begin(), o.pointer.end(), ptr.begin() + i * 256);
        }
        write_values(g.invisible, invisible);
        write_values(g.conditions, conditions);
        write_values(g.masks, masks);
        compute();
        bool conditioning = std::find(conditions.begin(), conditions.end(), 1.f) != conditions.end();
        auto &history = conditioning ? bucket.anchors : bucket.history;
        history.push_back({frame, image, read_values(g.memory), std::move(ptr)});
        auto &anchors = bucket.anchors;
        int limit = std::min({4, request.pointer_history, request.memory_history});
        if (int(anchors.size()) > limit) anchors.pop_front();
        auto &recent = bucket.history;
        while (recent.size() + anchors.size() > size_t(request.pointer_history)) recent.pop_front();
        int remaining = request.memory_history - int(anchors.size());
        for (auto it = recent.rbegin(); it != recent.rend(); ++it) {
            auto &past = *it;
            if (--remaining < 0 || frame - past.frame >= 6) {
                Floats().swap(past.image);
                Floats().swap(past.memory);
            }
        }
    }

    void initialize(Object &o, const Floats &mask) {
        o.mask = mask;
        o.condition = true;
        o.confidence = 10;
        auto &g = install<Initialize>();
        write_values(g.embedding, initial);
        write_values(g.mask, mask);
        compute();
        o.pointer = read_values(read_values(g.scores)[0] > 0 ? g.pointers : g.absent);
    }

    Object &allocate() {
        for (auto &b : buckets)
            for (auto &o : b.objects)
                if (o.id == -1) return o;
        buckets.emplace_back();
        return buckets.back().objects.front();
    }

    void associate(std::vector<Object> &detections) {
        std::vector<Object *> tracks;
        for (auto &b : buckets)
            for (auto &o : b.objects)
                if (o.id >= 0) tracks.push_back(&o);
        size_t nt = tracks.size(), nd = detections.size();
        Floats overlap(nt * nd);
        std::vector<int> matches(nt), hits(nd);
        std::vector<bool> fresh(nd, true);
        for (size_t i = 0; i < nt; ++i) {
            auto &o = *tracks[i];
            size_t prior = nd;
            int candidates = 0, consistent = 0;
            for (size_t j = 0; j < nd; ++j) {
                float v = overlap_ratio(o.mask, detections[j].mask);
                overlap[j * nt + i] = v;
                if (v < .1f || detections[j].score < .8f) continue;
                ++candidates;
                if (overlap_ratio(o.previous, detections[j].mask) >= .5f) {
                    prior = j;
                    ++consistent;
                }
            }
            // A propagated mask can span the previous object and a new neighbor.
            if (candidates > 1 && consistent == 1) {
                o.mask = detections[prior].mask;
                for (size_t j = 0; j < nd; ++j) overlap[j * nt + i] = overlap_ratio(o.mask, detections[j].mask);
            }
            for (size_t j = 0; j < nd; ++j) {
                float v = overlap[j * nt + i];
                if (v >= .1f) fresh[j] = false;
                if (v >= .5f) {
                    ++matches[i];
                    ++hits[j];
                }
            }
        }
        for (size_t i = 0; i < nt; ++i) {
            auto &o = *tracks[i];
            bool matched = false, duplicate = false;
            for (size_t j = 0; j < nd; ++j) {
                if (matches[i] > 1 || hits[j] > 1 || overlap[j * nt + i] < .1f) continue;
                matched = true;
                for (size_t k = 0; k < nt; ++k)
                    if (tracks[k]->birth < o.birth && overlap[j * nt + k] >= .1f && matches[k] <= 1)
                        duplicate |= ++o.duplicates[tracks[k]->id] >= 8;
                if (frame % 16 == 0 && overlap[j * nt + i] >= .5f && detections[j].score >= .8f)
                    initialize(o, detections[j].mask);
            }
            o.consecutive = matched ? o.consecutive + 1 : 0;
            if (o.consecutive == 3) confirmed.emplace(o.id, frame);
            bool visible = *std::max_element(o.mask.begin(), o.mask.end()) > 0;
            bool miss = !matches[i] && (visible || !nd);
            o.missed += miss;
            o.alive = std::clamp(o.alive + (matched ? 1 : -1), -4, 8);
            o.hidden = !visible || o.alive <= 0;
            o.lost = matched ? 0 : o.lost + 1;
            if (frame - o.birth < 15 && (duplicate || o.missed >= 8)) {
                confirmed.erase(o.id);
                o.id = -2;
            } else if (o.lost >= 16 && o.alive == -4) {
                o.id = -2;
            }
        }
        size_t active = 0;
        std::vector<bool> suppressed(nt);
        for (size_t i = 0; i < nt; ++i) {
            auto &o = *tracks[i];
            if (o.id < 0) continue;
            ++active;
            for (auto other : tracks) {
                if (other->id >= 0 && other->occluded >= 0 && o.occluded > other->occluded &&
                    overlap_ratio(o.mask, other->mask, false) >= .7f)
                    suppressed[i] = true;
            }
        }
        for (size_t i = 0; i < nt; ++i) {
            auto &o = *tracks[i];
            if (suppressed[i]) {
                std::fill(o.mask.begin(), o.mask.end(), -10.f);
                o.hidden = true;
            }
            if (*std::max_element(o.mask.begin(), o.mask.end()) <= 0) o.occluded = frame;
        }
        for (size_t j = 0; j < nd && active < max_objects; ++j) {
            if (!fresh[j] || detections[j].score < .65f) continue;
            if (next_id == INT_MAX) throw std::runtime_error("too many SAM tracks");
            auto &o = allocate();
            ++active;
            o.id = next_id++;
            o.birth = frame;
            o.score = detections[j].score;
            o.consecutive = 1;
            initialize(o, detections[j].mask);
        }
    }

    void suppress_shrunk_masks() {
        std::vector<Object *> objects;
        for (auto &bucket : buckets)
            for (auto &o : bucket.objects)
                if (o.id >= 0) objects.push_back(&o);
        if (objects.size() < 2) return;
        std::vector<int> before(objects.size()), after(objects.size());
        for (int i = 0; i < area; ++i) {
            float best = 0;
            size_t winner = 0;
            for (size_t j = 0; j < objects.size(); ++j) {
                float value = objects[j]->mask[i];
                before[j] += value > 0;
                if (value > best) {
                    best = value;
                    winner = j;
                }
            }
            if (best > 0) ++after[winner];
        }
        for (size_t j = 0; j < objects.size(); ++j) {
            if (after[j] < .3f * before[j]) {
                auto &mask = objects[j]->mask;
                for (auto &v : mask) v = std::min(v, -10.f);
            }
        }
    }

    void flush(int through) {
        size_t pixels = size_t(result.width) * result.height;
        while (!pending.empty() && pending.front().frame <= through) {
            request.check_cancelled();
            auto f = pending.front().frame;
            std::vector<float> best(pixels, -INFINITY);
            std::vector<uint8_t> owner(pixels);
            struct Candidate {
                int id;
                float score;
                uint8_t slot;
            };
            std::vector<Candidate> candidates;
            while (!pending.empty() && pending.front().frame == f) {
                auto p = std::move(pending.front());
                pending.pop_front();
                auto it = confirmed.find(p.id);
                if (it == confirmed.end() || it->second - f > 2) continue;
                auto slot = uint8_t(candidates.size() + 1);
                candidates.push_back({p.id, p.score, slot});
                resize_mask(p.mask, result.width, result.height, [&](size_t k, float value) {
                    if (value > 0 && best[k] < p.confidence) {
                        best[k] = p.confidence;
                        owner[k] = slot;
                    }
                });
            }
            std::sort(candidates.begin(), candidates.end(), [](auto &a, auto &b) { return a.id < b.id; });
            std::array<bool, max_objects + 1> visible{};
            for (auto slot : owner) visible[slot] = true;
            std::array<uint8_t, max_objects + 1> labels{};
            uint8_t label = 0;
            for (auto &c : candidates) {
                if (!visible[c.slot]) continue;
                if (request.indexed_masks) {
                    if (!label) result.track_masks.emplace_back().swap(owner);
                    labels[c.slot] = ++label;
                } else {
                    auto &mask = result.track_masks.emplace_back(pixels);
                    for (size_t k = 0; k < pixels; ++k) mask[k] = owner[k] == c.slot ? 255 : 0;
                }
                imaging_image mask{result.track_masks.back().data(),
                                   pixels,
                                   size_t(result.width),
                                   result.width,
                                   result.height,
                                   IMAGING_GRAY8};
                result.tracks.push_back({f, c.id, c.score, mask});
            }
            if (label) {
                for (auto &pixel : result.track_masks.back()) pixel = labels[pixel];
            }
        }
    }

    struct Grounding {
        Floats image, initial, high[2];
        std::vector<Object> detections;
    };
    std::deque<Grounding> batch;

    void ground(const imaging_image &rgb, int index) {
        imaging_result det{};
        det.width = result.width;
        det.height = result.height;
        detect(session, request, det, rgb, index, count);
        batch.emplace_back();
        auto &item = batch.back();
        auto &detections = item.detections;
        for (size_t i = 0; i < det.detections.size(); ++i) {
            auto &d = det.detections[i];
            float x = (d.x0 + d.x1) * .5f / det.width, y = (d.y0 + d.y1) * .5f / det.height;
            if (std::min({x, y, 1 - x, 1 - y}) <= .025f) continue;
            Object o;
            o.id = d.class_id;
            o.score = d.score;
            auto start = det.probabilities.begin() + i * area;
            o.mask.assign(start, start + area);
            bool keep = true;
            for (auto &other : detections)
                if (overlap_ratio(o.mask, other.mask) > .1f) {
                    keep = false;
                    break;
                }
            if (keep) detections.push_back(std::move(o));
        }
        if (!detections.empty() || !buckets.empty() || batch.size() > 1) {
            auto &neck = install<Neck>(session.sam3_cache.embedding, !detections.empty());
            compute();
            item.image = read_values(neck.image);
            if (neck.initial) item.initial = read_values(neck.initial);
            for (int i = 0; i < 2; ++i) item.high[i] = read_values(neck.high[i]);
        }
        if (batch.size() == size_t(request.grounding_batch) || index + 1 == count) {
            while (!batch.empty()) {
                step(batch.front());
                batch.pop_front();
            }
        }
    }

    void step(Grounding &item) {
        auto &detections = item.detections;
        if (!detections.empty() || !buckets.empty()) {
            image = std::move(item.image);
            initial = std::move(item.initial);
            for (int i = 0; i < 2; ++i) high[i] = std::move(item.high[i]);
            for (auto &b : buckets) propagate(b);
            std::sort(detections.begin(), detections.end(), [](auto &a, auto &b) { return a.id < b.id; });
            associate(detections);
            for (auto it = buckets.begin(); it != buckets.end();) {
                if (it->empty()) {
                    it = buckets.erase(it);
                    continue;
                }
                for (auto &o : it->objects)
                    if (o.id >= 0 && !o.hidden) pending.push_back({frame, o.id, o.score, o.confidence, o.mask});
                ++it;
            }
            if (frame + 1 < count) {
                suppress_shrunk_masks();
                for (auto &bucket : buckets) encode(bucket);
            }
        }
        flush(frame - 15);
        ++frame;
    }
};
}

void run_video(imaging_session &session, const imaging_request &request, imaging_result &result) {
    result.video_tracks = true;
    Video video(session, request, result);
    int index = 0;
    for (auto &chunk : request.chunks)
        for (int i = 0; i < chunk.count; ++i) {
            size_t offset = i * chunk.frame_stride;
            video.ground(
                {chunk.data + offset, chunk.size - offset, chunk.row_stride, chunk.width, chunk.height, IMAGING_RGB8},
                index++);
        }
    video.flush(video.count);
    if (result.tracks.size() > INT_MAX) throw std::runtime_error("too many mask tracks");
}
}
