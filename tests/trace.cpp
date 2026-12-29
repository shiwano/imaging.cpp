#include "core/internal.hpp"
#include "models/fgt/model.hpp"
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>

namespace {
void check(imaging_status status) {
    if (status != IMAGING_OK) throw std::runtime_error(imaging_last_error());
}

void require(bool test, const char *message) {
    if (!test) throw std::runtime_error(message);
}
}

#ifdef _WIN32
int wmain(int argc, wchar_t **args) try {
    std::vector<std::string> strings(argc);
    std::vector<char *> argv(argc);
    for (int i = 0; i < argc; ++i) {
        auto utf8 = std::filesystem::path(args[i]).u8string();
        strings[i].assign(utf8.begin(), utf8.end());
        argv[i] = strings[i].data();
    }
#else
int main(int argc, char **argv) try {
#endif
    if (argc >= 4 && !std::strcmp(argv[2], "--tokenize")) {
        imaging_model *m;
        check(imaging_model_load(argv[1], &m));
        std::unique_ptr<imaging_model> model(m);
        require(m->siglip || m->tokenizer, "expected SigLIP 2 or SAM 3");
        auto print = [](const auto &ids) {
            for (int id : ids) std::cout << id << ' ';
        };
        for (int i = 3; i < argc; ++i) {
            if (m->tokenizer)
                print(sam3::tokenize(*m->tokenizer, argv[i]));
            else
                print(siglip::tokenize(*m->siglip, argv[i]));
            std::cout << '\n';
        }
        return 0;
    }
    if (argc != 7 && argc != 8) throw std::invalid_argument("model backend width height tokens rgb-file [device]");
    int width = std::stoi(argv[3]), height = std::stoi(argv[4]);
    require(width > 0 && height > 0 && width <= 16384 && height <= 16384, "invalid dimensions");
    std::vector<uint8_t> pixels(size_t(width) * height * 3);
    std::ifstream input(argv[6], std::ios::binary);
    require(bool(input.read(reinterpret_cast<char *>(pixels.data()), pixels.size())), "invalid input");
    imaging_image image{pixels.data(), pixels.size(), size_t(width) * 3, width, height, IMAGING_RGB8};
    imaging_model *m;
    check(imaging_model_load(argv[1], &m));
    std::unique_ptr<imaging_model> model(m);
    imaging_options options;
    check(imaging_options_set(&options, "backend", argv[2]));
    check(imaging_options_set(&options, "threads", "10"));
    if (argc == 8) check(imaging_options_set(&options, "device", argv[7]));
    imaging_session *s;
    check(imaging_session_create(m, &options, &s));
    std::unique_ptr<imaging_session> session(s);
    if (m->family == Family::FGT) {
        int frames = std::stoi(argv[5]);
        require(width > 0 && height > 0 && width % 24 == 0 && height % 24 == 0 && frames >= 0, "invalid FGT size");
        s->prepare(width, height, frames, 0);
        auto &values = static_cast<fgt::Network &>(*s->plan).input;
        values.resize(size_t(width) * height * (frames ? 6 * frames : 9));
        input.seekg(0);
        require(bool(input.read(reinterpret_cast<char *>(values.data()), values.size() * sizeof(float))),
                "short input");
        imaging_result r{};
        s->compute({}, {}, r);
        std::ofstream out("inpaint.f32", std::ios::binary);
        require(bool(out.write(reinterpret_cast<const char *>(r.flow.data()), r.flow.size() * sizeof(float))), "write");
        return 0;
    }
    imaging_session *other;
    check(imaging_session_create(m, &options, &other));
    std::unique_ptr<imaging_session> second(other);
    require(other->device_model == s->device_model, "weights not shared");
    second.reset();

    imaging_request *q;
    check(imaging_request_create_for_task("image.estimate", &image, &q));
    std::unique_ptr<imaging_request> request(q);
    if (!std::strcmp(imaging_model_architecture(m), "moge-3-vitl"))
        check(imaging_request_set_int(q, "refine_steps", 0));
    check(imaging_request_set_int(q, "tokens", std::stoi(argv[5])));
    const char *names[] = {"preprocess", "encoder", "points_head", "normal_head", "mask_head", "scale_head"};
    imaging_result *first;
    check(imaging_session_run(s, q, &first));
    std::unique_ptr<imaging_result> saved(first);
    auto graph = s->plan.get();
    imaging_result *next;
    check(imaging_session_run(s, q, &next));
    std::unique_ptr<imaging_result> repeat(next);
    require(graph == s->plan.get(), "graph not reused");
    auto same = [](const auto &a, const auto &b) {
        return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0]));
    };
    require(same(saved->depth, repeat->depth) && same(saved->normal, repeat->normal) &&
                same(saved->mask, repeat->mask) && same(saved->points, repeat->points) &&
                same(saved->intrinsics, repeat->intrinsics),
            "repeat mismatch");
    auto dump = [](const char *name, const auto &values) {
        std::ofstream output(std::string(name) + ".bin", std::ios::binary);
        require(bool(output.write(reinterpret_cast<const char *>(values.data()), values.size() * sizeof(values[0]))),
                name);
    };
    dump("depth", first->depth);
    dump("points", first->points);
    dump("normal", first->normal);
    dump("mask", first->mask);
    dump("intrinsics", first->intrinsics);
    int w = graph->w, h = graph->h;
    check(imaging_trim_pools(s));
    require(!s->plan && !imaging_session_workspace_memory(s), "workspace still allocated");
    if (s->device_model) {
        auto limited = [](ggml_backend_t backend, const ggml_tensor *node) {
            return std::string(node->name) != "preprocess" && ggml_backend_supports_op(backend, node);
        };
        bool rejected = false;
        try {
            s->prepare(width, height, w, h, limited);
        } catch (const std::runtime_error &) {
            rejected = true;
        }
        require(rejected, "unsupported op accepted");
        s->options.fallback = true;
        s->prepare(width, height, w, h, limited);
        require(bool(s->scheduler), "missing CPU fallback");
        auto device_bytes = ggml_backend_sched_get_buffer_size(s->scheduler.get(), s->backend.get());
        auto cpu_bytes = ggml_backend_sched_get_buffer_size(s->scheduler.get(), s->cpu.get());
        require(device_bytes && cpu_bytes && imaging_session_workspace_memory(s) == device_bytes + cpu_bytes,
                "incorrect mixed graph workspace");
        check(imaging_session_run(s, q, &next));
        repeat.reset(next);
        require(saved->mask == repeat->mask, "fallback mask mismatch");
        check(imaging_session_run(s, q, &next));
        std::unique_ptr<imaging_result> again(next);
        require(repeat->depth == again->depth, "fallback repeat mismatch");
        check(imaging_trim_pools(s));
        require(!imaging_session_workspace_memory(s), "mixed graph workspace still allocated");
    }
    const Weights &weights = s->device_model ? *s->device_model : static_cast<const Weights &>(*m);
    auto trace = moge::build(weights, width, height, w, h);
    for (auto name : names) {
        auto tensor = ggml_get_tensor(trace->c, name);
        require(tensor != nullptr, name);
        ggml_set_output(tensor);
    }
    ggml_gallocr_ptr allocator(ggml_gallocr_new(ggml_backend_get_default_buffer_type(s->backend.get())));
    require(ggml_gallocr_alloc_graph(allocator.get(), trace->graph), "trace allocation");
    trace->populate(*m, q->image);
    require(ggml_backend_graph_compute(s->backend.get(), trace->graph) == GGML_STATUS_SUCCESS, "trace execution");
    for (auto name : names) {
        auto tensor = ggml_get_tensor(trace->c, name);
        std::vector<float> data(ggml_nelements(tensor));
        ggml_backend_tensor_get(tensor, data.data(), 0, ggml_nbytes(tensor));
        std::ofstream output(std::string(name) + ".f32", std::ios::binary);
        require(bool(output.write(reinterpret_cast<const char *>(data.data()), ggml_nbytes(tensor))), name);
    }
    return 0;
} catch (const std::exception &error) {
    std::cerr << error.what() << '\n';
    return 1;
}
