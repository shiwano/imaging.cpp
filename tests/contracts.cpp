#include "core/internal.hpp"
#include <ggml-cpu.h>
#include <cstdio>

#define CHECK(condition)                                                                                               \
    do {                                                                                                               \
        if (!(condition)) throw std::runtime_error(#condition);                                                        \
    } while (0)

namespace {
void check_workspace(bool cpu_first) {
    ggml_context_ptr ctx(ggml_init({1024 * 1024, nullptr, true}));
    auto *graph = ggml_new_graph_custom(ctx.get(), 32, false);
    auto *input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 256);
    ggml_build_forward_expand(graph, ggml_sqr(ctx.get(), input));

    imaging_session s{};
    s.backend.reset(ggml_backend_cpu_init());
    s.cpu.reset(ggml_backend_cpu_init());
    ggml_backend_t backends[] = {s.backend.get(), s.cpu.get()};
    // ggml attributes the shared CPU buffer to the first backend.
    if (cpu_first) std::swap(backends[0], backends[1]);
    s.scheduler.reset(ggml_backend_sched_new(backends, nullptr, 2, 32, false, true));
    CHECK(ggml_backend_sched_reserve(s.scheduler.get(), graph));
    size_t bytes = ggml_backend_sched_get_buffer_size(s.scheduler.get(), backends[0]);
    CHECK(bytes > 0);
    CHECK(imaging_session_workspace_memory(&s) == bytes);

    s.sam3_cache.buffer.reset(ggml_backend_alloc_buffer(s.backend.get(), 512));
    s.sam3_cache.pixels.reserve(4096);
    bytes += ggml_backend_buffer_get_size(s.sam3_cache.buffer.get()) + s.sam3_cache.pixels.capacity();
    CHECK(imaging_session_workspace_memory(&s) == bytes);
    s.nafnet_cuda_scratch = 1024;
    CHECK(imaging_trim_pools(&s) == IMAGING_OK);
    CHECK(s.nafnet_cuda_scratch == 0);
    CHECK(imaging_session_workspace_memory(&s) == 0);
}

void check_frame() {
    uint8_t pixels[47]{};
    imaging_frames chunk{pixels, sizeof(pixels), 8, 25, 2, 3, 2, IMAGING_FRAMES_RGB8};
    auto frame = rgb_frame(chunk, 1);
    CHECK(frame.data == pixels + 25 && frame.size == 22);
    CHECK(frame.stride == 8 && frame.width == 2 && frame.height == 3 && frame.format == IMAGING_RGB8);
}

void check_reconstruction() {
    imaging_result r{};
    r.family = Family::DepthAnything3;
    r.width = 5;
    r.height = 2;
    r.depth.resize(20);
    r.points.resize(60);
    r.cameras.resize(2);
    for (size_t frame = 0; frame < r.cameras.size(); ++frame)
        for (auto &output : r.reconstruction_outputs(frame))
            r.frame_names.push_back(output.prefix + std::to_string(frame));

    CHECK(imaging_result_count(&r) == 8);
    CHECK(!imaging_result_name(&r, 8));
    for (size_t frame = 0; frame < 2; ++frame) {
        const char *prefixes[] = {"depth_", "points_", "intrinsics_", "extrinsics_"};
        const float *data[] = {r.depth.data() + frame * 10, r.points.data() + frame * 30, r.cameras[frame].k.data(),
                               r.cameras[frame].extrinsics.data()};
        for (size_t i = 0; i < 4; ++i) {
            auto name = prefixes[i] + std::to_string(frame);
            auto *listed = imaging_result_name(&r, frame * 4 + i);
            CHECK(listed && name == listed);
            imaging_output_info info{};
            CHECK(imaging_result_info(&r, listed, &info) == IMAGING_OK);
            imaging_map map{};
            imaging_matrix matrix{};
            if (i < 2) {
                CHECK(info.format == IMAGING_F32_MAP && info.width == 5 && info.height == 2);
                CHECK(info.channels == (i == 0 ? 1 : 3));
                CHECK(imaging_result_get_map(&r, listed, &map) == IMAGING_OK);
                CHECK(map.width == info.width && map.height == info.height && map.channels == info.channels);
                CHECK(map.data == data[i]);
                CHECK(imaging_result_get_matrix(&r, listed, &matrix) == IMAGING_ERR_NOT_AVAILABLE);
            } else {
                CHECK(info.format == IMAGING_F32_MATRIX && info.height == 3 && info.channels == 1);
                CHECK(info.width == (i == 2 ? 3 : 4));
                CHECK(imaging_result_get_matrix(&r, listed, &matrix) == IMAGING_OK);
                CHECK(matrix.cols == info.width && matrix.rows == info.height && matrix.data == data[i]);
                CHECK(imaging_result_get_map(&r, listed, &map) == IMAGING_ERR_NOT_AVAILABLE);
            }
        }
    }
}
}

int main() try {
    check_workspace(false);
    check_workspace(true);
    check_frame();
    check_reconstruction();
    return 0;
} catch (const std::exception &e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
