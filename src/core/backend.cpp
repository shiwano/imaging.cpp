#include "internal.hpp"
#include <ggml-cpu.h>
#include <cmath>
#include <cstring>
#include <limits>

static std::shared_ptr<Weights> upload(imaging_session &s) {
    std::lock_guard<std::mutex> lock(s.model->mutex);
    auto &cached = s.model->devices[ggml_backend_get_device(s.backend.get())];
    if (auto weights = cached.lock()) return weights;
    auto weights = std::make_shared<Weights>();
    auto src = s.model->weights.get();
    auto &target = weights->weights;
    size_t count = 0;
    for (auto t = ggml_get_first_tensor(src); t; t = ggml_get_next_tensor(src, t)) ++count;
    target.reset(ggml_init({count * ggml_tensor_overhead(), nullptr, true}));
    if (!target) throw std::bad_alloc();
    for (auto t = ggml_get_first_tensor(src); t; t = ggml_get_next_tensor(src, t)) {
        if (!t->name[0] || (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) continue;
        ggml_set_name(ggml_dup_tensor(target.get(), t), t->name);
    }
    weights->buffer.reset(ggml_backend_alloc_ctx_tensors(target.get(), s.backend.get()));
    if (!weights->buffer) throw std::bad_alloc();
    for (auto t = ggml_get_first_tensor(target.get()); t; t = ggml_get_next_tensor(target.get(), t)) {
        auto original = ggml_get_tensor(src, t->name);
        ggml_backend_tensor_set(t, original->data, 0, ggml_nbytes(t));
    }
    ggml_backend_buffer_set_usage(weights->buffer.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    cached = weights;
    return weights;
}

void configure_backend(imaging_session &s) {
    auto &opts = s.options;
    if (!std::strcmp(opts.backend, "CPU")) {
        if (opts.device) throw std::invalid_argument("cpu device must be 0");
        s.backend.reset(ggml_backend_cpu_init());
        if (!s.backend) throw std::bad_alloc();
        ggml_backend_cpu_set_n_threads(s.backend.get(), opts.threads);
    } else {
        auto reg = ggml_backend_reg_by_name(opts.backend);
        if (!reg || size_t(opts.device) >= ggml_backend_reg_dev_count(reg))
            throw std::runtime_error(std::string("unavailable backend or device: ") + opts.backend);
        auto dev = ggml_backend_reg_dev_get(reg, opts.device);
        s.backend.reset(ggml_backend_dev_init(dev, nullptr));
        if (!s.backend) throw std::runtime_error("device initialization failed");
        s.device_model = upload(s);
    }
}

void imaging_session::prepare(int width, int height, int cols, int rows, decltype(&ggml_backend_supports_op) supports) {
    if (plan && !plan->reconstruction_views && plan->width == width && plan->height == height && plan->w == cols &&
        plan->h == rows)
        return;

    const Weights &weights = device_model ? *device_model : static_cast<const Weights &>(*model);
    std::unique_ptr<Graph> next;
    switch (model->family) {
    case Family::CoTracker3:
        throw std::logic_error("expected staged point tracking");
    case Family::VideoDepthAnything:
        throw std::logic_error("expected staged video depth inference");
    case Family::MatAnyone2:
        next = matanyone2::build(weights, width, height, cols, rows, !std::strcmp(options.backend, "CUDA"));
        break;
    case Family::FastDVDnet:
        next = fastdvdnet::build(weights, width, height, !std::strcmp(options.backend, "CUDA"));
        break;
    case Family::FGT:
        next = fgt::build(weights, width, height, cols);
        break;
    case Family::RAFT:
        next = raft::build(weights, width, height, model->architecture, cols);
        break;
    case Family::RIFE:
        next = rife::build(weights, width, height);
        break;
    case Family::TransNetV2:
        next = transnetv2::build(weights);
        break;
    case Family::DWPose:
        next = dwpose::build(weights, width, height, model->architecture);
        break;
    case Family::FaceLandmarker:
        throw std::logic_error("expected staged face landmark inference");
    case Family::YuNet:
        next = yunet::build(weights, width, height);
        break;
    case Family::RFDetr:
        next = rf_detr::build(weights, width, height);
        break;
    case Family::Anyline:
        next = anyline::build(weights, width, height);
        break;
    case Family::SAM3:
        next = sam3::build(weights, width, height, cols, sam3_cache, rows != 0);
        break;
    case Family::SAM:
        next = sam::build(weights, width, height, cols, model->architecture != "sam-vit-base", rows, sam_history.get());
        break;
    case Family::LaMa:
        next = lama::build(weights, width, height);
        break;
    case Family::DINOv2:
        next = dinov2::build(weights, width, height);
        break;
    case Family::GitCoco:
    case Family::GitVatex:
        throw std::logic_error("expected staged captioning");
    case Family::VideoMAE:
        next = videomae::build(weights, width, height);
        break;
    case Family::VideoPrism:
        next = videoprism::build(weights, *model->videoprism, width, height);
        break;
    case Family::SigLIP:
        next = siglip::build(weights, *model->siglip, width, height);
        break;
    case Family::MoGe:
        next = moge::build(weights, width, height, cols, rows, model->architecture == "moge-3-vitl");
        break;
    case Family::DepthAnything3:
        next =
            depth_anything3::build(weights, width, height, cols, rows, model->architecture == "depth-anything-3-base");
        break;
    case Family::TOPIQ:
        next = topiq::build(weights, width, height);
        break;
    case Family::SwinIR:
        // CUDA softmax launches one grid layer per attention window.
        if ((!std::strcmp(options.backend, "CUDA") || !std::strcmp(options.backend, "ROCm")) &&
            (width / 7 + 1) * (height / 7 + 1) > 65535)
            throw std::invalid_argument("too many SwinIR windows for GPU softmax");
        next = swinir::build(weights, width, height);
        break;
    case Family::DDColor:
        next = ddcolor::build(weights, width, height);
        break;
    case Family::NAFNetSIDD:
    case Family::NAFNetGoPro: {
        bool cuda = !std::strcmp(options.backend, "CUDA");
        next = nafnet::build(weights, width, height, model->family, model->channels, cuda);
        if (cuda) nafnet::check_memory(*this, next->graph);
        break;
    }
    case Family::RealCUGAN:
        next = real_cugan::build(weights, width, height, model->sr.scale, cols);
        break;
    case Family::RealESRGAN:
        next = realesrgan::build(weights, width, height, model->sr);
        break;
    case Family::BiRefNet:
        next = birefnet::build(weights, width, height, cols, model->architecture);
        break;
    case Family::ViTMatte:
        next = vitmatte::build(weights, width, height, cols);
        break;
    case Family::BEN2:
        next = ben2::build(weights, width, height, cols);
        break;
    }
    install(std::move(next), supports);
}

void imaging_session::install(std::unique_ptr<Graph> next, decltype(&ggml_backend_supports_op) supports) {
    auto graph = next->graph;
    bool mixed = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto node = ggml_graph_node(graph, i);
        if (supports(backend.get(), node)) continue;
        if (!device_model || !options.fallback)
            throw std::runtime_error(std::string("unsupported backend operation: ") + ggml_op_desc(node));
        mixed = true;
    }

    scheduler.reset();
    plan.reset();
    if (mixed) {
        allocator.reset();
        if (!cpu) {
            cpu.reset(ggml_backend_cpu_init());
            if (!cpu) throw std::bad_alloc();
            ggml_backend_cpu_set_n_threads(cpu.get(), options.threads);
        }
        ggml_backend_t backends[] = {backend.get(), cpu.get()};
        ggml_backend_sched_ptr sched(ggml_backend_sched_new(backends, nullptr, 2, Graph::nodes, false, true));
        if (!sched) throw std::bad_alloc();
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            auto node = ggml_graph_node(graph, i);
            if (node->view_src) continue;
            auto target = backend.get();
            if (!supports(target, node)) {
                target = cpu.get();
                if (!ggml_backend_supports_op(target, node))
                    throw std::runtime_error(std::string("unsupported CPU operation: ") + ggml_op_desc(node));
                imaging_log_message((std::string(ggml_op_desc(node)) + " -> CPU\n").c_str());
            }
            ggml_backend_sched_set_tensor_backend(sched.get(), node, target);
        }
        if (!ggml_backend_sched_alloc_graph(sched.get(), graph)) throw std::bad_alloc();
        scheduler = std::move(sched);
    } else {
        if (!allocator) allocator.reset(ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend.get())));
        if (!allocator || !ggml_gallocr_alloc_graph(allocator.get(), graph)) throw std::bad_alloc();
    }
    plan = std::move(next);
}

void imaging_result::read_embedding(ggml_tensor *output) {
    embedding.resize(ggml_nelements(output));
    ggml_backend_tensor_get(output, embedding.data(), 0, ggml_nbytes(output));
    double sum = 0;
    for (double v : embedding) sum += v * v;
    if (!std::isfinite(sum) || sum == 0) throw std::runtime_error("invalid embedding");
    for (float &v : embedding) v /= std::sqrt(sum);
}

void imaging_session::execute(const imaging_request &request, imaging_result &result) {
    if (!supports_task(model->family, request.task, model->sam_video, model->reconstruct))
        throw std::invalid_argument("task incompatible with model");
    if (request.iterations == 4) {
        auto flow = request.task == Task::Flow ? this : flow_session.get();
        if (flow && flow->model->architecture == "raft-small")
            throw std::invalid_argument("RAFT Small requires 12 iterations");
    }
    if (request.task == Task::Caption || request.task == Task::VideoCaption)
        return git_caption::run(*this, request, result);
    if (request.task == Task::LandmarkFace) return face_landmarker::run(*this, request, result);
    if (request.task == Task::TrackPoints) return cotracker3::run(*this, request, result);
    if (request.task == Task::VideoMatte) return matanyone2::run(*this, request, result);
    if (request.task == Task::VideoDenoise) return fastdvdnet::run(*this, request, result);
    if (request.task == Task::VideoInpaint) return video_inpaint::run(*this, request, result);
    if (request.task == Task::VideoSegment) {
        if (model->family == Family::SAM3) {
            if (request.chunks.empty() || request.text.empty())
                throw std::invalid_argument("SAM 3.1 video requires frames and text");
            return sam3::run_video(*this, request, result);
        }
        if (!request.chunks.empty()) throw std::invalid_argument("SAM 2 requires one image per request");
        int prompts = int(request.points.size()) + (request.box[2] ? 2 : 0);
        if (!sam_history) sam_history = std::make_unique<sam::History>();
        auto &state = *sam_history;
        if (!prompts && (!state.frames || state.width != result.width || state.height != result.height))
            throw std::invalid_argument("video.segment requires a prompt on the first frame or a size change");
        int pointers = prompts ? 0 : int(std::min<uint64_t>(state.frames, state.pointers.size()));
        prepare(result.width, result.height, prompts ? prompts + 1 : 2, pointers + 1);
        plan->configure(*model, request);
        return compute(request, request.image, result);
    }
    if (request.task == Task::Quality || request.task == Task::Colorize || request.task == Task::Interpolate ||
        request.task == Task::Flow || request.task == Task::Dejpeg) {
        prepare(result.width, result.height, request.iterations, 0);
        plan->configure(*model, request);
        return compute(request, request.image, result);
    }
    if (request.task == Task::VideoEstimate) return video_depth_anything::run(*this, request, result);
    if (request.task == Task::DetectShots) return transnetv2::run(*this, request, result);
    if (request.task == Task::Inpaint) return lama::run(*this, request, result);
    if (request.task == Task::Pose) return dwpose::run(*this, request, result);
    if (request.task == Task::DetectFace || request.task == Task::Detect || request.task == Task::Segment ||
        request.task == Task::Embed || request.task == Task::VideoClassify || request.task == Task::VideoEmbed ||
        request.task == Task::TextEmbed) {
        int prompts = 0;
        if (model->family == Family::SAM3) {
            if (request.text.empty() || !request.points.empty() || request.box[2])
                throw std::invalid_argument("SAM 3 requires only a text prompt");
            return sam3::run(*this, request, result);
        } else if (request.task == Task::Segment) {
            if (!request.text.empty() || request.threshold_set)
                throw std::invalid_argument("text and score threshold require SAM 3");
            if (request.points.empty() && !request.box[2]) throw std::invalid_argument("SAM requires points or a box");
            prompts = int(request.points.size()) + (request.box[2] ? 2 : 0);
            if (!request.box[2] || model->architecture != "sam-vit-base") ++prompts;
        }
        prepare(result.width, result.height, prompts, 0);
        plan->configure(*model, request);
        return compute(request, request.image, result);
    }
    if (request.task == Task::Matte) {
        if (request.refine_foreground && model->family != Family::BEN2)
            throw std::invalid_argument("refine_foreground requires BEN2");
        if (model->family == Family::ViTMatte) {
            if (!request.mask.data) throw std::invalid_argument("ViTMatte requires a trimap");
        } else if (request.mask.data || request.trimap_radius) {
            throw std::invalid_argument("matting with a mask requires ViTMatte");
        }
        result.refine_foreground = request.refine_foreground;
        int size = request.input_size ? request.input_size : 1024;
        prepare(result.width, result.height, size, size);
        plan->configure(*model, request);
        return compute(request, request.image, result);
    }
    if (request.task == Task::Lineart) {
        double scale = double(request.input_size ? request.input_size : 1280) / std::min(result.width, result.height);
        result.width = int(std::nearbyint(result.width * scale));
        result.height = int(std::nearbyint(result.height * scale));
        if (std::max(result.width, result.height) > 16384)
            throw std::invalid_argument("lineart output exceeds 16384 pixels per side");
        prepare(result.width, result.height, 0, 0);
        plan->configure(*model, request);
        return compute(request, request.image, result);
    }
    if (request.task == Task::Denoise || request.task == Task::Deblur) {
        if (!std::strcmp(options.backend, "CUDA") || !std::strcmp(options.backend, "ROCm")) {
            // ggml's depthwise kernel indexes the expanded, padded activation with a signed int.
            int64_t pixels = int64_t((result.width + 15) & ~15) * ((result.height + 15) & ~15);
            if (pixels * 2 * model->channels > std::numeric_limits<int>::max())
                throw std::invalid_argument("image too large for NAFNet depthwise convolution");
        }
        prepare(result.width, result.height, 0, 0);
        compute(request, request.image, result);
        if (!std::strcmp(options.backend, "CUDA"))
            nafnet_cuda_scratch = std::max(nafnet_cuda_scratch, nafnet::cuda_scratch(plan->graph));
        return;
    }
    if (model->family == Family::RealCUGAN) return real_cugan::upscale(*this, request, result);
    if (request.task == Task::Upscale) return realesrgan::upscale(*this, request, result);
    bool v3 = model->architecture == "moge-3-vitl";
    if (!v3 && request.refine_steps >= 0) throw std::invalid_argument("refine_steps requires MoGe-3");
    int cols, rows;
    if (model->family == Family::MoGe) {
        if (request.input_size) throw std::invalid_argument("input_size is not supported by MoGe");
        int tokens = request.tokens ? request.tokens : 1200;
        double aspect = double(result.width) / result.height;
        cols = int(std::nearbyint(std::sqrt(tokens * aspect)));
        rows = int(std::nearbyint(std::sqrt(tokens / aspect)));
    } else {
        if (request.tokens) throw std::invalid_argument("tokens is not supported by Depth Anything 3");
        double scale = double(request.input_size ? request.input_size : 504) / std::max(result.width, result.height);
        cols = (int(std::nearbyint(result.width * scale)) + 7) / 14;
        rows = (int(std::nearbyint(result.height * scale)) + 7) / 14;
    }
    if (!cols || !rows || int64_t(cols) * rows > 4096) throw std::invalid_argument("unsupported token grid");
    if (request.task == Task::Reconstruct) return depth_anything3::reconstruct(*this, request, result, cols, rows);
    prepare(result.width, result.height, cols, rows);
    if (v3) return moge::run(*this, request, result, request.refine_steps < 0 ? 3 : request.refine_steps);
    compute(request, request.image, result);
}

namespace {
struct GraphProgress {
    const imaging_request &request;
    size_t tile, total;
    int nodes, completed = 0;

    float fraction(float stage) const { return (tile + stage) / total; }

    static bool abort(void *data) {
        auto &p = *static_cast<GraphProgress *>(data);
        auto &r = p.request;
        if (r.cancelled.load(std::memory_order_relaxed)) return true;
        if (p.total && r.progress) {
            ++p.completed;
            if (p.completed < p.nodes && p.completed % 16 == 0)
                r.progress(p.fraction(.1f + .8f * p.completed / p.nodes), r.progress_data);
        }
        return r.cancelled.load(std::memory_order_relaxed);
    }
};

struct AbortHook {
    ggml_backend_t cpu;

    AbortHook(ggml_backend_t cpu, GraphProgress &progress) : cpu(cpu) {
        if (cpu) ggml_backend_cpu_set_abort_callback(cpu, GraphProgress::abort, &progress);
    }
    ~AbortHook() {
        if (cpu) ggml_backend_cpu_set_abort_callback(cpu, nullptr, nullptr);
    }
};
}

void imaging_session::compute(const imaging_request &request, const imaging_image &image, imaging_result &result,
                              size_t tile, size_t total) {
    request.check_cancelled();
    plan->populate(*model, image);
    GraphProgress progress{request, tile, total, ggml_graph_n_nodes(plan->graph)};
    if (total) request.report(progress.fraction(.1f));
    {
        AbortHook hook(device_model ? cpu.get() : backend.get(), progress);
        auto status = scheduler ? ggml_backend_sched_graph_compute(scheduler.get(), plan->graph)
                                : ggml_backend_graph_compute(backend.get(), plan->graph);
        if (status == GGML_STATUS_ABORTED) throw Cancelled{};
        if (status != GGML_STATUS_SUCCESS) throw std::runtime_error("graph execution failed");
    }
    if (total)
        request.report(progress.fraction(.9f));
    else
        request.check_cancelled();
    plan->read(result);
}
