#include "internal.hpp"
#include <ggml-cpu.h>
#include <charconv>
#include <climits>
#include <cstdio>
#include <cstring>
#include <string_view>

namespace {
thread_local char error[512];
imaging_log_callback logger = nullptr;

void forward_log(ggml_log_level level, const char *message, void *data) {
    if (logger) logger(int(level), message, data);
}

imaging_status fail(imaging_status status, const char *detail) {
    std::snprintf(error, sizeof(error), "%s", detail);
    return status;
}

template <class T, class F> imaging_status create(T **out, F initialize, imaging_status failure = IMAGING_ERR_RUNTIME) {
    if (!out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing output pointer");
    *out = nullptr;
    try {
        auto handle = std::make_unique<T>();
        initialize(*handle);
        *out = handle.release();
        return IMAGING_OK;
    } catch (const std::bad_alloc &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "allocation failed");
    } catch (const Cancelled &) {
        return fail(IMAGING_ERR_CANCELLED, "inference cancelled");
    } catch (const std::invalid_argument &e) {
        return fail(IMAGING_ERR_INVALID_ARGUMENT, e.what());
    } catch (const std::exception &e) {
        return fail(failure, e.what());
    } catch (...) {
        return fail(failure, "unknown exception");
    }
}
}

void imaging_log_message(const char *text) {
    ggml_log_callback callback;
    void *data;
    ggml_log_get(&callback, &data);
    if (callback) callback(GGML_LOG_LEVEL_INFO, text, data);
}

void imaging_log_set(imaging_log_callback callback, void *data) {
    logger = callback;
    ggml_log_set(callback ? forward_log : nullptr, data);
}

namespace {
enum class Input { Image, Frames, Text, ImageOrFrames };

struct TaskInfo {
    const char *name;
    Task task;
    Input input;
};

constexpr TaskInfo tasks[] = {
    {"image.estimate", Task::Estimate, Input::Image},
    {"image.upscale", Task::Upscale, Input::Image},
    {"image.matte", Task::Matte, Input::Image},
    {"image.segment", Task::Segment, Input::Image},
    {"image.inpaint", Task::Inpaint, Input::Image},
    {"image.embed", Task::Embed, Input::Image},
    {"text.embed", Task::TextEmbed, Input::Text},
    {"image.denoise", Task::Denoise, Input::Image},
    {"image.deblur", Task::Deblur, Input::Image},
    {"image.lineart", Task::Lineart, Input::Image},
    {"image.detect", Task::Detect, Input::Image},
    {"video.detect_shots", Task::DetectShots, Input::Frames},
    {"video.interpolate", Task::Interpolate, Input::Frames},
    {"video.segment", Task::VideoSegment, Input::ImageOrFrames},
    {"video.estimate", Task::VideoEstimate, Input::Frames},
    {"video.flow", Task::Flow, Input::Frames},
    {"video.inpaint", Task::VideoInpaint, Input::Frames},
    {"video.embed", Task::VideoEmbed, Input::Frames},
    {"video.track_points", Task::TrackPoints, Input::Frames},
    {"video.classify", Task::VideoClassify, Input::Frames},
    {"image.landmark_face", Task::LandmarkFace, Input::Image},
    {"image.detect_face", Task::DetectFace, Input::Image},
    {"image.colorize", Task::Colorize, Input::Image},
    {"video.reconstruct", Task::Reconstruct, Input::Frames},
    {"image.caption", Task::Caption, Input::Image},
    {"video.caption", Task::VideoCaption, Input::Frames},
    {"image.pose", Task::Pose, Input::Image},
    {"video.denoise", Task::VideoDenoise, Input::Frames},
    {"video.matte", Task::VideoMatte, Input::Frames},
    {"image.quality", Task::Quality, Input::Image},
    {"image.dejpeg", Task::Dejpeg, Input::Image},
};

static_assert(std::size(tasks) == size_t(Task::Count), "missing task definition");
static_assert(
    [] {
        for (size_t i = 0; i < std::size(tasks); ++i) {
            if (tasks[i].task == Task::Count) return false;
            for (size_t j = 0; j < i; ++j)
                if (tasks[i].task == tasks[j].task || std::string_view(tasks[i].name) == tasks[j].name) return false;
        }
        return true;
    }(),
    "invalid or duplicate task definition");

const TaskInfo *find_task(const char *name) {
    if (name)
        for (auto &entry : tasks)
            if (!std::strcmp(name, entry.name)) return &entry;
    return nullptr;
}

bool valid_chunk(const imaging_frames &f, imaging_format format, int width, int height, int remaining) {
    size_t row = size_t(width) * (format == IMAGING_FRAMES_RGB8 ? 3 : 1);
    if (!f.data || f.format != format || f.width != width || f.height != height || f.count < 1 || f.count > remaining ||
        f.row_stride < row || f.frame_stride < row || (f.frame_stride - row) / f.row_stride < size_t(height - 1))
        return false;
    size_t bytes = (height - 1) * f.row_stride + row;
    return f.size >= bytes && (f.size - bytes) / f.frame_stride >= size_t(f.count - 1);
}
}

int imaging_model_supports(const imaging_model *m, const char *task) {
    auto info = find_task(task);
    return m && info && supports_task(m->family, info->task, m->sam_video, m->reconstruct);
}

uint32_t imaging_abi_version() {
    return 0x1000a;
}
const char *imaging_build_version() {
    return IMAGING_VERSION;
}
const char *imaging_last_error() {
    return error;
}

const char *imaging_status_string(imaging_status status) {
    switch (status) {
    case IMAGING_OK:
        return "ok";
    case IMAGING_ERR_INVALID_ARGUMENT:
        return "invalid argument";
    case IMAGING_ERR_LOAD_FAILED:
        return "load failed";
    case IMAGING_ERR_NOT_AVAILABLE:
        return "not available";
    case IMAGING_ERR_OUT_OF_MEMORY:
        return "out of memory";
    case IMAGING_ERR_RUNTIME:
        return "runtime error";
    case IMAGING_ERR_CANCELLED:
        return "cancelled";
    }
    return "unknown status";
}

ggml_tensor *Weights::tensor(const std::string &name, int x, int y, int z, int w, bool allow_f16) const {
    auto *t = ggml_get_tensor(weights.get(), name.c_str());
    if (!t || (t->type != GGML_TYPE_F32 && !(allow_f16 && t->type == GGML_TYPE_F16)) || t->ne[0] != x ||
        t->ne[1] != y || t->ne[2] != z || t->ne[3] != w)
        throw std::runtime_error("missing or incompatible tensor: " + name);
    return t;
}

imaging_status imaging_model_load(const char *path, imaging_model **out) {
    return create(
        out,
        [&](imaging_model &m) {
            if (!path || !*path) throw std::invalid_argument("missing model path");
            ggml_context *ctx = nullptr;
            gguf_context_ptr file(gguf_init_from_file(path, {false, &ctx}));
            if (!file) throw std::runtime_error("cannot read GGUF");
            m.weights.reset(ctx);
            auto id = gguf_find_key(file.get(), "general.architecture");
            if (id < 0 || gguf_get_kv_type(file.get(), id) != GGUF_TYPE_STRING)
                throw std::runtime_error("missing general.architecture");
            m.architecture = gguf_get_val_str(file.get(), id);
            const auto &arch = m.architecture;
            m.sam_video = arch == "sam2.1-hiera-tiny-video";
            if (arch == "sam-vit-base" || arch == "sam2.1-hiera-tiny" || m.sam_video) {
                m.family = Family::SAM;
                sam::build(m, 64, 64, 2, arch != "sam-vit-base");
                if (m.sam_video) sam::build(m, 64, 64, 2, true, 2);
            } else if (arch == "matanyone2") {
                m.family = Family::MatAnyone2;
                matanyone2::build(m, 96, 96, 1, 1, false);
            } else if (arch == "fastdvdnet") {
                m.family = Family::FastDVDnet;
                fastdvdnet::build(m, 8, 8, false);
            } else if (arch == "fgt-lafc") {
                m.family = Family::FGT;
                fgt::build(m, 24, 24, 0);
                fgt::build(m, 24, 24, 1);
            } else if (arch == "raft-small" || arch == "sea-raft-s" || arch == "sea-raft-m") {
                m.family = Family::RAFT;
                raft::build(m, 128, 128, arch);
            } else if (arch == "rife-4.26") {
                m.family = Family::RIFE;
                rife::build(m, 128, 128);
            } else if (arch == "video-depth-anything-small" || arch == "metric-video-depth-anything-small") {
                m.family = Family::VideoDepthAnything;
                video_depth_anything::validate(m);
            } else if (arch == "transnetv2") {
                m.family = Family::TransNetV2;
                transnetv2::build(m);
            } else if (arch == "big-lama") {
                m.family = Family::LaMa;
                lama::build(m, 64, 64);
            } else if (arch == "sam3" || arch == "sam3.1-video") {
                m.sam_video = arch == "sam3.1-video";
                if (m.sam_video) sam3::validate_video(m);
                m.family = Family::SAM3;
                sam3::load(m, file.get());
                sam3::ImageCache cache;
                sam3::build(m, 64, 64, 3, cache, false);
            } else if (arch == "dinov2-small") {
                m.family = Family::DINOv2;
                dinov2::build(m, 224, 224);
            } else if (arch == "cotracker3-offline") {
                m.family = Family::CoTracker3;
                cotracker3::validate(m);
            } else if (arch == "git-base-coco" || arch == "git-base-vatex") {
                m.family = arch == "git-base-coco" ? Family::GitCoco : Family::GitVatex;
                git_caption::load(m, file.get());
            } else if (arch == "videomae-base-kinetics") {
                m.family = Family::VideoMAE;
                videomae::load(m, file.get());
            } else if (arch == "videoprism-lvt-base") {
                m.family = Family::VideoPrism;
                videoprism::load(m, file.get());
            } else if (arch == "siglip2") {
                m.family = Family::SigLIP;
                siglip::load(m, file.get());
            } else if (arch == "moge-2-vitl-normal" || arch == "moge-3-vitl") {
                m.family = Family::MoGe;
                moge::build(m, 28, 28, 2, 2);
                if (arch == "moge-3-vitl") moge::validate_refiner(m);
            } else if (arch == "depth-anything-3-small" || arch == "depth-anything-3-base" ||
                       arch == "depth-anything-3-small-video") {
                m.reconstruct = arch == "depth-anything-3-small-video";
                if (m.reconstruct) {
                    m.matrix("cam_dec.fc_t.weight", 768, 3);
                    m.tensor("cam_dec.fc_t.bias", 3);
                    m.matrix("cam_dec.fc_qvec.weight", 768, 4);
                    m.tensor("cam_dec.fc_qvec.bias", 4);
                }
                m.family = Family::DepthAnything3;
                depth_anything3::build(m, 56, 56, 4, 4, arch == "depth-anything-3-base");
            } else if (arch == "dwpose-l-384" || arch == "rtmpose-m-256" || arch == "rtmw-l-384") {
                m.family = Family::DWPose;
                dwpose::build(m, 288, 384, arch);
            } else if (arch == "mediapipe-face-landmarker") {
                m.family = Family::FaceLandmarker;
                face_landmarker::validate(m);
            } else if (arch == "yunet") {
                m.family = Family::YuNet;
                yunet::build(m, 32, 32);
            } else if (arch == "rf-detr-nano") {
                m.family = Family::RFDetr;
                rf_detr::build(m, 384, 384);
            } else if (arch == "anyline") {
                m.family = Family::Anyline;
                anyline::build(m, 64, 64);
            } else if (arch == "topiq-nr") {
                m.family = Family::TOPIQ;
                topiq::build(m, 32, 32);
            } else if (arch == "swinir-jpeg10" || arch == "swinir-jpeg20" || arch == "swinir-jpeg30" ||
                       arch == "swinir-jpeg40") {
                m.family = Family::SwinIR;
                swinir::build(m, 1, 1);
            } else if (arch == "ddcolor-tiny") {
                m.family = Family::DDColor;
                ddcolor::build(m, 1, 1);
            } else if (arch == "nafnet-sidd-width32" || arch == "nafnet-gopro-width32" ||
                       arch == "nafnet-sidd-width64" || arch == "nafnet-gopro-width64") {
                m.family = arch.find("sidd") != std::string::npos ? Family::NAFNetSIDD : Family::NAFNetGoPro;
                m.channels = arch.find("width32") != std::string::npos ? 32 : 64;
                nafnet::build(m, 16, 16, m.family, m.channels, false);
            } else if (arch == "real-cugan-x2-conservative" || arch == "real-cugan-x4-conservative") {
                m.family = Family::RealCUGAN;
                m.sr.scale = arch == "real-cugan-x2-conservative" ? 2 : 4;
                real_cugan::build(m, 8, 8, m.sr.scale, -1);
            } else if (arch == "realesr-general-x4v3" || arch == "realesr-animevideov3" ||
                       arch == "realesrgan-x2plus" || arch == "realesrgan-x4plus" ||
                       arch == "realesrgan-x4plus-anime-6b") {
                m.family = Family::RealESRGAN;
                if (arch == "realesr-general-x4v3")
                    m.sr = {4, 34, 0};
                else if (arch == "realesr-animevideov3")
                    m.sr = {4, 18, 0};
                else if (arch == "realesrgan-x2plus")
                    m.sr = {2, 0, 23};
                else if (arch == "realesrgan-x4plus")
                    m.sr = {4, 0, 23};
                else
                    m.sr = {4, 0, 6};
                realesrgan::build(m, 8, 8, m.sr);
            } else if (arch == "birefnet-lite" || arch == "birefnet" || arch == "birefnet-matting") {
                m.family = Family::BiRefNet;
                birefnet::build(m, 32, 32, 512, arch);
            } else if (arch == "vitmatte-small-composition-1k") {
                m.family = Family::ViTMatte;
                for (int size : {512, 1024}) vitmatte::build(m, 32, 32, size);
            } else if (arch == "ben2-base") {
                m.family = Family::BEN2;
                ben2::build(m, 32, 32, 512);
            } else
                throw std::runtime_error("unsupported GGUF architecture");
        },
        IMAGING_ERR_LOAD_FAILED);
}
const char *imaging_model_architecture(const imaging_model *m) {
    return m ? m->architecture.c_str() : nullptr;
}
const char *imaging_model_class_label(const imaging_model *m, size_t class_id) {
    return m && class_id < m->class_labels.size() ? m->class_labels[class_id].c_str() : nullptr;
}
void imaging_model_free(imaging_model *m) {
    delete m;
}

imaging_options *imaging_options_create() {
    return new (std::nothrow) imaging_options;
}
void imaging_options_free(imaging_options *options) {
    delete options;
}

imaging_status imaging_options_set(imaging_options *opts, const char *key, const char *value) {
    if (!opts || !key || !value) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing option");
    if (!std::strcmp(key, "backend")) {
        static constexpr const char *names[][2] = {
            {"cpu", "CPU"}, {"cuda", "CUDA"}, {"rocm", "ROCm"}, {"vulkan", "Vulkan"}, {"metal", "MTL"}};
        for (auto &pair : names) {
            if (!std::strcmp(value, pair[0])) {
                opts->backend = pair[1];
                return IMAGING_OK;
            }
        }
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown backend");
    }
    if (!std::strcmp(key, "cpu_fallback")) {
        if (!std::strcmp(value, "true"))
            opts->fallback = true;
        else if (!std::strcmp(value, "false"))
            opts->fallback = false;
        else
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected true or false");
        return IMAGING_OK;
    }
    int n;
    auto end = value + std::strlen(value);
    auto result = std::from_chars(value, end, n);
    if (result.ec != std::errc() || result.ptr != end || n < 0)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid option value");
    if (!std::strcmp(key, "threads") && n > 0 && n <= GGML_MAX_N_THREADS)
        opts->threads = n;
    else if (!std::strcmp(key, "device"))
        opts->device = n;
    else
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "unknown option or invalid thread count");
    return IMAGING_OK;
}

imaging_status imaging_session_create(const imaging_model *m, const imaging_options *options, imaging_session **out) {
    return create(out, [&](imaging_session &s) {
        if (!m) throw std::invalid_argument("missing model");
        s.model = m;
        if (options) s.options = *options;
        configure_backend(s);
    });
}

imaging_status imaging_session_set_track_params(imaging_session *s, float score_threshold, int max_lost_frames) {
    if (!s || s->model->family != Family::RFDetr || !(score_threshold >= .1f && score_threshold <= .9f) ||
        max_lost_frames < 0)
        return fail(IMAGING_ERR_INVALID_ARGUMENT,
                    "expected RF-DETR, score threshold in [0.1, 0.9] and nonnegative lost frames");
    s->tracker.score_threshold = score_threshold;
    s->tracker.max_lost_frames = max_lost_frames;
    s->tracker.reset();
    return IMAGING_OK;
}

imaging_status imaging_session_reset_tracks(imaging_session *s) {
    if (s && s->model->sam_video) {
        if (s->sam_history) *s->sam_history = {};
        return IMAGING_OK;
    }
    if (!s || s->model->family != Family::RFDetr)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "tracking requires RF-DETR or SAM 2 video");
    s->tracker.reset();
    return IMAGING_OK;
}

imaging_status imaging_session_update_tracks(imaging_session *s, const imaging_detection *data, size_t count,
                                             const imaging_track **tracks, size_t *track_count) {
    if (!s || s->model->family != Family::RFDetr || !tracks || !track_count || (count && !data) || count > 300)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected RF-DETR detections and track outputs");
    for (size_t i = 0; i < count; ++i) {
        const auto &d = data[i];
        if (d.x0 < 0 || d.y0 < 0 || d.x1 <= d.x0 || d.y1 <= d.y0 || d.class_id < 0 || !(d.score >= 0 && d.score <= 1))
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid detection");
    }
    try {
        auto next = s->tracker;
        next.update(data, count);
        s->tracker = std::move(next);
        const auto &output = s->tracker.output;
        *tracks = output.empty() ? nullptr : output.data();
        *track_count = output.size();
        return IMAGING_OK;
    } catch (const std::bad_alloc &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "allocation failed");
    } catch (const std::exception &e) {
        return fail(IMAGING_ERR_RUNTIME, e.what());
    }
}

void imaging_session_free(imaging_session *s) {
    delete s;
}

size_t imaging_session_weight_memory(const imaging_session *s) {
    if (!s) return 0;
    size_t bytes = s->device_model ? ggml_backend_buffer_get_size(s->device_model->buffer.get())
                                   : ggml_used_mem(s->model->weights.get());
    return bytes + imaging_session_weight_memory(s->flow_session.get());
}
size_t imaging_session_workspace_memory(const imaging_session *s) {
    if (!s) return 0;
    size_t bytes = s->sam3_cache.buffer ? ggml_backend_buffer_get_size(s->sam3_cache.buffer.get()) : 0;
    if (s->sam_history) {
        bytes += sizeof(sam::History);
        for (auto &frame : s->sam_history->spatial) bytes += frame.capacity() * sizeof(float);
    }
    bytes += s->sam3_cache.pixels.capacity();
    if (s->scheduler) {
        bytes += ggml_backend_sched_get_buffer_size(s->scheduler.get(), s->backend.get());
        bytes += ggml_backend_sched_get_buffer_size(s->scheduler.get(), s->cpu.get());
    }
    if (s->allocator) bytes += ggml_gallocr_get_buffer_size(s->allocator.get(), 0);
    return bytes + imaging_session_workspace_memory(s->flow_session.get());
}
size_t imaging_session_memory(const imaging_session *s) {
    return imaging_session_weight_memory(s) + imaging_session_workspace_memory(s);
}
imaging_status imaging_trim_pools(imaging_session *s) {
    if (!s) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing session");
    if (s->flow_session) {
        auto status = imaging_trim_pools(s->flow_session.get());
        if (status != IMAGING_OK) return status;
    }
    if (!s->plan && !s->allocator && !s->scheduler && !s->sam3_cache.buffer && !s->sam_history) return IMAGING_OK;
    ggml_backend_ptr fresh(ggml_backend_dev_init(ggml_backend_get_device(s->backend.get()), nullptr));
    if (!fresh) return fail(IMAGING_ERR_NOT_AVAILABLE, "cannot reset backend pools");
    if (!s->device_model) ggml_backend_cpu_set_n_threads(fresh.get(), s->options.threads);
    s->scheduler.reset();
    s->plan.reset();
    s->allocator.reset();
    s->sam3_cache = {};
    s->sam_history.reset();
    s->cpu.reset();
    s->backend = std::move(fresh);
    s->nafnet_cuda_scratch = 0;
    return IMAGING_OK;
}

imaging_status imaging_device_memory(const imaging_session *s, size_t *available, size_t *total) {
    if (!s || !available || !total) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing session or memory output");
    ggml_backend_dev_memory(ggml_backend_get_device(s->backend.get()), available, total);
    return *total ? IMAGING_OK : fail(IMAGING_ERR_NOT_AVAILABLE, "device memory unavailable");
}

imaging_status imaging_request_create_for_frames(const char *task, const imaging_frames *chunks, size_t count,
                                                 imaging_request **out) {
    return create(out, [&](imaging_request &request) {
        auto info = find_task(task);
        if (!info || (info->input != Input::Frames && info->input != Input::ImageOrFrames) || !chunks || !count ||
            count > INT_MAX)
            throw std::invalid_argument("expected video task and RGB8 frames");
        request.task = info->task;
        bool native = request.task != Task::DetectShots;
        bool pair = request.task == Task::Flow || request.task == Task::Interpolate;
        int width = native ? chunks->width : 48, height = native ? chunks->height : 27;
        // Warp gathers use flattened pixel indices computed in F32.
        int minimum = request.task == Task::TrackPoints ? 2 : 1;
        if (width < minimum || height < minimum || width > 16384 || height > 16384 ||
            (request.task == Task::Interpolate && int64_t((width + 127) & ~127) * ((height + 127) & ~127) > (1 << 24)))
            throw std::invalid_argument("invalid frame dimensions");
        int total = 0;
        for (size_t i = 0; i < count; ++i) {
            if (!valid_chunk(chunks[i], IMAGING_FRAMES_RGB8, width, height, INT_MAX - total))
                throw std::invalid_argument("invalid RGB8 frames, strides or size");
            total += chunks[i].count;
        }
        if (pair && total != 2) throw std::invalid_argument(std::string(task) + " requires two frames");
        if (native) request.image = rgb_frame(*chunks, 0);
        request.chunks.assign(chunks, chunks + count);
    });
}

imaging_status imaging_request_create_for_text(const char *task, const char *text, size_t size, imaging_request **out) {
    return create(out, [&](imaging_request &request) {
        auto info = find_task(task);
        if (!info || info->input != Input::Text || !text || size > request.text.max_size())
            throw std::invalid_argument("expected text.embed and UTF-8 text");
        request.task = info->task;
        request.text.assign(text, size);
    });
}

imaging_status imaging_request_create_for_task(const char *task, const imaging_image *image, imaging_request **out) {
    return create(out, [&](imaging_request &request) {
        auto info = find_task(task);
        if (!info || (info->input != Input::Image && info->input != Input::ImageOrFrames))
            throw std::invalid_argument("unknown task");
        request.task = info->task;
        if (!image || !image->data || image->width < 1 || image->height < 1 || image->width > 16384 ||
            image->height > 16384)
            throw std::invalid_argument("invalid image dimensions");
        size_t channels = image->format == IMAGING_RGB8    ? 3
                          : image->format == IMAGING_RGBA8 ? 4
                          : image->format == IMAGING_GRAY8 ? 1
                                                           : 0;
        size_t row = channels * image->width;
        if (!channels || image->stride < row || image->size < row ||
            (image->size - row) / image->stride < size_t(image->height - 1))
            throw std::invalid_argument("invalid image format, stride or size");
        request.image = *image;
    });
}

imaging_status imaging_request_set_text(imaging_request *r, const char *text, size_t size) {
    if (!r || (r->task != Task::Segment && (r->task != Task::VideoSegment || r->chunks.empty())) || !text || !size ||
        size > 512)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected a segmentation prompt of 1 to 512 bytes");
    if (!sam3::valid_prompt(text, size))
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected a nonblank UTF-8 prompt without NUL");
    try {
        r->text.assign(text, size);
        return IMAGING_OK;
    } catch (const std::bad_alloc &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "allocation failed");
    }
}

imaging_status imaging_request_set_score_threshold(imaging_request *r, float threshold) {
    if (!r ||
        (r->task != Task::Detect && r->task != Task::Pose && r->task != Task::DetectFace &&
         r->task != Task::LandmarkFace && r->task != Task::Segment &&
         (r->task != Task::VideoSegment || r->chunks.empty())) ||
        !(threshold >= 0 && threshold <= 1))
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected score threshold in [0, 1]");
    r->threshold_set = true;
    r->score_threshold = threshold;
    return IMAGING_OK;
}

imaging_status imaging_request_set_int(imaging_request *request, const char *key, int value) {
    if (request && (request->task == Task::Flow || request->task == Task::VideoInpaint) && key &&
        !std::strcmp(key, "iterations")) {
        if (value != 4 && value != 12) return fail(IMAGING_ERR_INVALID_ARGUMENT, "iterations must be 4 or 12");
        request->iterations = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::VideoDenoise && key && !std::strcmp(key, "noise_sigma")) {
        if (value < 5 || value > 55) return fail(IMAGING_ERR_INVALID_ARGUMENT, "noise_sigma must be 5 to 55");
        request->noise_sigma = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::Pose && key && !std::strcmp(key, "pose_parts") && value >= 0 && value <= 7) {
        request->pose_parts = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::VideoSegment && !request->chunks.empty() && key) {
        if (!std::strcmp(key, "grounding_batch") && value >= 1 && value <= 16)
            request->grounding_batch = value;
        else if (!std::strcmp(key, "indexed_masks") && (value == 0 || value == 1))
            request->indexed_masks = value;
        else if (!std::strcmp(key, "memory_history") && value >= 1 && value <= 7)
            request->memory_history = value;
        else if (!std::strcmp(key, "pointer_history") && value >= 1 && value <= 16)
            request->pointer_history = value;
        else
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid SAM 3.1 video setting");
        return IMAGING_OK;
    }
    if (request && request->task == Task::Inpaint && key && !std::strcmp(key, "crop_padding")) {
        if (value < 0 || value > 16384)
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected crop_padding from 0 to 16384");
        request->crop_padding = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::Reconstruct && key) {
        if (!std::strcmp(key, "window") && value >= 2 && value <= 4)
            request->window = value;
        else if (!std::strcmp(key, "input_size") && value >= 14 && value <= 504 && value % 14 == 0)
            request->input_size = value;
        else
            return fail(IMAGING_ERR_INVALID_ARGUMENT,
                        "video.reconstruct requires window 2-4 or input_size 14-504 in multiples of 14");
        return IMAGING_OK;
    }
    if (request && request->task == Task::VideoEstimate && key && !std::strcmp(key, "input_size")) {
        if (value < 14 || value > 518 || value % 14)
            return fail(IMAGING_ERR_INVALID_ARGUMENT,
                        "video.estimate requires input_size 14 to 518 in multiples of 14");
        request->input_size = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::Lineart && key) {
        auto &params = request->lineart;
        if (!std::strcmp(key, "input_size") && value >= 64 && value <= 1280)
            request->input_size = value;
        else if (!std::strcmp(key, "lower_bound") && value >= 0 && value <= params.upper_bound)
            params.lower_bound = value;
        else if (!std::strcmp(key, "upper_bound") && value >= params.lower_bound && value <= 255)
            params.upper_bound = value;
        else if (!std::strcmp(key, "min_size") && value >= 0)
            params.min_size = value;
        else
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid image.lineart setting");
        return IMAGING_OK;
    }
    if (request && request->task == Task::Estimate && key && !std::strcmp(key, "refine_steps")) {
        if (value < 0 || request->input_size)
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "refine_steps requires MoGe-3 and a nonnegative integer");
        request->refine_steps = value;
        return IMAGING_OK;
    }
    if (request && request->task == Task::Matte && key && !std::strcmp(key, "refine_foreground")) {
        if (value != 0 && value != 1) return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected 0 or 1");
        request->refine_foreground = value != 0;
        return IMAGING_OK;
    }
    if (!request || (request->task != Task::Estimate && request->task != Task::Matte) || !key || value < 1)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid request parameter");
    if (request->task == Task::Matte) {
        if (!std::strcmp(key, "trimap_radius")) {
            if (value > 16384) return fail(IMAGING_ERR_INVALID_ARGUMENT, "trimap_radius exceeds 16384");
            request->trimap_radius = value;
            return IMAGING_OK;
        }
        if (std::strcmp(key, "input_size") || (value != 512 && value != 1024))
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "image.matte requires input_size 512 or 1024");
        request->input_size = value;
    } else if (!std::strcmp(key, "tokens") && value <= 3600 && !request->input_size)
        request->tokens = value;
    else if (!std::strcmp(key, "input_size") && value <= 896 && value % 14 == 0 && !request->tokens &&
             request->refine_steps < 0)
        request->input_size = value;
    else
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid or conflicting request parameter");
    return IMAGING_OK;
}

imaging_status imaging_request_set_progress_callback(imaging_request *r, imaging_progress_callback callback,
                                                     void *data) {
    if (!r) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing request");
    r->progress = callback;
    r->progress_data = data;
    return IMAGING_OK;
}

void imaging_request_cancel(imaging_request *r) {
    if (r) r->cancelled.store(true, std::memory_order_relaxed);
}

void imaging_request_reset_cancel(imaging_request *r) {
    if (r) r->cancelled.store(false, std::memory_order_relaxed);
}

imaging_status imaging_request_add_point(imaging_request *r, int x, int y, int foreground) {
    bool tracking = r && r->task == Task::TrackPoints && foreground == 1;
    bool sam = r && r->chunks.empty() && (r->task == Task::Segment || r->task == Task::VideoSegment);
    if ((!tracking && !sam) || x < 0 || x >= r->image.width || y < 0 || y >= r->image.height ||
        (foreground != 0 && foreground != 1) || r->points.size() >= 256)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid point or too many points");
    try {
        r->points.push_back({x, y, foreground});
        return IMAGING_OK;
    } catch (const std::bad_alloc &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "point allocation failed");
    }
}

imaging_status imaging_request_add_pose_box(imaging_request *r, int x0, int y0, int x1, int y1) {
    if (!r || r->task != Task::Pose || x0 < 0 || y0 < 0 || x1 <= x0 || y1 <= y0 || x1 > r->image.width ||
        y1 > r->image.height || r->pose_boxes.size() >= 300)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid pose box or too many boxes");
    try {
        r->pose_boxes.push_back({x0, y0, x1, y1});
        return IMAGING_OK;
    } catch (const std::bad_alloc &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "pose box allocation failed");
    }
}

imaging_status imaging_request_set_box(imaging_request *r, int x0, int y0, int x1, int y1) {
    if (!r || !r->chunks.empty() || (r->task != Task::Segment && r->task != Task::VideoSegment) || x0 < 0 || y0 < 0 ||
        x1 <= x0 || y1 <= y0 || x1 > r->image.width || y1 > r->image.height)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid SAM box");
    r->box = {x0, y0, x1, y1};
    return IMAGING_OK;
}

imaging_status imaging_session_set_flow_model(imaging_session *s, const imaging_model *model) {
    if (!s || !imaging_model_supports(s->model, "video.inpaint") || !model || model->family != Family::RAFT)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected video inpainting session and a flow model");
    imaging_session *flow = nullptr;
    auto status = imaging_session_create(model, &s->options, &flow);
    if (status == IMAGING_OK) s->flow_session.reset(flow);
    return status;
}

imaging_status imaging_request_set_masks(imaging_request *r, const imaging_frames *chunks, size_t count) {
    if (!r || r->task != Task::VideoInpaint || !chunks || !count || count > INT_MAX)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected video.inpaint and mask frames");
    int left = 0;
    for (auto &f : r->chunks) left += f.count;
    for (size_t i = 0; i < count; ++i) {
        if (!valid_chunk(chunks[i], IMAGING_FRAMES_GRAY8, r->image.width, r->image.height, left))
            return fail(IMAGING_ERR_INVALID_ARGUMENT, "invalid mask frames, strides or size");
        left -= chunks[i].count;
    }
    if (left) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing mask frames");
    try {
        r->masks.assign(chunks, chunks + count);
        return IMAGING_OK;
    } catch (const std::exception &) {
        return fail(IMAGING_ERR_OUT_OF_MEMORY, "mask allocation failed");
    }
}

imaging_status imaging_result_get_frames(const imaging_result *r, const char *name, imaging_frames *out) {
    if (!r || !name || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result, name or frames");
    if (!r->frame_count || std::strcmp(name, "frames")) return fail(IMAGING_ERR_NOT_AVAILABLE, "no RGB8 frames");
    size_t row = 3 * r->width;
    *out = {r->image.data(), r->image.size(),    row, row * r->height, r->width, r->height,
            r->frame_count,  IMAGING_FRAMES_RGB8};
    return IMAGING_OK;
}

imaging_status imaging_request_set_mask(imaging_request *r, const imaging_image *mask) {
    if (!r || (r->task != Task::Inpaint && r->task != Task::Matte && r->task != Task::VideoMatte) || !mask ||
        !mask->data || mask->format != IMAGING_GRAY8 || mask->width != r->image.width ||
        mask->height != r->image.height || mask->stride < size_t(mask->width) || mask->size < size_t(mask->width) ||
        (mask->size - mask->width) / mask->stride < size_t(mask->height - 1))
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "expected a GRAY8 mask matching the image");
    r->mask = *mask;
    return IMAGING_OK;
}

void imaging_request_free(imaging_request *request) {
    delete request;
}

imaging_status imaging_session_run(imaging_session *s, const imaging_request *request, imaging_result **out) {
    return create(out, [&](imaging_result &r) {
        if (!s || !request) throw std::invalid_argument("missing session or request");
        r.width = request->image.width;
        r.height = request->image.height;
        r.family = s->model->family;
        if (r.family == Family::MoGe) r.depth_kind = IMAGING_DEPTH_METRIC_Z;
        request->report(0.f);
        s->execute(*request, r);
        if (request->task == Task::VideoSegment && r.family == Family::SAM)
            sam::finish_frame(*s->plan, *request);
        else
            request->report(1.f);
    });
}

constexpr const char *names[] = {"depth", "normal", "points", "mask", "intrinsics"};
constexpr const char *da3_names[] = {"depth", "confidence", "points", "intrinsics"};
size_t imaging_result_count(const imaging_result *r) {
    if (!r) return 0;
    if (r->family == Family::FaceLandmarker) return r->landmarks.empty() ? 0 : 2;
    if (r->family == Family::RAFT || r->family == Family::DWPose) return 2;
    if (!r->frame_names.empty()) return r->frame_names.size();
    if (r->family == Family::SAM3) return 1 + r->mask_names.size();
    if (task_for(r->family) == Task::Matte) return 2;
    if (r->family == Family::DepthAnything3) return std::size(da3_names);
    return r->family == Family::MoGe ? std::size(names) : 1;
}
const char *imaging_result_name(const imaging_result *r, size_t index) {
    if (index >= imaging_result_count(r)) return nullptr;
    if (!r->frame_names.empty()) return r->frame_names[index].c_str();
    if (r->family == Family::CoTracker3) return "point_tracks";
    if (r->family == Family::RAFT) return index ? "flow_y" : "flow_x";
    if (r->frame_count) return "frames";
    if (r->video_tracks) return "tracks";
    if (r->family == Family::DepthAnything3) return da3_names[index];
    if (r->family == Family::SAM3) return index ? r->mask_names[index - 1].c_str() : "detections";
    if (r->family == Family::GitCoco || r->family == Family::GitVatex) return "caption";
    if (r->family == Family::VideoMAE) return "class_probabilities";
    if (r->family == Family::TransNetV2) return "probabilities";
    if (r->family == Family::DWPose) return index ? "image" : "poses";
    if (r->family == Family::FaceLandmarker) return index ? "blendshapes" : "landmarks";
    if (r->family == Family::YuNet) return "faces";
    if (r->family == Family::RFDetr) return "detections";
    if (r->family == Family::SAM) return "mask";
    if (r->family == Family::TOPIQ) return "score";
    if (!r->embedding.empty()) return "embedding";
    if (task_for(r->family) == Task::Matte) return index ? "mask" : "image";
    return r->family == Family::MoGe ? names[index] : "image";
}

imaging_status imaging_result_depth_kind(const imaging_result *r, imaging_depth_kind *out) {
    if (!r || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result or depth kind");
    if (r->depth.empty()) return fail(IMAGING_ERR_NOT_AVAILABLE, "no depth output");
    *out = r->depth_kind;
    return IMAGING_OK;
}

static size_t frame_map_index(const imaging_result *r, const char *name) {
    size_t index = 0;
    if (!std::strncmp(name, r->family == Family::MatAnyone2 ? "alpha_" : "depth_", 6) &&
        std::from_chars(name + 6, name + std::strlen(name), index).ec == std::errc{} && index < r->frame_names.size() &&
        r->frame_names[index] == name)
        return index;
    return r->frame_names.size();
}

static std::optional<imaging_result::Output> reconstruction_output(const imaging_result &r, const char *name) {
    auto suffix = std::strchr(name, '_');
    size_t frame;
    if (!suffix || std::from_chars(suffix + 1, name + std::strlen(name), frame).ec != std::errc{} ||
        frame >= r.cameras.size())
        return std::nullopt;
    auto outputs = r.reconstruction_outputs(frame);
    for (size_t i = 0; i < outputs.size(); ++i)
        if (r.frame_names[frame * outputs.size() + i] == name) return outputs[i];
    return std::nullopt;
}

imaging_status imaging_result_info(const imaging_result *r, const char *name, imaging_output_info *out) {
    if (!r || !name || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result, name or info");
    if (r->family == Family::VideoDepthAnything || r->family == Family::MatAnyone2) {
        if (frame_map_index(r, name) == r->frame_names.size())
            return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown frame map");
        *out = {IMAGING_F32_MAP, r->width, r->height, 1};
        return IMAGING_OK;
    }
    if (!r->cameras.empty()) {
        auto output = reconstruction_output(*r, name);
        if (!output) return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown reconstruction output");
        *out = output->info;
        return IMAGING_OK;
    }
    for (size_t i = 0; i < imaging_result_count(r); ++i) {
        if (std::strcmp(imaging_result_name(r, i), name)) continue;
        if (r->family == Family::GitCoco || r->family == Family::GitVatex)
            *out = {IMAGING_UTF8, int(r->caption.size()), 1, 1};
        else if (r->frame_count)
            *out = {IMAGING_FRAMES_RGB8, r->width, r->height, 3};
        else if (task_for(r->family) == Task::Matte)
            *out = {i ? IMAGING_GRAY8 : IMAGING_RGBA8, r->width, r->height, i ? 1 : 4};
        else if (r->family == Family::TransNetV2 || r->family == Family::VideoMAE)
            *out = {IMAGING_F32_VECTOR, int(r->probabilities.size()), 1, 1};
        else if (r->family == Family::TOPIQ)
            *out = {IMAGING_F32_VECTOR, 1, 1, 1};
        else if (r->family == Family::FaceLandmarker)
            *out = i ? imaging_output_info{IMAGING_F32_VECTOR, 52, 1, 1}
                     : imaging_output_info{IMAGING_F32_MATRIX, 3, 478, 1};
        else if (!r->embedding.empty())
            *out = {IMAGING_F32_VECTOR, int(r->embedding.size()), 1, 1};
        else if (r->video_tracks)
            *out = {IMAGING_TRACKS, int(r->tracks.size()), 1, 1};
        else if ((r->family == Family::SAM3 && i) || r->family == Family::Anyline || !std::strcmp(name, "mask"))
            *out = {IMAGING_GRAY8, r->width, r->height, 1};
        else if (r->family == Family::DWPose && !i)
            *out = {IMAGING_F32_MAP, 133, int(r->poses.size() / 399), 3};
        else if (r->family == Family::YuNet)
            *out = {IMAGING_FACES, int(r->faces.size()), 1, 1};
        else if (r->family == Family::RFDetr || r->family == Family::SAM3)
            *out = {IMAGING_DETECTIONS, int(r->detections.size()), 1, 1};
        else if (!std::strcmp(name, "image"))
            *out = {IMAGING_RGB8, r->width, r->height, 3};
        else if (!std::strcmp(name, "intrinsics"))
            *out = {IMAGING_F32_MATRIX, 3, 3, 1};
        else {
            int channels =
                !std::strcmp(name, "normal") || !std::strcmp(name, "points") || !std::strcmp(name, "point_tracks") ? 3
                                                                                                                   : 1;
            *out = {IMAGING_F32_MAP, r->width, r->height, channels};
        }
        return IMAGING_OK;
    }
    return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown output");
}

imaging_status imaging_result_get_map(const imaging_result *r, const char *name, imaging_map *out) {
    if (!r || !name || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result, name or map");
    if (!r->cameras.empty()) {
        auto output = reconstruction_output(*r, name);
        if (!output || output->info.format != IMAGING_F32_MAP) return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown map");
        *out = {output->data, output->info.width, output->info.height, output->info.channels};
    } else if (r->family == Family::VideoDepthAnything || r->family == Family::MatAnyone2) {
        auto i = frame_map_index(r, name);
        if (i == r->frame_names.size()) return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown frame map");
        *out = {(r->family == Family::MatAnyone2 ? r->alpha : r->depth).data() + i * r->width * r->height, r->width,
                r->height, 1};
    } else if (r->family == Family::RAFT && (!std::strcmp(name, "flow_x") || !std::strcmp(name, "flow_y"))) {
        size_t offset = !std::strcmp(name, "flow_y") ? size_t(r->width) * r->height : 0;
        *out = {r->flow.data() + offset, r->width, r->height, 1};
    } else if (!r->depth.empty() && !std::strcmp(name, "depth"))
        *out = {r->depth.data(), r->width, r->height, 1};
    else if (!r->confidence.empty() && !std::strcmp(name, "confidence"))
        *out = {r->confidence.data(), r->width, r->height, 1};
    else if (!r->normal.empty() && !std::strcmp(name, "normal"))
        *out = {r->normal.data(), r->width, r->height, 3};
    else if (!r->poses.empty() && !std::strcmp(name, "poses"))
        *out = {r->poses.data(), 133, int(r->poses.size() / 399), 3};
    else if (!r->point_tracks.empty() && !std::strcmp(name, "point_tracks"))
        *out = {r->point_tracks.data(), r->width, r->height, 3};
    else if (!r->points.empty() && !std::strcmp(name, "points"))
        *out = {r->points.data(), r->width, r->height, 3};
    else
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown map");
    return IMAGING_OK;
}
imaging_status imaging_result_get_logit_params(const imaging_result *r, float *logit_scale, float *logit_bias) {
    if (!r || !logit_scale || !logit_bias)
        return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result or logit parameters");
    if (!r->logit_params) return fail(IMAGING_ERR_NOT_AVAILABLE, "no logit parameters");
    *logit_scale = r->logit_params->scale;
    *logit_bias = r->logit_params->bias;
    return IMAGING_OK;
}

imaging_status imaging_result_get_tracks(const imaging_result *r, const char *name, const imaging_mask_track **data,
                                         size_t *count) {
    if (!r || !name || !data || !count) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing tracks output");
    if (!r->video_tracks || std::strcmp(name, "tracks")) return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown tracks");
    *data = r->tracks.empty() ? nullptr : r->tracks.data();
    *count = r->tracks.size();
    return IMAGING_OK;
}

imaging_status imaging_result_get_faces(const imaging_result *r, const char *name, const imaging_face **data,
                                        size_t *count) {
    if (!r || !name || !data || !count) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing faces output");
    if (r->family != Family::YuNet || std::strcmp(name, "faces"))
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown faces");
    *data = r->faces.empty() ? nullptr : r->faces.data();
    *count = r->faces.size();
    return IMAGING_OK;
}

imaging_status imaging_result_get_detections(const imaging_result *r, const char *name, const imaging_detection **data,
                                             size_t *count) {
    if (!r || !name || !data || !count) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing detections output");
    if (r->video_tracks || (r->family != Family::RFDetr && r->family != Family::SAM3) ||
        std::strcmp(name, "detections"))
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown detections");
    *data = r->detections.empty() ? nullptr : r->detections.data();
    *count = r->detections.size();
    return IMAGING_OK;
}

imaging_status imaging_result_get_text(const imaging_result *r, const char *name, const char **data, size_t *size) {
    if (!r || !name || !data || !size) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing text argument");
    if ((r->family != Family::GitCoco && r->family != Family::GitVatex) || std::strcmp(name, "caption"))
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown text output");
    *data = r->caption.c_str();
    *size = r->caption.size();
    return IMAGING_OK;
}

imaging_status imaging_result_get_vector(const imaging_result *r, const char *name, const float **data, size_t *count) {
    if (!r || !name || !data || !count) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing vector output");
    if ((r->family == Family::TransNetV2 || r->family == Family::VideoMAE) &&
        !std::strcmp(name, imaging_result_name(r, 0))) {
        *data = r->probabilities.data();
        *count = r->probabilities.size();
        return IMAGING_OK;
    }
    if (r->family == Family::TOPIQ && !std::strcmp(name, "score")) {
        *data = &r->score;
        *count = 1;
        return IMAGING_OK;
    }
    if (!r->blendshapes.empty() && !std::strcmp(name, "blendshapes")) {
        *data = r->blendshapes.data();
        *count = r->blendshapes.size();
        return IMAGING_OK;
    }
    if (r->embedding.empty() || std::strcmp(name, "embedding"))
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown vector");
    *data = r->embedding.data();
    *count = r->embedding.size();
    return IMAGING_OK;
}
imaging_status imaging_result_get_image(const imaging_result *r, const char *name, imaging_image *out) {
    if (!r || !name || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result, name or image");
    if (r->family == Family::SAM3) {
        for (size_t i = 0; i < r->mask_names.size(); ++i) {
            if (r->mask_names[i] != name) continue;
            size_t n = size_t(r->width) * r->height;
            *out = {r->mask.data() + n * i, n, size_t(r->width), r->width, r->height, IMAGING_GRAY8};
            return IMAGING_OK;
        }
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown instance mask");
    }
    if (!r->mask.empty() && !std::strcmp(name, "mask")) {
        *out = {r->mask.data(), r->mask.size(), size_t(r->width), r->width, r->height, IMAGING_GRAY8};
        return IMAGING_OK;
    }
    if (r->frame_count || r->image.empty() || std::strcmp(name, "image"))
        return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown image");
    imaging_output_info info{};
    imaging_result_info(r, name, &info);
    *out = {r->image.data(), r->image.size(), size_t(info.width) * info.channels, info.width, info.height, info.format};
    return IMAGING_OK;
}
imaging_status imaging_result_get_matrix(const imaging_result *r, const char *name, imaging_matrix *out) {
    if (!r || !name || !out) return fail(IMAGING_ERR_INVALID_ARGUMENT, "missing result, name or matrix");
    if (!r->cameras.empty()) {
        auto output = reconstruction_output(*r, name);
        if (!output || output->info.format != IMAGING_F32_MATRIX)
            return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown matrix");
        *out = {output->data, output->info.height, output->info.width};
        return IMAGING_OK;
    }
    if (!r->landmarks.empty() && !std::strcmp(name, "landmarks")) {
        *out = {r->landmarks.data(), 478, 3};
        return IMAGING_OK;
    }
    if (r->points.empty() || std::strcmp(name, "intrinsics")) return fail(IMAGING_ERR_NOT_AVAILABLE, "unknown matrix");
    *out = {r->intrinsics.data(), 3, 3};
    return IMAGING_OK;
}
void imaging_result_free(imaging_result *r) {
    delete r;
}
