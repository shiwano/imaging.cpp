#pragma once
#include "imaging.h"
#include "models/rf_detr/bytetrack.hpp"
#include <ggml-cpp.h>
#include <array>
#include <atomic>
#include <map>
#include <mutex>
#include <optional>
#include <vector>
#include <stdexcept>
#include <string>

enum class Family {
    MoGe,
    DepthAnything3,
    RealESRGAN,
    RealCUGAN,
    TOPIQ,
    SwinIR,
    DDColor,
    NAFNetSIDD,
    NAFNetGoPro,
    BEN2,
    ViTMatte,
    BiRefNet,
    SAM,
    SAM3,
    LaMa,
    DINOv2,
    CoTracker3,
    GitCoco,
    GitVatex,
    VideoMAE,
    VideoPrism,
    SigLIP,
    Anyline,
    DWPose,
    FaceLandmarker,
    YuNet,
    RFDetr,
    TransNetV2,
    RIFE,
    RAFT,
    MatAnyone2,
    FastDVDnet,
    FGT,
    VideoDepthAnything
};
enum class Task {
    Estimate,
    Upscale,
    Matte,
    Segment,
    Inpaint,
    Embed,
    TextEmbed,
    Denoise,
    Deblur,
    Lineart,
    Detect,
    DetectShots,
    Interpolate,
    VideoSegment,
    VideoEstimate,
    Flow,
    VideoInpaint,
    VideoEmbed,
    TrackPoints,
    VideoClassify,
    LandmarkFace,
    DetectFace,
    Colorize,
    Reconstruct,
    Caption,
    VideoCaption,
    Pose,
    VideoDenoise,
    VideoMatte,
    Quality,
    Dejpeg,
    Count
};

inline Task task_for(Family family) {
    if (family == Family::GitCoco) return Task::Caption;
    if (family == Family::GitVatex) return Task::VideoCaption;
    if (family == Family::VideoMAE) return Task::VideoClassify;
    if (family == Family::CoTracker3) return Task::TrackPoints;
    if (family == Family::VideoPrism) return Task::VideoEmbed;
    if (family == Family::VideoDepthAnything) return Task::VideoEstimate;
    if (family == Family::MatAnyone2) return Task::VideoMatte;
    if (family == Family::FastDVDnet) return Task::VideoDenoise;
    if (family == Family::FGT) return Task::VideoInpaint;
    if (family == Family::RAFT) return Task::Flow;
    if (family == Family::RIFE) return Task::Interpolate;
    if (family == Family::TransNetV2) return Task::DetectShots;
    if (family == Family::DWPose) return Task::Pose;
    if (family == Family::FaceLandmarker) return Task::LandmarkFace;
    if (family == Family::YuNet) return Task::DetectFace;
    if (family == Family::RFDetr) return Task::Detect;
    if (family == Family::Anyline) return Task::Lineart;
    if (family == Family::TOPIQ) return Task::Quality;
    if (family == Family::SwinIR) return Task::Dejpeg;
    if (family == Family::DDColor) return Task::Colorize;
    if (family == Family::NAFNetSIDD) return Task::Denoise;
    if (family == Family::NAFNetGoPro) return Task::Deblur;
    if (family == Family::RealESRGAN || family == Family::RealCUGAN) return Task::Upscale;
    if (family == Family::ViTMatte || family == Family::BEN2 || family == Family::BiRefNet) return Task::Matte;
    if (family == Family::SAM || family == Family::SAM3) return Task::Segment;
    if (family == Family::LaMa) return Task::Inpaint;
    if (family == Family::DINOv2 || family == Family::SigLIP) return Task::Embed;
    return Task::Estimate;
}

inline bool supports_task(Family family, Task task, bool sam_video, bool reconstruct) {
    if (task == Task::Reconstruct) return reconstruct;
    if (task == Task::VideoInpaint) return family == Family::LaMa || family == Family::FGT;
    if (task == Task::VideoSegment) return sam_video;
    if (task == Task::TextEmbed) return family == Family::SigLIP || family == Family::VideoPrism;
    return task == task_for(family);
}

namespace videoprism {
struct Tokenizer;
}

namespace siglip {
struct Config;
}

struct Weights {
    ggml_context_ptr weights;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor *tensor(const std::string &name, int x, int y = 1, int z = 1, int w = 1, bool allow_f16 = false) const;
    ggml_tensor *matrix(const std::string &name, int x, int y, int z = 1, int w = 1) const {
        return tensor(name, x, y, z, w, true);
    }
};

namespace realesrgan {
struct Config {
    int scale, layers, blocks;
};
}

namespace sam3 {
struct Tokenizer;
}

struct imaging_model : Weights {
    Family family;
    std::string architecture;
    std::vector<std::string> class_labels, vocabulary;
    bool sam_video = false, reconstruct = false;
    std::shared_ptr<sam3::Tokenizer> tokenizer;
    std::shared_ptr<videoprism::Tokenizer> videoprism;
    std::shared_ptr<siglip::Config> siglip;
    realesrgan::Config sr{};
    int channels = 0;
    mutable std::mutex mutex;
    mutable std::map<ggml_backend_dev_t, std::weak_ptr<Weights>> devices;
};

struct imaging_options {
    const char *backend = "CPU";
    int device = 0;
    int threads = 4;
    bool fallback = false;
};

struct Cancelled {};

inline imaging_image rgb_frame(const imaging_frames &chunk, int index) {
    size_t offset = index * chunk.frame_stride;
    return {chunk.data + offset, chunk.size - offset, chunk.row_stride, chunk.width, chunk.height, IMAGING_RGB8};
}

struct imaging_request {
    std::atomic<bool> cancelled{false};
    imaging_progress_callback progress = nullptr;
    void *progress_data = nullptr;

    void check_cancelled() const {
        if (cancelled.load(std::memory_order_relaxed)) throw Cancelled{};
    }

    void report(float fraction) const {
        check_cancelled();
        if (progress) progress(fraction, progress_data);
        if (fraction < 1.f) check_cancelled();
    }

    struct Point {
        int x, y, label;
    };
    std::vector<Point> points;
    std::vector<std::array<int, 4>> pose_boxes;
    int pose_parts = 7;
    std::array<int, 4> box{};
    std::string text;
    std::vector<imaging_frames> chunks, masks;
    imaging_image mask{};
    imaging_image image{};
    Task task = Task::Estimate;
    bool threshold_set = false;
    float score_threshold = 0.5f;
    bool indexed_masks = false;
    int grounding_batch = 1, memory_history = 7, pointer_history = 16;
    int noise_sigma = 30;
    int window = 4;
    int iterations = 0;
    int tokens = 0;
    int refine_steps = -1;
    int input_size = 0;
    struct LineartParams {
        int lower_bound = 0, upper_bound = 255, min_size = 12;
    } lineart;
    int crop_padding = 0;
    int trimap_radius = 0;
    bool refine_foreground = false;
};

struct LogitParams {
    float scale, bias;
};

struct imaging_result {
    std::string caption;
    bool refine_foreground = false;
    int width, height;
    std::optional<LogitParams> logit_params;
    int frame_count = 0;
    bool video_tracks = false;
    std::vector<imaging_mask_track> tracks;
    std::vector<std::vector<uint8_t>> track_masks;
    std::vector<std::string> mask_names, frame_names;
    std::vector<imaging_detection> detections;
    std::vector<float> poses, landmarks, blendshapes;
    std::vector<imaging_face> faces;
    float score = 0;
    void read_embedding(ggml_tensor *output);
    std::vector<float> flow, alpha, depth, confidence, normal, points, point_tracks, embedding, probabilities;
    std::vector<uint8_t> mask, image;
    std::array<float, 9> intrinsics{};
    struct Camera {
        std::array<float, 9> k;
        std::array<float, 12> extrinsics;
    };
    std::vector<Camera> cameras;
    struct Output {
        const char *prefix;
        imaging_output_info info;
        const float *data;
    };
    static constexpr size_t outputs_per_view = 4;
    std::array<Output, outputs_per_view> reconstruction_outputs(size_t frame) const {
        size_t offset = frame * width * height;
        return {{{"depth_", {IMAGING_F32_MAP, width, height, 1}, depth.data() + offset},
                 {"points_", {IMAGING_F32_MAP, width, height, 3}, points.data() + 3 * offset},
                 {"intrinsics_", {IMAGING_F32_MATRIX, 3, 3, 1}, cameras[frame].k.data()},
                 {"extrinsics_", {IMAGING_F32_MATRIX, 4, 3, 1}, cameras[frame].extrinsics.data()}}};
    }
    Family family = Family::MoGe;
    imaging_depth_kind depth_kind = IMAGING_DEPTH_RELATIVE_Z;
};

struct Graph {
    static constexpr size_t nodes = 8192;
    const Weights &model;
    ggml_context_ptr context{
        ggml_init({nodes * ggml_tensor_overhead() + ggml_graph_overhead_custom(nodes, false), nullptr, true})};
    ggml_context *c = context.get();
    ggml_cgraph *graph = ggml_new_graph_custom(c, nodes, false);
    const int width, height, w, h;
    int reconstruction_views = 0;
    Graph(const Weights &m, int width, int height, int cols, int rows)
        : model(m), width(width), height(height), w(cols), h(rows) {}
    virtual ~Graph() = default;
    virtual void configure(const Weights &, const imaging_request &) {}
    virtual void populate(const Weights &host, const imaging_image &image) = 0;
    virtual void read(imaging_result &result) const = 0;
};

namespace sam3 {
struct ImageCache {
    ggml_context_ptr context;
    ggml_backend_buffer_ptr buffer;
    ggml_tensor *embedding = nullptr;
    std::vector<uint8_t> pixels;
    int width = 0, height = 0;
};
}

namespace sam {
void finish_frame(Graph &, const imaging_request &);
struct History {
    int width = 0, height = 0;
    uint64_t frames = 0;
    std::array<std::vector<float>, 7> spatial;
    std::array<std::array<float, 256>, 16> pointers;
};
}

struct imaging_session {
    const imaging_model *model;
    imaging_options options;
    std::unique_ptr<imaging_session> flow_session;
    ggml_backend_ptr backend, cpu;
    std::shared_ptr<Weights> device_model;
    sam3::ImageCache sam3_cache;
    bytetrack::Tracker tracker;
    std::unique_ptr<sam::History> sam_history;
    size_t nafnet_cuda_scratch = 0;
    ggml_gallocr_ptr allocator;
    ggml_backend_sched_ptr scheduler;
    std::unique_ptr<Graph> plan;
    void prepare(int width, int height, int cols, int rows,
                 decltype(&ggml_backend_supports_op) supports = ggml_backend_supports_op);
    void install(std::unique_ptr<Graph> next, decltype(&ggml_backend_supports_op) supports = ggml_backend_supports_op);
    void compute(const imaging_request &request, const imaging_image &image, imaging_result &result, size_t tile = 0,
                 size_t total = 1);
    void execute(const imaging_request &request, imaging_result &result);
};

namespace cotracker3 {
void validate(const Weights &);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace sam3 {
void validate_video(const Weights &);
void run_video(imaging_session &, const imaging_request &, imaging_result &);
bool valid_prompt(const char *, size_t);
void load(imaging_model &, const gguf_context *);
std::vector<int32_t> tokenize(const Tokenizer &, const std::string &);
std::unique_ptr<Graph> build(const Weights &, int width, int height, int tokens, ImageCache &, bool reuse);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace sam {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int prompts, bool hiera, int stage = 0,
                             History *history = nullptr);
}
namespace dinov2 {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace video_inpaint {
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace matanyone2 {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int memory, int update, bool cuda);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace fastdvdnet {
std::unique_ptr<Graph> build(const Weights &, int width, int height, bool cuda);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace fgt {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int frames);
}
namespace raft {
std::unique_ptr<Graph> build(const Weights &, int width, int height, const std::string &arch, int iterations = 0);
}
namespace rife {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace video_depth_anything {
void validate(const Weights &);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace transnetv2 {
void run(imaging_session &, const imaging_request &, imaging_result &);
std::unique_ptr<Graph> build(const Weights &);
}
namespace lama {
void run(imaging_session &, const imaging_request &, imaging_result &);
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace git_caption {
void load(imaging_model &, const gguf_context *);
void run(imaging_session &, const imaging_request &, imaging_result &);
}
namespace videomae {
void load(imaging_model &, const gguf_context *);
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace videoprism {
void load(imaging_model &, const gguf_context *);
std::unique_ptr<Graph> build(const Weights &, const Tokenizer &, int width, int height);
}
namespace siglip {
void load(imaging_model &, const gguf_context *);
std::array<int32_t, 64> tokenize(const Config &, const std::string &);
std::unique_ptr<Graph> build(const Weights &, const Config &, int width, int height);
}
namespace birefnet {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int size, const std::string &arch);
}
namespace vitmatte {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int size);
}
namespace ben2 {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int size);
}
namespace dwpose {
std::unique_ptr<Graph> build(const Weights &model, int width, int height, const std::string &arch);
void run(imaging_session &, const imaging_request &, imaging_result &);
void render(imaging_result &result, int parts, float threshold);
}

namespace face_landmarker {
void validate(const Weights &);
void run(imaging_session &, const imaging_request &, imaging_result &);
}

namespace yunet {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace rf_detr {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}

namespace anyline {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace topiq {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace swinir {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace ddcolor {
std::unique_ptr<Graph> build(const Weights &, int width, int height);
}
namespace nafnet {
size_t cuda_scratch(ggml_cgraph *graph);
void check_memory(const imaging_session &session, ggml_cgraph *graph);
std::unique_ptr<Graph> build(const Weights &, int width, int height, Family family, int channels, bool cuda);
}
namespace real_cugan {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int scale, int pass);
void upscale(imaging_session &, const imaging_request &, imaging_result &);
}

namespace realesrgan {
std::unique_ptr<Graph> build(const Weights &, int width, int height, Config config);
void upscale(imaging_session &, const imaging_request &, imaging_result &);
}
namespace moge {
std::unique_ptr<Graph> build(const Weights &, int width, int height, int cols, int rows, bool refine = false);
void validate_refiner(const Weights &);
void run(imaging_session &, const imaging_request &, imaging_result &, int steps);
void refine(imaging_session &, const imaging_request &, imaging_result &, int steps, int cols, int rows,
            const std::vector<float> &features);
void project(imaging_result &result, float scale);
}
namespace depth_anything3 {
void reconstruct(imaging_session &, const imaging_request &, imaging_result &, int cols, int rows);
std::unique_ptr<Graph> build(const Weights &, int width, int height, int cols, int rows, bool base);
}
void imaging_log_message(const char *text);
void configure_backend(imaging_session &session);
