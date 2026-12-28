#pragma once
#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32) && defined(IMAGING_EXPORTS)
#define IMAGING_API __declspec(dllexport)
#else
#define IMAGING_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct imaging_options imaging_options;
typedef struct imaging_model imaging_model;
typedef struct imaging_session imaging_session;
typedef struct imaging_result imaging_result;
typedef struct imaging_request imaging_request;
typedef void (*imaging_progress_callback)(float fraction, void *user_data);
typedef void (*imaging_log_callback)(int level, const char *message, void *user_data);

typedef enum imaging_status {
    IMAGING_OK,
    IMAGING_ERR_INVALID_ARGUMENT,
    IMAGING_ERR_LOAD_FAILED,
    IMAGING_ERR_NOT_AVAILABLE,
    IMAGING_ERR_OUT_OF_MEMORY,
    IMAGING_ERR_RUNTIME,
    IMAGING_ERR_CANCELLED
} imaging_status;

typedef enum imaging_format {
    IMAGING_RGB8 = 1,
    IMAGING_RGBA8,
    IMAGING_GRAY8,
    IMAGING_F32_MAP,
    IMAGING_F32_MATRIX,
    IMAGING_F32_VECTOR,
    IMAGING_DETECTIONS,
    IMAGING_FRAMES_RGB8,
    IMAGING_TRACKS,
    IMAGING_FRAMES_GRAY8,
    IMAGING_FACES,
    IMAGING_UTF8
} imaging_format;

typedef enum imaging_depth_kind {
    IMAGING_DEPTH_METRIC_Z = 1,
    IMAGING_DEPTH_RELATIVE_Z,
    IMAGING_DEPTH_RELATIVE_INVERSE
} imaging_depth_kind;

typedef struct imaging_image {
    const uint8_t *data;
    size_t size;
    size_t stride;
    int width;
    int height;
    imaging_format format;
} imaging_image;

typedef struct imaging_frames {
    const uint8_t *data;
    size_t size, row_stride, frame_stride;
    int width, height, count;
    imaging_format format;
} imaging_frames;

typedef struct imaging_output_info {
    imaging_format format;
    int width;
    int height;
    int channels;
} imaging_output_info;

typedef struct imaging_face {
    float x0, y0, x1, y1;
    float landmarks[5][2];
    float score;
} imaging_face;

typedef struct imaging_detection {
    int x0, y0, x1, y1;
    int class_id;
    float score;
} imaging_detection;

typedef struct imaging_track {
    int track_id, class_id;
    float x0, y0, x1, y1;
    float score;
} imaging_track;

typedef struct imaging_mask_track {
    int frame_index, track_id;
    float score;
    imaging_image mask;
} imaging_mask_track;

typedef struct imaging_matrix {
    const float *data;
    int rows;
    int cols;
} imaging_matrix;

typedef struct imaging_map {
    const float *data;
    int width;
    int height;
    int channels;
} imaging_map;

IMAGING_API uint32_t imaging_abi_version(void);
IMAGING_API const char *imaging_build_version(void);
IMAGING_API const char *imaging_last_error(void);
IMAGING_API const char *imaging_status_string(imaging_status status);

IMAGING_API void imaging_log_set(imaging_log_callback callback, void *user_data);
IMAGING_API int imaging_model_supports(const imaging_model *model, const char *task);
IMAGING_API imaging_status imaging_model_load(const char *path, imaging_model **out);
IMAGING_API const char *imaging_model_class_label(const imaging_model *model, size_t class_id);
IMAGING_API const char *imaging_model_architecture(const imaging_model *model);
IMAGING_API void imaging_model_free(imaging_model *model);
IMAGING_API imaging_options *imaging_options_create(void);
IMAGING_API void imaging_options_free(imaging_options *options);
IMAGING_API imaging_status imaging_options_set(imaging_options *options, const char *key, const char *value);
IMAGING_API imaging_status imaging_session_create(const imaging_model *model, const imaging_options *options,
                                                  imaging_session **out);
IMAGING_API imaging_status imaging_session_set_track_params(imaging_session *session, float score_threshold,
                                                            int max_lost_frames);
IMAGING_API imaging_status imaging_session_update_tracks(imaging_session *session, const imaging_detection *data,
                                                         size_t count, const imaging_track **tracks,
                                                         size_t *track_count);
IMAGING_API imaging_status imaging_session_reset_tracks(imaging_session *session);
IMAGING_API void imaging_session_free(imaging_session *session);
IMAGING_API size_t imaging_session_memory(const imaging_session *session);
IMAGING_API size_t imaging_session_weight_memory(const imaging_session *session);
IMAGING_API size_t imaging_session_workspace_memory(const imaging_session *session);
IMAGING_API imaging_status imaging_trim_pools(imaging_session *session);
IMAGING_API imaging_status imaging_device_memory(const imaging_session *session, size_t *available, size_t *total);
IMAGING_API imaging_status imaging_request_create_for_frames(const char *task, const imaging_frames *chunks,
                                                             size_t count, imaging_request **out);
IMAGING_API imaging_status imaging_request_create_for_text(const char *task, const char *text, size_t size,
                                                           imaging_request **out);
IMAGING_API imaging_status imaging_request_create_for_task(const char *task, const imaging_image *image,
                                                           imaging_request **out);
IMAGING_API imaging_status imaging_request_set_text(imaging_request *request, const char *text, size_t size);
IMAGING_API imaging_status imaging_request_set_score_threshold(imaging_request *request, float threshold);
IMAGING_API imaging_status imaging_request_set_int(imaging_request *request, const char *key, int value);
IMAGING_API imaging_status imaging_request_add_point(imaging_request *request, int x, int y, int foreground);
IMAGING_API imaging_status imaging_request_add_pose_box(imaging_request *r, int x0, int y0, int x1, int y1);
IMAGING_API imaging_status imaging_request_set_box(imaging_request *request, int x0, int y0, int x1, int y1);
IMAGING_API imaging_status imaging_session_set_flow_model(imaging_session *session, const imaging_model *model);
IMAGING_API imaging_status imaging_request_set_masks(imaging_request *request, const imaging_frames *chunks,
                                                     size_t count);
IMAGING_API imaging_status imaging_result_get_frames(const imaging_result *result, const char *name,
                                                     imaging_frames *out);
IMAGING_API imaging_status imaging_request_set_mask(imaging_request *request, const imaging_image *mask);
IMAGING_API imaging_status imaging_request_set_progress_callback(imaging_request *request,
                                                                 imaging_progress_callback callback, void *user_data);
IMAGING_API void imaging_request_cancel(imaging_request *request);
IMAGING_API void imaging_request_reset_cancel(imaging_request *request);
IMAGING_API void imaging_request_free(imaging_request *request);
IMAGING_API imaging_status imaging_session_run(imaging_session *session, const imaging_request *request,
                                               imaging_result **out);

IMAGING_API size_t imaging_result_count(const imaging_result *result);
IMAGING_API const char *imaging_result_name(const imaging_result *result, size_t index);
IMAGING_API imaging_status imaging_result_info(const imaging_result *result, const char *name,
                                               imaging_output_info *out);
IMAGING_API imaging_status imaging_result_depth_kind(const imaging_result *result, imaging_depth_kind *out);
IMAGING_API imaging_status imaging_result_get_map(const imaging_result *result, const char *name, imaging_map *out);
IMAGING_API imaging_status imaging_result_get_tracks(const imaging_result *result, const char *name,
                                                     const imaging_mask_track **data, size_t *count);
IMAGING_API imaging_status imaging_result_get_faces(const imaging_result *result, const char *name,
                                                    const imaging_face **data, size_t *count);
IMAGING_API imaging_status imaging_result_get_detections(const imaging_result *result, const char *name,
                                                         const imaging_detection **data, size_t *count);
IMAGING_API imaging_status imaging_result_get_text(const imaging_result *result, const char *name, const char **data,
                                                   size_t *size);
IMAGING_API imaging_status imaging_result_get_vector(const imaging_result *result, const char *name, const float **data,
                                                     size_t *count);
IMAGING_API imaging_status imaging_result_get_logit_params(const imaging_result *result, float *logit_scale,
                                                           float *logit_bias);
IMAGING_API imaging_status imaging_result_get_image(const imaging_result *result, const char *name, imaging_image *out);
IMAGING_API imaging_status imaging_result_get_matrix(const imaging_result *result, const char *name,
                                                     imaging_matrix *out);
IMAGING_API void imaging_result_free(imaging_result *result);

#ifdef __cplusplus
}
#endif
