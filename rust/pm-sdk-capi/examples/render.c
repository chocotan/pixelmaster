/* Direct C consumer of the same SDK .so used by other bindings. No Electron.
 * Usage: c_example config.json photo preview.ppm [recipe.json|-]
 *                  [export-options.json|-] [--analyze]
 */
#include "pm_sdk.h"
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static char *read_text(const char *path) {
    FILE *file = fopen(path, "rb");
    if (!file) { perror(path); return NULL; }
    if (fseek(file, 0, SEEK_END) || ftell(file) < 0) { fclose(file); return NULL; }
    long size = ftell(file);
    if (size > 16 * 1024 * 1024 || fseek(file, 0, SEEK_SET)) { fclose(file); return NULL; }
    char *data = (char *)malloc((size_t)size + 1);
    if (!data) { fclose(file); return NULL; }
    size_t count = fread(data, 1, (size_t)size, file);
    fclose(file);
    if (count != (size_t)size) { free(data); return NULL; }
    data[count] = '\0';
    return data;
}

static int check(PmSdkStatus status, PmSdkSession *session, const char *operation) {
    if (status == PM_SDK_OK) return 1;
    const char *message = pm_sdk_v1_last_error(session);
    fprintf(stderr, "%s failed (%" PRId32 "): %s\n", operation, status,
            message ? message : "no session error available");
    return 0;
}

/* PPM is deliberately used to keep this example dependency-free. It copies
 * RGB from the returned display-ready frame; SDK export supports JPEG/PNG/TIFF.
 */
static int save_ppm(const char *path, const PmSdkFrame *frame) {
    if (frame->abi_version != PM_SDK_ABI_V1 || frame->struct_size < sizeof(*frame) ||
        frame->pixel_format != PM_SDK_PIXEL_RGBA8 || frame->color_space != PM_SDK_COLOR_SRGB ||
        !frame->data || frame->stride_bytes != (uint64_t)frame->width * 4 ||
        frame->data_len != frame->stride_bytes * frame->height) {
        fprintf(stderr, "unsupported frame layout\n");
        return 0;
    }
    FILE *file = fopen(path, "wb");
    if (!file) { perror(path); return 0; }
    int ok = fprintf(file, "P6\n%u %u\n255\n", frame->width, frame->height) > 0;
    for (uint32_t y = 0; ok && y < frame->height; ++y) {
        const uint8_t *row = frame->data + frame->stride_bytes * y;
        for (uint32_t x = 0; x < frame->width; ++x) {
            if (fwrite(row + x * 4, 1, 3, file) != 3) { ok = 0; break; }
        }
    }
    if (fclose(file)) ok = 0;
    return ok;
}

int main(int argc, char **argv) {
    if (argc < 4 || argc > 7) {
        fprintf(stderr, "Usage: %s config.json photo preview.ppm [recipe.json|-] "
                        "[export-options.json|-] [--analyze]\n", argv[0]);
        return 2;
    }
    if (pm_sdk_v1_abi_version() != PM_SDK_ABI_V1) {
        fprintf(stderr, "incompatible SDK ABI\n"); return 2;
    }
    int exit_code = 1;
    char *config = NULL, *recipe_file = NULL, *export_options = NULL;
    char *default_recipe = NULL, *metadata = NULL, *create_error = NULL;
    PmSdkSession *session = NULL;
    PmSdkFrame *frame = NULL;

    config = read_text(argv[1]);
    if (!config) goto done;
    PmSdkStatus status = pm_sdk_v1_session_create(config, &session, &create_error);
    if (status != PM_SDK_OK) {
        fprintf(stderr, "create failed (%" PRId32 "): %s\n", status,
                create_error ? create_error : "no error text");
        goto done;
    }
    if (!check(pm_sdk_v1_capabilities(session, &metadata), session, "capabilities")) goto done;
    printf("capabilities: %s\n", metadata);
    pm_sdk_v1_string_free(metadata); metadata = NULL;
    if (!check(pm_sdk_v1_open(session, argv[2], &metadata), session, "open")) goto done;
    printf("open: %s\n", metadata);
    pm_sdk_v1_string_free(metadata); metadata = NULL;

    if (argc == 7) {
        if (strcmp(argv[6], "--analyze")) { fprintf(stderr, "expected --analyze\n"); goto done; }
        if (!check(pm_sdk_v1_analyze(session, 0, &metadata), session, "analyze")) goto done;
        printf("analysis: %s\n", metadata);
        pm_sdk_v1_string_free(metadata); metadata = NULL;
    }

    if (argc >= 5 && strcmp(argv[4], "-")) {
        recipe_file = read_text(argv[4]);
        if (!recipe_file) goto done;
    } else {
        status = pm_sdk_v1_default_recipe(&default_recipe, &create_error);
        if (status != PM_SDK_OK) {
            fprintf(stderr, "default recipe failed: %s\n", create_error ? create_error : "unknown");
            goto done;
        }
    }
    const char *recipe = recipe_file ? recipe_file : default_recipe;
    if (!check(pm_sdk_v1_render_preview(session, recipe, 1600, 1600, 0, &frame),
               session, "render_preview")) goto done;
    if (!save_ppm(argv[3], frame)) goto done;
    printf("preview: %u x %u, stride=%" PRIu64 ", gpu_ms=%.3f\n",
           frame->width, frame->height, frame->stride_bytes, frame->gpu_ms);
    pm_sdk_v1_frame_free(frame); frame = NULL;

    if (argc >= 6 && strcmp(argv[5], "-")) {
        export_options = read_text(argv[5]);
        if (!export_options) goto done;
        if (!check(pm_sdk_v1_export(session, recipe, export_options, &metadata),
                   session, "export")) goto done;
        printf("export: %s\n", metadata);
    }
    exit_code = 0;
done:
    pm_sdk_v1_frame_free(frame);
    pm_sdk_v1_string_free(metadata);
    pm_sdk_v1_string_free(default_recipe);
    pm_sdk_v1_string_free(create_error);
    pm_sdk_v1_session_destroy(session);
    free(config); free(recipe_file); free(export_options);
    return exit_code;
}
