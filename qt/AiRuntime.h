#pragma once

#include "pm_ai.h"
#include <QLibrary>

// Own the native library until all analyzer jobs/results have been released.
// Explicit unload runs ort's environment finalizer before CUDA's exit callbacks.
class AiRuntime final {
public:
    AiRuntime();
    ~AiRuntime();
    bool isLoaded() const { return error_.isEmpty(); }
    const QString &errorString() const { return error_; }

    decltype(&pm_analyzer_create) create = nullptr;
    decltype(&pm_analyzer_free) destroy = nullptr;
    decltype(&pm_analyzer_last_error) lastError = nullptr;
    decltype(&pm_analyzer_analyze_path) analyze = nullptr;
    decltype(&pm_analyzer_analyze_path_refresh) refresh = nullptr;
    decltype(&pm_analysis_result_free) freeResult = nullptr;
    decltype(&pm_analyzer_build_geometry) geometry = nullptr;
    decltype(&pm_geometry_free) freeGeometry = nullptr;

private:
    template <typename T> bool bind(T &function, const char *name) {
        function = reinterpret_cast<T>(library_.resolve(name));
        return function != nullptr;
    }
    QLibrary library_;
    QString error_;
};
