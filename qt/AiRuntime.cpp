#include "AiRuntime.h"

#include <QCoreApplication>
#include <QDir>
#include <QFileInfo>

AiRuntime::AiRuntime() {
    const QDir executable(QCoreApplication::applicationDirPath());
    const QStringList candidates = {
        executable.filePath(QStringLiteral("libpm_ai.so")),
        executable.filePath(QStringLiteral("../lib/libpm_ai.so")),
        QStringLiteral(PM_AI_DEV_LIBRARY)};
    for (const auto &path : candidates) {
        if (!QFileInfo::exists(path)) continue;
        library_.setFileName(path);
        if (library_.load()) break;
    }
    if (!library_.isLoaded()) {
        error_ = QStringLiteral("load native AI library: ") + library_.errorString();
        return;
    }
    if (!(bind(create, "pm_analyzer_create") &&
          bind(destroy, "pm_analyzer_free") &&
          bind(lastError, "pm_analyzer_last_error") &&
          bind(analyze, "pm_analyzer_analyze_path") &&
          bind(refresh, "pm_analyzer_analyze_path_refresh") &&
          bind(freeResult, "pm_analysis_result_free") &&
          bind(geometry, "pm_analyzer_build_geometry") &&
          bind(freeGeometry, "pm_geometry_free"))) {
        error_ = QStringLiteral("native AI ABI: ") + library_.errorString();
    }
}

AiRuntime::~AiRuntime() {
    library_.unload();
}
