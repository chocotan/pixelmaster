#pragma once

#include "pm_engine.h"

#include <QtMath>

inline int localRecordFor(int mask, int semantic) {
    if ((mask == 1 || (mask >= 3 && mask <= 6)) && semantic >= 0 &&
        semantic < PM_LOCAL_ADJUSTMENT_SEMANTICS)
        return (mask - 1) * PM_LOCAL_ADJUSTMENT_SEMANTICS + semantic;
    if (mask == 2 && semantic == 0) return PM_LOCAL_ADJUSTMENT_SEMANTICS;
    if (mask >= 7 && mask <= 14 && semantic == 0)
        return PM_LOCAL_ADJUSTMENT_RECORDS - 8 + (mask - 7);
    return -1;
}

inline int localRecordFor(float mask, float semantic) {
    return localRecordFor(qRound(mask), qRound(semantic));
}
