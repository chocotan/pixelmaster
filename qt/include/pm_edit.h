#pragma once
#include "pm_engine.h"

#ifdef __cplusplus
extern "C" {
#endif

/* NUL-terminated UTF-8 request, <=64 MiB. Returned JSON is
 * {"ok":true,...} or {"ok":false,"error":"..."}; free with pm_bytes_free.
 * Preset ops: capture(name,photo), validate(preset), apply(preset,photo).
 * History ops: record(before,after,label?), undo(photo), redo(photo),
 * jump(photo,index), clear(photo), validate(photo). Photos use .pmp v2 format.
 */
PmBytes *pm_edit_preset_json(const char *request);
PmBytes *pm_edit_history_json(const char *request);

#ifdef __cplusplus
}
#endif
