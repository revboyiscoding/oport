// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#ifndef ORBIS_RENDER_TRACE_H
#define ORBIS_RENDER_TRACE_H

#include <stdint.h>
#include "loader/module.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Option 1 Phase 2: Passive Tracer
 * Installs non-invasive logging hooks on ndgi indexed draw, compute dispatch,
 * frame completion, and buffer allocation.
 *
 * Enabled by setting environment variable ORBIS_RENDER_TRACE=1.
 * Completely dormant (zero overhead) when disabled.
 */
void install_render_trace(Module *main);

/* Final summary of passive tracing metrics printed on exit. */
void render_trace_report(void);

#ifdef __cplusplus
}
#endif

#endif /* ORBIS_RENDER_TRACE_H */
