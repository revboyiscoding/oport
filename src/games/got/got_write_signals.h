// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <stdint.h>

/* Installs Ghost of Tsushima's CPU write signals when ORBIS_CPU_SIGNALS=1. */
void got_install_write_signals(uint8_t *eboot_base);
