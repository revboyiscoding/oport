// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <stdint.h>

/* Installs Marvel's Spider-Man's CPU write signals (hooks, per-frame ring) when ORBIS_CPU_SIGNALS=1. */
void spiderman_install_write_signals(uint8_t *eboot_base);
