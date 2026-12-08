// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-FileCopyrightText: 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: the MemoryManager surface used by the video core and GnmDriver.
// Guest memory lives at identical host addresses; the C runtime owns the VMAs.
#pragma once
#include "common/types.h"
#include "common/singleton.h"
#include "core/address_space.h"

namespace Vulkan
{
class Rasterizer;
}

namespace Core
{
/* The memory manager surface the video core and GnmDriver use (memory.cpp). */
class MemoryManager
{
  public:
    /* The rasterizer to tell about memory changes. */
    void SetRasterizer(Vulkan::Rasterizer *rasterizer_);
    /* The guest address space. */
    AddressSpace &GetAddressSpace()
    {
        return impl;
    }
    /* Whether the GPU can address the range: the PS4's GPU handles 40-bit addresses only. */
    bool IsValidGpuMapping(VAddr virtual_addr, u64 size)
    {
        return virtual_addr + size < 0x100'0000'0000ULL;
    }
    /* The size of the range clamped to its mapping. */
    u64 ClampRangeSize(VAddr virtual_addr, u64 size);
    /* Copies guest memory, unmapped parts as zeros. */
    void CopySparseMemory(VAddr source, u8 *dest, u64 size);
    /* Writes guest memory past page protection; false when it cannot. */
    bool TryWriteBacking(void *address, const void *data, u64 size);
    /* Reads guest memory past page protection; false when it cannot. */
    bool TryReadBacking(void *address, void *data, u64 size);
    /* The CPU wrote guest memory outside page tracking (e.g. decoded video frames). */
    void InvalidateMemory(VAddr address, u64 size);
    /* The rasterizer, or NULL. */
    Vulkan::Rasterizer *GetRasterizer() const
    {
        return rasterizer;
    }

  private:
    AddressSpace impl;
    Vulkan::Rasterizer *rasterizer{};
};
/* The memory manager instance. */
using Memory = Common::Singleton<MemoryManager>;
} // namespace Core
