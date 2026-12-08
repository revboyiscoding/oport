// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: address-space operations the video core needs, backed by the C
// runtime's VMA table (runtime_memory.c).
#pragma once
#include <boost/icl/interval_set.hpp>
#include "common/enum.h"
#include "common/types.h"

namespace Core
{
/* Host page permissions. */
enum class MemoryPermission : u32 {
    None = 0,
    Read = 1 << 0,
    Write = 1 << 1,
    ReadWrite = Read | Write,
    Execute = 1 << 2,
    ReadWriteExecute = Read | Write | Execute,
};
DECLARE_ENUM_FLAG_OPERATORS(MemoryPermission)

/* The guest address space as the video core sees it (memory.cpp, backed by the runtime's VMA table). */
class AddressSpace
{
  public:
    /* Sets the host protection of a guest range. */
    void Protect(VAddr virtual_addr, u64 size, MemoryPermission perms);
    /* The guest ranges the GPU may use. */
    boost::icl::interval_set<VAddr> GetUsableRegions();
    /* The system-reserved range: 0x7'0000'0000, 4 GiB. */
    VAddr SystemReservedVirtualBase() const
    {
        return 0x7'0000'0000ULL;
    }
    /* The size of the system-reserved range. */
    u64 SystemReservedVirtualSize() const
    {
        return 0x1'0000'0000ULL;
    }
};
} // namespace Core
