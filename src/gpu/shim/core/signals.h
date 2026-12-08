// SPDX-FileCopyrightText: SpartanPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

// spartanport: fault-handler registry. The C loader's SIGSEGV handler calls
// orbisgpu_handle_fault() first; registered handlers run in priority order.
#pragma once
#include <compare>
#include <set>
#include <signal.h>
#include "common/singleton.h"
#include "common/types.h"

namespace Core
{
/* Fault handlers: true when the fault was handled. */
using AccessViolationHandler = bool (*)(void *context, void *fault_address);
using IllegalInstructionHandler = bool (*)(void *context);

/* The registered fault handlers, run in priority order. */
class SignalDispatch
{
  public:
    /* Removes every handler. */
    void RemoveHandlers()
    {
        access_violation_handlers.clear();
        illegal_instruction_handlers.clear();
    }
    /* Adds an access violation handler. */
    void RegisterAccessViolationHandler(const AccessViolationHandler &handler, u32 priority)
    {
        access_violation_handlers.emplace(handler, priority);
    }
    /* Adds an illegal instruction handler. */
    void RegisterIllegalInstructionHandler(const IllegalInstructionHandler &handler, u32 priority)
    {
        illegal_instruction_handlers.emplace(handler, priority);
    }
    /* Runs the access violation handlers until one handles the fault. */
    bool DispatchAccessViolation(void *context, void *fault_address) const
    {
        for (const auto &entry : access_violation_handlers)
            if (entry.handler(context, fault_address))
                return true;
        return false;
    }
    /* Runs the illegal instruction handlers until one handles it. */
    bool DispatchIllegalInstruction(void *context) const
    {
        for (const auto &entry : illegal_instruction_handlers)
            if (entry.handler(context))
                return true;
        return false;
    }

  private:
    /* A handler and its priority (lower runs first). */
    template <typename T> struct HandlerEntry {
        T handler;
        u32 priority;
        /* Ordered by priority. */
        std::strong_ordering operator<=>(const HandlerEntry &right) const
        {
            return priority <=> right.priority;
        }
    };
    std::set<HandlerEntry<AccessViolationHandler>> access_violation_handlers;
    std::set<HandlerEntry<IllegalInstructionHandler>> illegal_instruction_handlers;
};
/* The fault handler registry. */
using Signals = Common::Singleton<SignalDispatch>;
} // namespace Core
