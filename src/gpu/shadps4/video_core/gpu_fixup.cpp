// SPDX-FileCopyrightText: Copyright 2026 OrbisPort contributors
// SPDX-License-Identifier: GPL-2.0-or-later

#include "../../gpu_fixup.h"

#include <mutex>
#include <vector>

namespace GpuFixup {

namespace {

std::mutex g_rules_mutex;
std::vector<Rule> g_rules;

struct CRuleShim {
    const char* name;
    uint64_t shader_hash;
    int (*enabled_fn)(void);
    void (*apply_fn)(void* ctx_ptr);
};

std::mutex g_c_rules_mutex;
std::vector<CRuleShim> g_c_rules;

} // namespace

void RegisterRule(Rule rule) {
    if (!rule.apply) {
        return;
    }
    std::scoped_lock lk{g_rules_mutex};
    g_rules.push_back(rule);
}

bool HasRules(Trigger trigger) {
    std::scoped_lock lk{g_rules_mutex};
    for (const auto& r : g_rules) {
        if (r.trigger == trigger && (!r.enabled || r.enabled())) {
            return true;
        }
    }
    if (trigger == Trigger::BeforeCompute) {
        std::scoped_lock clk{g_c_rules_mutex};
        for (const auto& r : g_c_rules) {
            if (!r.enabled_fn || r.enabled_fn() != 0) {
                return true;
            }
        }
    }
    return false;
}

void RunRules(Trigger trigger, uint64_t key, Context& ctx) {
    {
        std::scoped_lock lk{g_rules_mutex};
        for (const auto& r : g_rules) {
            if (r.trigger != trigger) {
                continue;
            }
            if (r.shader_hash != 0 && r.shader_hash != key) {
                continue;
            }
            if (r.guest_addr != 0 && r.guest_addr != key) {
                continue;
            }
            if (r.enabled && !r.enabled()) {
                continue;
            }
            r.apply(ctx);
        }
    }
    if (trigger == Trigger::BeforeCompute) {
        std::scoped_lock clk{g_c_rules_mutex};
        for (const auto& r : g_c_rules) {
            if (r.shader_hash != 0 && r.shader_hash != key) {
                continue;
            }
            if (r.enabled_fn && r.enabled_fn() == 0) {
                continue;
            }
            if (r.apply_fn) {
                r.apply_fn(&ctx);
            }
        }
    }
}

} // namespace GpuFixup

extern "C" void orbisgpu_fixup_register_compute_rule(const char* name, uint64_t shader_hash,
                                                     int (*enabled_fn)(void),
                                                     void (*apply_fn)(void* ctx_ptr)) {
    if (!apply_fn) {
        return;
    }
    // Store C rule callbacks via lambda-free registry cleanly.
    // Note: CRuleShim is intentionally tiny and never unloaded before process exit.
    struct Entry {
        const char* name;
        uint64_t hash;
        int (*en)(void);
        void (*fn)(void*);
    };
    static std::mutex m;
    static std::vector<Entry> entries;
    {
        std::scoped_lock lk{m};
        entries.push_back({name, shader_hash, enabled_fn, apply_fn});
    }
    // Register a stateless dispatcher on first C rule registration.
    static bool registered = [] {
        GpuFixup::RegisterRule({
            .name = "c_compute_rules",
            .trigger = GpuFixup::Trigger::BeforeCompute,
            .shader_hash = 0,
            .guest_addr = 0,
            .enabled = nullptr,
            .apply =
                [](GpuFixup::Context& ctx) {
                    std::scoped_lock lk{m};
                    const uint64_t h = ctx.ShaderHash();
                    for (const auto& e : entries) {
                        if (e.hash != 0 && e.hash != h) {
                            continue;
                        }
                        if (e.en && e.en() == 0) {
                            continue;
                        }
                        e.fn(&ctx);
                    }
                },
        });
        return true;
    }();
    (void)registered;
}
