// SPDX-License-Identifier: MIT
// Speedwagon v0 — the static Planner (v0spec §9). todo-9 / T8.
//
// "The Planner receives the plan once at session start, then serves static lookups …
// lookup() is a std::unordered_map access with no synchronization." Construction
// validates the injected plan; lookup() partitions the assignment SoA by owning
// receiver, PRESERVING wire order within each receiver (index-filter, never re-sort —
// hld D4/D9). Placement decisions only; no wire mechanics (that is the Dispatcher's).

#include "ff/dispatch.h"

#include <stdexcept>
#include <string>

namespace ff {

Planner::Planner(PlacementPlan plan) : plan_(std::move(plan)) {
    // [plan_invalid] construction guards (hld D10 token). DYNAMIC is a v0 guardrail;
    // an out-of-range owner index or a modes/expert_owner size disagreement is a bad
    // plan. These are directly-drivable negatives (test T-6).
    const size_t n_recv = plan_.receivers.size();
    for (LayerMode m : plan_.modes) {
        if (m == LayerMode::DYNAMIC) {
            throw std::runtime_error("[plan_invalid] mode 'dynamic' is reserved in v0");
        }
    }
    if (!plan_.expert_owner.empty() && plan_.expert_owner.size() != plan_.modes.size()) {
        throw std::runtime_error(
            "[plan_invalid] expert_owner size (" + std::to_string(plan_.expert_owner.size()) +
            ") != modes size (" + std::to_string(plan_.modes.size()) + ")");
    }
    for (const auto & layer_map : plan_.expert_owner) {
        for (const auto & kv : layer_map) {
            if (kv.second >= n_recv) {
                throw std::runtime_error(
                    "[plan_invalid] expert " + std::to_string(kv.first) +
                    " owned by out-of-range receiver index " + std::to_string(kv.second) +
                    " (n_receivers=" + std::to_string(n_recv) + ")");
            }
        }
    }
}

LayerMode Planner::layer_mode(int layer_idx) const {
    if (layer_idx < 0 || (size_t) layer_idx >= plan_.modes.size()) {
        return LayerMode::DECLINE;   // DENSE-ish default OOR (matches SeamState policy)
    }
    return plan_.modes[layer_idx];
}

bool Planner::lookup(int layer_idx, const AssignmentArrays & a,
                     std::vector<Part> * out, std::string * token) const {
    auto fail = [&](const std::string & t) {
        if (token) { *token = t; }
        return false;
    };
    if (layer_idx < 0 || (size_t) layer_idx >= plan_.expert_owner.size()) {
        return fail("[disp_no_receiver_for_expert] layer " + std::to_string(layer_idx) +
                    ": no placement entry for this intercept layer");
    }
    if (a.token_idx.size() != a.expert_id.size() || a.token_idx.size() != a.weight.size()) {
        return fail("[disp_assignment_soa_mismatch] token_idx/expert_id/weight lengths differ");
    }
    const auto & owner_map = plan_.expert_owner[layer_idx];

    // Build per-receiver index lists in a fixed vector sized to n_receivers; then emit
    // ONLY non-empty parts in plan-receiver order (empty-dispatch omission, reo-p §5 —
    // hld D9). Index-filtering preserves the SoA's wire order (ascending token, then
    // top-k rank) by construction.
    const size_t n_recv = plan_.receivers.size();
    std::vector<std::vector<size_t>> per_receiver(n_recv);
    const size_t n = a.size();
    for (size_t i = 0; i < n; ++i) {
        const uint32_t eid = a.expert_id[i];
        auto it = owner_map.find(eid);
        if (it == owner_map.end()) {
            return fail("[disp_no_receiver_for_expert] layer " + std::to_string(layer_idx) +
                        " expert " + std::to_string(eid) + ": no receiver owns this expert");
        }
        per_receiver[it->second].push_back(i);
    }

    out->clear();
    for (size_t r = 0; r < n_recv; ++r) {
        if (!per_receiver[r].empty()) {
            Part p;
            p.receiver = r;
            p.assignment_indices = std::move(per_receiver[r]);
            out->push_back(std::move(p));
        }
    }
    return true;
}

} // namespace ff
