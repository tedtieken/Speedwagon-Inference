// SPDX-License-Identifier: MIT
// Speedwagon v0 — routed-expert tensor-name classifier (todo-7 / T5).
//
// ghost §2.6 / §3 step 2e: every speedwagon.ghost_tensor_names entry must be
// a routed-expert weight for the source architecture, else the file is rejected
// (a ghost the Seam has no intercept point for would crash at first dispatch).
// Conservative per-arch table; unknown arch ⇒ false ⇒ reject ("the right
// failure mode"). See ffseam _sahltt/IMPLEMENTATION_DECISIONS.md D-039 (classifier).
//
// v0 arch table = the three shipped fixture archs qwen3moe, qwen2moe, qwen35moe
// from D-017 (toy-MoE GGUF fixture package). Real target: qwen35moe Pattern-B-separate.
//
// todo-2-4 (FFN-graph generalization): this arch guard extends IN LOCKSTEP with the
// splitter's ACTIVATION_TABLE (source_check.py) — the ghost loader must accept the routed
// experts of every arch the splitter supports, else a valid split's head_ghost cannot load.
// The routed-expert tensor NAMING is identical across these archs (gguf-py FFN_*_EXPS), so
// the accepted anchored forms below are unchanged; only the arch allowlist widens.
//   deepseek2, smallthinker: VERIFIED (executed e2e). olmoe: cite-only (expected-supported).
//   gpt-oss (2-20a, gap-fix-1): admitted by the splitter per D-211 (router-bias head-side; gpt-oss admission).
//     Its routed experts are the
//     SAME anchored ffn_{gate,up,down}_exps.weight forms — but this allowlist was NOT widened in
//     lockstep, so the gpt-oss head_ghost split could not LOAD (ghost_name_not_routed_expert on
//     blk.0.ffn_down_exps.weight). The rung-2 run surfaced it; added here. The per-component
//     expert BIAS sidecars are admitted routed inputs: canonical heads ghost them, and the
//     Seam short-circuit bypasses local bias dereference just like routed weights.
//   nemotron_h_moe (2-20b): admitted by the splitter per D-214 (ungated relu²). Its routed
//     experts are ONLY ffn_{up,down}_exps.weight (no gate — structurally ungated), which the
//     anchored (up|down) forms below already match; added in lockstep so the ungated head_ghost
//     split can LOAD (the D-213 (ghost allowlist) lesson). The router bias (exp_probs_b) + shared experts stay
//     head-real, never ghosts (false below); this hybrid-mamba2 arch's SSM/attn head is stock.
// shexp/router/fused/scale still false by construction (the anchored regex below).
//
// MTP/NextN: b9867's trailing MTP block uses the same routed FFN names. The
// unbounded blk.<N> patterns therefore admit its routed weights/biases while all
// nextn.*, router, shared-expert, attention, and normalization names remain false.
#include "ff/ghost.h"

#include <regex>

namespace ff {

bool is_routed_expert_tensor_name(const std::string & arch, const std::string & name) {
    // Unknown architecture ⇒ conservative reject. Allowlist == the splitter's supported archs
    // (ACTIVATION_TABLE lockstep, todo-2-4).
    if (arch != "qwen3moe" && arch != "qwen2moe" && arch != "qwen35moe" &&
        arch != "deepseek2" && arch != "smallthinker" && arch != "olmoe" &&
        arch != "gpt-oss" && arch != "nemotron_h_moe" && arch != "kimi-linear") {
        return false;
    }

    // Anchored, NOT a substring `_exps` test (lesson-13: 4.2.4 must fail on the
    // pattern branch). These two anchored forms are the ONLY accepted separate shapes:
    //   Pattern B: blk.<N>.ffn_{gate|up|down}_exps.{weight|bias}
    //   Pattern A: blk.<N>.ffn_{gate|up|down}_exps.<E>.{weight|bias}
    // Everything else is false by construction, including:
    //   - _shexp  (shared expert)      : component isn't gate/up/down + _exps
    //   - ffn_gate_inp / *_inp (router): no _exps
    //   - scale sidecars (e.g. ffn_gate_exps_s.weight): "_exps_s" != "_exps."
    //   - every non-MoE tensor (attn/embed/norm/output)
    static const std::regex re_pattern_b(
        R"(^blk\.[0-9]+\.ffn_(gate|up|down)_exps\.(weight|bias)$)");
    static const std::regex re_pattern_a(
        R"(^blk\.[0-9]+\.ffn_(gate|up|down)_exps\.[0-9]+\.(weight|bias)$)");
    if (std::regex_match(name, re_pattern_b) || std::regex_match(name, re_pattern_a)) {
        return true;
    }

    // 2-20c (ff-split v0v9 §6.1 item 5 / §7, SI-027): the carry-fused ffn_gate_up_exps
    // WEIGHT is a routed expert (ghosted + split) for a fused-allowlisted arch. This NAME
    // classifier must match the Python authority (classify.routed_disposition, which drives
    // classify_golden.txt) EXACTLY (SI-016 two-implementation equivalence). routed_disposition
    // returns `routed` for a fused name ONLY when the arch is on FUSED_ARCH_ALLOWLIST AND
    // gguf-py's TensorNameMap actually maps FFN_GATE_UP_EXP for it. Among the supported (top-
    // level-allowlisted) archs at b9867, ONLY qwen35moe satisfies BOTH — notably `deepseek2` is
    // on §7's allowlist but gguf-py does NOT map its base fused (SI-034: the DEEPSEEK2 arch lacks
    // the FFN_GATE_UP_EXP registration; only its OCR sibling has it), so a deepseek2 fused name
    // classifies stale in Python and MUST stay false here. When deepseek2-ocr / cohere2moe /
    // qwen3next / gemma4 join the top-level allowlist above, add them here in the SAME lockstep.
    // A fused BIAS/scale sidecar is forbidden (§3.2) and never matches (anchored to .weight).
    const bool fused_allowlisted = (arch == "qwen35moe");
    if (fused_allowlisted) {
        static const std::regex re_fused_b(
            R"(^blk\.[0-9]+\.ffn_gate_up_exps\.weight$)");
        static const std::regex re_fused_a(
            R"(^blk\.[0-9]+\.ffn_gate_up_exps\.[0-9]+\.weight$)");
        if (std::regex_match(name, re_fused_b) || std::regex_match(name, re_fused_a)) {
            return true;
        }
    }
    return false;
}

} // namespace ff
