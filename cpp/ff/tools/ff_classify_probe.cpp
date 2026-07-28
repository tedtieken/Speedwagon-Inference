// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-2-5 classifier-equivalence probe (BLOCKER-1 / L-CLASSIFY).
//
// Exposes the C++ routed-expert classifier ff::is_routed_expert_tensor_name to the
// cross-language equivalence harness. Reads "<arch> <tensor_name>" lines from stdin
// (one per line; the name may contain no spaces — GGUF tensor names never do) and
// prints "<routed:0|1> <arch> <tensor_name>" per line. The Python side
// (python/tests/gen_classify_golden.py) drives the SAME name set through the
// splitter's own classify authority and asserts an identical routed partition, so
// the two implementations (SI-016: two implementations, equivalence-proven-by-test)
// cannot drift. ff_ghost only (no libllama). Not a ctest — a harness helper.
#include "ff/ghost.h"

#include <cstdio>
#include <string>

int main() {
    std::string arch, name;
    char line[4096];
    while (std::fgets(line, sizeof(line), stdin)) {
        std::string s(line);
        // strip trailing newline
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) { s.pop_back(); }
        if (s.empty()) { continue; }
        const auto sp = s.find(' ');
        if (sp == std::string::npos) { std::fprintf(stderr, "bad line: %s\n", s.c_str()); return 2; }
        arch = s.substr(0, sp);
        name = s.substr(sp + 1);
        const int routed = ff::is_routed_expert_tensor_name(arch, name) ? 1 : 0;
        std::printf("%d %s %s\n", routed, arch.c_str(), name.c_str());
    }
    return 0;
}
