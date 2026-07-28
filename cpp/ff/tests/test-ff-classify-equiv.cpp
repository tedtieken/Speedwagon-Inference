// SPDX-License-Identifier: MIT
// Speedwagon v0 — todo-2-5 L-CLASSIFY: C++/Python classifier equivalence (BLOCKER-1).
//
// The live-load path classifies routed experts with C++ ff::is_routed_expert_tensor_name;
// the offline `ff split` path classifies with Python ff.split.classify (gguf-py
// TensorNameMap). SI-016 (re-filed) records these as TWO implementations whose
// equivalence is PROVEN BY THIS TEST across the whole allowlisted architecture set,
// fail-closed on an unknown arch. The committed golden classify_golden.txt is generated
// from the Python authority (python/tests/gen_classify_golden.py) — a Python drift test
// keeps it fresh; this test asserts the C++ classifier reproduces every row. A single
// disagreement (or a future arch the two classify differently) is a hard RED here, so a
// live head can never build a ghost set the splitter would not (ghost §2.6 fail-closed).
#include "ff/ghost.h"

#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <classify_golden.txt>\n", argv[0]); return 2; }
    std::ifstream in(argv[1]);
    if (!in) { std::fprintf(stderr, "cannot open golden %s\n", argv[1]); return 2; }

    std::string line;
    int rows = 0, mism = 0, routed_rows = 0;
    while (std::getline(in, line)) {
        if (line.empty() || line[0] == '#') { continue; }
        std::istringstream ss(line);
        int expect = -1; std::string arch, name;
        ss >> expect >> arch;
        std::getline(ss, name);
        // trim the single leading space before the (space-free) tensor name
        if (!name.empty() && name[0] == ' ') { name.erase(0, 1); }
        if (expect < 0 || arch.empty() || name.empty()) {
            std::fprintf(stderr, "malformed golden row: %s\n", line.c_str()); return 2;
        }
        const int got = ff::is_routed_expert_tensor_name(arch, name) ? 1 : 0;
        ++rows;
        if (expect == 1) { ++routed_rows; }
        if (got != expect) {
            ++mism;
            std::fprintf(stderr, "  MISMATCH arch=%s name=%s cpp_routed=%d python_routed=%d\n",
                         arch.c_str(), name.c_str(), got, expect);
        }
    }
    std::fprintf(stderr, "[classify-equiv] %d rows (%d routed) checked; %d mismatch(es)\n",
                 rows, routed_rows, mism);
    if (rows == 0) { std::fprintf(stderr, "empty golden — refusing to pass on zero rows\n"); return 2; }
    if (mism != 0) { std::fprintf(stderr, "FAILED: C++/Python classifier DISAGREE\n"); return 1; }
    std::fprintf(stderr, "PASS: C++ classifier == Python authority on every row\n");
    return 0;
}
