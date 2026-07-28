// SPDX-License-Identifier: MIT
// Speedwagon v0 — group 4.2 REJECTION matrix (todo-7 / T5). ctest labels ff, ff-4.2.
//
// One ctest invocation per row: `test-ff-ghost-reject <file> <expected>`.
// Loads the (mutated) head and asserts the load FAILS and the captured log carries
// the expected token. Normally <expected> is an hld D5 branch-id and the match is
// on "[<id>]" — never a full literal message (lesson-1). A "raw:<substr>" prefix
// means the divergence is a STOCK ggml/llama message fragment (no FF bracket): used
// where the stock gate legally fires first — e.g. N13's offset-contiguity gate now
// lives in stock gguf.cpp after the SI-006 Option-B revert of
// D-043 (guarded gguf offset-contiguity relaxation).
// The writer runs each row and confirms the fired token before locking it
// (lesson-13); a legal divergence is lab-noted and the ctest expected updated. See
// test-plan §C.
#include "ff_test_util.h"

using namespace fftest;

LogCapture * LogCapture::active = nullptr;

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: %s <file> <branch-id>\n", argv[0]); return 2; }
    const std::string path = argv[1];
    const std::string branch = argv[2];
    llama_backend_init();

    LogCapture cap; cap.install();
    llama_model * m = load_model(path, true);
    LogCapture::off();

    int rc = 0;
    if (m != nullptr) {
        std::fprintf(stderr, "FAIL: expected load to fail for %s (branch %s) but it succeeded\n",
                     path.c_str(), branch.c_str());
        llama_model_free(m);
        rc = 1;
    } else {
        const bool raw = branch.rfind("raw:", 0) == 0;
        const std::string token = raw ? branch.substr(4) : ("[" + branch + "]");
        if (!cap.has(token)) {
            std::fprintf(stderr, "FAIL: load failed but branch token %s not in log for %s\n",
                         token.c_str(), path.c_str());
            std::fprintf(stderr, "----- captured log -----\n%s\n------------------------\n", cap.text.c_str());
            rc = 1;
        } else {
            std::fprintf(stderr, "PASS: %s -> %s\n", path.c_str(), token.c_str());
        }
    }

    llama_backend_free();
    return rc;
}
