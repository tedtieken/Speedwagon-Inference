// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_core trivial translation unit (todo-1 scaffolding).
//
// Only compiled when LLAMA_SPEEDWAGON is ON (ff_core is added to the build only
// inside the guarded CMake path). Deliberately touches the ZeroMQ C API so the
// resulting binary genuinely links libzmq — the flag-on/flag-off symbol tests in
// the test plan depend on this being a real dependency, not a stub.
#include "ff/build_info.h"

#include <zmq.h>

#include <cstdio>

namespace ff {

const char * build_info() {
    static char buf[128];
    int major = 0, minor = 0, patch = 0;
    zmq_version(&major, &minor, &patch);
    std::snprintf(buf, sizeof(buf),
                  "frankenfence v0 (ff_core) | libzmq %d.%d.%d",
                  major, minor, patch);
    return buf;
}

} // namespace ff
