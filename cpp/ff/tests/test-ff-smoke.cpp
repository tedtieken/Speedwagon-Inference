// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_core ZeroMQ smoke test (todo-1 scaffolding).
//
// Registered with ctest under label "ff". Proves the flag-on build genuinely
// links a working ZeroMQ: construct and destroy a zmq::context_t, and assert the
// linked runtime version matches the pinned major.minor. This file is the
// D-005 (C++ test framework) exemplar; the libzmq pin it checks is
// D-004 (ZeroMQ acquisition). Group labels ff-4.2 .. ff-4.7 attach to real
// component tests in todo-7+.
#include "ff/build_info.h"

#include <zmq.hpp>

#include <cstdio>
#include <cstdlib>

// Pinned libzmq series (see cpp/ff/CMakeLists.txt FetchContent tag). Kept in sync
// with the fetched tag; a mismatch here means the pin drifted and is a real failure.
#ifndef FF_EXPECTED_ZMQ_MAJOR
#define FF_EXPECTED_ZMQ_MAJOR 4
#endif
#ifndef FF_EXPECTED_ZMQ_MINOR
#define FF_EXPECTED_ZMQ_MINOR 3
#endif

int main() {
    int major = 0, minor = 0, patch = 0;
    zmq::version(&major, &minor, &patch);
    std::printf("[test-ff-smoke] linked libzmq %d.%d.%d\n", major, minor, patch);
    std::printf("[test-ff-smoke] ff::build_info() -> %s\n", ff::build_info());

    if (major != FF_EXPECTED_ZMQ_MAJOR || minor != FF_EXPECTED_ZMQ_MINOR) {
        std::fprintf(stderr,
                     "[test-ff-smoke] FAIL: expected libzmq %d.%d.x, linked %d.%d.%d\n",
                     FF_EXPECTED_ZMQ_MAJOR, FF_EXPECTED_ZMQ_MINOR, major, minor, patch);
        return 1;
    }

    // Exercise a real context lifecycle — this is the linkage the flag exists to gate.
    try {
        zmq::context_t ctx(1);
        zmq::socket_t sock(ctx, zmq::socket_type::rep);
        sock.close();
        ctx.close();
    } catch (const zmq::error_t & e) {
        std::fprintf(stderr, "[test-ff-smoke] FAIL: zmq error: %s\n", e.what());
        return 1;
    }

    std::printf("[test-ff-smoke] PASS\n");
    return 0;
}
