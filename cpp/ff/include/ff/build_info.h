// SPDX-License-Identifier: MIT
// Speedwagon v0 — ff_core trivial translation unit (todo-1 scaffolding).
//
// This header exists so the LLAMA_SPEEDWAGON flag-on path has a real symbol to
// pull ff_core (and, through it, statically-linked ZeroMQ) into the fork binary.
// It is NOT a seam/ghost patch point — those land in T5/T6.
#pragma once

namespace ff {

// Returns a static, human-readable build-info string that embeds the ZeroMQ
// runtime version (via zmq_version()). Touching the zmq API here forces real
// libzmq linkage whenever ff_core is compiled into a target.
const char * build_info();

} // namespace ff
