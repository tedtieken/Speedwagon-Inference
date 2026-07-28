// SPDX-License-Identifier: MIT
// Speedwagon v0 — one zmq context per process (arch §3). todo-9 / T8.
//
// A single lazily-constructed zmq::context_t serves every ff component in the process
// (the Dispatcher today; T10's ff seam channels join it later). A per-component context
// would break the one-context rule the project arch records. The context is never
// explicitly terminated here — its destructor runs at process teardown AFTER all
// Dispatcher sockets are closed (Dispatcher::close(), LINGER=0, owning thread). An
// un-closed socket would block zmq_ctx_term forever (the fail-fast law's known enemy),
// so socket lifetime discipline lives in the Dispatcher, not here.

#include "ff/dispatch.h"

namespace ff {
namespace net {

zmq::context_t & process_context() {
    static zmq::context_t ctx{ /*io_threads=*/1 };
    return ctx;
}

} // namespace net
} // namespace ff
