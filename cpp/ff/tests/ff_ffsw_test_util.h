// SPDX-License-Identifier: MIT
// Speedwagon v0 — shared helpers for the ff-4.7 FFSW C++ tests (todo-11 / T10).
// zmq-free-ish (only pulls in ff/ffsw_wire.h which is zmq-free). NOT the ff library.
#pragma once

#include "ff/ffsw_wire.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace fftest {

inline int g_failures = 0;

#define FF_CHECK(cond, msg) do { \
    if (!(cond)) { std::fprintf(stderr, "  FAIL: %s (%s:%d)\n", (msg), __FILE__, __LINE__); ++fftest::g_failures; } \
} while (0)

// hex-decode ("deadbeef" -> bytes).
inline std::vector<uint8_t> hex_decode(const std::string & h) {
    std::vector<uint8_t> out;
    out.reserve(h.size() / 2);
    auto nib = [](char c) -> int {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    };
    for (size_t i = 0; i + 1 < h.size(); i += 2) {
        out.push_back((uint8_t) ((nib(h[i]) << 4) | nib(h[i + 1])));
    }
    return out;
}

inline std::string hex_encode(const std::vector<uint8_t> & b) {
    static const char * d = "0123456789abcdef";
    std::string out; out.reserve(b.size() * 2);
    for (uint8_t x : b) { out.push_back(d[x >> 4]); out.push_back(d[x & 0xF]); }
    return out;
}

struct Vector {
    std::string name;
    int verb = 0;
    std::vector<std::vector<uint8_t>> frames;
};

// Parse the committed ffsw_vectors.txt (one "name verb hexf0 [hexf1 ...]" per line).
inline std::vector<Vector> load_vectors(const std::string & path) {
    std::vector<Vector> out;
    std::ifstream in(path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) { continue; }
        std::istringstream ss(line);
        Vector v;
        ss >> v.name >> v.verb;
        std::string hf;
        while (ss >> hf) { v.frames.push_back(hf == "-" ? std::vector<uint8_t>{} : hex_decode(hf)); }
        out.push_back(std::move(v));
    }
    return out;
}

// Build Frame views over a set of owned buffers.
inline std::vector<ff::ffsw::Frame> views(const std::vector<std::vector<uint8_t>> & bufs) {
    std::vector<ff::ffsw::Frame> fv;
    fv.reserve(bufs.size());
    for (const auto & b : bufs) { fv.push_back({ b.data(), b.size() }); }
    return fv;
}

} // namespace fftest
