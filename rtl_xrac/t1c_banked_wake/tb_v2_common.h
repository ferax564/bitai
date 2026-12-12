// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Shared helpers for the M10b-route Verilator testbenches (RTL and post-route gate-level builds use the same TB).
#pragma once
#include <openssl/evp.h>
#include <verilated.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

#if defined(TRACE_SAIF)
#include <verilated_saif_c.h>
typedef VerilatedSaifC TraceT;
#elif defined(TRACE_VCD)
#include <verilated_vcd_c.h>
typedef VerilatedVcdC TraceT;
#endif

struct Arr {
    std::vector<int64_t> d;
    std::vector<int64_t> shape;
    int64_t size() const { return (int64_t)d.size(); }
};

static std::map<std::string, Arr> load_dir(const std::string& dir) {
    std::map<std::string, Arr> m;
    std::ifstream meta(dir + "/meta.txt");
    if (!meta) { fprintf(stderr, "cannot open %s/meta.txt\n", dir.c_str()); exit(2); }
    std::string line;
    while (std::getline(meta, line)) {
        std::istringstream is(line);
        std::string name; int nd; is >> name >> nd;
        Arr a; int64_t n = 1;
        for (int i = 0; i < nd; i++) { int64_t s; is >> s; a.shape.push_back(s); n *= s; }
        a.d.resize(n);
        std::ifstream f(dir + "/" + name + ".bin", std::ios::binary);
        f.read((char*)a.d.data(), n * 8);
        if (!f) { fprintf(stderr, "short read %s\n", name.c_str()); exit(2); }
        m[name] = a;
    }
    return m;
}

static std::vector<int64_t> load_raw(const std::string& path, int64_t n) {
    std::vector<int64_t> v(n);
    std::ifstream f(path, std::ios::binary);
    if (!f) { fprintf(stderr, "cannot open %s\n", path.c_str()); exit(2); }
    f.read((char*)v.data(), n * 8);
    return v;
}

// h8: SHA-256 over the int64 little-endian bytes of each array, concatenated; first 8 bytes read big-endian.
struct H8 {
    EVP_MD_CTX* c;
    H8() { c = EVP_MD_CTX_new(); EVP_DigestInit_ex(c, EVP_sha256(), nullptr); }
    ~H8() { EVP_MD_CTX_free(c); }
    H8& add(const int64_t* p, size_t n) { EVP_DigestUpdate(c, p, n * 8); return *this; }
    H8& add(const std::vector<int64_t>& v) { return add(v.data(), v.size()); }
    uint64_t fin() {
        unsigned char md[32]; unsigned int l;
        EVP_DigestFinal_ex(c, md, &l);
        uint64_t r = 0;
        for (int i = 0; i < 8; i++) r = (r << 8) | md[i];
        return r;
    }
};

// bit-field access on Verilator wide/narrow ports
template <typename W> static inline int64_t wget(const W& w, int lsb, int width) {
    uint64_t v = 0;
    for (int b = 0; b < width; b++) {
        int bit = lsb + b;
        if ((w[bit >> 5] >> (bit & 31)) & 1u) v |= (1ull << b);
    }
    if (width < 64 && ((v >> (width - 1)) & 1)) v |= ~0ull << width;  // sign-extend
    return (int64_t)v;
}
template <typename W> static inline void wset(W& w, int lsb, int width, int64_t val) {
    for (int b = 0; b < width; b++) {
        int bit = lsb + b;
        uint32_t m = 1u << (bit & 31);
        if ((val >> b) & 1) w[bit >> 5] |= m; else w[bit >> 5] &= ~m;
    }
}
static inline int64_t sext(uint64_t v, int width) {
    if (width < 64 && ((v >> (width - 1)) & 1)) v |= ~0ull << width;
    return (int64_t)v;
}

// golden round-half-up arithmetic shift and shi (int64, k <= 62)
static inline int64_t rs64(int64_t x, int k) {
    if (k == 0) return x;
    return (x >> k) + ((x >> (k - 1)) & 1);
}
static inline int64_t shi64(int64_t x, int n) { return n >= 0 ? (int64_t)((uint64_t)x << n) : rs64(x, -n); }

// 2048 x 128-bit single-port SRAM model (4 x 32-bit banks, all enabled together), synchronous read
struct Sram {
    std::vector<int16_t> m;  // [addr][lane]
    uint64_t rbeats = 0, wbeats = 0, cen_bad = 0, enables = 0;
    std::vector<int64_t> rlog, wlog;
    int16_t rdata[8] = {0};
    Sram() : m(2048 * 8, 0) {}
    void garbage(uint64_t seed) {  // stale nonzero contents (incl. -32768) to prove the zero-state semantics
        uint64_t x = seed * 6364136223846793005ull + 1442695040888963407ull;
        for (auto& v : m) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; v = (int16_t)(x & 0xffff); }
    }
};
