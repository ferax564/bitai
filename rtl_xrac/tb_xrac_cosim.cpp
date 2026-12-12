// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Bit-exact Verilator co-simulation: the full 4-layer d=192 XRAC LM (real trained XRAC_lm_s1.pt) is
// executed token-by-token on real text8 validation windows, with EVERY arithmetic op done by the RTL
// xrac_tile (host only moves data). Every intermediate of the first --tap-windows windows and the
// logits of every token are compared bit-for-bit against the Python reference int_forward.
//
//   ./Vxrac_tile --vec DIR --win-begin A --win-end B [--trace-win W --trace-tok T --stim-prefix P]
//                [--vcd F --vcd-cycles N]
// Prints one JSON line with token / cycle / invocation / mismatch counts and the RTL-logit BPB.
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include "Vxrac_tile.h"
#include "tb_common.h"
#include "verilated_vcd_c.h"

// ------------------------------------------------------------------ model
struct Gain { std::vector<int32_t> e1, s, e2; };
struct Lin { int in = 0, out = 0, e1 = 0, s = 0, e2 = 0, hasb = 0; std::vector<int8_t> t, q8; std::vector<int32_t> b; };
struct Block { Gain n1, n2; Lin w[6]; };  // wf wc wg wo w1 w2
struct Model { int d, hid, nl, V; std::vector<int32_t> emb; std::vector<Block> blk; Gain nf; Lin head; };

static std::vector<char> slurp(const std::string& fn) {
  FILE* f = fopen(fn.c_str(), "rb");
  if (!f) throw std::runtime_error("open " + fn);
  fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
  std::vector<char> b(n);
  if (fread(b.data(), 1, n, f) != (size_t)n) throw std::runtime_error("read " + fn);
  fclose(f);
  return b;
}

struct Rd {
  const int32_t* p; const int32_t* e;
  int32_t i() { if (p >= e) throw std::runtime_error("model.bin short"); return *p++; }
  template <class T> std::vector<T> v(size_t n) { std::vector<T> r(n); for (auto& x : r) x = (T)i(); return r; }
};

static Gain rd_gain(Rd& r, int d) { Gain g; g.e1 = r.v<int32_t>(d); g.s = r.v<int32_t>(d); g.e2 = r.v<int32_t>(d); return g; }
static Lin rd_lin(Rd& r) {
  Lin l; l.in = r.i(); l.out = r.i(); l.e1 = r.i(); l.s = r.i(); l.e2 = r.i(); l.hasb = r.i();
  l.t = r.v<int8_t>((size_t)l.in * l.out);
  if (l.hasb) l.b = r.v<int32_t>(l.out);
  l.q8 = r.v<int8_t>((size_t)l.in * l.out);
  return l;
}
static Model load_model(const std::string& fn, std::vector<char>& keep) {
  keep = slurp(fn);
  Rd r{(const int32_t*)keep.data(), (const int32_t*)(keep.data() + keep.size())};
  Model m; m.d = r.i(); m.hid = r.i(); m.nl = r.i(); m.V = r.i();
  m.emb = r.v<int32_t>((size_t)m.V * m.d);
  for (int b = 0; b < m.nl; b++) {
    Block B; B.n1 = rd_gain(r, m.d); B.n2 = rd_gain(r, m.d);
    for (auto& w : B.w) w = rd_lin(r);
    m.blk.push_back(std::move(B));
  }
  m.nf = rd_gain(r, m.d); m.head = rd_lin(r);
  if (r.p != r.e) throw std::runtime_error("model.bin trailing data");
  return m;
}

// ------------------------------------------------------------------ per-tile port encoders
struct Iss {
  int op = NOP; int32_t x = 0;
  const int8_t* t = nullptr; const int8_t* q = nullptr;       // L ternary codes / L int8 latent weights
  const int32_t *va = nullptr, *vb = nullptr, *vc = nullptr, *vd = nullptr;
  const Gain* g = nullptr; int g0 = 0; const Lin* ln = nullptr;
};
static inline uint32_t scode(int s) { return s > 0 ? 1u : s < 0 ? 2u : 0u; }
static void cpv(std::vector<uint32_t>& d, const int32_t* s) { if (s) for (int l = 0; l < L; l++) d[l] = (uint32_t)s[l]; }

static void enc_common(Ports& P, const Iss& s) {
  P.op = s.op;
  switch (s.op) {
    case MV_CLR: case MV_ACC: case NS_CLR: case NS_ACC: P.x = (uint32_t)s.x; break;
    case MV_OUT: case NORM_OUT: case ACT: cpv(P.va, s.va); break;
    case REC: cpv(P.va, s.va); cpv(P.vb, s.vb); cpv(P.vc, s.vc); cpv(P.vd, s.vd); break;
    case ADD: cpv(P.va, s.va); cpv(P.vb, s.vb); break;
    default: break;
  }
}
static void enc_xrac(Ports& P, const Iss& s) {
  enc_common(P, s);
  if (s.op == MV_CLR || s.op == MV_ACC)
    for (int l = 0; l < L; l++) put_bits(P.w, 2 * l, 2, scode(s.t[l]));
  if (s.op == MV_OUT) P.ps = (uint32_t)(s.ln->e1 & 255) | ((uint32_t)(s.ln->e2 & 255) << 8) | (scode(s.ln->s) << 16);
  if (s.op == NORM_OUT)
    for (int l = 0; l < L; l++) {
      int c = s.g0 + l;
      put_bits(P.pl, 24 * l, 24, (uint32_t)(s.g->e1[c] & 255) | ((uint32_t)(s.g->e2[c] & 255) << 8) | (scode(s.g->s[c]) << 16));
    }
}
static double csdv(int e1, int s, int e2) { return std::ldexp(1.0, e1) + s * std::ldexp(1.0, e2); }
static void enc_m1(Ports& P, const Iss& s, bool int8) {
  enc_common(P, s);
  if (s.op == MV_CLR || s.op == MV_ACC) {
    if (int8) {
      int32_t q = (s.x + (1 << 11)) >> 12;                         // Q16 -> int8 Q4 activation stream
      P.x = (uint32_t)(q > 127 ? 127 : q < -128 ? -128 : q);
      for (int l = 0; l < L; l++) put_bits(P.w, 8 * l, 8, (uint8_t)s.q[l]);
    } else {
      for (int l = 0; l < L; l++) put_bits(P.w, 2 * l, 2, scode(s.t[l]));
    }
  }
  if (s.op == MV_OUT) {                                            // fp absmean scale as Q15 mantissa + exponent
    double v = csdv(s.ln->e1, s.ln->s, s.ln->e2);
    int se = (int)std::floor(std::log2(v)) + 1;
    int sm = (int)std::lround(std::ldexp(v, 15 - se));
    if (sm >= 32768) { sm = 16384; se++; }
    P.ps = (uint32_t)sm | ((uint32_t)(se & 255) << 16);
  }
  if (s.op == NORM_OUT)
    for (int l = 0; l < L; l++) {
      int c = s.g0 + l;
      long gq = std::lround(std::ldexp(csdv(s.g->e1[c], s.g->s[c], s.g->e2[c]), 14));
      put_bits(P.pl, 24 * l, 24, (uint32_t)(gq > 32767 ? 32767 : gq) & 0xffff);
    }
}

// ------------------------------------------------------------------ driver
struct Drv {
  Vxrac_tile* t;
  VerilatedVcdC* vcd = nullptr;
  uint64_t cyc = 0, inv = 0, vcd_left = 0, simt = 0;
  Ports px{2}, pm{2}, pq{8};
  FILE* fs[3] = {nullptr, nullptr, nullptr};   // stim: xrac, m1, int8
  bool cap = false;
  std::deque<std::pair<int32_t*, int32_t*>> pend;

  void tick() {
    apply(t, px);
    if (cap) { px.write(fs[0]); pm.write(fs[1]); pq.write(fs[2]); }
    t->clk = 1; t->eval();
    if (vcd && vcd_left) vcd->dump(simt++);
    if (t->y_valid) {
      if (pend.empty()) throw std::runtime_error("unexpected y_valid");
      auto d = pend.front(); pend.pop_front();
      if (d.first) for (int l = 0; l < L; l++) d.first[l] = lane_of(t->y0, l);
      if (d.second) for (int l = 0; l < L; l++) d.second[l] = lane_of(t->y1, l);
    }
    t->clk = 0; t->eval();
    if (vcd && vcd_left) { vcd->dump(simt++); if (--vcd_left == 0) vcd->flush(); }
    cyc++;
  }
  void issue(const Iss& s, int32_t* y0 = nullptr, int32_t* y1 = nullptr) {
    enc_xrac(px, s);
    if (cap) { enc_m1(pm, s, false); enc_m1(pq, s, true); }
    if (has_out(s.op)) { pend.push_back({y0, y1}); inv++; }
    tick();
    if (cap && s.op == NS_FIN)                // M1/INT8 rsqrt micro-sequence: 4 NOP cycles
      for (int i = 0; i < 4; i++) { pm.op = NOP; pq.op = NOP; pm.write(fs[1]); pq.write(fs[2]); }
    if (cap && (s.op == NORM_OUT || s.op == REC || s.op == ACT)) {   // INT8: requantize for the next matvec
      pq.op = QUANT; pq.ps = 16384u | (26u << 16); pq.write(fs[2]);
    }
  }
  void drain() { Iss n; while (!pend.empty()) issue(n); }
};

static const int32_t ZERO[1024] = {0};

static void mv(Drv& D, const int32_t* x, const Lin& ln, int32_t* out, bool drain = true) {
  for (int g = 0; g < ln.out / L; g++) {
    for (int i = 0; i < ln.in; i++) {
      Iss s; s.op = i ? MV_ACC : MV_CLR; s.x = x[i];
      s.t = &ln.t[(size_t)i * ln.out + g * L]; s.q = &ln.q8[(size_t)i * ln.out + g * L];
      D.issue(s);
    }
    Iss o; o.op = MV_OUT; o.va = ln.hasb ? &ln.b[g * L] : ZERO; o.ln = &ln;
    D.issue(o, out + g * L);
  }
  if (drain) D.drain();
}
static void norm(Drv& D, const int32_t* x, int d, const Gain& G, int32_t* out) {
  for (int i = 0; i < d; i++) { Iss s; s.op = i ? NS_ACC : NS_CLR; s.x = x[i]; D.issue(s); }
  Iss f; f.op = NS_FIN; D.issue(f);
  for (int g = 0; g < d / L; g++) { Iss s; s.op = NORM_OUT; s.va = x + g * L; s.g = &G; s.g0 = g * L; D.issue(s, out + g * L); }
  D.drain();
}
static void lanes(Drv& D, int op, int n, const int32_t* a, const int32_t* b, const int32_t* c, const int32_t* d,
                  int32_t* y0, int32_t* y1 = nullptr) {
  for (int g = 0; g < n / L; g++) {
    Iss s; s.op = op; s.va = a + g * L; s.vb = b ? b + g * L : nullptr; s.vc = c ? c + g * L : nullptr; s.vd = d ? d + g * L : nullptr;
    D.issue(s, y0 + g * L, y1 ? y1 + g * L : nullptr);
  }
  D.drain();
}

// ------------------------------------------------------------------ main
int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  std::string vec = "vec", stim_prefix, vcdf;
  int wb = 0, we = 1, trw = -1, trt = -1; uint64_t vcd_cycles = 2000;
  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(argv[++i]); };
    if (a == "--vec") vec = nx();
    else if (a == "--win-begin") wb = std::stoi(nx());
    else if (a == "--win-end") we = std::stoi(nx());
    else if (a == "--trace-win") trw = std::stoi(nx());
    else if (a == "--trace-tok") trt = std::stoi(nx());
    else if (a == "--stim-prefix") stim_prefix = nx();
    else if (a == "--vcd") vcdf = nx();
    else if (a == "--vcd-cycles") vcd_cycles = std::stoull(nx());
  }
  std::vector<char> mk; Model M = load_model(vec + "/model.bin", mk);
  std::vector<char> tokb = slurp(vec + "/tokens.bin"), tgtb = slurp(vec + "/targets.bin");
  std::vector<char> lgb = slurp(vec + "/golden_logits.bin"), tpb = slurp(vec + "/golden_taps.bin");
  const int T = 256, d = M.d, hid = M.hid, V = M.V;
  const int TAPN = M.nl * (11 * d + 2 * hid) + d + V;
  const int nwin = (int)(tokb.size() / T);
  const int tapw = (int)(tpb.size() / 4 / ((size_t)T * TAPN));
  if (we > nwin) we = nwin;
  const int32_t* GL = (const int32_t*)lgb.data();
  const int32_t* GT = (const int32_t*)tpb.data();

  Vxrac_tile* t = new Vxrac_tile;
  Drv D; D.t = t;
  if (!vcdf.empty()) { Verilated::traceEverOn(true); D.vcd = new VerilatedVcdC; t->trace(D.vcd, 99); D.vcd->open(vcdf.c_str()); }
  t->rst_n = 0; t->clk = 0; t->eval(); t->rst_n = 1; t->eval();

  uint64_t ints = 0, mism = 0, lmism = 0, tmism = 0, tap_tokens = 0;
  double bits = 0;
  const char* first_bad = nullptr; uint64_t first_bad_tok = 0;
  std::vector<int32_t> hs(M.nl * d), h(d), xn(d), f(d), c(d), g(d), o(d), r(d), h1(d), xn2(d), z(hid), ac(hid), r2(d), lg(V);
  auto t0 = std::chrono::steady_clock::now();
  uint64_t c_tok0 = 0;
  for (int w = wb; w < we; w++) {
    std::fill(hs.begin(), hs.end(), 0);
    for (int tt = 0; tt < T; tt++) {
      size_t gi = (size_t)w * T + tt;
      int tok = (uint8_t)tokb[gi];
      const int32_t* tap = (w < tapw) ? GT + gi * TAPN : nullptr;
      if (tap) tap_tokens++;
      auto cmp = [&](const int32_t* got, int n, const char* name) {
        if (!tap) return;
        for (int i = 0; i < n; i++) if (got[i] != tap[i]) { tmism++; mism++; if (!first_bad) { first_bad = name; first_bad_tok = gi; } }
        ints += n; tap += n;
      };
      std::memcpy(h.data(), &M.emb[(size_t)tok * d], d * 4);
      uint64_t c_start = D.cyc;
      for (int li = 0; li < M.nl; li++) {
        const Block& B = M.blk[li];
        int32_t* hl = &hs[li * d];
        bool trace_here = (w == trw && tt == trt && li == 0 && !stim_prefix.empty());
        if (trace_here) {
          const char* sfx[3] = {"_xrac.stim", "_m1.stim", "_int8.stim"};
          for (int k = 0; k < 3; k++) D.fs[k] = fopen((stim_prefix + sfx[k]).c_str(), "w");
          D.cap = true;
          if (D.vcd) D.vcd_left = vcd_cycles;
        }
        norm(D, h.data(), d, B.n1, xn.data());                              cmp(xn.data(), d, "xn1");
        mv(D, xn.data(), B.w[0], f.data(), false);
        mv(D, xn.data(), B.w[1], c.data(), false);
        mv(D, xn.data(), B.w[2], g.data(), true);                           cmp(f.data(), d, "f"); cmp(c.data(), d, "c"); cmp(g.data(), d, "g");
        lanes(D, REC, d, f.data(), c.data(), g.data(), hl, hl, o.data());   cmp(hl, d, "h"); cmp(o.data(), d, "o");
        mv(D, o.data(), B.w[3], r.data());                                  cmp(r.data(), d, "wo");
        lanes(D, ADD, d, h.data(), r.data(), nullptr, nullptr, h1.data());  cmp(h1.data(), d, "h1");
        norm(D, h1.data(), d, B.n2, xn2.data());                            cmp(xn2.data(), d, "xn2");
        mv(D, xn2.data(), B.w[4], z.data());                                cmp(z.data(), hid, "w1");
        lanes(D, ACT, hid, z.data(), nullptr, nullptr, nullptr, ac.data()); cmp(ac.data(), hid, "relu");
        mv(D, ac.data(), B.w[5], r2.data());                                cmp(r2.data(), d, "w2");
        lanes(D, ADD, d, h1.data(), r2.data(), nullptr, nullptr, h.data()); cmp(h.data(), d, "h2");
        if (trace_here) { D.cap = false; for (auto& fp : D.fs) { fclose(fp); fp = nullptr; } }
      }
      norm(D, h.data(), d, M.nf, xn.data());                                cmp(xn.data(), d, "xnf");
      mv(D, xn.data(), M.head, lg.data());                                  cmp(lg.data(), V, "logits(tap)");
      if (w == wb && tt == 0) c_tok0 = D.cyc - c_start;
      const int32_t* gl = GL + gi * V;
      for (int i = 0; i < V; i++) if (lg[i] != gl[i]) { lmism++; mism++; if (!first_bad) { first_bad = "logits"; first_bad_tok = gi; } }
      ints += V;
      double mx = -1e300; for (int i = 0; i < V; i++) mx = std::max(mx, lg[i] / 65536.0);
      double se = 0; for (int i = 0; i < V; i++) se += std::exp(lg[i] / 65536.0 - mx);
      bits += (std::log(se) + mx - lg[(uint8_t)tgtb[gi]] / 65536.0) / std::log(2.0);
    }
  }
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  uint64_t ntok = (uint64_t)(we - wb) * T;
  if (D.vcd) D.vcd->close();
  printf("{\"win_begin\":%d,\"win_end\":%d,\"tokens\":%llu,\"tap_tokens\":%llu,\"cycles\":%llu,\"cycles_per_token\":%llu,"
         "\"invocations\":%llu,\"ints_compared\":%llu,\"mismatches\":%llu,\"tap_mismatches\":%llu,\"logit_mismatches\":%llu,"
         "\"bits\":%.6f,\"bpb_rtl\":%.6f,\"sim_s\":%.1f,\"first_bad\":\"%s\",\"first_bad_tok\":%llu,\"lanes\":%d}\n",
         wb, we, (unsigned long long)ntok, (unsigned long long)tap_tokens, (unsigned long long)D.cyc, (unsigned long long)c_tok0,
         (unsigned long long)D.inv, (unsigned long long)ints, (unsigned long long)mism, (unsigned long long)tmism,
         (unsigned long long)lmism, bits, bits / ntok, secs, first_bad ? first_bad : "", (unsigned long long)first_bad_tok, L);
  delete t;
  return mism ? 1 : 0;
}
