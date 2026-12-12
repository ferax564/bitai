// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Milestone 5A bit-exact Verilator co-simulation of xrac_tile_i8: the full 4-layer d=192 I8 LM (real trained
// lm_I8_s1.pt of tools/bench_m4_int8_shift_deltanet.py) executed token-by-token on real text8 validation
// windows. EVERY arithmetic op (norm, int8 pow2 quantizer, ternary matvec, fixC(+sh) scale, fixR recurrence,
// pow2 gate, ReLU, residual) is done by the RTL tile; the host only moves data. All 17 taps / layer of the
// first --tap-windows windows and the logits of every token are compared bit-for-bit against
// gen_vectors_i8.py (reference: int_forward_v2).
//
//   ./Vxrac_i8_cosim --vec DIR --win-begin A --win-end B [--trace-win W --trace-tok T --stim-prefix P]
//                    [--vcd F --vcd-cycles N]
#include <chrono>
#include <cmath>
#include <cstring>
#include <deque>
#include <stdexcept>
#include "Vxrac_tile_i8.h"
#include "tb_common.h"
#include "verilated_vcd_c.h"

enum { Q8_CLR = 12, Q8_ACC = 13, Q8_FIN = 14, Q8_OUT = 15 };
static inline bool has_out_i8(int op) { return op == MV_OUT || op == NORM_OUT || op == REC || op == ACT || op == ADD || op == Q8_OUT; }

struct Gain { std::vector<int32_t> e1, s, e2; };
struct Lin { int in = 0, out = 0, e1 = 0, s = 0, e2 = 0, hasb = 0; std::vector<int8_t> t; std::vector<int32_t> b; };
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

struct Iss {
  int op = NOP; int32_t x = 0;
  const int8_t* t = nullptr;
  const int32_t *va = nullptr, *vb = nullptr, *vc = nullptr, *vd = nullptr;
  const Gain* g = nullptr; int g0 = 0; const Lin* ln = nullptr;
};
static inline uint32_t scode(int s) { return s > 0 ? 1u : s < 0 ? 2u : 0u; }
static void cpv(std::vector<uint32_t>& d, const int32_t* s) { if (s) for (int l = 0; l < L; l++) d[l] = (uint32_t)s[l]; }

static void enc(Ports& P, const Iss& s) {
  P.op = s.op;
  switch (s.op) {
    case MV_CLR: case MV_ACC:                                   // 1-byte activation SRAM read: 8 live wires
      if (s.x < -127 || s.x > 127) throw std::runtime_error("matvec input not int8");
      P.x = (uint32_t)(uint8_t)(int8_t)s.x;
      for (int l = 0; l < L; l++) put_bits(P.w, 2 * l, 2, scode(s.t[l]));
      break;
    case NS_CLR: case NS_ACC: case Q8_CLR: case Q8_ACC: P.x = (uint32_t)s.x; break;
    case MV_OUT: cpv(P.va, s.va);
      P.ps = (uint32_t)(s.ln->e1 & 255) | ((uint32_t)(s.ln->e2 & 255) << 8) | (scode(s.ln->s) << 16); break;
    case NORM_OUT: cpv(P.va, s.va);
      for (int l = 0; l < L; l++) {
        int c = s.g0 + l;
        put_bits(P.pl, 24 * l, 24, (uint32_t)(s.g->e1[c] & 255) | ((uint32_t)(s.g->e2[c] & 255) << 8) | (scode(s.g->s[c]) << 16));
      }
      break;
    case ACT: case Q8_OUT: cpv(P.va, s.va); break;
    case REC: cpv(P.va, s.va); cpv(P.vb, s.vb); cpv(P.vc, s.vc); cpv(P.vd, s.vd); break;
    case ADD: cpv(P.va, s.va); cpv(P.vb, s.vb); break;
    default: break;
  }
}

struct Drv {
  Vxrac_tile_i8* t;
  VerilatedVcdC* vcd = nullptr;
  uint64_t cyc = 0, inv = 0, vcd_left = 0, simt = 0, ophist[16] = {0};
  Ports px{2};
  FILE* fs = nullptr;
  std::deque<std::pair<int32_t*, int32_t*>> pend;

  void tick() {
    apply(t, px);
    if (fs) px.write(fs);
    ophist[px.op & 15]++;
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
    enc(px, s);
    if (has_out_i8(s.op)) { pend.push_back({y0, y1}); inv++; }
    tick();
  }
  void drain() { Iss n; while (!pend.empty()) issue(n); }
};

static const int32_t ZERO[1024] = {0};

static void mv(Drv& D, const int32_t* x, const Lin& ln, int32_t* out, bool drain = true) {
  for (int g = 0; g < ln.out / L; g++) {
    for (int i = 0; i < ln.in; i++) {
      Iss s; s.op = i ? MV_ACC : MV_CLR; s.x = x[i]; s.t = &ln.t[(size_t)i * ln.out + g * L];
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
static void q8(Drv& D, const int32_t* x, int n, int32_t* out) {     // pow2 int8 quantizer, all in RTL
  for (int i = 0; i < n; i++) { Iss s; s.op = i ? Q8_ACC : Q8_CLR; s.x = x[i]; D.issue(s); }
  Iss f; f.op = Q8_FIN; D.issue(f);
  for (int g = 0; g < n / L; g++) { Iss s; s.op = Q8_OUT; s.va = x + g * L; D.issue(s, out + g * L); }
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

int main(int argc, char** argv) {
  Verilated::commandArgs(argc, argv);
  std::string vec = "vec_i8", stim_prefix, vcdf;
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
  const int TAPN = M.nl * (14 * d + 3 * hid) + 2 * d + V;
  const int nwin = (int)(tokb.size() / T);
  const int tapw = (int)(tpb.size() / 4 / ((size_t)T * TAPN));
  if (we > nwin) we = nwin;
  const int32_t* GL = (const int32_t*)lgb.data();
  const int32_t* GT = (const int32_t*)tpb.data();

  Vxrac_tile_i8* t = new Vxrac_tile_i8;
  Drv D; D.t = t;
  if (!vcdf.empty()) { Verilated::traceEverOn(true); D.vcd = new VerilatedVcdC; t->trace(D.vcd, 99); D.vcd->open(vcdf.c_str()); }
  t->rst_n = 0; t->clk = 0; t->eval(); t->rst_n = 1; t->eval();

  uint64_t ints = 0, mism = 0, lmism = 0, tmism = 0, tap_tokens = 0;
  double bits = 0;
  const char* first_bad = nullptr; uint64_t first_bad_tok = 0;
  std::vector<int32_t> hs(M.nl * d), h(d), xn(d), xq(d), f(d), c(d), g(d), o(d), oq(d), r(d), h1(d), xn2(d), xq2(d),
      z(hid), ac(hid), aq(hid), r2(d), lg(V);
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
          D.fs = fopen((stim_prefix + "_xrac_i8.stim").c_str(), "w");
          if (D.vcd) D.vcd_left = vcd_cycles;
        }
        norm(D, h.data(), d, B.n1, xn.data());                              cmp(xn.data(), d, "xn1");
        q8(D, xn.data(), d, xq.data());                                     cmp(xq.data(), d, "q_xn1");
        mv(D, xq.data(), B.w[0], f.data(), false);
        mv(D, xq.data(), B.w[1], c.data(), false);
        mv(D, xq.data(), B.w[2], g.data(), true);                           cmp(f.data(), d, "f"); cmp(c.data(), d, "c"); cmp(g.data(), d, "g");
        lanes(D, REC, d, f.data(), c.data(), g.data(), hl, hl, o.data());   cmp(hl, d, "h"); cmp(o.data(), d, "o");
        q8(D, o.data(), d, oq.data());                                      cmp(oq.data(), d, "q_o");
        mv(D, oq.data(), B.w[3], r.data());                                 cmp(r.data(), d, "wo");
        lanes(D, ADD, d, h.data(), r.data(), nullptr, nullptr, h1.data());  cmp(h1.data(), d, "h1");
        norm(D, h1.data(), d, B.n2, xn2.data());                            cmp(xn2.data(), d, "xn2");
        q8(D, xn2.data(), d, xq2.data());                                   cmp(xq2.data(), d, "q_xn2");
        mv(D, xq2.data(), B.w[4], z.data());                                cmp(z.data(), hid, "w1");
        lanes(D, ACT, hid, z.data(), nullptr, nullptr, nullptr, ac.data()); cmp(ac.data(), hid, "relu");
        q8(D, ac.data(), hid, aq.data());                                   cmp(aq.data(), hid, "q_relu");
        mv(D, aq.data(), B.w[5], r2.data());                                cmp(r2.data(), d, "w2");
        lanes(D, ADD, d, h1.data(), r2.data(), nullptr, nullptr, h.data()); cmp(h.data(), d, "h2");
        if (trace_here) { fclose(D.fs); D.fs = nullptr; }
      }
      norm(D, h.data(), d, M.nf, xn.data());                                cmp(xn.data(), d, "xnf");
      q8(D, xn.data(), d, xq.data());                                       cmp(xq.data(), d, "q_nf");
      mv(D, xq.data(), M.head, lg.data());                                  cmp(lg.data(), V, "logits(tap)");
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
         "\"bits\":%.6f,\"bpb_rtl\":%.6f,\"sim_s\":%.1f,\"first_bad\":\"%s\",\"first_bad_tok\":%llu,\"lanes\":%d,\"op_hist\":[",
         wb, we, (unsigned long long)ntok, (unsigned long long)tap_tokens, (unsigned long long)D.cyc, (unsigned long long)c_tok0,
         (unsigned long long)D.inv, (unsigned long long)ints, (unsigned long long)mism, (unsigned long long)tmism,
         (unsigned long long)lmism, bits, bits / ntok, secs, first_bad ? first_bad : "", (unsigned long long)first_bad_tok, L);
  for (int i = 0; i < 16; i++) printf("%s%llu", i ? "," : "", (unsigned long long)D.ophist[i]);
  printf("]}\n");
  delete t;
  return mism ? 1 : 0;
}
