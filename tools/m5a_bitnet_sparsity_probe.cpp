// Copyright 2026 BitAi Contributors
// SPDX-License-Identifier: Apache-2.0
// Milestone 5A: ReLU^2 sparsity probe for microsoft/BitNet (bitnet.cpp) BitNet-b1.58-2B-4T.
// Drop-in replacement for 3rdparty/llama.cpp/examples/eval-callback/eval-callback.cpp (builds as
// llama-eval-callback). The graph callback asks ONLY for the tensors named "ffn_sub_norm-<il>" = the exact
// f32 input of ffn_down (src/models/bitnet.cpp: relu(gate)^2 * up -> ffn_sub_norm -> ffn_down), and for each
// token row records:
//   zero_exact : #elements == 0.0f                      (what a float sparse kernel can skip)
//   zero_q8    : #elements whose I8_S code is 0          (quantize_row_i8_s: round(x * 127/amax) == 0;
//                                                         what the int8 I2_S kernel actually multiplies by 0)
// One JSON line per (ubatch, layer) to $M5A_STATS; optional raw I8_S rows (int8[n_ff] + float scale +
// int32 sum per row, exactly quantize_row_i8_s) to $M5A_DUMP for kernel replay.
#include "arg.h"
#include "common.h"
#include "log.h"
#include "llama.h"
#include "ggml.h"

#include <clocale>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static FILE * g_stats = nullptr;
static FILE * g_dump = nullptr;
static int g_ubatch = -1, g_last_layer = 1 << 30;

static bool m5a_cb(struct ggml_tensor * t, bool ask, void * /*user*/) {
    const bool want = strncmp(t->name, "ffn_sub_norm-", 13) == 0;
    if (ask) return want;
    if (!want || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return true;
    const int il = atoi(t->name + 13);
    if (il <= g_last_layer) g_ubatch++;
    g_last_layer = il;
    const int64_t n = t->ne[0], rows = ggml_nrows(t);
    const float * x = (const float *) t->data;        // CPU backend: host memory
    std::vector<int8_t> q(n);
    fprintf(g_stats, "{\"ubatch\":%d,\"layer\":%d,\"n_ff\":%lld,\"rows\":%lld,\"zero_exact\":[", g_ubatch, il, (long long) n, (long long) rows);
    std::string zq = "", amx = "";
    for (int64_t r = 0; r < rows; r++) {
        const float * xr = x + r * n;
        float amax = 0.0f;
        int64_t z = 0;
        for (int64_t i = 0; i < n; i++) { amax = fmaxf(amax, fabsf(xr[i])); z += xr[i] == 0.0f; }
        const float s = amax > 0.0f ? 127.0f / amax : 0.0f;    // identical to quantize_row_i8_s
        int64_t z8 = 0; int32_t sum = 0;
        for (int64_t i = 0; i < n; i++) {
            int v = (int) roundf(xr[i] * s);
            v = v > 127 ? 127 : v < -128 ? -128 : v;
            q[i] = (int8_t) v; z8 += v == 0; sum += v;
        }
        fprintf(g_stats, "%s%lld", r ? "," : "", (long long) z);
        zq += (r ? "," : "") + std::to_string(z8);
        char b[32]; snprintf(b, sizeof b, "%s%.6g", r ? "," : "", amax); amx += b;
        if (g_dump) { fwrite(q.data(), 1, n, g_dump); fwrite(&s, 4, 1, g_dump); fwrite(&sum, 4, 1, g_dump); }
    }
    fprintf(g_stats, "],\"zero_q8\":[%s],\"amax\":[%s]}\n", zq.c_str(), amx.c_str());
    return true;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    common_params params;
    common_init();
    if (!common_params_parse(argc, argv, params, LLAMA_EXAMPLE_COMMON)) return 1;
    const char * sp = getenv("M5A_STATS");
    const char * dp = getenv("M5A_DUMP");
    g_stats = fopen(sp ? sp : "m5a_sparsity.jsonl", "w");
    if (dp) g_dump = fopen(dp, "wb");
    llama_backend_init();
    llama_numa_init(params.numa);
    params.cb_eval = m5a_cb;
    params.cb_eval_user_data = nullptr;
    params.warmup = false;
    auto llama_init = common_init_from_params(params);
    auto * model = llama_init->model();
    auto * ctx   = llama_init->context();
    if (model == nullptr || ctx == nullptr) { LOG_ERR("failed to init\n"); return 1; }
    const llama_vocab * vocab = llama_model_get_vocab(model);
    std::vector<llama_token> tokens = common_tokenize(ctx, params.prompt, llama_vocab_get_add_bos(vocab), true);
    LOG_INF("m5a probe: %zu prompt tokens\n", tokens.size());
    // request outputs for EVERY token: otherwise the last layer only computes the final row (inp_out_ids)
    llama_batch batch = llama_batch_init((int32_t) tokens.size(), 0, 1);
    for (size_t i = 0; i < tokens.size(); i++) common_batch_add(batch, tokens[i], (llama_pos) i, {0}, true);
    if (tokens.empty() || llama_decode(ctx, batch)) { LOG_ERR("eval failed\n"); return 1; }
    llama_batch_free(batch);
    fprintf(stderr, "M5A_TOKENS %zu\n", tokens.size());
    fclose(g_stats);
    if (g_dump) fclose(g_dump);
    llama_backend_free();
    return 0;
}
