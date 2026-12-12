import sys
p = sys.argv[1]
s = open(p).read()
anchor = "    if (tensor->op == GGML_OP_NONE || ggml_is_empty(tensor)) {\n        return;\n    }\n"
assert s.count(anchor) == 1
patch = anchor + r'''
    {   // T2-A timing-only ablation: T2A_SKIP="gdn,conv,attn,head,proj" skips those ops (outputs left stale).
        static int t2a_mask = -1;
        if (t2a_mask < 0) {
            const char * e = getenv("T2A_SKIP"); int m = 0;
            if (e) { m |= strstr(e, "gdn") ? 1 : 0; m |= strstr(e, "conv") ? 2 : 0; m |= strstr(e, "attn") ? 4 : 0;
                     m |= strstr(e, "head") ? 8 : 0; m |= strstr(e, "proj") ? 16 : 0; }
            t2a_mask = m;
        }
        if (t2a_mask) {
            const int op = tensor->op;
            const int is_mm = op == GGML_OP_MUL_MAT || op == GGML_OP_MUL_MAT_ID;
            const int is_head = op == GGML_OP_MUL_MAT && strcmp(tensor->name, "result_output") == 0;
            if (((t2a_mask & 1) && op == GGML_OP_GATED_DELTA_NET) || ((t2a_mask & 2) && op == GGML_OP_SSM_CONV) ||
                ((t2a_mask & 4) && op == GGML_OP_FLASH_ATTN_EXT) || ((t2a_mask & 8) && is_head) ||
                ((t2a_mask & 16) && is_mm && !is_head)) {
                return;
            }
        }
    }
'''
s = s.replace(anchor, patch)
if "#include <string.h>" not in s:
    s = "#include <string.h>\n" + s
open(p, "w").write(s)
print("patched")
