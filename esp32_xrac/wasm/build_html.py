#!/usr/bin/env python3
# Copyright 2026 BitAi Contributors
# SPDX-License-Identifier: Apache-2.0
"""python3 build_html.py smarthome.wasm index.template.html index.html -> single file, wasm inlined as base64."""
import base64
import sys

wasm, tpl, out = sys.argv[1:4]
b = open(wasm, "rb").read()
assert b[:4] == b"\0asm"
html = open(tpl).read()
assert html.count("__WASM_B64__") == 1 and html.count("__WASM_BYTES__") == 1
html = html.replace("__WASM_B64__", base64.b64encode(b).decode()).replace("__WASM_BYTES__", f"{len(b):,}")
open(out, "w").write(html)
print(f"index.html: {len(html.encode()):,} bytes (wasm {len(b):,} bytes inlined as base64)")
