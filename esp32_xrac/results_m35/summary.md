| Demo B engine | ISA | footprint B (text+rodata+data+bss) | .bss B | stack B | weights/token | instr/token (exact) | instr/weight | vs BRANCH | exact-match 500 | exact unseen-pair 125 | valid JSON | hw mul in ELF | est. C3 tok/s @160 MHz, CPI 1.0 / 1.5 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| XRAC-BRANCH | rv32i2p1_c2p0 | 137,310 | 5,652 | 276 | 409,600 | 2,531,470 | 6.180 | 1.00x | 99.2% | 99.2% | 100% | 0 | 63 / 42 |
| XRAC-LUT16 | rv32i2p1_c2p0 | 139,702 | 7,696 | 380 | 409,600 | 1,395,859 | 3.408 | 1.81x | 99.2% | 99.2% | 100% | 0 | 115 / 76 |
| XRAC-LUT81 | rv32i2p1_c2p0 | 148,734 | 16,016 | 440 | 409,600 | 903,139 | 2.205 | 2.80x | 99.2% | 99.2% | 100% | 0 | 177 / 118 |
| INT8-GRU d=76 | rv32i2p1_m2p0_c2p0_zmmul1p0 | 134,940 | 2,960 | 292 | 113,696 | 599,824 | 5.276 | 4.22x | 53.2% | 47.2% | 100% | 13 | 267 / 178 |
| INT8-GRU d=128 | rv32i2p1_m2p0_c2p0_zmmul1p0 | 343,936 | 4,624 | 292 | 311,296 | 1,575,949 | 5.063 | 1.61x | 91.2% | 91.2% | 100% | 13 | 102 / 68 |

| Demo A (text8, d=192) | footprint B | .bss B | instr/token | instr/trit | vs BRANCH | build instr (d inputs) | matvec instr/trit (d x d, table reused) |
|---|---|---|---|---|---|---|
| XRAC-BRANCH | 349,336 | 9,492 | 7,466,992 | 6.077 | 1.00x | 0 | 6.019 |
| XRAC-LUT16 | 352,754 | 12,560 | 3,982,805 | 3.241 | 1.87x | 1,652 | 3.148 |
| XRAC-LUT81 | 365,946 | 25,040 | 2,405,342 | 1.957 | 3.10x | 10,649 | 1.710 |

| Demo B micro (layer-0 wf, 128x128) | table build instr | matvec instr (table reused) | matvec instr/trit |
|---|---|---|---|
| XRAC-BRANCH | 0 | 99,852 | 6.094 |
| XRAC-LUT16 | 1,108 | 53,323 | 3.255 |
| XRAC-LUT81 | 7,113 | 29,771 | 1.817 |
