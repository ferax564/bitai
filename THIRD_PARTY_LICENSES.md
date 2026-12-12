# Third-party licenses

BitAi does not redistribute the model weights or the upstream runtime
binaries. The Escha MLX implementation interoperates with separately
downloaded components:

| Component | License | Source |
|---|---|---|
| Escha-W2 model weights | Apache-2.0 | <https://huggingface.co/EschaLabs/Qwen3.6-35B-A3B-Escha-W2> |
| Escha Runtime | Apache-2.0, with its own third-party inventory | <https://huggingface.co/EschaLabs/escha-runtime-qwen3moe> |
| Qwen3.6-35B-A3B | Apache-2.0 | <https://huggingface.co/Qwen/Qwen3.6-35B-A3B> |
| MLX | MIT | <https://github.com/ml-explore/mlx> |
| MLX-LM | MIT | <https://github.com/ml-explore/mlx-lm> |

The complete Apache License, Version 2.0 is included in [`LICENSE`](LICENSE).
When redistributing upstream components rather than downloading them
separately, include the license and notice files shipped by those components.
