# Changelog

## 2.10.1-r0.1.0 (unreleased draft)

Release names give the Radiance release first, then the pack's own version: 2.10.1-r0.1.0 is the
pack's first release, for Radiance 2.10.1.

First release. Plugins for unmodified stock Radiance 2.10.1 (`stilldeadcode/radiance:2.10.1`,
plugin ABI 51), built against the SDK in that image. Mount the directory ahead of the image's
(`radiance-home: /plugins:/opt/radiance/share/radiance`); nothing in the image is changed.

### Added

- `architectures/gguf_exact.so`: serves dense llama-family GGUFs (llama.cpp's `llama` and
  `qwen3` architectures: Llama 3.x, Mistral, Qwen3 dense) from the file's own blocks. It claims
  containers stamped `quantization_config.quant_method=gguf_exact`, so stock's own plugins are
  never shadowed. It reads llama.cpp's tensor names, a tied or separate head, fused or separate
  q|k|v, Llama 3 rotary scaling, and q|k|v (gate|up) parts of different block types (each part
  its own GEMM; llama.cpp's Q4_K_M keeps some layers' attn_v at q6_K). Such parts are looked up
  before the fused name, so stock `rad-convert` plans them without a recipe. Each residual add is
  folded into the norm after it (one `add_rmsnorm` launch, byte-identical to the pair), and the
  decode step's launches are chained.
- `kernels/ggx_r4d.so`: the GGUF block ops (`gemm_nt_ggml`, `moe_gemm_ggml`,
  `logits_gemm_ggml`, `embed_lookup_ggml`) on RDNA4 (gfx1201) for 21 block types, from the
  author's libr4d series: 14 block types stock does not read (q4_0, q4_1, q5_0, q5_1, q4_K, q2_K,
  q3_K, iq4_xs, iq2_xs, iq2_s, iq3_s, iq1_m, q2_0, q1_0), `[rows..., K]` inputs, and a one-row
  Q4_K / Q6_K decode GEMV that applies each sub-block's scale to its partial sum
  (`R4D_GG_K1=0` turns it off).
- `kernels/ggx_host.so`: the same ops on the host (stock libref's GGUF kernels) for the 14 types
  stock does not rebuild, for the host backend and as the oracle of tools.
- `tools/gguf-exact-convert.py`: runs stock `rad-convert` with the `--set` keys a GGUF needs:
  the `gguf_exact` stamp, Llama 3 rotary scaling recovered from `rope_freqs.weight`, the file's
  sampling defaults; refuses block types stock does not import, and SentencePiece vocabularies
  without merges unless a `tokenizer.json` is given.
- `examples/serve-docker.sh`: serve a container on the stock image with the pack mounted, with
  `RADIANCE_DS41_CHAIN=1` (same output, faster decode; see the README).
- Host tests (`ctest -L host`): every engine symbol a plugin needs is exported by the stock
  binaries (and the device library's HIP symbols bind to the image's libamdhip64.so.7); the
  kernel libraries' row tables and ggx_r4d's chain rule; the converter wrapper's GGUF reader,
  Llama 3 recovery and refusals.

### Known limits

- Block types: what stock `rad-convert` 2.10.1 imports without a recipe (q8_0, q4_K, q6_K,
  q5_1, iq2_xxs; f32 and bf16 kept). Files with q5_K, q5_0, q4_0, iq4_nl ... tensors are refused
  by tensor name.
- Qwen4 GGUFs: the next release (r0.2.0). They need converter fixes in Radiance itself.
- Mistral v0.3 and other SentencePiece GGUFs need the model's `tokenizer.json` for text prompts.
- gfx1201 (RDNA4) only; one card (tp 1).
