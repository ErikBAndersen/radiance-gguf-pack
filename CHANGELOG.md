# Changelog

## 2.14.0-r0.1.0 (2026-12-29)

The pack for Radiance 2.14.0 (commit 9de96b5f, plugin ABI 54). It is the first release since 2.10.1-r0.1.0. The ports to
2.11.0, 2.12.1 and 2.13.0 in between were never released, so what is new here is this entry and the 2.13.0 draft below:
**Qwen4 GGUFs, all 21 block types the pack has kernels for (before: only those stock `rad-convert` imports), and files written by a
current llama.cpp.**

### Measured on a card

On the official image `stilldeadcode/radiance:2.14.0`, one R9700, 2026-12-29, against llama.cpp d106dbe71 (docs/RESULTS.md):

- **Writing against the faster of llama.cpp's HIP and Vulkan backends, same file:** Qwen4-35B-A3B UD-Q4_K_XL 121 against 77 tok/s
  (1.57x), Mistral-7B Q4_K_M 115 against 111 (1.04x), Llama-3.2-1B Q4_K_M 444 against 350 (1.27x).
- **Reading a 16K prompt:** 2.3x, 1.45x and 1.7x.
- **Slower in one case:** Llama-3.2-1B after a 16K prompt writes 82 tok/s against 261. Stock Radiance has no writing kernel for attention
  heads 64 wide.
- **Same answers:** top-1 agreement with llama.cpp HIP 99.61% (Mistral) and 99.32% (Llama), KL 0.00028 and 0.00034 at 1024 positions.
  All 16 prompts split into the same token ids.
- **Same output chained and not chained,** bit for bit, on all three files.

### Changed

- **Llama files under the release's names.** Stock's reader since 2.14.0
  ([#1746](https://codeberg.org/StillDeadcode/radiance/pulls/1746)) presents a llama GGUF as the release it
  was converted from: that release's tensor names, and the rows of `attn_q` and `attn_k` back in its rotary
  order (llama.cpp's converter interleaves each head's two halves). `gguf_exact` asks for those names and
  rotates the pairs `j` and `j + head_dim / 2` where it paired neighbours before; `ggx` picks the same rows
  out of the file. Every block is still the file's own, a whole row of q or k has moved. The attention's
  sums run in another order, and with bf16 activations that changes the rounding of everything after them, so the
  output is not bit-equal to the 2.13.0 draft's. It is as exact: against the same graph computed in f32 from the file's
  weights (4 short texts, CPU backend), the mean KL is 0.00087 (2.13.0 draft) and 0.00083 (this one) on SmolLM2-135M
  Q4_K_M, 0.00018 and 0.00019 on Llama-3.2-1B Q4_K_M. A qwen3 file gives the same output bit for bit.
- **Containers of earlier versions of the pack still serve.** A llama container written from now on names its
  token table `model.embed_tokens.weight`; one that holds `token_embd.weight` has the file's row order, and
  is served with the rotary it was written for. Containers of the 2.13.0 draft gave the same output on this version
  (SmolLM2-135M and Llama-3.2-1B, CPU backend).
- A llama GGUF that states a sliding window shorter than its context is refused by name. Stock 2.14.0 calls it
  `mistral` and leaves it in llama.cpp's names and row order. The 2.13.0 draft served it over all positions, as llama.cpp
  does; with the key set to 0 in a copy of the file the pack still does.
- `gguf_exact_qwen4` rebased on 2.14.0's `qwen4exp_fp8`.
- `examples/serve-docker.sh` runs the server as you. Since 2.14.0 the stock image runs as a user of its own, which could not read the
  script's configuration file.
- `tools/build.sh` also takes the FFmpeg libraries from the stock image, which stock's tools link since 2.14.0; the conversion test needs them.
- `ggx` writes q1_0 and q2_0 too (21 block types): stock's converter decodes them since 2.14.0
  ([#1744](https://codeberg.org/StillDeadcode/radiance/pulls/1744),
  [#1747](https://codeberg.org/StillDeadcode/radiance/pulls/1747)).
- `gguf_exact` refuses a file with `prism.hadamard.*` keys; its weights are stored in a rotated basis.
- Plugin ABI 54; the version strings and the default image say 2.14.0. The vendored copies are taken from 2.14.0 or merged with it
  (`radiance-target.json`, file by file). From its GGUF kernels two changes are taken: no prefetch past a weight's last row, and the operand types that newer HIP compilers ask for (`RAD_HIP_STRICT_BUILTINS`).
  Its other changes to them (Q4_K and Q5_1, which the pack had, and how many work groups a launch gets) are left out: the pack's kernels are the measured ones.

### Removed, because stock 2.14.0 does it

- From `tools/gguf-exact-convert.py`: Llama 3's rotary scaling recovered from `rope_freqs.weight`, the mapping
  of `general.sampling.*`, the MTP block's count, and the refusal of a SentencePiece vocabulary whose scores give the merges.
  On Llama-3.2-1B the rotary keys come out the same; the sampling defaults are the same numbers, printed with six
  digits (`0.95`) where the script wrote the file's f32 (`0.949999988079071`).
- From `gguf_exact`, for llama files: the questions about biases, a fused `attn_qkv` and
  `rope_freqs.weight`. Stock's reader refuses the first two and reads the third. **Llama files with a fused
  `attn_qkv` were served before and are refused now.**
- From `gguf_exact_qwen4`: the MTP block's fused `eh_proj` and `hc_*_down_inject`, which stock's reader now cuts
  itself.
- From `ggx`: its list of the types stock can decode; that is now every type the pack has planes for.

### Not changed, but relevant

- Stock 2.14.0 still refuses files that state four dimensions for every tensor (llama.cpp since 15 December
  2026), so the wrapper still converts a copy.
- Stock's kernel libraries serve q4_K and q5_1 since 2.14.0. The pack's rows for both stay: they come first and keep the
  output what it was.
- Stock `rad-convert` imports q5_K without a recipe since 2.14.0, beside q8_0, q4_K, q6_K, q5_1 and iq2_xxs.

## 2.13.0-r0.1.0 (draft, never released)

The pack ported from Radiance 2.12.1 to Radiance 2.13.0 (commit fdf733d9, plugin ABI 53), and Qwen4
GGUFs added. The 2.11.0 and 2.12.1 ports below were never released, so
this entry follows from 2.10.1-r0.1.0 through them. It was built and its host tests run against an SDK
installed from a source build of the unmodified v2.13.0 tree (gfx1201, FFmpeg off), because no
stock 2.13.0 image was at hand; `tools/build.sh` still takes the SDK from the stock image by
default, and a build against that image is the one to release.

### Measured on a card

Qwen4-35B-A3B UD-Q4_K_XL, one R9700, 2026-12-23, the pack at e92f8415 on the source build above laid
over the 2.12.0 release image, against the fork build the pack's code comes from (README source [6]):

- **Same output.** Greedy text and top-10 logprobs bit-equal at 1024 of 1024 positions (16 prompts x 64
  tokens), with both builds on the same kernel paths and with each as it ships; also with
  `RADIANCE_GGML_CHAIN=1` and with MTP at 2 drafts, against the pack without them.
- **Same speed.** Decode 111.9 / 112.1 tok/s against 112.2 / 112.0; prefill at 16K tokens 7161 / 7193
  against 7205 / 7197.
- **Chained:** 118.5 tok/s against the fork's 121.6, one server each. The fork also chains two of
  stock's own rows. **MTP with 2 drafts:** 118.8 against 118.9, one server each.
- The container was written by stock `rad-convert` with the importer below, and holds the plane bytes of
  the fork's container in all 21,815 weights both name (six names differ: the MTP block's down and
  inject matrices are fused in one container and apart in the other).

Mistral-7B-Instruct-v0.3 and Llama-3.2-1B-Instruct Q4_K_M, one R9700, 2026-12-27, the same plugins
against llama.cpp HIP 1f48d0c2d (README source [9]):

- **Faster than llama.cpp on the same file:** 115.8 / 114.7 tok/s against 105.0 / 104.9 (1.10x), and
  451.3 / 454.0 against 311.0 / 305.2 (1.47x).
- **Same answers:** top-1 agreement 99.32% and 99.02%, KL 0.00027 and 0.00033 at 1024 positions.
- **Same output chained and unchained,** bit for bit, on both files.

### Not measured on 2.13.0

- Any comparison of the Qwen4 rows with llama.cpp or with a native container on this release, and their KL.
- Prompt reading on Mistral-7B and Llama-3.2-1B.
- The official image `stilldeadcode/radiance:2.13.0`: neither a build against its SDK nor a run on it.
- More than one request at a time, contexts beyond 16K tokens of prompt, Qwen3.8-Flash-Next, qwen3.

### Added

- **A line at startup** in both plugins: serving a GGUF's own blocks is for comparing engines and for models
  with no native container yet, a native container is faster, and how to make one.
- **Qwen4 GGUFs** (`gguf_exact_qwen4`, `arch/gguf_exact_qwen4/`): stock's `qwen4exp_fp8` with the series'
  serving of a GGUF's own blocks, against stock 2.13.0 with no core change. Three things the series
  did in Radiance itself are done in the pack: a fused `hc_*_down_inject` is one weight issued as two
  runs of rows; an `ssm_out` whose blocks span two value heads goes behind `unit_transpose`, an op the
  pack's kernel libraries export the schema of; and an n-gram table of packed codes (Q5_0) is read by
  a row of the pack's under stock's `embed_lookup_planes`, which stock's row declines.
- `ggx` reads `qwen4exp` files and splits (the other parts beside the first), and resolves the names
  that plugin declares. `tools/gguf-exact-convert.py` takes `qwen4exp`, splits, `--table FILE` and
  `--no-mtp`.
- **Q4_K kernels** from the author's Muse Glimmer branch, merged into the vendored GGUF kernel beside
  the block types it had: the bf16 WMMA at up to 48 rows from a crossover, multi-row forms, prefill
  windows of 3 and 4 rows. `RADIANCE_GG_Q4K_WMMA=0 RADIANCE_GG_Q4K_WM_MT=3 R4D_GG_K1=0` gives the
  series' bits. The Q5_K and Q6_K word decoders and the half-wave one-token row are in too.
- `RADIANCE_GGML_CHAIN=1` chains the GGUF rows of both bands (off by default).
- Tests: `ctest -L emu` (the vendored card kernels on a host SIMT emulator, against the definitions and
  against outputs recorded from the series' kernels), `qwen4_graph_test` (the declared graph linted at
  the Qwen4-35B-A3B and Flash-Next shapes; needs `GGUF_PACK_RADIANCE_SRC`), and qwen4exp cases in
  `ggx_import` and `gguf_exact_convert`.
- **The importer quantiser `ggx`** (`quantizers/ggx_import.so`, `quant/ggx_import/`). Stock
  `rad-convert` writes a GGUF tensor's blocks as their planes by itself for q8_0, q4_K, q6_K, q5_1
  and iq2_xxs only; with the rule `--quant '*=ggx:src=FILE.gguf'` the pack now writes the file's
  own blocks as their planes for q4_0, q4_1, q5_0, q2_K, q3_K, q5_K, iq4_nl, iq4_xs, iq2_xs,
  iq2_s, iq3_xxs, iq3_s, iq1_s and iq1_m too (and for stock's five, with the same planes). Nothing
  is quantised: the f32 `rad-convert` hands over is a check against the pack's dequantisation of
  the same blocks, and a weight that fails it is refused by name. It reads the GGUF's header and
  tensor table itself (`ggx_gguf.h`, versions 2 and 3) and finds a weight's tensors by the names `gguf_exact` declares (`ggx_names.h`: fused
  q|k|v and gate|up, their parts, a tied head, the plugin's probes).
- **GGUFs of a current llama.cpp.** Since 70c67e1cf (15 December 2026) `llama-quantize` and `gguf-split`
  state four dimensions for every tensor, a vector as `[n, 1, 1, 1]`. The wrapper refused a Llama 3
  file written so (`rope_freqs.weight is not a 1-d f32 tensor`), and stock 2.13.0 refuses the
  shapes (seen with a llama, a Qwen4 and a Ling 3.0 file). The wrapper now reads them and hands `rad-convert` a copy that states each tensor's own
  dimensions; the copy is removed afterwards. `ggx` reads such a file too. Llama-3.2-1B Q8_0 written
  both ways gives the same planes in all 99 weights. On the host only; none was served.
- `tools/gguf-exact-convert.py` adds that rule by itself when a tensor needs it (`--importer
  auto|always|never`), and no longer refuses such files. `gguf_exact`'s refusal of a tensor
  converted without the rule now names the rule.
- Host tests: `ggx_import` (the plugin loaded with dlopen and driven as `rad-convert` drives a
  quantiser: for each of the 19 types the planes it writes pack back to the file's bytes; names,
  declines, refusals, the f32 check) and `ggx_convert` (stock `rad-convert` with the pack on a
  small llama GGUF written by the test, holding all 19 types: every weight `ggx` wrote is the
  GGUF's blocks byte for byte; a file of stock's five types gives the same planes with and without
  the rule; a rule naming another file stops the conversion).
- **Not covered, and why:** q1_0, q2_0, tq1_0, tq2_0, mxfp4 and nvfp4. Stock `rad-convert` 2.13.0
  has no dequantiser for them (`libquant/lq_ggml_dequant.cpp`) and reads a weight's values before
  it calls a quantiser (`core/format/quantise.cpp`), so no plugin is reached for such a tensor.
  The pack's card kernels read q1_0 and q2_0; those files still need a converter change upstream
  or the fork.
- **On a card** the importer's q4_K, q5_K, q6_K, q8_0 and iq4_nl planes have been served (Qwen4, above).
  Its other 14 types are held to the file's bytes on the host only.

### Changed

- Plugin ABI 53: `find_package(radiance 53)` and the ABI check in `CMakeLists.txt`, the ABI the
  kernel-row test expects, `radiance_abi` in the release manifest. 2.13.0's ABI changes are new
  layout rows (control vectors, a tool-call channel, a video-generation continuation), one new op
  (`flow_sampler`) and one new parameter (`logit_bias`); none is in an op, a row or a structure the
  pack's plugins declare or fill, so no pack source changed for it beyond the number.
- The version strings, the default image of `tools/build.sh`, `tools/gguf-exact-convert.py`,
  `tools/package-release.sh` and `examples/serve-docker.sh`, and the text that names the stock
  release, now say 2.13.0.
- `vendor/radiance/arch/rad_linear.h` rebased on 2.13.0's (a three-way merge from 2.12.1's, no
  conflict markers). 2.13.0 took out `LinearQ`'s plain bf16 view of a LoRA-adapted weight (79 lines
  net); the pack's mixed-type parts and add_rmsnorm fold are kept. One line of the pack's
  mixed-parts branch cleared the member that went with that view and was removed by hand.
- Re-vendored from 2.13.0 where upstream changed and the pack has no change in the file:
  `libref/ref_ops.h`, `libr4d/r4d.h`, `libr4d/r4d_plugin.h`. Every other vendored file is
  byte-identical upstream between 2.12.1 and 2.13.0 (`radiance-target.json` says so file by file).
- `ggx_r4d`'s `rad_plugin_open` returns at once where `/dev/kfd` cannot be opened for reading and
  writing, as stock libr4d's does since 2.13.0.
- `LICENSES/NOTICE-radiance` is Radiance 2.13.0's NOTICE; `NOTICE` names 2.13.0.

### Not changed, but relevant

- **This release is for 2.13.0 only, and the next Radiance release needs more than a rebuild.** Upstream has
  accepted a reader for llama and gemma3 GGUFs
  ([#1746](https://codeberg.org/StillDeadcode/radiance/pulls/1746)), which gives the file's tensors the
  model release's names whatever the container's stamp. `gguf_exact` asks for llama.cpp's names: with a
  `rad-convert` built from that pull request it stops at `blk.0.attn_qkv.part0.weight` on
  Llama-3.2-1B and writes nothing.
- The wrapper's messages about SentencePiece vocabularies ("BPE over single characters") describe
  Radiance before 2.12.0. Stock has derived the merges from the pieces' scores since then (#1559).
- 2.13.0 changes no GGUF kernel row, no GGUF op schema and nothing in libquant. Stock
  `rad-convert` 2.13.0 still imports only q8_0, q4_K, q6_K, q5_1 and iq2_xxs as planes without a
  recipe.

## 2.12.1-r0.1.0 (DRAFT, unreleased)

The pack ported from Radiance 2.11.0 to Radiance 2.12.1 (commit 60883f88). The plugin ABI is 52 in
2.11.0, 2.12.0 and 2.12.1, so no pack source changed for the ABI. What the pack serves is
unchanged; this entry is the port. The 2.11.0 port below was never released, so this entry follows
from 2.10.1-r0.1.0 through it. **Card results for 2.12.1 (speed, fidelity) are pending: nothing
here was measured on a card.**

### Changed

- The version strings, the default image of `tools/build.sh`, `tools/gguf-exact-convert.py`,
  `tools/package-release.sh` and `examples/serve-docker.sh`, and the text that names the stock
  release, now say 2.12.1.
- `vendor/radiance/arch/rad_linear.h` rebased on 2.12.1's (a three-way merge from 2.11.0's, no
  conflicts). 2.12.0 added rotated asymmetric 4/5-bit linears and the column span of a rotated
  int8 weight; the pack's mixed-type parts and add_rmsnorm fold are kept.
- Re-vendored from 2.12.1 where upstream changed (in 2.12.0) and the pack has no change in the
  file: `libr4d/r4d.h`, `libr4d/r4d_chain.h`, `libr4d/r4d_plugin.h`,
  `kernelcommon/rad_gpu_shapes.h`. The `r4d_chain.h` change is a fix that the chained GGUF rows
  use: `r4d_chain_done` takes the checked counter pointer from the kernarg segment instead of
  loading it again behind the acquire.
- `LICENSES/NOTICE-radiance` is Radiance 2.12.1's NOTICE; `NOTICE` names 2.12.1.

### Not changed, but relevant

- 2.12.0 (#1560) dequantises q2_K, q3_K, iq2_xs, iq2_s, iq3_s, iq4_xs and iq1_m blocks, for
  recipes. The vendored K1 copy of `lq_ggml_dequant.cpp` already had these functions, with the same
  bodies, and is unchanged. Stock `rad-convert` 2.12.1 still imports only q8_0, q4_K, q6_K, q5_1
  and iq2_xxs as planes without a recipe, the list `tools/gguf-exact-convert.py` checks against.
- 2.12.0 reads current llama.cpp Qwen4-35B-A3B GGUFs (#1553) and splits their fused projections;
  the pack serves llama and qwen3 files only and is not affected.
- The vendored GGUF kernels (`r4d_ds41_ggml.hip` and the rest of the K1/K2 family) are as in
  2.10.1-r0.1.0. Later kernel commits on the fork's gguf branches (Q5_K / Q6_K decoders, one-token
  routed rows, chained bands) are not in the pack.
- The 2.11.0 port's card check (2026-12-19) gave the same greedy text as 2.10.1 with release
  2.10.1-r0.1.0, and decode 10-12% slower (Mistral-7B, Llama-3.2-1B) with the same kernel choice.
  The same day's A/B put that on stock 2.11.0's cap on chained launches (`chain_room`): 2.11.0
  with the cap removed decoded at 2.10.1's speed (Mistral-7B 114.6 vs 114.8 tok/s, Llama-3.2-1B
  447.1 vs 447.4). 2.12.0 dropped that cap (its chained run is now bounded by a count of
  unbarred dispatches instead); decode on 2.12.1 has not been measured.

## 2.11.0-r0.1.0 (draft, never released)

The pack ported from Radiance 2.10.1 (plugin ABI 51) to Radiance 2.11.0 (plugin ABI 52,
`stilldeadcode/radiance:2.11.0`, commit 127f1647), built against the SDK in that image. What the
pack serves is unchanged; this entry is the port. **Card results for 2.11.0 (speed, fidelity) are
pending: nothing here was measured on a card.**

### Changed

- Built for ABI 52: `find_package(radiance 52)` and the ABI check, the version strings, the test
  of `rad_plugin_abi_version`, the default image of `tools/build.sh`, `tools/gguf-exact-convert.py`,
  `tools/package-release.sh` and `examples/serve-docker.sh`. No pack source needed a change for
  the ABI itself (abi/ grew optional fields and exports only for other models' features).
- `vendor/radiance/arch/rad_linear.h` rebased on 2.11.0's (a three-way merge from 2.10.1's, no
  conflicts): the pack's mixed-type parts and add_rmsnorm fold are kept. 2.11.0's header includes
  `rad_calib_rows.h`, which the pack does not vendor, so `gguf_exact`'s include path now ends with
  the SDK's installed `arch/` directory (CMakeLists.txt).
- Re-vendored from 2.11.0 where upstream changed and the pack has no change in the file:
  `libref/ref_ops.h`, `libr4d/r4d.h`, `libr4d/r4d_plugin.h`, `libr4d/r4d_ggml_wmma.hip`,
  `kernelcommon/rad_gpu_shapes.h`; `libquant/lq_ggml_port.cpp` (not compiled) with the K1 Q1_0 /
  Q2_0 size cases applied again.
- `LICENSES/NOTICE-radiance` is the 2.11.0 image's NOTICE again, which gained three entries
  (Relic-Y2K, radiance-nemochonk, NemoArch); `NOTICE` names 2.11.0.

### Removed

- `vendor/radiance/arch/rad_arch.h`: its only pack change, Llama 3 rotary scaling, is in
  Radiance 2.11.0 byte for byte (#1391), so the installed header is used. `rad_block_attn_q.h` is
  identical to 2.11.0's too and stays vendored only so that it includes the vendored `rad_linear.h`.

### Not changed, but relevant

- Radiance 2.11.0's `rad-convert` reads split GGUFs (#1355); `tools/gguf-exact-convert.py` still
  reads one file's header and says so. Its tied-head fix (#1403) and the `mistral` model type in
  `llama_fp8` (#1400) are in 2.11.0; the pack has not been checked against them.

## 2.10.1-r0.1.0 (2026-12-17)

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
