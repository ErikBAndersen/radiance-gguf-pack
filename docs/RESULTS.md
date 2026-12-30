# Results: every measurement, with its source

The README shows the headline figures. This file has all of them, release by release, with the method and the raw
logs behind each. One R9700 (gfx1201, power cap 240 W). Decode is greedy, 256 tokens, one request at a time. Each
server is started fresh and its first request is discarded; arms alternate. Two values are two servers.

## On Radiance 2.14.0, with release 2.14.0-r0.1.0 (plugin ABI 54)

**The release test** (2026-12-29) [11]: this release's files on the official image `stilldeadcode/radiance:2.14.0`
(sha256:4ffffc0f...ef571b2), against both backends of llama.cpp d106dbe71 (2026-12-21) on the same card and day. Tokens per
second; "chained" is with `RADIANCE_DS41_CHAIN=1` and `RADIANCE_GGML_CHAIN=1`, as the example script sets them.

| file | row | writing | reading 4K | reading 16K | writing after 16K |
|---|---|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | llama.cpp HIP | 62.1 / 61.7 | 2815 / 2865 | 3130 / 3070 | 55.7 / 54.4 |
| | llama.cpp Vulkan | 74.5 / 78.8 | 2757 / 2762 | 3096 / 3099 | 81.8 / 80.1 |
| | **pack, chained** | **120.8 / 120.6** | 7398 / 7380 | 7215 / 7209 | 116.4 / 116.1 |
| | pack, not chained | 114.0 | 7372 | 7211 | 110.0 |
| | pack, chained, MTP with 2 drafts | 116.4 | 7243 | 6967 | 114.6 |
| Mistral-7B Q4_K_M | llama.cpp HIP | 104.0 / 107.1 | 2897 / 2936 | 2251 / 2328 | 77.6 / 77.5 |
| | llama.cpp Vulkan | 110.7 / 110.5 | 2575 / 2496 | 2300 / 2307 | 81.1 / 80.1 |
| | **pack, chained** | **114.8 / 114.8** | 4028 / 4035 | 3338 / 3336 | 83.3 / 83.2 |
| | pack, not chained | 109.4 | 4026 | 3330 | 80.3 |
| Llama-3.2-1B Q4_K_M | llama.cpp HIP | 347.3 / 352.7 | 14412 / 14851 | 11733 / 11788 | 249.1 / 252.8 |
| | llama.cpp Vulkan | 329.6 / 298.9 | 10220 / 9624 | 11266 / 11256 | 268.6 / 253.5 |
| | **pack, chained** | **445.0 / 443.8** | 25113 / 24976 | 19857 / 19795 | 81.9 / 81.9 |
| | pack, not chained | 401.7 | 24915 | 19756 | 80.1 |

- Writing is measured on a 128-token prompt. Reading is prompt tokens over the time to the first token. Each figure is the
  median of three requests on one server. KV cache bf16 in Radiance, f16 in llama.cpp, 32K context. The Qwen4 n-gram table is in host
  memory in both engines.
- **Same output with and without the chain switches, and with MTP,** on every file it was tried on: 16 of 16 texts, and the
  logprobs of all 1024 positions bit for bit. On Qwen4 it is also bit-equal to the record of the 2.13.0 draft below.
- **Against llama.cpp HIP,** forced along its text: Mistral-7B top-1 99.61% (1020/1024), KL 0.000278; Llama-3.2-1B 99.32%
  (1017/1024), KL 0.000335. All 16 prompts gave the same token ids. llama.cpp's Vulkan backend was timed, not compared.
- **Weights:** the 162 and 82 block weights of the Mistral and Llama containers hold the GGUF's own bytes. The Qwen4 container equals
  the 2.13.0 draft's in 21,813 weights; two matrices of its MTP block are stored as four in 2.14.0.
- **Llama-3.2-1B is slow after a long prompt.** Its heads are 64 wide, and `libr4d` has no decode kernel for that width: the
  prefill kernel (`attn_prefill_h64_gqa4_bf16kv`) serves every step. The same model from its BF16 release, on stock 2.14.0 without this pack, needs 10.0 ms more a token after 16K
  tokens than on a short prompt. With the pack it is 9.9 ms [12].

**The day before, on a source build.** Mistral-7B-Instruct-v0.3 and Llama-3.2-1B-Instruct, Q4_K_M, against llama.cpp HIP 1f48d0c2d on the same card and
day (2026-12-28) [10]:

| file | row | decode tok/s | vs llama.cpp HIP: top-1, KL |
|---|---|---|---|
| Mistral-7B | llama.cpp HIP | 105.1 / 105.0 | (reference) |
| Mistral-7B | **stock Radiance 2.14.0 + this pack** | **114.6 / 114.5 (1.09x)** | 99.61% (1020/1024), 0.000278 |
| Mistral-7B | the same without `RADIANCE_DS41_CHAIN=1` | 109.0 (one server) | bit-equal to the row above (1024/1024) |
| Llama-3.2-1B | llama.cpp HIP | 339.6 / 336.8 | (reference) |
| Llama-3.2-1B | **stock Radiance 2.14.0 + this pack** | **452.8 / 453.5 (1.34x)** | 99.32% (1017/1024), 0.000335 |
| Llama-3.2-1B | the same without `RADIANCE_DS41_CHAIN=1` | 410.0 (one server) | bit-equal to the row above (1024/1024) |

- Fidelity is teacher-forced on the same token ids, 16 prompts x 64 tokens, top-10 logprobs (KL over the shared top-10
  plus one bucket for the rest, a lower bound).
- All 16 test prompts gave the same token ids in both engines, on both files.
- Every block weight of the two containers (162 and 82) holds the GGUF's own bytes.
- The text is not bit-equal to the 2.13.0 draft's: 12 and 15 of 16 answers are the same. This release reads the rows of
  two attention matrices in the release's order, so the sums round differently (CHANGELOG.md).
- "Stock Radiance 2.14.0" is here a source build of the unmodified tree (9de96b5f), not the official image.

## On Radiance 2.13.0, with the pack's 2.13.0 draft (plugin ABI 53)

**Qwen4-35B-A3B UD-Q4_K_XL** (unsloth's split GGUF, sha256 `df7f699d...9421e6`, with the n-gram table's
own GGUF, `0d6fdae2...4e31ec`)

| row | weights | decode tok/s | prefill 4K, 16K tok/s | output | source |
|---|---|---|---|---|---|
| **stock Radiance 2.13.0 + this pack** | the GGUF, as stored | **111.9 / 112.1** | 7356, 7161 / 7363, 7193 | bit-equal to the fork build's (1024/1024) | [6] |
| the same, `RADIANCE_GGML_CHAIN=1` | the GGUF, as stored | 118.5 (one server) | 7280, 7136 | bit-equal to the row above (1024/1024) | [6] |
| the same, MTP with 2 drafts, not chained | the GGUF, as stored | 118.8 (one server) | not measured | bit-equal to the first row (1024/1024) | [6] |
| the fork build the pack's code comes from, on 2.13.0 | the GGUF, as stored | 112.2 / 112.0 | 7390, 7205 / 7388, 7197 | (reference) | [6] |

The rows below are from an earlier session (2026-12-17, Radiance 2.10.1) on the same file, on another
R9700. Compare the rows of one table with each other, not one table with the other: no llama.cpp or
native row has been measured beside the pack on 2.13.0.

| row | weights | decode tok/s | prefill 4K, 16K tok/s | KL from an F32 run of the GGUF, top-1 | source |
|---|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2), f16 KV | the GGUF | 62.5 / 62.5 | 2877, 3181 / 2850, 3140 | 0.0529, 93.7% (with bf16 KV) | [7] |
| llama.cpp Vulkan (3a4d3041), f16 KV | the GGUF | 80.7 / 87.0 | 2302, 2895 / 2798, 3003 | 0.0461, 93.9% (with bf16 KV) | [7] |
| the fork build, on 2.10.1 | the GGUF, as stored | 107.9 / 107.7 | 7290, 7123 / 7300, 7115 | 0.0511, 93.4% | [7] |
| Radiance, native 4-bit (IQ4R-V4) from BF16 (no pack) | re-quantised | 157.6 / 157.5 | 11155, 10996 / 11179, 10995 | 0.0936, 89.5% | [7] |

How to read this:

- The pack gives the fork build's greedy text and top-10 logprobs bit for bit, over 16 prompts x 64
  tokens, both with the two builds on the same kernel paths and with each as it ships [6].
- The KL column was not measured on 2.13.0. On 2.10.1 the fork build is at parity with llama.cpp HIP (0.965
  times its KL, 95% interval 0.801 to 1.172), and llama.cpp's own two backends differ by as much [7].
- The native 4-bit row is 1.4 times as fast as the exact rows. Its KL is not a verdict on it: the
  reference is this GGUF's own weights, whose rounding every row that runs the file shares and the
  native container, made from the BF16 release, does not.
- "Stock Radiance 2.13.0" is here a source build of the unmodified tree (fdf733d9, gfx1201, FFmpeg
  off) laid over the 2.12.0 release image, not the official 2.13.0 image.

**Mistral-7B-Instruct-v0.3 and Llama-3.2-1B-Instruct, Q4_K_M** (the same two files as below), against
llama.cpp HIP 1f48d0c2d on the same card and day, two servers each [9]:

| file | row | decode tok/s | vs llama.cpp HIP: top-1, KL |
|---|---|---|---|
| Mistral-7B | llama.cpp HIP | 105.0 / 104.9 | (reference) |
| Mistral-7B | **stock Radiance 2.13.0 + this pack** | **115.8 / 114.7 (1.10x)** | 99.32% (1017/1024), 0.000270 |
| Llama-3.2-1B | llama.cpp HIP | 311.0 / 305.2 | (reference) |
| Llama-3.2-1B | **stock Radiance 2.13.0 + this pack** | **451.3 / 454.0 (1.47x)** | 99.02% (1014/1024), 0.000332 |

The pack rows run with `RADIANCE_DS41_CHAIN=1`; without it they gave 107.0 and 402.8, with bit-equal
output. llama.cpp's Llama-3.2-1B was slower than in the session below (338), so 1.47x is partly that; the
pack itself was within 1.0% of its own figures there. Prompt reading was not measured. The containers
hold the GGUFs' own blocks, plane for plane the bytes measured below [8].

## On Radiance 2.10.1, with release 2.10.1-r0.1.0 (plugin ABI 51)

Fidelity here is measured over 16 prompts x 64 tokens, teacher-forced on the same token ids, top-10
logprobs (KL over the shared top-10 plus one bucket for the rest, a lower bound).

**Mistral-7B-Instruct-v0.3 Q4_K_M** ([bartowski/Mistral-7B-Instruct-v0.3-GGUF](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF)
at 61fd4167, sha256 `1270d22c...e562b6`)

| row | weights | decode tok/s | vs llama.cpp HIP: top-1, KL | vs the BF16 original: top-1, KL | source |
|---|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2) | the GGUF | 104.9 / 105.0 | (reference) | 95.3%, 0.0116 | speed [4], vs BF16 [2] |
| **stock Radiance 2.10.1 + the 2.10.1-r0.1.0 pack** | the GGUF, as stored | **114.8 / 114.6 (1.09x)** | 99.51% (1019/1024), 0.000273 | not measured | [4] |
| the fork build the pack's code comes from | the GGUF, as stored | 114.7 / 114.8 | logprobs bit-equal to the row above (1024/1024) | - | [4] |
| Radiance, native 4-bit from BF16, no calibration (no pack) | re-quantised | 141.4 / 141.4 (1.36x llama.cpp's 104.3 in that session) | - | 93.0%, 0.0320 | [2] |

**Llama-3.2-1B-Instruct Q4_K_M** ([unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF)
at b69aef11, sha256 `3f5a2242...62dcc1`)

| row | weights | decode tok/s | vs llama.cpp HIP: top-1, KL | source |
|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2) | the GGUF | 338.0 / 338.4 | (reference) | [4] |
| **stock Radiance 2.10.1 + the 2.10.1-r0.1.0 pack** | the GGUF, as stored | **447.7 / 448.3 (1.32x)** | 98.93% (1013/1024), 0.000320 | [4] |
| the fork build the pack's code comes from | the GGUF, as stored | 448.2 / 447.7 | logprobs bit-equal to the row above (1024/1024) | [4] |

How to read this:

- The exact rows are as close to llama.cpp HIP as two correct implementations get: KL about
  0.0003, and the top-1 misses are near-ties: on Mistral-7B all 5 have a top-2 gap under 0.1
  nats, on Llama-3.2-1B 9 of the 11 [4]. That is parity with **llama.cpp HIP**. llama.cpp's
  Vulkan backend has not been measured on these files.
- The native 4-bit row is faster but further from the original weights than the GGUF itself
  (KL 0.0320 against 0.0116). That row uses plain rounding with no calibration; Radiance's GPTQ
  recipes were not run on this model.
- The pack rows are the unmodified image `stilldeadcode/radiance:2.10.1` with release 2.10.1-r0.1.0 mounted
  (the plugins' sha256s are listed in [4]), with `RADIANCE_DS41_CHAIN=1` (see "Serve" below).
  Their greedy text and top-10 logprobs are bit-equal, at 1024 of 1024 positions, to the fork build
  the pack's code comes from (`sage/radiance:2.10.1-gexact-z1`, branch up2101-gguf-exact-speed at
  e98236e8) [4]. The containers stock `rad-convert` writes through this pack hold the same weight
  bytes as that build's, plane for plane [5].

Sources: the raw logs of [1] to [5] are published beside the 2.10.1 release as
`radiance-gguf-pack-2.10.1-r0.1.0-logs.tar.gz`, and the paths below are inside it. Those of [6] to [12]
are published the same way beside release 2.14.0-r0.1.0.

1. `radiance-gguf/v210/gllama/card7/RESULTS.md`: the fork build's own runs; output with and
   without `RADIANCE_DS41_CHAIN=1` on an earlier fork build in queue gllama7a
   (`card7/a/ident.txt`).
2. `radiance-gguf/v210/gllama/card6/RESULTS.md`: rows against the BF16 release (HF rev
   c170c708), served by stock `llama_fp8` from `rad-convert` with no recipe.
3. `radiance-gguf/v210/gllama/card3/RESULTS.md`: the native 4-bit lane converted from the GGUF
   (140.0 / 139.7 tok/s, 93.3% top-1 against llama.cpp): faster than llama.cpp, but a second
   rounding of the weights.
4. `radiance-gguf/pack/card/RESULTS-queue.md`, queue packrel (2026-12-17, this release's
   plugins, sha256s at its top): speed in `card/*-speed.txt` (arms in `card/arms.tsv`), identity
   in `card/ident.txt` (ident.py, 16 prompts x 64 tokens), fidelity in `card/cmp/`
   (cmp_engines.py `--force`), kernel selection in `card/*-server.log`.
5. `radiance-gguf/pack/host/`: `host-tests.log`, `planes-*.txt` (`rad-info --planes` of both
   containers, each plane's bytes hashed and compared by name).
6. `radiance-gguf/packq4/card/RESULTS.md`, queue packq4 (2026-12-23, this pack at e92f8415): speed in
   `card/*-speed.txt` (medians of 3), identity from `card/*-ident.json` (ident.py, 16 prompts x 64
   tokens), kernel selection in `card/*-server.log`, the conversion in `card/convert.log`. bf16 KV,
   32K context, one sequence. Both containers hold the same plane bytes in 21,815 weights
   (`card/planes.txt`); six more names differ because the two builds store the MTP block's
   down and inject matrices fused or apart.
7. `radiance-gguf/table/QWEN4-UDQ4KXL.md` (2026-12-17): the method, every engine's rows, and the
   intervals of the KL (2,400 positions of code, agent, chat, prose and non-English text).
8. `radiance-gguf/pack213/host/` (2026-12-27, no card): `conv-*.log`, `planes-*.txt`.
9. `radiance-gguf/pack213/card/RESULTS.md`, queue pack213 (2026-12-27, the plugins of e92f8415 on a source
   build of the unmodified 2.13.0 tree): speed, identity (ident.py, 16 prompts x 64 tokens) and fidelity
   (cmp_engines.py `--force`, 1024 positions), with the method of [4].
10. `radiance-gguf/pack214/card/RESULTS.md`, queue pack214 (2026-12-28, this release's plugins on a source build of the
   unmodified 2.14.0 tree): the method of [9].
11. `radiance-gguf/packfinal/card/RESULTS.md`, queue packfinal (2026-12-29, this release's plugins, sha256s in
   `card/pack-sha256.txt`, on the official 2.14.0 image): speed in `card/*-speed-r.json`, identity in `card/*-ident.json`, fidelity in
   `card/mis-cmp.txt` and `card/l1b-cmp.txt`, conversions in `card/*-convert.log`, planes in `card/*-planes.txt`.
12. `radiance-gguf/packfinal/l1bctx/` (2026-12-29): Llama-3.2-1B with and without the pack, two servers each.
