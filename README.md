# radiance-gguf-pack: run a llama.cpp GGUF as it is on stock Radiance

> DRAFT, unreleased: 2.13.0-r0.1.0 (for Radiance 2.13.0, plugin ABI 53, the pack's release 0.1.0).
> **Nothing in this draft was measured on a card.** Every figure below was measured on Radiance
> 2.10.1 with release 2.10.1-r0.1.0 and names its source; none was measured on 2.13.0, 2.12.1 or
> 2.11.0's port. (The unreleased 2.11.0 port gave the same greedy text as 2.10.1 on the card on
> 2026-12-19, and decoded 10-12% slower: stock 2.11.0's chained-launch room cap, since removing the
> cap gave back 2.10.1's speed. 2.12.1 and 2.13.0 no longer have that cap; their decode speed with
> the pack is not measured yet.)

These are plugins for **unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance)
2.13.0** (`stilldeadcode/radiance:2.13.0`, plugin ABI 53) on an AMD RDNA4 card (gfx1201). You mount
a directory into the stock image; the image itself is not changed, and this is not a fork of the
engine.

## First: the fast path is a native container

Radiance's own advice is to convert the model's original BF16 release with one of its recipes
(IQ8R, IQR-V4, ...). Those encodings are what Radiance is built to serve fastest, and
[docs/IQR.md](https://codeberg.org/StillDeadcode/radiance/src/branch/main/docs/IQR.md) compares
each recipe with "the GGUF at that size". Upstream does not serve GGUF blocks in mainline. This
pack does so out of tree, through the plugin interface upstream documents for other formats
([docs/PLUGIN.md](https://codeberg.org/StillDeadcode/radiance/src/branch/main/docs/PLUGIN.md)).

If you have the BF16 release and a recipe for your model, use that. This pack is for the other
cases.

## What this adds

- **Run a GGUF as it is.** The file's own quantised blocks are written into the `.rad` container
  and served block for block: no re-quantisation and no second rounding. You get the weights
  llama.cpp serves from the same file, which matters for fine-tunes and models that ship only as
  GGUF.
- **Compare engines on one file.** With the same file and the same weights on both sides, any
  difference in speed or output belongs to the engines, not to the quantisation.

## Results: one R9700 (gfx1201), one table per file

**These tables were measured on stock Radiance 2.10.1 with release 2.10.1-r0.1.0 (plugin ABI 51).
Card results for 2.13.0 (speed and fidelity, same method) are pending; no 2.13.0 figure is given
here.**

Decode is greedy, 256 tokens, one request at a time. Each server is started fresh and its first
request is discarded; arms alternate. Fidelity is measured over 16 prompts x 64 tokens,
teacher-forced on the same token ids, top-10 logprobs (KL over the shared top-10 plus one bucket
for the rest, a lower bound).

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

Sources: the raw logs are published beside the release as
`radiance-gguf-pack-2.10.1-r0.1.0-logs.tar.gz` (the 2.10.1 release); the paths below are inside it.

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

Reproduce one row (the stock image, this pack, one card):

```sh
P=radiance-gguf-pack-2.13.0-r0.1.0-gfx1201
python3 $P/tools/gguf-exact-convert.py --plugins $P \
    --tokenizer /srv/models/Mistral-7B-Instruct-v0.3/tokenizer.json \
    /srv/models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf -o /srv/models/mistral-7b-q4_k_m.exact.rad
RADIANCE_API_KEY=... $P/examples/serve-docker.sh $P /srv/models mistral-7b-q4_k_m.exact.rad 8000
```

## Install

Each release is one tarball with a `.sha256` beside it, the same file wherever it is downloaded
from: [Codeberg](https://codeberg.org/ErikBAndersen/radiance-gguf-pack/releases) or its
[GitHub mirror](https://github.com/ErikBAndersen/radiance-gguf-pack/releases).

```sh
sha256sum -c radiance-gguf-pack-2.13.0-r0.1.0-gfx1201.tar.xz.sha256
tar xf radiance-gguf-pack-2.13.0-r0.1.0-gfx1201.tar.xz
```

The extracted directory is a plugin directory. Put it ahead of the image's own:

```yaml
server:
  radiance-home: /plugins:/opt/radiance/share/radiance
```

and mount it at `/plugins` (`-v $PWD/radiance-gguf-pack-2.13.0-r0.1.0-gfx1201:/plugins:ro`).
`examples/serve-docker.sh` does both. `rad-info --plugins` in the same container lists
`gguf_exact`, `gguf_exact_qwen4`, `ggx_r4d`, `ggx_host` and `ggx_import`.

Release names give the Radiance release first, then the pack's own version: 2.13.0-r0.1.0 is
release 0.1.0 of the pack, for Radiance 2.13.0 (plugin ABI 53). It is built for that release only;
for Radiance 2.10.1 (ABI 51) use release 2.10.1-r0.1.0.

## Serve

`examples/serve-docker.sh PACK_DIR MODELS_DIR CONTAINER.rad [PORT]` runs the stock image with the
pack mounted, on one card, bound to 127.0.0.1. It sets `RADIANCE_DS41_CHAIN=1`, which lets the
GGUF decode kernels chain with the rest of the step. The output is bit-identical with and without
it: greedy text and top-10 logprobs equal at 1024 of 1024 positions on both models, re-checked on
this release [4] (first seen on an earlier fork build [1]). Decode measured 114.8 tok/s with it
against 109.4 without on Mistral-7B, and 447.7 against 406.8 on Llama-3.2-1B [4].

## Convert

Stock `rad-convert` does the conversion. `tools/gguf-exact-convert.py` (Python 3, standard
library only, run on the host because the image has no Python) reads the GGUF header and adds what
stock `rad-convert` does not take from the file:

- `--set quantization_config.quant_method=gguf_exact`: the stamp this pack's architecture claims.
  Containers without the stamp go to stock's plugins as before.
- Llama 3's rotary scaling, which llama.cpp stores as the tensor `rope_freqs.weight`. The wrapper
  recovers the parameters and recomputes every entry within 1e-5; any other tensor is refused.
- The file's sampling defaults (`general.sampling.*`), mapped to Radiance's `generation.*`.
- The block types. Stock `rad-convert` writes q8_0, q4_K, q6_K, q5_1 and iq2_xxs tensors as their
  planes by itself. For a file with any other block type the pack's importer handles, the wrapper
  adds the recipe rule `--quant '*=ggx:src=FILE.gguf'` (see "The importer" below). Tensors of a
  type neither can take are refused by name.
- SentencePiece vocabularies without merges (Mistral v0.3, for one). Stock Radiance's GGUF
  vocabulary reader builds them with no merges and tokenises wrongly, so the wrapper asks for the model's `tokenizer.json`, or for
  `--allow-spm-as-bpe` if your client sends token ids.

It runs `rad-convert` in the stock image (`--docker`, the default) or from your PATH (`--local`).

### The importer (`ggx`)

Stock `rad-convert` reaches every other GGUF block type only through a recipe rule, and a rule
that quantises starts from the dequantised values, so the blocks would be chosen a second time.
`quantizers/ggx_import.so` is a quantiser plugin that chooses nothing. Under the rule

```sh
rad-convert model.gguf --quant '*=ggx:src=/path/model.gguf' \
    --set quantization_config.quant_method=gguf_exact -o model.rad
```

it finds, for each weight, the GGUF tensors the weight is made of (by the names `gguf_exact`
declares, in the file `src` names: the file being converted, by the path `rad-convert` sees) and
writes their own blocks as the planes Radiance's libquant defines for that type. Unpacking a block
into planes moves bits and rounds nothing. The values `rad-convert` hands a quantiser are used only
as a check: each row is compared with the pack's own dequantisation of the blocks being written,
and a weight whose rows differ is refused by name. It is the pattern
[radiance-ktq](https://codeberg.org/keptn42/radiance-ktq)'s `ktqi` uses for its own format.

- **Types it writes (19):** q4_0 q4_1 q5_0 q5_1 q8_0 q2_K q3_K q4_K q5_K q6_K iq4_nl iq4_xs
  iq2_xxs iq2_xs iq2_s iq3_xxs iq3_s iq1_s iq1_m. For the five stock imports by itself it writes
  the same planes stock does (the host tests compare the two containers plane for plane).
- **Not covered:** q1_0, q2_0, tq1_0, tq2_0, mxfp4, nvfp4. Stock `rad-convert` 2.13.0 has no
  dequantiser for them, and it reads a weight's values before it calls any quantiser, so no plugin
  is reached; these need a change in Radiance's converter. f16 matrices are not block-coded and
  are not the importer's.
- **Splits.** Name the first part; the importer opens the others beside it. A later part is refused
  by name. A path with a comma cannot be written in a rule.
- **Float tensors** (norms, an f32 or bf16 matrix) are declined, and `rad-convert` keeps them as
  they are, as without the rule. `rad-convert` treats a rule that declines a GGUF *block* tensor as
  an error, so a block tensor the importer cannot take stops the conversion; nothing is quantised
  behind your back.
- Conversion through the rule is slower than stock's own import: `rad-convert` dequantises every
  row first. It was tested on the host only (synthetic files of every type; see CHANGELOG for
  what was run); no container written this way has been served on a card yet.

## Qwen4 (`qwen4exp`) files

New in this draft, **checked on the host only**: `gguf_exact_qwen4` is stock's `qwen4exp_fp8`
plugin with the reading of a GGUF's own blocks added. It claims `qwen4exp` containers stamped
`gguf_exact`; every other Qwen4 container still goes to stock's plugin.

```sh
python3 $P/tools/gguf-exact-convert.py --plugins $P \
    --table /srv/models/Qwen4-35B-A3B-engram-Q8_0.gguf \
    /srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -o /srv/models/qwen4-ud-q4_k_xl.exact.rad
```

- **Splits:** name the first part; the others are read beside it. `--table FILE` puts the n-gram
  table's own GGUF where the split's last part belongs, for uploads that ship it as a separate
  file. The table is copied beside the container for the conversion and the copy is removed after.
- **As stored:** the experts, the delta net, attention, the residual stream's fused matrices, the
  token and n-gram tables, the head and the MTP block. The importer finds them behind the names the
  plugin declares: one expert of a layer's stack, the rows stock's reader cuts from fused tensors,
  and the delta net's value heads in the release's order.
- **`ssm_out` in the file's order:** a K-quant block spans two value heads, so its columns cannot be
  put back in the release's order without quantising again. The plugin keeps the file's order and
  moves the input instead, with an op of the pack's own (`unit_transpose`).
- **Cast to bf16:** a few small matrices the graph reads as floats (`*_hc_down`, `*_hc_up`,
  `*_hc_inject`, `mtp.fc_*`, `ssm_ab`, `ple_conv`, `qsa_qk`). The convert log lists them.
- **MTP drafting** (`num-speculative-tokens`) uses the file's own block; `--no-mtp` leaves it out.
- **`RADIANCE_GGML_CHAIN=1`** lets the GGUF rows of both bands chain with the step. The author's fork
  measured decode 111.0 -> 114.3 tok/s with it on Radiance 2.11.0, together with a change to a stock
  row that the pack cannot make. With the pack it is not measured.

What was checked, without a card: every one of the 21,180 block weights stock `rad-convert` + the pack
wrote from Qwen4-35B-A3B UD-Q4_K_XL is the file's block bytes, and stock's `rad-kbench --graph`
declares the same ops with the same parameters as the author's fork on the same container. **No Qwen4
token has been served by the pack yet, and there is no speed figure.**

## Limits

- **Block types:** q8_0, q4_K, q6_K, q5_1 and iq2_xxs are imported by stock `rad-convert` 2.13.0
  itself; q4_0, q4_1, q5_0, q2_K, q3_K, q5_K, iq4_nl, iq4_xs, iq2_xs, iq2_s, iq3_xxs, iq3_s, iq1_s
  and iq1_m go through the pack's importer rule (new in this draft, host-tested only). f32 and bf16
  tensors are kept. q1_0, q2_0, tq1_0, tq2_0, mxfp4 and f16 matrices are refused by tensor name:
  the card kernels read q1_0 and q2_0, but stock's converter cannot read those files.
- **Architectures:** llama.cpp's `llama` (Llama 3.x, Mistral), `qwen3` (dense) and `qwen4exp`
  (Qwen4-35B-A3B and its fine-tunes, Qwen3.8-Flash-Next). `qwen35` and `glm5-next` files need a
  reader in Radiance's converter first.
- **Nothing is cast** for `llama` and `qwen3`: every weight is served as the file stores it. The convert log shows the
  plan (`exact as the file holds them`, `cast`). A tensor that cannot be served as stored is
  refused, not silently converted.
- **Speed:** exact serving can be slower than a native container. On Mistral-7B, native 4-bit
  without calibration decodes at 141.4 tok/s [2] against 114.8 for the exact GGUF [4] (separate
  sessions; llama.cpp gave 104.3 and 104.9 in them). Only
  one-request decode has been measured. Prefill, batching and long context have not.
- **Hardware:** gfx1201 (RDNA4), one card (`tp: 1`). The kernel library declines other cards. The
  host library serves the same types on the CPU backend, slowly.
- **Selection:** with the pack mounted ahead of the image's directory, its kernel library comes
  before stock's for the GGUF block ops on the card. In [4] it served 322 op bands of Mistral-7B's
  graph and 162 of Llama-3.2-1B's (stock libr4d and libgeneric served the rest), and the output
  matched the fork build bit for bit. Stock's own GGUF containers would get it first too; that has
  not been tested. A `kernels:` list without `ggx_r4d` keeps stock's rows.

## Build from source

```sh
tools/build.sh build              # extracts the SDK from stilldeadcode/radiance:2.13.0, builds
                                  # in a ROCm image (BUILDER=...), runs ctest -L host
tools/package-release.sh build dist
```

The builder needs ROCm with clang for gfx1201 (the same toolchain family as the image's runtime),
CMake 3.21 or newer, Ninja and Python 3. `ctest -L emu` runs the card kernels on a host emulator
(minutes). `CMAKE_ARGS=-DGGUF_PACK_RADIANCE_SRC=DIR` adds the graph lint of the Qwen4 plugin, which
needs the headers of a Radiance source tree. `tools/dev/` holds the scripts used for the measurements
on the author's machine; their paths are local.

It is built against the SDK in the stock image only, never against Radiance's sources. The copies
under `vendor/` are listed in `radiance-target.json`, each with the upstream file and commit it
came from.

## Licence

Apache-2.0, like Radiance. It includes code from Radiance (Apache-2.0) and from ggml / llama.cpp
(MIT); see NOTICE and LICENSES/.
