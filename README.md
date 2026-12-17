# radiance-gguf-pack: run a llama.cpp GGUF as it is on stock Radiance

> DRAFT for 2.10.1-r0.1.0 (Radiance 2.10.1, the pack's release 0.1.0), not released. Every
> figure below names its source. Rows marked "pending" are filled from the pack's own card run
> (queue packrel) before release.

These are plugins for **unmodified stock [Radiance](https://codeberg.org/StillDeadcode/radiance)
2.10.1** (`stilldeadcode/radiance:2.10.1`, plugin ABI 51) on an AMD RDNA4 card (gfx1201). You mount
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

Decode is greedy, 256 tokens, one request at a time. Each server is started fresh and its first
request is discarded; arms alternate. Fidelity is measured over 16 prompts x 64 tokens,
teacher-forced on the same token ids, top-10 logprobs (KL over the shared top-10 plus one bucket
for the rest, a lower bound).

**Mistral-7B-Instruct-v0.3 Q4_K_M** ([bartowski/Mistral-7B-Instruct-v0.3-GGUF](https://huggingface.co/bartowski/Mistral-7B-Instruct-v0.3-GGUF)
at 61fd4167, sha256 `1270d22c...e562b6`)

| row | weights | decode tok/s | vs llama.cpp HIP: top-1, KL | vs the BF16 original: top-1, KL | source |
|---|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2) | the GGUF | 105.4 / 105.2 | (reference) | 95.3%, 0.0116 | [1], [2] |
| Radiance + this pack | the GGUF, as stored | 114.7 / 114.7 (1.09x) | 99.51% (1019/1024), 0.000273 | not measured | [1] |
| Radiance + this pack, on the stock image | the GGUF, as stored | pending | pending | - | [4] |
| Radiance, native 4-bit from BF16, no calibration (no pack) | re-quantised | 141.4 / 141.4 (1.36x llama.cpp's 104.3 in that session) | - | 93.0%, 0.0320 | [2] |

**Llama-3.2-1B-Instruct Q4_K_M** ([unsloth/Llama-3.2-1B-Instruct-GGUF](https://huggingface.co/unsloth/Llama-3.2-1B-Instruct-GGUF)
at b69aef11, sha256 `3f5a2242...62dcc1`)

| row | weights | decode tok/s | vs llama.cpp HIP: top-1, KL | source |
|---|---|---|---|---|
| llama.cpp HIP (1f48d0c2) | the GGUF | 333.9 / 334.5 | (reference) | [1] |
| Radiance + this pack | the GGUF, as stored | 446.8 / 448.2 (1.34x) | 98.93% (1013/1024), 0.000320 | [1] |
| Radiance + this pack, on the stock image | the GGUF, as stored | pending | pending | [4] |

How to read this:

- The exact rows are as close to llama.cpp HIP as two correct implementations get: KL about
  0.0003, and on Llama-3.2-1B 9 of the 11 top-1 misses are near-ties (top-2 gap under 0.1 nats).
  That is parity with **llama.cpp HIP**. llama.cpp's Vulkan backend has not been measured on these
  files.
- The native 4-bit row is faster but further from the original weights than the GGUF itself
  (KL 0.0320 against 0.0116). That row uses plain rounding with no calibration; Radiance's GPTQ
  recipes were not run on this model.
- "Radiance + this pack" in [1] was measured on the fork build the pack's code comes from
  (`sage/radiance:2.10.1-gexact-z1`, branch up2101-gguf-exact-speed at e98236e8), with
  `RADIANCE_DS41_CHAIN=1` (see "Serve" below). The pending rows are
  the same measurement on the stock image with the pack mounted, plus a bit-for-bit comparison
  with that fork build. The containers stock `rad-convert` writes through this pack hold the same
  weight bytes as the fork build's, plane for plane, for both files [5].

Sources (raw logs on the measuring machine; to be published beside the release):

1. `radiance-gguf/v210/gllama/card7/RESULTS.md`, queue gllama7d: speed in `card7/d/*-speed.txt`
   (arms in `card7/d/arms.tsv`), fidelity in `card7/d/cmp/`, cmp_engines.py `--force`. Output
   with and without `RADIANCE_DS41_CHAIN=1`: queue gllama7a, `card7/a/ident.txt`.
2. `radiance-gguf/v210/gllama/card6/RESULTS.md`: rows against the BF16 release (HF rev
   c170c708), served by stock `llama_fp8` from `rad-convert` with no recipe.
3. `radiance-gguf/v210/gllama/card3/RESULTS.md`: the native 4-bit lane converted from the GGUF
   (140.0 / 139.7 tok/s, 93.3% top-1 against llama.cpp): faster than llama.cpp, but a second
   rounding of the weights.
4. `radiance-gguf/pack/card/RESULTS-queue.md` (queue packrel), pending.
   It also compares the output with and without `RADIANCE_DS41_CHAIN=1` on the stock image.
5. `radiance-gguf/pack/host/`: `host-tests.log`, `planes-*.txt` (`rad-info --planes` of both
   containers, each plane's bytes hashed and compared by name).

Reproduce one row (the stock image, this pack, one card):

```sh
P=radiance-gguf-pack-2.10.1-r0.1.0-gfx1201
python3 $P/tools/gguf-exact-convert.py --plugins $P \
    --tokenizer /srv/models/Mistral-7B-Instruct-v0.3/tokenizer.json \
    /srv/models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf -o /srv/models/mistral-7b-q4_k_m.exact.rad
RADIANCE_API_KEY=... $P/examples/serve-docker.sh $P /srv/models mistral-7b-q4_k_m.exact.rad 8000
```

## Install

Each release is one tarball with a `.sha256` beside it, the same file wherever it is downloaded
from (the project is hosted on Codeberg and mirrored on GitHub).

```sh
sha256sum -c radiance-gguf-pack-2.10.1-r0.1.0-gfx1201.tar.gz.sha256
tar xzf radiance-gguf-pack-2.10.1-r0.1.0-gfx1201.tar.gz
```

The extracted directory is a plugin directory. Put it ahead of the image's own:

```yaml
server:
  radiance-home: /plugins:/opt/radiance/share/radiance
```

and mount it at `/plugins` (`-v $PWD/radiance-gguf-pack-2.10.1-r0.1.0-gfx1201:/plugins:ro`).
`examples/serve-docker.sh` does both. `rad-info --plugins` in the same container lists
`gguf_exact`, `ggx_r4d` and `ggx_host`.

Release names give the Radiance release first, then the pack's own version: 2.10.1-r0.1.0 is
release 0.1.0 of the pack, for Radiance 2.10.1. It is built and tested against that release only.

## Serve

`examples/serve-docker.sh PACK_DIR MODELS_DIR CONTAINER.rad [PORT]` runs the stock image with the
pack mounted, on one card, bound to 127.0.0.1. It sets `RADIANCE_DS41_CHAIN=1`, which lets the
GGUF decode kernels chain with the rest of the step. The output is bit-identical with and without
it (greedy text and top-10 logprobs equal at 1024 of 1024 positions on an earlier fork build [1];
[4] repeats the check on this release), and on Mistral-7B decode measured 114.7 tok/s with it
against 109.4 without [1].

## Convert

Stock `rad-convert` does the conversion. `tools/gguf-exact-convert.py` (Python 3, standard
library only, run on the host because the image has no Python) reads the GGUF header and adds what
stock `rad-convert` does not take from the file:

- `--set quantization_config.quant_method=gguf_exact`: the stamp this pack's architecture claims.
  Containers without the stamp go to stock's plugins as before.
- Llama 3's rotary scaling, which llama.cpp stores as the tensor `rope_freqs.weight`. The wrapper
  recovers the parameters and recomputes every entry within 1e-5; any other tensor is refused.
- The file's sampling defaults (`general.sampling.*`), mapped to Radiance's `generation.*`.
- A check of the block types. Tensors of a type stock `rad-convert` cannot import are refused by
  name.
- SentencePiece vocabularies without merges (Mistral v0.3, for one). Stock Radiance tokenises them
  wrongly from the GGUF, so the wrapper asks for the model's `tokenizer.json`, or for
  `--allow-spm-as-bpe` if your client sends token ids.

It runs `rad-convert` in the stock image (`--docker`, the default) or from your PATH (`--local`).

## Limits

- **Block types:** q8_0, q4_K, q6_K, q5_1 and iq2_xxs, with f32 and bf16 tensors, which is what
  stock `rad-convert` 2.10.1 imports without a recipe. That covers Q4_K_M, Q6_K and Q8_0 files of
  Llama and Mistral whose tensors are all of those types. A file with q5_K, q5_0, q4_0, iq4_nl or
  any other block type is refused by tensor name. The card kernels already read 21 block types; the
  gap is in the converter.
- **Architectures:** llama.cpp's `llama` (Llama 3.x, Mistral) and `qwen3` (dense). Qwen4 GGUFs
  come in the next release (r0.2.0); they need converter fixes in Radiance itself.
- **Nothing is cast:** every weight is served as the file stores it. The convert log shows the
  plan (`exact as the file holds them`, `cast`). A tensor that cannot be served as stored is
  refused, not silently converted.
- **Speed:** exact serving can be slower than a native container. On Mistral-7B, native 4-bit
  without calibration decodes at 141.4 tok/s against 114.7 for the exact GGUF (table above). Only
  one-request decode has been measured. Prefill, batching and long context have not.
- **Hardware:** gfx1201 (RDNA4), one card (`tp: 1`). The kernel library declines other cards. The
  host library serves the same types on the CPU backend, slowly.
- **Selection:** with the pack mounted ahead of the image's directory, its kernel library is
  meant to take the GGUF-block ops on the card, for any model, stock's own included (pending: the
  card run's `kernel selection` line). A `kernels:` list without `ggx_r4d` keeps stock's rows.

## Build from source

```sh
tools/build.sh build              # extracts the SDK from stilldeadcode/radiance:2.10.1, builds
                                  # in a ROCm image (BUILDER=...), runs ctest -L host
tools/package-release.sh build dist
```

The builder needs ROCm with clang for gfx1201 (the same toolchain family as the image's runtime),
CMake 3.21 or newer, Ninja and Python 3. `tools/dev/` holds the scripts used for the measurements
on the author's machine; their paths are local.

It is built against the SDK in the stock image only, never against Radiance's sources. The copies
under `vendor/` are listed in `radiance-target.json`, each with the upstream file and commit it
came from.

## Licence

Apache-2.0, like Radiance. It includes code from Radiance (Apache-2.0) and from ggml / llama.cpp
(MIT); see NOTICE and LICENSES/.
