# radiance-gguf-pack: serve a llama.cpp GGUF as it is on stock Radiance

Plugins that let **unmodified, stock [Radiance](https://codeberg.org/StillDeadcode/radiance) 2.14.0** serve a GGUF's own
quantised blocks on an AMD RDNA4 card (gfx1201). You mount one directory into the stock image. There is no fork and
nothing to rebuild.

The same file and the same weights as llama.cpp, with answers just as exact, and mostly faster. One Radeon AI PRO R9700, one request
at a time, tokens per second. Each cell compares with the **faster** of llama.cpp's two backends for AMD cards, HIP and Vulkan:

| GGUF | writing | writing after a 16K prompt | reading a 16K prompt |
|---|---|---|---|
| Qwen4-35B-A3B UD-Q4_K_XL | 77 → 121 (**1.57x**) | 81 → 116 (**1.44x**) | 3,100 → 7,212 (**2.3x**) |
| Mistral-7B-Instruct-v0.3 Q4_K_M | 111 → 115 (**1.04x**) | 81 → 83 (**1.03x**) | 2,304 → 3,337 (**1.45x**) |
| Llama-3.2-1B-Instruct Q4_K_M | 350 → 444 (**1.27x**) | 261 → 82 (**0.31x**, slower) | 11,760 → 19,826 (**1.7x**) |

The one slow cell is not the pack's doing. Llama-3.2-1B has attention heads 64 wide. For that width Radiance has a kernel for reading
prompts but none for writing, so the reading kernel does both. Without the pack, the same model slows down by the same 10 ms a token.
Mistral's heads are 128 wide, and so are those of the larger Llama 3 models.

"Just as exact" is measured too. Forced along llama.cpp's own text, the pack picks the same next token at 99.3 to 99.6% of 1,024
positions on the Llama and Mistral files, with a KL of 0.0003. On Qwen4, llama.cpp and the engine build this pack comes from were
both compared with a full-precision run of the same file, and came out equally close to it. All 16 test prompts gave the same token ids in both engines.

## Use a native container if you can

If your model has a BF16 release and a Radiance recipe, convert that instead. It is what Radiance is built for, and it is
faster still:

| model | this pack, the GGUF as stored | native 4-bit container |
|---|---|---|
| Qwen4-35B-A3B | 121 tok/s | 158 tok/s |
| Mistral-7B-Instruct-v0.3 | 115 tok/s | 141 tok/s |

(The native figures are from Radiance 2.10.1.)

This pack is for the other two cases:

- **The model ships only as a GGUF**, as many fine-tunes do. The file's blocks go into the `.rad` container bit for bit.
  Nothing is quantised a second time, so you get exactly the weights llama.cpp serves.
- **You want to compare engines.** With one file on both sides, any difference in speed or output belongs to the engine.
  That is what this pack was written for.

## Install

Download the release from [Codeberg](https://codeberg.org/ErikBAndersen/radiance-gguf-pack/releases) or its
[GitHub mirror](https://github.com/ErikBAndersen/radiance-gguf-pack/releases) (the same file on both), then:

```sh
sha256sum -c radiance-gguf-pack-2.14.0-r0.1.0-gfx1201.tar.xz.sha256
tar xf radiance-gguf-pack-2.14.0-r0.1.0-gfx1201.tar.xz
```

## Convert and serve

```sh
P=radiance-gguf-pack-2.14.0-r0.1.0-gfx1201

# 1. Put the GGUF's blocks into a container (stock rad-convert, run in the stock image)
python3 $P/tools/gguf-exact-convert.py --plugins $P \
    /srv/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -o /srv/models/llama-3.2-1b-q4_k_m.exact.rad

# 2. Serve it on 127.0.0.1:8000 (stock image, one card)
RADIANCE_API_KEY=... $P/examples/serve-docker.sh $P /srv/models llama-3.2-1b-q4_k_m.exact.rad 8000
```

To use your own configuration, mount the directory at `/plugins` and put it ahead of the image's own:

```yaml
server:
  radiance-home: /plugins:/opt/radiance/share/radiance
```

Set `RADIANCE_DS41_CHAIN=1` and `RADIANCE_GGML_CHAIN=1` in the container's environment too, as the example script does. They let the
GGUF kernels start back to back: 444 against 402 tok/s on Llama-3.2-1B, 115 against 109 on Mistral-7B, 121 against 114 on Qwen4, with
bit-identical output.

## What it serves

| | |
|---|---|
| **Models** | llama.cpp's `llama` (Llama 3.x, Mistral), `qwen3` (dense), `qwen4exp` (Qwen4-35B-A3B and its fine-tunes) |
| **Block types** | q8_0, q4_0, q4_1, q5_0, q5_1, q2_K, q3_K, q4_K, q5_K, q6_K, iq4_nl, iq4_xs, iq3_s, iq3_xxs, iq2_s, iq2_xs, iq2_xxs, iq1_s, iq1_m, q1_0, q2_0 |
| **Card** | gfx1201, one card; measured on the R9700. The CPU backend serves the same files, slowly |

Of the block types, q4_K, q5_K, q6_K, q8_0 and iq4_nl have been served on a card. The other sixteen are tested on the host only,
with synthetic files of every type.

The converter shows its plan and refuses what it cannot carry over exactly, by tensor name. It never re-quantises behind your
back. It refuses:

- tq1_0, tq2_0, mxfp4 and f16 matrices;
- files with `prism.hadamard.*` keys (stock Radiance serves those itself);
- llama files that state a sliding window (set the key to 0 in a copy: llama.cpp ignores it too).

Files written by llama.cpp of 15 December 2026 or later are copied beside the output first, because stock 2.14.0 does not read their
tensor shapes. That needs the file's size in free space.

### Qwen4

Name the first part of a split file. Uploads that ship the n-gram table as a file of its own need `--table`:

```sh
python3 $P/tools/gguf-exact-convert.py --plugins $P \
    --table /srv/models/Qwen4-35B-A3B-engram-Q8_0.gguf \
    /srv/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf -o /srv/models/qwen4-ud-q4_k_xl.exact.rad
```

The converter needs room beside the output for a copy of the table while it runs. Experts, attention, the tables, the head and the
draft block are served as stored. A few small matrices the graph reads as floats are cast to bf16, and the log lists them.
`num-speculative-tokens: 2` drafts with the file's own MTP block. The text is the same, but on this card it is no faster (116 against
121 tok/s).

### SentencePiece files without merges

For a file like Mistral v0.3's the merges are derived from the pieces' scores, and all 16 test prompts gave llama.cpp's token ids. If you
have the model's `tokenizer.json`, pass it with `--tokenizer`.

## What has been tested, and what has not

The files of this release were tested on 29 December 2026 on the official image `stilldeadcode/radiance:2.14.0`, with the three GGUFs
above, against llama.cpp of 21 December (d106dbe71) on the same card and day. Every weight block in the Llama and Mistral containers holds
the GGUF's own bytes, and the Qwen4 container matches the one checked for the 2.13.0 draft. The comparison of Qwen4 with a
full-precision run was made on Radiance 2.10.1 and not repeated.

Not measured: several requests at once, prompts beyond 16K tokens, `qwen3` files and Qwen3.8-Flash-Next on a card.

Every figure, with its method and raw logs, is in [docs/RESULTS.md](docs/RESULTS.md). What changed since the last release is in
[CHANGELOG.md](CHANGELOG.md).

## How it works

Five plugins, against the interface Radiance documents for out-of-tree formats
([docs/PLUGIN.md](https://codeberg.org/StillDeadcode/radiance/src/branch/main/docs/PLUGIN.md)):

- `ggx_import` (quantiser) moves the GGUF's blocks into the container's planes for the block types stock `rad-convert` does not
  import by itself. It moves bits and rounds nothing. Each row is checked against the dequantised values, and a weight that
  differs is refused. The converter script adds it when a file needs it.
- `gguf_exact` and `gguf_exact_qwen4` (architectures) claim containers stamped `gguf_exact`. Every other container still goes to
  Radiance's own plugins.
- `ggx_r4d` and `ggx_host` (kernels) serve the GGUF blocks on the card and on the CPU. They come before stock's rows for those
  blocks. A `kernels:` list without `ggx_r4d` keeps stock's.

A release is built for one Radiance version: 2.14.0-r0.1.0 is the pack's release 0.1.0 for Radiance 2.14.0 (plugin ABI 54). For
Radiance 2.10.1 use 2.10.1-r0.1.0.

## Build from source

```sh
tools/build.sh build              # takes the SDK from the stock image, builds in a ROCm image, runs the host tests
tools/package-release.sh build dist
```

This needs ROCm with clang for gfx1201, CMake 3.21 or newer, Ninja and Python 3. `ctest -L emu` runs the card kernels on a host emulator.
The pack builds against the SDK in the stock image, never against Radiance's sources. Copied files are under `vendor/`, and
`radiance-target.json` lists the upstream file and commit of each.

## Licence

Apache-2.0, like Radiance. It includes code from Radiance (Apache-2.0) and from ggml / llama.cpp (MIT); see NOTICE and LICENSES/.
