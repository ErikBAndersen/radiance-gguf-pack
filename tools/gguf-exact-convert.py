#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Erik Andersen
"""gguf-exact-convert.py -- convert a llama.cpp GGUF into a Radiance container that the pack's
gguf_exact plugin serves from the file's own blocks, with STOCK rad-convert (Radiance 2.13.0).

It reads the GGUF header (and one small tensor, rope_freqs.weight) and runs

    rad-convert FILE.gguf --set quantization_config.quant_method=gguf_exact [--set ...] \
        [--quant '*=ggx:src=FILE.gguf'] -o OUT.rad

adding what stock rad-convert does not take from the file itself:

  * Llama 3's rotary scaling. llama.cpp's converter stores it as the tensor rope_freqs.weight, not
    as keys; a plugin cannot read tensor values while it declares, so the four parameters
    (rope_type llama3, factor, low_freq_factor, high_freq_factor, original_max_position_embeddings)
    are recovered here, the tensor recomputed from them entry for entry (within 1e-5, as our
    in-tree reader does), and passed as --set rope_scaling.*. Any other rope_freqs.weight is refused.
  * The file's sampling defaults (general.sampling.temp / top_k / top_p / min_p) as the engine's
    generation.* keys. Other general.sampling.* keys are listed as not used.
  * The block types. Stock rad-convert imports q8_0, q4_K, q6_K, q5_1 and iq2_xxs as their planes
    by itself (f32 and bf16 tensors are kept as they are). A file with any other block type the
    pack's importer writes (q4_0 q4_1 q5_0 q2_K q3_K q5_K iq4_nl iq4_xs iq2_xs iq2_s iq3_xxs iq3_s
    iq1_s iq1_m) is converted with the rule `*=ggx:src=FILE.gguf`: the pack's quantiser plugin
    `ggx` (quantizers/ggx_import.so) then writes each tensor's own blocks as their planes, and
    checks them against the f32 rad-convert read. Any other type is refused by tensor name (q1_0,
    q2_0, tq1_0, tq2_0, mxfp4: stock rad-convert cannot read them; f16, which no rule here keeps).
    --importer always uses the rule for every file, never refuses the file instead.
  * A SentencePiece vocabulary without merges (Mistral v0.3, Gemma): stock Radiance tokenises it
    as BPE over single characters, so text prompts would not match llama.cpp. Give the model's
    tokenizer.json (--tokenizer) or say --allow-spm-as-bpe (for token-id clients only).

Runs rad-convert either in the stock image (--docker IMAGE, the default; the pack's plugin
directory mounted ahead of the image's) or from PATH (--local, RADIANCE_HOME set by the caller).
Python 3.8+, standard library only (the stock image has no python, so this runs on the host).
"""
import argparse
import math
import os
import shlex
import struct
import subprocess
import sys

GGML_TYPES = {
    0: "f32", 1: "f16", 2: "q4_0", 3: "q4_1", 6: "q5_0", 7: "q5_1", 8: "q8_0", 9: "q8_1",
    10: "q2_K", 11: "q3_K", 12: "q4_K", 13: "q5_K", 14: "q6_K", 15: "q8_K", 16: "iq2_xxs",
    17: "iq2_xs", 18: "iq3_xxs", 19: "iq1_s", 20: "iq4_nl", 21: "iq3_s", 22: "iq2_s",
    23: "iq4_xs", 24: "i8", 25: "i16", 26: "i32", 27: "i64", 28: "f64", 29: "iq1_m", 30: "bf16",
    34: "tq1_0", 35: "tq2_0", 39: "mxfp4", 41: "q1_0", 42: "q2_0",
}
# Stock 2.13.0 rad-convert imports these GGUF block types as planes with no recipe
# (core/format/checkpoint.cpp, ggml_plane_encoding); f32 and bf16 tensors are kept as they are.
IMPORTED = {"q8_0", "q4_K", "q6_K", "q5_1", "iq2_xxs"}
# The pack's importer quantiser `ggx` (quant/ggx_import) writes these as their planes through the
# rule this script adds: the types stock rad-convert can dequantise and the pack's libquant has
# planes for. The list in quant/ggx_import/ggx_import.cpp (stock_decodes) is the same one.
GGX = IMPORTED | {"q4_0", "q4_1", "q5_0", "q2_K", "q3_K", "q5_K", "iq4_nl", "iq4_xs", "iq2_xs",
                  "iq2_s", "iq3_xxs", "iq3_s", "iq1_s", "iq1_m"}
KEPT = {"f32", "bf16"}
ARCHES = {"llama", "qwen3"}
SAMPLING = {   # GGUF general.sampling.* -> the engine's generation.* (core/gen_config.cpp)
    "general.sampling.temp": "generation.temperature",
    "general.sampling.top_k": "generation.top_k",
    "general.sampling.top_p": "generation.top_p",
    "general.sampling.min_p": "generation.min_p",
}


class GgufError(Exception):
    pass


def read_gguf(path, want_tensor=None):
    """The header of a GGUF file: (kv dict, [(name, dims, type, offset)], data_start, tensor bytes
    of `want_tensor` as f32 list or None). Arrays of strings are kept as lists; tokens are read."""
    with open(path, "rb") as f:
        def rd(n):
            b = f.read(n)
            if len(b) != n:
                raise GgufError("%s: truncated header" % path)
            return b

        def u32():
            return struct.unpack("<I", rd(4))[0]

        def u64():
            return struct.unpack("<Q", rd(8))[0]

        def string():
            return rd(u64()).decode("utf-8", "replace")

        scalar = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?",
                  10: "<Q", 11: "<q", 12: "<d"}

        def value(t):
            if t in scalar:
                fmt = scalar[t]
                return struct.unpack(fmt, rd(struct.calcsize(fmt)))[0]
            if t == 8:
                return string()
            if t == 9:
                et, n = u32(), u64()
                return [value(et) for _ in range(n)]
            raise GgufError("%s: unknown GGUF value type %d" % (path, t))

        if rd(4) != b"GGUF":
            raise GgufError("%s: not a GGUF file" % path)
        ver = u32()
        if ver not in (2, 3):
            raise GgufError("%s: GGUF version %d (2 or 3 read here)" % (path, ver))
        n_t, n_kv = u64(), u64()
        kv = {}
        for _ in range(n_kv):
            k = string()
            kv[k] = value(u32())
        tensors = []
        for _ in range(n_t):
            name = string()
            nd = u32()
            dims = [u64() for _ in range(nd)]
            t = u32()
            off = u64()
            tensors.append((name, dims, t, off))
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data = (pos + align - 1) // align * align
        want = None
        for name, dims, t, off in tensors:
            if name == want_tensor:
                if t != 0 or len(dims) != 1:
                    raise GgufError("%s: %s is not a 1-d f32 tensor" % (path, name))
                f.seek(data + off)
                want = list(struct.unpack("<%df" % dims[0], rd(4 * dims[0])))
        return kv, tensors, data, want


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def llama3_from_freqs(freqs, head_dim, theta, orig):
    """Recover rope_type llama3's (factor, low_freq_factor, high_freq_factor) from llama.cpp's
    rope_freqs.weight (conversion/llama.py, generate_extra_tensors): Meta's low 1 / high 4 first,
    else the two the blended entries fix. None when no llama3 scaling recomputes every entry within
    1e-5. Ported from the series' GGUF reader (1ecb53ae, core/format/checkpoint.cpp)."""
    half = head_dim // 2
    if len(freqs) != half:
        return None

    def inv(i):   # torch's f32 1 / base ** (arange(0, dim, 2) / dim)
        e = f32(f32(2 * i) / f32(head_dim))
        return f32(1.0 / f32(math.pow(theta, e)))

    def factors(factor, lo, hi, i):
        wl = 2.0 * math.pi / inv(i)
        if wl < orig / hi:
            return 1.0
        if wl > orig / lo:
            return factor
        s = (orig / wl - lo) / (hi - lo)
        return 1.0 / ((1.0 - s) / factor + s)

    factor = max(freqs)

    def matches(lo, hi):
        if not (lo > 0.0) or not (hi > lo):
            return False
        return all(abs(factors(factor, lo, hi, i) - freqs[i]) <= 1e-5 * freqs[i]
                   for i in range(half))

    lo, hi = 1.0, 4.0
    if factor > 1.0 and matches(lo, hi):
        return factor, lo, hi
    pts = [(inv(i), (1.0 / v - 1.0 / factor) / (1.0 - 1.0 / factor))
           for i, v in enumerate(freqs) if 1.0 < v < factor]
    if factor > 1.0 and len(pts) >= 2:
        (p0, s0), (p1, s1) = pts[0], pts[-1]
        if p1 != p0:
            a = (s1 - s0) / (p1 - p0)
            b = s0 - a * p0
            if a != 0:
                width = orig / (2.0 * math.pi * a)
                lo = -b * width
                hi = lo + width
                if math.isfinite(lo) and math.isfinite(hi) and matches(lo, hi):
                    return factor, lo, hi
    return None


def g17(x):
    return "%.17g" % x


def plan(path, tokenizer=None, allow_spm_as_bpe=False, log=print, importer="auto", info=None):
    """The --set pairs for one GGUF, or GgufError naming what is refused. `importer` is auto (use
    the pack's `ggx` rule when a tensor needs it), always or never; `info`, a dict when given,
    gets "ggx": the block types that need the rule, sorted (empty when the rule is not used)."""
    kv, tensors, _, freqs = read_gguf(path, want_tensor="rope_freqs.weight")
    arch = kv.get("general.architecture")
    if arch not in ARCHES:
        raise GgufError("%s: architecture %r; gguf_exact serves %s" % (path, arch, sorted(ARCHES)))
    sets = [("quantization_config.quant_method", "gguf_exact")]

    # Block types.
    bad, counts, need = [], {}, set()
    for name, dims, t, _ in tensors:
        tn = GGML_TYPES.get(t, "type %d" % t)
        counts[tn] = counts.get(tn, 0) + 1
        if name == "rope_freqs.weight":
            continue
        if tn in IMPORTED or tn in KEPT:
            continue
        if tn in GGX and importer != "never":
            need.add(tn)
        else:
            bad.append("%s (%s)" % (name, tn))
    log("types: " + ", ".join("%s %d" % (k, counts[k]) for k in sorted(counts)))
    if bad:
        some = ", ".join(bad[:8]) + (" ..." if len(bad) > 8 else "")
        if importer == "never":
            raise GgufError(
                "%d tensor(s) of block types stock rad-convert 2.13.0 does not import without a "
                "recipe (it imports %s), and --importer never: %s"
                % (len(bad), ", ".join(sorted(IMPORTED)), some))
        raise GgufError(
            "%d tensor(s) of types neither stock rad-convert 2.13.0 imports (%s) nor the pack's "
            "importer writes (%s): %s" % (len(bad), ", ".join(sorted(IMPORTED)),
                                          ", ".join(sorted(GGX - IMPORTED)), some))
    if importer == "always":
        need |= {t for t in counts if t in GGX}
    if need:
        log("importer: the rule *=ggx:src=FILE writes the file's own blocks as their planes (%s "
            "%s); quantizers/ggx_import.so of the pack must be on RADIANCE_HOME"
            % (", ".join(sorted(need)),
               "need it" if importer == "auto" else "and every other block type, --importer always"))
    if info is not None:
        info["ggx"] = sorted(need)

    # Llama 3 rotary scaling.
    if freqs is not None:
        if arch != "llama":
            raise GgufError("%s: rope_freqs.weight in a %s file; read for llama only" % (path, arch))
        if ("%s.rope.scaling.type" % arch) in kv:
            raise GgufError("%s: the file states a rotary scaling (%s) and rope_freqs.weight both"
                            % (path, kv["%s.rope.scaling.type" % arch]))
        n_embd = int(kv["%s.embedding_length" % arch])
        n_head = int(kv["%s.attention.head_count" % arch])
        head_dim = int(kv.get("%s.attention.key_length" % arch, n_embd // n_head))
        theta = float(kv.get("%s.rope.freq_base" % arch, 10000.0))
        orig = float(kv.get("%s.rope.scaling.original_context_length" % arch, 8192))
        got = llama3_from_freqs(freqs, head_dim, theta, orig)
        if got is None:
            raise GgufError("%s: rope_freqs.weight (largest factor %g) is not llama3 frequency "
                            "scaling at theta %g, original context %g; it is not served unscaled"
                            % (path, max(freqs) if freqs else 0.0, theta, orig))
        factor, lo, hi = got
        sets += [("rope_scaling.rope_type", "llama3"), ("rope_scaling.factor", g17(factor)),
                 ("rope_scaling.low_freq_factor", g17(lo)),
                 ("rope_scaling.high_freq_factor", g17(hi)),
                 ("rope_scaling.original_max_position_embeddings", g17(orig))]
        log("rope_freqs.weight is llama3 rotary scaling: factor %g, low_freq_factor %g, "
            "high_freq_factor %g, original context %g (every one of its %d entries recomputed "
            "within 1e-5)" % (factor, lo, hi, orig, len(freqs)))

    # Sampling defaults.
    for k in sorted(kv):
        if not k.startswith("general.sampling."):
            continue
        if k in SAMPLING:
            sets.append((SAMPLING[k], g17(float(kv[k])) if isinstance(kv[k], float) else str(kv[k])))
            log("sampling: %s = %s -> %s" % (k, kv[k], SAMPLING[k]))
        else:
            log("sampling: %s = %s is not used (the engine has no such setting)" % (k, kv[k]))

    # Tokenizer.
    model = kv.get("tokenizer.ggml.model")
    if model == "llama" and not kv.get("tokenizer.ggml.merges"):
        if tokenizer:
            log("tokenizer: SentencePiece vocabulary without merges; using %s" % tokenizer)
        elif allow_spm_as_bpe:
            log("tokenizer: SentencePiece vocabulary without merges, tokenised by stock Radiance as "
                "BPE over single characters (--allow-spm-as-bpe): text prompts will not match "
                "llama.cpp's tokens; clients sending token ids are unaffected")
        else:
            raise GgufError(
                "%s: a SentencePiece vocabulary without merges, which stock Radiance tokenises as "
                "BPE over single characters (text prompts would not match llama.cpp); give the "
                "model's tokenizer.json with --tokenizer, or --allow-spm-as-bpe for token-id "
                "clients" % path)
    return sets


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("gguf", help="the .gguf file (one file; split GGUFs are not read)")
    ap.add_argument("-o", "--out", required=True, help="the container to write (.rad)")
    ap.add_argument("--tokenizer", help="the model's tokenizer.json (SentencePiece vocabularies)")
    ap.add_argument("--allow-spm-as-bpe", action="store_true",
                    help="convert a SentencePiece vocabulary without merges anyway")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--docker", metavar="IMAGE", default="stilldeadcode/radiance:2.13.0",
                      help="run rad-convert in this stock image (default %(default)s)")
    mode.add_argument("--local", action="store_true",
                      help="run rad-convert from PATH (set RADIANCE_HOME to the pack first)")
    ap.add_argument("--plugins", help="the pack's plugin directory (radiance_home), for --docker; "
                    "default: the directory above this script's, if it has architectures/")
    ap.add_argument("--importer", choices=("auto", "always", "never"), default="auto",
                    help="the pack's importer rule (*=ggx:src=FILE): auto adds it when a tensor's "
                    "block type is one stock rad-convert does not import by itself (default); "
                    "always adds it; never refuses such a file")
    ap.add_argument("--docker-opts", default="", help="extra docker run options (quoted)")
    ap.add_argument("--timeout", type=int, default=7200, help="seconds (docker), default 7200")
    ap.add_argument("--dry-run", action="store_true", help="print the command, run nothing")
    ap.epilog = ("Arguments after -- go to rad-convert as they are (e.g. -- --max-ctx 8192 "
                 "--plan-only).")
    argv = list(sys.argv[1:] if argv is None else argv)
    extra = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)

    def log(msg):
        print("gguf-exact-convert: " + msg, file=sys.stderr)

    info = {}
    try:
        sets = plan(a.gguf, a.tokenizer, a.allow_spm_as_bpe, log, a.importer, info)
    except (GgufError, OSError, KeyError, ValueError) as e:
        log("refused: %s" % e)
        return 2

    gg = os.path.abspath(a.gguf)
    # The rule's src is the file as rad-convert sees it. A rule's options are split at commas
    # (core/format/recipe.cpp), so a path with one cannot be named.
    seen_as = gg if a.local else "/in/" + os.path.basename(gg)
    if info["ggx"] and "," in seen_as:
        log("refused: the importer rule cannot name a path with a comma (%s); rename the file"
            % seen_as)
        return 2
    out = os.path.abspath(a.out)
    tok = os.path.abspath(a.tokenizer) if a.tokenizer else None
    tail = []
    for k, v in sets:
        tail += ["--set", "%s=%s" % (k, v)]
    if info["ggx"]:
        tail += ["--quant", "*=ggx:src=" + seen_as]
    tail += extra
    if a.local:
        cmd = ["rad-convert", gg] + (["--tokenizer", tok] if tok else []) + tail + ["-o", out]
        if a.dry_run:
            print(" ".join(shlex.quote(c) for c in cmd))
            return 0
        return subprocess.call(cmd)

    plugins = a.plugins
    if not plugins:
        here = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        plugins = here if os.path.isdir(os.path.join(here, "architectures")) else None
    if not plugins or not os.path.isdir(os.path.join(plugins, "architectures")):
        log("refused: --plugins DIR (the pack's radiance_home, with architectures/gguf_exact.so)")
        return 2
    plugins = os.path.abspath(plugins)
    if info["ggx"] and not os.path.isfile(os.path.join(plugins, "quantizers", "ggx_import.so")):
        log("refused: %s has no quantizers/ggx_import.so (the pack's importer), which this file's "
            "block types need: %s" % (plugins, ", ".join(info["ggx"])))
        return 2
    name = "gguf-exact-convert-%d" % os.getpid()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    cmd = ["timeout", "-k", "120", str(a.timeout), "docker", "run", "--rm", "--init",
           "--name", name, "--network", "none", "--user", "%d:%d" % (os.getuid(), os.getgid()),
           "-v", "%s:/plugins:ro" % plugins,
           "-e", "RADIANCE_HOME=/plugins:/opt/radiance/share/radiance",
           "-v", "%s:/in/%s:ro" % (gg, os.path.basename(gg)),
           "-v", "%s:/out" % os.path.dirname(out)]
    if tok:
        cmd += ["-v", "%s:/in/tokenizer.json:ro" % tok]
    cmd += shlex.split(a.docker_opts)
    cmd += ["--entrypoint", "rad-convert", a.docker, "/in/" + os.path.basename(gg)]
    cmd += (["--tokenizer", "/in/tokenizer.json"] if tok else []) + tail
    cmd += ["-o", "/out/" + os.path.basename(out)]
    if a.dry_run:
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    try:
        rc = subprocess.call(cmd)
    finally:
        subprocess.call(["docker", "rm", "-f", name], stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL)
    return rc


if __name__ == "__main__":
    sys.exit(main())
