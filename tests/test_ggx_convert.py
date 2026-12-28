#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Erik Andersen
"""Host test of the pack's importer quantiser through STOCK rad-convert (no model, no card):

    test_ggx_convert.py GGX_IMPORT_TEST RAD_CONVERT RADIANCE_HOME [--keep DIR]

GGX_IMPORT_TEST is the pack's test program (tests/ggx_import_test.cpp), RAD_CONVERT the stock
converter, RADIANCE_HOME the pack's plugin directory followed by stock's (a:b).

1. A four-layer llama GGUF is written here with a tensor of every block type the importer
   writes (21: the fused q|k|v and gate|up of layer 0, part-by-part mixes in the other layers, a
   tied head), its blocks random and finite. tools/gguf-exact-convert.py converts it; it must add
   the importer rule by itself. Every weight `ggx` wrote in the container is then held to the
   GGUF's own block bytes (ggx_import_test --container: the planes packed back with the pack's
   libquant), and every one of the 21 types must be among them.
2. The same shapes in the six types stock imports by itself, converted without the rule and with
   it (--importer never / always): the two containers must hold the same planes, weight for
   weight (ggx_import_test --same-planes).
3. The file of 1 with every tensor stated at four dimensions, as llama-quantize writes it since
   llama.cpp 70c67e1cf, must give the container of 1, weight for weight.
4. The file of 1 stating a sliding window shorter than its context, which stock's reader calls mistral,
   must be refused with the key's name and nothing written; stating 0, it must give the planes of 1.
5. A rule whose src names another GGUF (same shapes, other blocks) must stop the conversion and
   leave no container.
"""
import os
import shutil
import struct
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
WRAPPER = os.path.join(HERE, "..", "tools", "gguf-exact-convert.py")

# GGUF type numbers, values a block covers, bytes a block.
TYPES = {
    "q4_0": (2, 32, 18), "q4_1": (3, 32, 20), "q5_0": (6, 32, 22), "q5_1": (7, 32, 24),
    "q8_0": (8, 32, 34), "q2_K": (10, 256, 84), "q3_K": (11, 256, 110), "q4_K": (12, 256, 144),
    "q5_K": (13, 256, 176), "q6_K": (14, 256, 210), "iq2_xxs": (16, 256, 66),
    "iq2_xs": (17, 256, 74), "iq3_xxs": (18, 256, 98), "iq1_s": (19, 256, 50),
    "iq4_nl": (20, 32, 18), "iq3_s": (21, 256, 110), "iq2_s": (22, 256, 82),
    "iq4_xs": (23, 256, 136), "iq1_m": (29, 256, 56), "q1_0": (41, 128, 18), "q2_0": (42, 64, 18),
}
N_EMBD, N_HEAD, N_KV, N_FF, N_VOCAB = 256, 4, 2, 512, 64
HEAD_DIM = N_EMBD // N_HEAD

# layer -> tensor -> type. Layer 0: q|k|v and gate|up of one type each (declared fused); the others:
# mixes (declared part by part). The head is tied to the token table.
EVERY = [
    {"attn_q": "q5_K", "attn_k": "q5_K", "attn_v": "q5_K", "attn_output": "iq4_xs",
     "ffn_gate": "q3_K", "ffn_up": "q3_K", "ffn_down": "q4_0"},
    {"attn_q": "q5_0", "attn_k": "q4_1", "attn_v": "iq4_nl", "attn_output": "q2_K",
     "ffn_gate": "iq3_s", "ffn_up": "iq3_xxs", "ffn_down": "iq2_s"},
    {"attn_q": "iq2_xs", "attn_k": "iq2_xxs", "attn_v": "q4_K", "attn_output": "iq1_s",
     "ffn_gate": "iq1_m", "ffn_up": "q5_1", "ffn_down": "q8_0"},
    {"attn_q": "q1_0", "attn_k": "q2_0", "attn_v": "q8_0", "attn_output": "q2_0",
     "ffn_gate": "q2_0", "ffn_up": "q1_0", "ffn_down": "q1_0"},
]
EVERY_EMBD = "q6_K"
NATIVE = [
    {"attn_q": "q4_K", "attn_k": "q4_K", "attn_v": "q6_K", "attn_output": "q4_K",
     "ffn_gate": "q4_K", "ffn_up": "q4_K", "ffn_down": "q6_K"},
    {"attn_q": "q8_0", "attn_k": "q8_0", "attn_v": "q8_0", "attn_output": "q5_1",
     "ffn_gate": "iq2_xxs", "ffn_up": "q5_1", "ffn_down": "iq2_xxs"},
    {"attn_q": "q5_K", "attn_k": "q5_K", "attn_v": "q5_K", "attn_output": "q5_K",
     "ffn_gate": "q5_K", "ffn_up": "q6_K", "ffn_down": "q5_K"},
]
NATIVE_EMBD = "q6_K"


def s(b):
    b = b.encode()
    return struct.pack("<Q", len(b)) + b


def kv_bytes(k, v):
    if isinstance(v, int):
        return s(k) + struct.pack("<II", 4, v)
    if isinstance(v, float):
        return s(k) + struct.pack("<If", 6, v)
    if isinstance(v, str):
        return s(k) + struct.pack("<I", 8) + s(v)
    if isinstance(v, list) and v and isinstance(v[0], int):
        return s(k) + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack("<%di" % len(v), *v)
    if isinstance(v, list):
        return s(k) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
    raise TypeError(v)


def write_gguf(path, kvs, tensors):
    """tensors: (name, dims as GGUF states them, type number, bytes)."""
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    hdr += b"".join(kv_bytes(k, v) for k, v in kvs.items())
    off, infos, blobs = 0, b"", []
    for name, dims, t, data in tensors:
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
        pad = (len(data) + 31) // 32 * 32
        blobs.append(data + b"\0" * (pad - len(data)))
        off += pad
    head = hdr + infos
    head += b"\0" * ((len(head) + 31) // 32 * 32 - len(head))
    with open(path, "wb") as f:
        f.write(head)
        for b in blobs:
            f.write(b)


class Maker:
    def __init__(self, test_bin, work):
        self.test_bin, self.work, self.seed = test_bin, work, 1

    def blocks(self, tname, rows, cols):
        _, per, size = TYPES[tname]
        n = rows * cols // per
        out = os.path.join(self.work, "blocks.bin")
        self.seed += 1
        subprocess.check_call([self.test_bin, "--blocks", tname, str(n), str(self.seed), out])
        with open(out, "rb") as f:
            data = f.read()
        assert len(data) == n * size, (tname, len(data), n * size)
        return data

    def model(self, path, layers, embd_type):
        toks = ["<s>", "</s>"] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
        toks += [chr(c) for c in range(ord("A"), ord("Z") + 1)]
        merges = []
        while len(toks) < N_VOCAB:
            a, b = toks[2 + len(merges)], toks[3 + len(merges)]
            merges.append("%s %s" % (a, b))
            toks.append(a + b)
        kvs = {
            "general.architecture": "llama", "general.name": "ggx-test",
            "llama.block_count": len(layers), "llama.embedding_length": N_EMBD,
            "llama.attention.head_count": N_HEAD, "llama.attention.head_count_kv": N_KV,
            "llama.feed_forward_length": N_FF, "llama.context_length": 2048,
            "llama.vocab_size": N_VOCAB, "llama.attention.layer_norm_rms_epsilon": 1e-5,
            "llama.rope.freq_base": 10000.0, "llama.rope.dimension_count": HEAD_DIM,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": toks,
            "tokenizer.ggml.token_type": [3, 3] + [1] * (N_VOCAB - 2),
            "tokenizer.ggml.merges": merges,
            "tokenizer.ggml.bos_token_id": 0, "tokenizer.ggml.eos_token_id": 1,
        }
        ones = struct.pack("<%df" % N_EMBD, *([1.0] * N_EMBD))
        ts = [("token_embd.weight", [N_EMBD, N_VOCAB], TYPES[embd_type][0],
               self.blocks(embd_type, N_VOCAB, N_EMBD))]
        shapes = {"attn_q": (N_HEAD * HEAD_DIM, N_EMBD), "attn_k": (N_KV * HEAD_DIM, N_EMBD),
                  "attn_v": (N_KV * HEAD_DIM, N_EMBD), "attn_output": (N_EMBD, N_HEAD * HEAD_DIM),
                  "ffn_gate": (N_FF, N_EMBD), "ffn_up": (N_FF, N_EMBD), "ffn_down": (N_EMBD, N_FF)}
        for i, layer in enumerate(layers):
            ts.append(("blk.%d.attn_norm.weight" % i, [N_EMBD], 0, ones))
            for name in ("attn_q", "attn_k", "attn_v", "attn_output"):
                rows, cols = shapes[name]
                ts.append(("blk.%d.%s.weight" % (i, name), [cols, rows], TYPES[layer[name]][0],
                           self.blocks(layer[name], rows, cols)))
            ts.append(("blk.%d.ffn_norm.weight" % i, [N_EMBD], 0, ones))
            for name in ("ffn_gate", "ffn_up", "ffn_down"):
                rows, cols = shapes[name]
                ts.append(("blk.%d.%s.weight" % (i, name), [cols, rows], TYPES[layer[name]][0],
                           self.blocks(layer[name], rows, cols)))
        ts.append(("output_norm.weight", [N_EMBD], 0, ones))
        write_gguf(path, kvs, ts)
        return kvs, ts


def main():
    argv = sys.argv[1:]
    keep = None
    if "--keep" in argv:
        i = argv.index("--keep")
        keep = argv[i + 1]
        del argv[i:i + 2]
    if len(argv) != 3:
        print(__doc__, file=sys.stderr)
        return 2
    test_bin, rad_convert, home = argv
    work = keep or tempfile.mkdtemp(prefix="ggx_convert.")
    os.makedirs(work, exist_ok=True)
    env = dict(os.environ)
    env["PATH"] = os.path.dirname(os.path.abspath(rad_convert)) + os.pathsep + env.get("PATH", "")
    env["RADIANCE_HOME"] = home
    fails = []

    def check(ok, what):
        print("%s %s" % ("ok  " if ok else "FAIL", what))
        if not ok:
            fails.append(what)

    def convert(gguf, out, *args):
        """The wrapper, --local; (rc, its output)."""
        cmd = [sys.executable, "-I", "-B", WRAPPER, gguf, "-o", out, "--local"] + list(args)
        p = subprocess.run(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        with open(out + ".log", "w") as f:
            f.write(" ".join(cmd) + "\n" + p.stdout)
        return p.returncode, p.stdout

    def exact(log, what):
        """Not a check: whether the converter's f32 and the pack's dequantisation were the same
        bits everywhere, or within the importer's tolerance somewhere (it says so once)."""
        n = log.count("to the last few bits only")
        print("note %s: the converter's f32 and the pack's dequantisation %s"
              % (what, "differ in their last bits somewhere (within tolerance)" if n else
                 "are the same bits in every value"))

    def tool(*args):
        p = subprocess.run([test_bin] + list(args), stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, text=True)
        return p.returncode, p.stdout

    mk = Maker(test_bin, work)

    # 1. every type the importer writes
    every = os.path.join(work, "every.gguf")
    kvs, ts = mk.model(every, EVERY, EVERY_EMBD)
    out = os.path.join(work, "every.rad")
    rc, log = convert(every, out)
    check(rc == 0 and os.path.isfile(out), "stock rad-convert converts every.gguf with the pack (rc %d)" % rc)
    check("*=ggx:src=" in log, "the wrapper added the importer rule by itself")
    if rc != 0:
        print(log[-6000:])
    else:
        exact(log, "every.gguf")
        rc, txt = tool("--container", out, every)
        print(txt, end="")
        check(rc == 0, "every weight ggx wrote is the GGUF's blocks, byte for byte")
        seen = {ln.split()[1] for ln in txt.splitlines() if ln.startswith("ggx-container:") and
                "block bytes identical" in ln}
        want = {t for layer in EVERY for t in layer.values()} | {EVERY_EMBD}
        check(len(want) == 21 and seen == want,
              "all 21 block types are among them (missing: %s)" % (sorted(want - seen) or "none"))
        last = [ln for ln in txt.splitlines() if "written by ggx" in ln]
        n_other = int(last[0].split(";")[1].split()[0]) if last else -1
        check(n_other == 0, "no block-coded weight was written by anything else (%d)" % n_other)

    # 2. stock's own types: the same planes with and without the importer
    native = os.path.join(work, "native.gguf")
    mk.model(native, NATIVE, NATIVE_EMBD)
    a, b = os.path.join(work, "native-stock.rad"), os.path.join(work, "native-ggx.rad")
    rc_a, log_a = convert(native, a, "--importer", "never")
    rc_b, log_b = convert(native, b, "--importer", "always")
    check(rc_a == 0 and "*=ggx:src=" not in log_a and os.path.isfile(a),
          "native.gguf converts with stock's own import (rc %d)" % rc_a)
    check(rc_b == 0 and "*=ggx:src=" in log_b and os.path.isfile(b),
          "native.gguf converts through the importer (rc %d)" % rc_b)
    if rc_a == 0 and rc_b == 0:
        exact(log_b, "native.gguf")
        rc, txt = tool("--same-planes", a, b)
        print(txt, end="")
        check(rc == 0, "stock's import and the importer wrote the same planes")
        rc, txt = tool("--container", b, native)
        print(txt, end="")
        check(rc == 0, "and the importer's are the GGUF's blocks")
    else:
        print((log_a if rc_a else log_b)[-6000:])

    # 3. the same file with four stated dimensions
    four = os.path.join(work, "four.gguf")
    write_gguf(four, kvs, [(n, d + [1] * (4 - len(d)), t, b) for n, d, t, b in ts])
    out4 = os.path.join(work, "four.rad")
    rc4, log = convert(four, out4)
    check(rc4 == 0 and os.path.isfile(out4), "every.gguf stated at four dimensions converts (rc %d)" % rc4)
    check(not os.path.exists(out4 + ".parts"), "and its copy is gone")
    if rc4 == 0 and os.path.isfile(out):
        rc, txt = tool("--same-planes", out, out4)
        print(txt, end="")
        check(rc == 0, "to the same planes")
    else:
        print(log[-6000:])

    # 4. a sliding window
    window, out5 = os.path.join(work, "window.gguf"), os.path.join(work, "window.rad")
    write_gguf(window, dict(kvs, **{"llama.attention.sliding_window": 64}), ts)
    rc5, log = convert(window, out5)
    check(rc5 != 0 and not os.path.exists(out5), "a file with a sliding window is refused (rc %d)" % rc5)
    check("states llama.attention.sliding_window 64" in log, "and the refusal names the key")
    window = os.path.join(work, "window0.gguf")
    write_gguf(window, dict(kvs, **{"llama.attention.sliding_window": 0}), ts)
    rc5, log = convert(window, out5)
    check(rc5 == 0 and os.path.isfile(out5), "a file that states 0 converts (rc %d)" % rc5)
    if rc5 == 0 and os.path.isfile(out):
        rc, txt = tool("--same-planes", out, out5)
        print(txt, end="")
        check(rc == 0, "to the same planes")
    else:
        print(log[-6000:])

    # 5. a rule naming another file is refused, nothing written
    other = os.path.join(work, "other.gguf")
    mk.model(other, EVERY, EVERY_EMBD)
    out3 = os.path.join(work, "wrong.rad")
    p = subprocess.run([rad_convert, every, "--set", "quantization_config.quant_method=gguf_exact",
                        "--quant", "*=ggx:src=" + other, "-o", out3], env=env,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    check(p.returncode != 0 and not os.path.exists(out3),
          "a rule whose src is another file stops the conversion (rc %d)" % p.returncode)
    check("did not read the same tensor rows" in p.stdout, "and says the rows differ")
    if p.returncode == 0 or "did not read the same tensor rows" not in p.stdout:
        print(p.stdout[-4000:])

    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    print("test_ggx_convert: %d failed" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
