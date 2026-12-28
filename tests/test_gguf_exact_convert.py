#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Erik Andersen
"""Host tests of tools/gguf-exact-convert.py on small GGUF files written here (no model needed):
the header reader, the Llama 3 rotary scaling recovered from rope_freqs.weight (Meta's values and
others, a tensor that is not llama3 refused), the block-type check and the importer rule it adds,
the sampling keys and the
SentencePiece-without-merges refusal. The rope_freqs tensors are computed as llama.cpp's
conversion/llama.py computes them (generate_extra_tensors), in f32."""
import importlib.util
import math
import os
import struct
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location(
    "gec", os.path.join(HERE, "..", "tools", "gguf-exact-convert.py"))
gec = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gec)


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def llama3_freqs(dim, theta, factor, lo, hi, orig):
    out = []
    for i in range(dim // 2):
        inv = f32(1.0 / f32(math.pow(f32(theta), f32(f32(2 * i) / f32(dim)))))
        wl = 2.0 * math.pi / inv
        if wl < orig / hi:
            out.append(1.0)
        elif wl > orig / lo:
            out.append(f32(factor))
        else:
            s = (orig / wl - lo) / (hi - lo)
            out.append(f32(1.0 / ((1.0 - s) / factor + s)))
    return out


def s(b):
    b = b.encode()
    return struct.pack("<Q", len(b)) + b


def kv_bytes(k, v):
    if isinstance(v, bool):
        return s(k) + struct.pack("<I?", 7, v)
    if isinstance(v, int):
        return s(k) + struct.pack("<Ii", 5, v)
    if isinstance(v, float):
        return s(k) + struct.pack("<If", 6, v)
    if isinstance(v, str):
        return s(k) + struct.pack("<I", 8) + s(v)
    if isinstance(v, list):   # of strings
        return s(k) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
    raise TypeError(v)


def write_gguf(path, kvs, tensors):
    """tensors: (name, dims, ggml_type, bytes)."""
    hdr = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(kvs))
    hdr += b"".join(kv_bytes(k, v) for k, v in kvs.items())
    off, infos, blobs = 0, b"", b""
    for name, dims, t, data in tensors:
        infos += s(name) + struct.pack("<I", len(dims)) + b"".join(struct.pack("<Q", d) for d in dims)
        infos += struct.pack("<IQ", t, off)
        pad = (len(data) + 31) // 32 * 32
        blobs += data + b"\0" * (pad - len(data))
        off += pad
    head = hdr + infos
    head += b"\0" * ((len(head) + 31) // 32 * 32 - len(head))
    with open(path, "wb") as f:
        f.write(head + blobs)


def llama_kvs(**more):
    kv = {
        "general.architecture": "llama", "llama.block_count": 2, "llama.embedding_length": 128,
        "llama.attention.head_count": 2, "llama.attention.head_count_kv": 1,
        "llama.rope.freq_base": 500000.0, "llama.context_length": 131072,
        "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.tokens": ["a", "b"],
        "tokenizer.ggml.merges": ["a b"],
    }
    kv.update(more)
    return kv


def f32_tensor(name, vals):
    return (name, [len(vals)], 0, struct.pack("<%df" % len(vals), *vals))


QK = ("blk.0.attn_q.weight", [256, 128], 12, b"\0" * (128 * 144))   # q4_K: 144 bytes a block


class Plan(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "m.gguf")
        self.log = []

    def tearDown(self):
        self.dir.cleanup()

    def plan(self, kvs, tensors, **kw):
        write_gguf(self.path, kvs, tensors)
        return dict(gec.plan(self.path, log=self.log.append, **kw))

    def test_meta_llama3_values_are_recovered(self):
        fr = llama3_freqs(64, 500000.0, 32.0, 1.0, 4.0, 8192.0)
        p = self.plan(llama_kvs(), [QK, f32_tensor("rope_freqs.weight", fr)])
        self.assertEqual(p["quantization_config.quant_method"], "gguf_exact")
        self.assertEqual(p["rope_scaling.rope_type"], "llama3")
        self.assertEqual(float(p["rope_scaling.factor"]), 32.0)
        self.assertEqual(float(p["rope_scaling.low_freq_factor"]), 1.0)
        self.assertEqual(float(p["rope_scaling.high_freq_factor"]), 4.0)
        self.assertEqual(float(p["rope_scaling.original_max_position_embeddings"]), 8192.0)

    def test_other_llama3_values_are_recovered(self):
        fr = llama3_freqs(64, 500000.0, 8.0, 2.0, 16.0, 8192.0)
        p = self.plan(llama_kvs(), [QK, f32_tensor("rope_freqs.weight", fr)])
        self.assertAlmostEqual(float(p["rope_scaling.low_freq_factor"]), 2.0, places=3)
        self.assertAlmostEqual(float(p["rope_scaling.high_freq_factor"]), 16.0, places=2)
        self.assertEqual(float(p["rope_scaling.factor"]), 8.0)

    def test_a_tensor_that_is_not_llama3_is_refused(self):
        fr = llama3_freqs(64, 500000.0, 32.0, 1.0, 4.0, 8192.0)
        fr[3] = fr[3] * 1.5 + 0.25
        with self.assertRaisesRegex(gec.GgufError, "not llama3 frequency scaling"):
            self.plan(llama_kvs(), [QK, f32_tensor("rope_freqs.weight", fr)])

    def test_rope_freqs_stated_at_four_dimensions(self):
        """llama-quantize since llama.cpp 70c67e1cf states [32, 1, 1, 1] where older ones state [32]."""
        rf = f32_tensor("rope_freqs.weight", llama3_freqs(64, 500000.0, 32.0, 1.0, 4.0, 8192))
        want = self.plan(llama_kvs(), [QK, rf])
        four = [(n, d + [1] * (4 - len(d)), t, b) for n, d, t, b in (QK, rf)]
        self.assertEqual(self.plan(llama_kvs(), four), want)
        self.assertEqual(want["rope_scaling.rope_type"], "llama3")
        self.assertTrue(any("states four for every tensor" in m for m in self.log))

    def test_no_rope_freqs_no_scaling_keys(self):
        p = self.plan(llama_kvs(), [QK])
        self.assertNotIn("rope_scaling.rope_type", p)

    def test_block_types_stock_does_not_import_use_the_importer(self):
        q5k = ("blk.0.ffn_down.weight", [256, 128], 13, b"\0" * (128 * 176))
        info = {}
        self.plan(llama_kvs(), [QK, q5k], info=info)
        self.assertEqual(info["ggx"], ["q5_K"])
        self.assertTrue(any("*=ggx:src=FILE" in m and "q5_K" in m for m in self.log))
        # only stock's own types: no rule, unless asked for
        info = {}
        self.plan(llama_kvs(), [QK], info=info)
        self.assertEqual(info["ggx"], [])
        self.plan(llama_kvs(), [QK, q5k], importer="always", info=info)
        self.assertEqual(info["ggx"], ["q4_K", "q5_K"])
        # --importer never: the release behaviour, refused by tensor name
        with self.assertRaisesRegex(gec.GgufError, r"blk\.0\.ffn_down\.weight \(q5_K\)"):
            self.plan(llama_kvs(), [QK, q5k], importer="never")

    def test_types_nothing_imports_are_refused_by_name(self):
        for t, name, size in ((42, "q2_0", 34), (41, "q1_0", 18), (1, "f16", 2 * 256), (34, "tq1_0", 54)):
            bad = ("blk.0.ffn_down.weight", [256, 128], t, b"\0" * (128 * size))
            with self.assertRaisesRegex(gec.GgufError, r"blk\.0\.ffn_down\.weight \(%s\)" % name):
                self.plan(llama_kvs(), [QK, bad])

    def test_the_importer_list_is_the_plugins(self):
        with open(os.path.join(HERE, "..", "quant", "ggx_import", "ggx_import.cpp")) as f:
            src = f.read()
        body = src[src.index("bool stock_decodes"):]
        body = body[:body.index("default:")]
        import re
        got = set()
        for m in re.findall(r"GGML_TYPE_(\w+)", body):
            got.add(m.lower()[:-2] + "_K" if m.endswith("_K") else m.lower())
        self.assertEqual(got, gec.GGX)

    def test_sampling_keys_are_mapped_and_others_listed(self):
        p = self.plan(llama_kvs(**{"general.sampling.temp": 0.5, "general.sampling.top_k": 20,
                                   "general.sampling.mirostat": 2}), [QK])
        self.assertEqual(float(p["generation.temperature"]), 0.5)
        self.assertEqual(p["generation.top_k"], "20")
        self.assertTrue(any("mirostat" in m and "not used" in m for m in self.log))

    def test_spm_without_merges_needs_a_tokenizer(self):
        kv = llama_kvs(**{"tokenizer.ggml.model": "llama"})
        del kv["tokenizer.ggml.merges"]
        with self.assertRaisesRegex(gec.GgufError, "SentencePiece"):
            self.plan(kv, [QK])
        self.plan(kv, [QK], tokenizer="tokenizer.json")
        self.plan(kv, [QK], allow_spm_as_bpe=True)

    def test_other_architectures_are_refused(self):
        with self.assertRaisesRegex(gec.GgufError, "architecture"):
            self.plan(llama_kvs(**{"general.architecture": "gemma3"}), [QK])

    def test_dry_run_command(self):
        write_gguf(self.path, llama_kvs(), [QK])
        os.makedirs(os.path.join(self.dir.name, "home", "architectures"))
        out = os.path.join(self.dir.name, "o.rad")
        import io
        import contextlib
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf), contextlib.redirect_stderr(io.StringIO()):
            rc = gec.main([self.path, "-o", out, "--plugins", os.path.join(self.dir.name, "home"),
                           "--dry-run", "--", "--max-ctx", "8192"])
        self.assertEqual(rc, 0)
        cmd = buf.getvalue()
        for want in ("timeout -k 120", "--rm --init", "RADIANCE_HOME=/plugins:/opt/radiance",
                     "--set quantization_config.quant_method=gguf_exact", "--max-ctx 8192",
                     "-o /out/o.rad"):
            self.assertIn(want, cmd)
        self.assertNotIn("ggx", cmd)

    def run_main(self, args):
        import io
        import contextlib
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = gec.main(args)
        return rc, out.getvalue(), err.getvalue()

    def test_dry_run_command_with_the_importer(self):
        q5k = ("blk.0.ffn_down.weight", [256, 128], 13, b"\0" * (128 * 176))
        write_gguf(self.path, llama_kvs(), [QK, q5k])
        home = os.path.join(self.dir.name, "home")
        os.makedirs(os.path.join(home, "architectures"))
        out = os.path.join(self.dir.name, "o.rad")
        # the plugin directory must hold the importer
        rc, _, err = self.run_main([self.path, "-o", out, "--plugins", home, "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("quantizers/ggx_import.so", err)
        os.makedirs(os.path.join(home, "quantizers"))
        open(os.path.join(home, "quantizers", "ggx_import.so"), "w").close()
        rc, cmd, _ = self.run_main([self.path, "-o", out, "--plugins", home, "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("--quant '*=ggx:src=/in/m.gguf'", cmd)
        # --local: the rule names the file where it is
        rc, cmd, _ = self.run_main([self.path, "-o", out, "--local", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertIn("--quant '*=ggx:src=%s'" % self.path, cmd)
        # a comma in the path cannot be written in a rule
        comma = os.path.join(self.dir.name, "a,b.gguf")
        os.rename(self.path, comma)
        rc, _, err = self.run_main([comma, "-o", out, "--local", "--dry-run"])
        self.assertEqual(rc, 2)
        self.assertIn("comma", err)

    def local(self, args, script):
        """main() --local with `script` (sh) as the rad-convert it finds."""
        bind = os.path.join(self.dir.name, "bin")
        os.makedirs(bind)
        with open(os.path.join(bind, "rad-convert"), "w") as f:
            f.write("#!/bin/sh\n" + script)
        os.chmod(os.path.join(bind, "rad-convert"), 0o755)
        path = os.environ["PATH"]
        os.environ["PATH"] = bind + os.pathsep + path
        try:
            return self.run_main(args + ["--local"])
        finally:
            os.environ["PATH"] = path

    def test_a_file_of_four_stated_dimensions_is_converted_from_a_copy(self):
        """What rad-convert is given: the file older tools write, byte for byte; the source is left as it
        was and the copy is gone afterwards."""
        rf = f32_tensor("rope_freqs.weight", llama3_freqs(64, 500000.0, 32.0, 1.0, 4.0, 8192))
        odd = ("blk.0.odd.weight", [1, 32], 0, bytes(range(128)))     # a leading 1 is a dimension
        ts = [QK, rf, odd]
        four = [(n, d + [1] * (4 - len(d)), t, b) for n, d, t, b in ts]
        own = os.path.join(self.dir.name, "own.gguf")
        write_gguf(own, llama_kvs(), ts)
        write_gguf(self.path, llama_kvs(), four)
        with open(own, "rb") as f, open(self.path, "rb") as g:
            want, before = f.read(), g.read()
        self.assertNotEqual(want, before)
        out = os.path.join(self.dir.name, "o.rad")
        rc, _, err = self.local([self.path, "-o", out], "cp \"$1\" '%s'\n" % out)
        self.assertEqual(rc, 0, err)
        with open(out, "rb") as f, open(self.path, "rb") as g:
            self.assertEqual(f.read(), want)
            self.assertEqual(g.read(), before)
        self.assertFalse(os.path.exists(out + ".parts"))
        # a file that states its own dimensions is not copied
        rc, cmd, _ = self.run_main([own, "-o", out, "--local", "--dry-run"])
        self.assertIn(own, cmd)
        self.assertNotIn(".parts", cmd)

    def test_a_copy_directory_that_is_there_is_left_alone(self):
        write_gguf(self.path, llama_kvs(), [(QK[0], QK[1] + [1, 1], QK[2], QK[3])])
        out = os.path.join(self.dir.name, "o.rad")
        os.makedirs(out + ".parts")
        with open(os.path.join(out + ".parts", "theirs"), "w") as f:
            f.write("x")
        rc, _, err = self.local([self.path, "-o", out], "exit 0\n")
        self.assertEqual(rc, 2)
        self.assertIn(".parts", err)
        self.assertTrue(os.path.exists(os.path.join(out + ".parts", "theirs")))

    # ---- qwen4exp and splits
    def qwen4(self, table_here=True, **more):
        """A two-part qwen4exp split: the model, then (with table_here) the n-gram table."""
        first = os.path.join(self.dir.name, "q-00001-of-00002.gguf")
        kv = llama_kvs(**{"general.architecture": "qwen4exp", "qwen4exp.nextn_predict_layers": 1,
                          "split.no": 0, "split.count": 2, "split.tensors.count": 3, **more})
        write_gguf(first, kv, [QK, ("blk.1.ple_conv1d.weight", [4, 8], 1, b"\0" * 64)])
        table = [("per_layer_token_embd.weight", [32, 4], 8, bytes(range(136)))]
        name = "q-00002-of-00002.gguf" if table_here else "engram.gguf_file"
        other = os.path.join(self.dir.name, name)
        # a table's own file as published: a part of some other split
        write_gguf(other, {"split.no": 1 if table_here else 4, "split.count": 2 if table_here else 5,
                           "split.tensors.count": 3 if table_here else 1239}, table)
        return first, other

    def test_qwen4_a_split_is_planned_whole(self):
        first, _ = self.qwen4()
        info = {}
        sets = dict(gec.plan(first, log=self.log.append, info=info))
        self.assertEqual(sets["mtp_num_hidden_layers"], "1")
        self.assertEqual(info["max_ctx"], "262144")
        self.assertEqual(info["ggx"], ["q4_K", "q8_0"])
        self.assertEqual(len(info["parts"]), 2)
        self.assertIn("blk.*.ssm_ab.weight=cast:dtype=bf16", info["casts"])
        self.assertNotIn("mtp_num_hidden_layers", dict(gec.plan(first, log=self.log.append, mtp=False)))
        rc, cmd, _ = self.run_main([first, "-o", os.path.join(self.dir.name, "o.rad"), "--local", "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertLess(cmd.index("*_hc_down.weight=cast"), cmd.index("*=ggx:src="))   # the first match wins
        self.assertIn("--max-ctx 262144", cmd)
        rc, cmd, _ = self.run_main([first, "-o", "o.rad", "--local", "--dry-run", "--", "--max-ctx", "8192"])
        self.assertNotIn("262144", cmd)

    def test_qwen4_what_is_missing_is_named(self):
        first, table = self.qwen4(table_here=False)
        with self.assertRaisesRegex(gec.GgufError, "part 2 of 2 is missing.*--table"):
            gec.plan(first, log=self.log.append)
        with self.assertRaisesRegex(gec.GgufError, "name the first part"):
            gec.split_parts(os.path.join(self.dir.name, "q-00002-of-00002.gguf"), {"split.count": 2})
        info = {}
        gec.plan(first, log=self.log.append, info=info, table=table)
        self.assertTrue(info["table"].endswith("q-00002-of-00002.gguf"))
        write_gguf(self.path, llama_kvs(**{"general.architecture": "qwen4exp"}), [QK])
        with self.assertRaisesRegex(gec.GgufError, "no per_layer_token_embd.weight"):
            gec.plan(self.path, log=self.log.append)
        write_gguf(self.path, llama_kvs(), [QK])
        with self.assertRaisesRegex(gec.GgufError, "--table"):
            gec.plan(self.path, log=self.log.append, table=table)

    def test_qwen4_the_table_becomes_the_last_part(self):
        """--local with a stand-in rad-convert: what it finds beside the first part, and that the copy is
        gone afterwards."""
        first, table = self.qwen4(table_here=False)
        out = os.path.join(self.dir.name, "o.rad")
        rc, _, _ = self.local([first, "-o", out, "--table", table],
                              "cp \"$(dirname \"$1\")/q-00002-of-00002.gguf\" '%s'\n" % out)
        self.assertEqual(rc, 0)
        kv, tensors, data, _ = gec.read_gguf(out)
        self.assertEqual((kv["split.no"], kv["split.count"], kv["split.tensors.count"]), (1, 2, 3))
        self.assertEqual([t[0] for t in tensors], ["per_layer_token_embd.weight"])
        with open(out, "rb") as f:
            f.seek(data)
            self.assertEqual(f.read(136), bytes(range(136)))
        self.assertFalse(os.path.exists(out + ".parts"))
        self.assertEqual(gec.read_gguf(table)[0]["split.no"], 4)     # the source is as it was


if __name__ == "__main__":
    unittest.main(verbosity=2)
