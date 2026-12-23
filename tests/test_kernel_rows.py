#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Erik Andersen
"""test_kernel_rows.py VERSION LIB.so... -- host checks of the pack's kernel libraries, loaded with
dlopen (RTLD_LAZY: the engine's rad_* functions they call are not needed to read their tables):
the ABI version, the plugin info, every row's name (ggx_*, unique) and op (the four GGUF block ops),
its domain (ggx_r4d: device, ggx_host: host), and ggx_r4d's chain rule, which follows stock
libr4d's for these rows: the embedding always, the decode GEMVs only at RADIANCE_DS41_CHAIN=1."""
import ctypes
import os
import subprocess
import sys

OPS = {"gemm_nt_ggml", "moe_gemm_ggml", "logits_gemm_ggml", "embed_lookup_ggml", "embed_lookup_planes",
       "unit_transpose"}


class PluginInfo(ctypes.Structure):
    _fields_ = [("kind", ctypes.c_uint32), ("name", ctypes.c_char_p), ("version", ctypes.c_char_p),
                ("description", ctypes.c_char_p), ("build_target", ctypes.c_char_p)]


class KernelInfo(ctypes.Structure):   # the leading fields of RadKernelInfo (abi/rad_abi.h)
    _fields_ = [("name", ctypes.c_char_p), ("op", ctypes.c_char_p), ("family", ctypes.c_char_p),
                ("computes", ctypes.c_char_p), ("shape", ctypes.c_char_p), ("dtypes", ctypes.c_char_p),
                ("domain", ctypes.c_int), ("priority", ctypes.c_int)]


def load(path):
    lib = ctypes.CDLL(path, mode=os.RTLD_LAZY | os.RTLD_LOCAL)
    lib.rad_plugin_abi_version.restype = ctypes.c_uint32
    lib.rad_plugin_info.restype = ctypes.POINTER(PluginInfo)
    lib.rad_kernel_count.restype = ctypes.c_int
    lib.rad_kernel_at.restype = ctypes.POINTER(KernelInfo)
    lib.rad_kernel_at.argtypes = [ctypes.c_int]
    return lib


def rows(lib):
    out = []
    for i in range(lib.rad_kernel_count()):
        k = lib.rad_kernel_at(i).contents
        out.append((k.name.decode(), k.op.decode(), k.domain))
    return out


def chain_child(path):
    """Printed by a child process: name and rad_kernel_chain of every row (the rule reads the
    environment once a process)."""
    lib = load(path)
    lib.rad_kernel_chain.restype = ctypes.c_int
    lib.rad_kernel_chain.argtypes = [ctypes.c_int]
    for i, (n, _, _) in enumerate(rows(lib)):
        print(n, lib.rad_kernel_chain(i))


def chains(path, env_val, ggml=None):
    env = dict(os.environ)
    env.pop("RADIANCE_GGML_CHAIN", None)
    if ggml is not None:
        env["RADIANCE_GGML_CHAIN"] = ggml
    env.pop("RADIANCE_DS41_CHAIN", None)
    env.pop("RADIANCE_R4D_CHAIN_SKIP", None)
    if env_val is not None:
        env["RADIANCE_DS41_CHAIN"] = env_val
    out = subprocess.run([sys.executable, "-I", "-B", __file__, "--chain-child", path], env=env,
                         check=True, capture_output=True, text=True).stdout
    return {l.split()[0]: int(l.split()[1]) for l in out.splitlines()}


def main():
    if sys.argv[1] == "--chain-child":
        chain_child(sys.argv[2])
        return 0
    version, libs = sys.argv[1], sys.argv[2:]
    fails = []

    def check(ok, what):
        print(("ok    " if ok else "FAIL  ") + what)
        if not ok:
            fails.append(what)

    for path in libs:
        base = os.path.basename(path)
        lib = load(path)
        check(lib.rad_plugin_abi_version() == 53, "%s: plugin ABI 53" % base)
        info = lib.rad_plugin_info().contents
        name = info.name.decode()
        check(info.kind == 1 and name == base[:-3], "%s: a kernel library named %s" % (base, name))
        check(info.version.decode() == version, "%s: version %s" % (base, info.version.decode()))
        rs = rows(lib)
        names = [r[0] for r in rs]
        check(len(rs) > 0 and len(set(names)) == len(names), "%s: %d rows, names unique" % (base, len(rs)))
        check(all(n.startswith("ggx_") for n in names), "%s: every row named ggx_*" % base)
        check({r[1] for r in rs} <= OPS, "%s: ops %s" % (base, sorted({r[1] for r in rs})))
        if name == "ggx_r4d":
            check(info.build_target.decode() == "gfx1201", "ggx_r4d: build target gfx1201")
            check(len(rs) == 16 and {r[1] for r in rs} == OPS,
                  "ggx_r4d: the 14 rows of the GGUF block family, the packed-code gather and unit_transpose")
            check(all(r[2] == 0 for r in rs), "ggx_r4d: every row on the device")
            off, on = chains(path, None), chains(path, "1")
            emb = [n for n in names if "embed_lookup_ggml" in n]
            gemv = [n for n in names if n.endswith("_gemv")]
            tiled = [n for n in names if n.endswith("_tiled")]
            check(len(emb) == 2 and all(off[n] == 2 and on[n] == 2 for n in emb),
                  "ggx_r4d: the embedding rows chain always")
            check(len(gemv) == 6 and all(off[n] == 0 for n in gemv) and all(on[n] == 2 for n in gemv),
                  "ggx_r4d: the decode GEMVs chain only at RADIANCE_DS41_CHAIN=1")
            both = chains(path, None, "1")
            check(len(tiled) == 6 and all(off[n] == 0 and on[n] == 0 and both[n] == 2 for n in tiled) and
                  all(both[n] == 2 for n in gemv + emb),
                  "ggx_r4d: the tiled rows chain only at RADIANCE_GGML_CHAIN=1, which chains the GEMVs too")
        if name == "ggx_host":
            check(all(r[2] == 1 for r in rs), "ggx_host: every row on the host")
    print("%d failed" % len(fails))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
