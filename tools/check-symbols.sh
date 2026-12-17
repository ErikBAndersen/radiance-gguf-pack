#!/bin/sh
# check-symbols.sh PLUGIN.so BIN... -- every symbol the plugin leaves undefined that is not the C or
# C++ runtime's must be exported by each binary that loads it (radiance, rad-convert, rad-info):
# the engine dlopens plugins RTLD_NOW | RTLD_LOCAL, so one ABI function a stock binary lacks (the
# series' rad_decl_dtype_wanted, say) fails the load. The HIP runtime's symbols (a device
# library's) must come versioned from libamdhip64.so.7, a DT_NEEDED of the plugin, which is the
# soname the stock image ships (/usr/lib/x86_64-linux-gnu/libamdhip64.so.7). Prints each missing
# symbol and binary; exit 1 if any.
set -eu
so=$1; shift
need=$(nm -D --undefined-only "$so" | awk '{print $NF}' | grep -v '@' | grep -E '^rad_' | sort -u)
rc=0
for bin in "$@"; do
    have=$(nm -D --defined-only "$bin" | awk '{print $NF}' | sed 's/@.*//' | sort -u)
    for s in $need; do
        printf '%s\n' "$have" | grep -qx "$s" || { echo "MISSING $s in $(basename "$bin")"; rc=1; }
    done
done
hip=$(nm -D --undefined-only "$so" | awk '{print $NF}' | grep -E '^hip' || true)
if [ -n "$hip" ]; then
    bad=$(printf '%s\n' "$hip" | grep -v '@hip_' || true)
    for s in $bad; do echo "UNVERSIONED $s (a HIP symbol not bound to libamdhip64's version)"; rc=1; done
    readelf -d "$so" | grep -q 'NEEDED.*\[libamdhip64\.so\.7\]' \
        || { echo "NOT NEEDED libamdhip64.so.7 (the stock image's HIP runtime soname)"; rc=1; }
fi
# Unversioned undefined symbols that are not the engine's: nothing at run time provides them
# (the C/C++/OpenMP runtimes' symbols carry a version), so the load would fail on them.
stray=$(nm -D --undefined-only "$so" | awk '{print $NF}' | grep -v '@' | grep -vE '^rad_|^_ITM_|^__gmon_start__$|^_Jv_|^__cxa_finalize$' || true)
for s in $stray; do echo "UNRESOLVED $s (not the engine's, not a versioned runtime symbol)"; rc=1; done
n=$(printf '%s\n' "$need" | grep -c . || true)
echo "$(basename "$so"): $n engine symbols needed; checked against $# binaries; $(printf '%s\n' "$hip" | grep -c . || true) HIP runtime symbols: $([ $rc = 0 ] && echo all present || echo SOME MISSING)"
exit $rc
