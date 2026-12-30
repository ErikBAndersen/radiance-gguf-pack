#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# package-release.sh BUILD_DIR DIST_DIR -- the release tarball from a build (tools/build.sh), local
# only: DIST_DIR/radiance-gguf-pack-<version>-gfx1201.tar.xz and its .sha256. Uploads nothing.
#
# The tarball's top directory is itself a plugin directory (architectures/, kernels/, quantizers/) to put ahead
# of the image's on radiance-home, with the converter wrapper, the example, the documents and
# plugin-manifest.json (each plugin's sha256 and the Radiance it was built against).
set -euo pipefail
B=$(cd "${1:?usage: package-release.sh BUILD_DIR DIST_DIR}" && pwd)
DIST=${2:?usage: package-release.sh BUILD_DIR DIST_DIR}
PACK=$(cd "$(dirname "$0")/.." && pwd)
VER=$(sed -n 's/^set(GGUF_PACK_VERSION "\([0-9A-Za-z.-]*\)")$/\1/p' "$PACK/CMakeLists.txt")
[ -n "$VER" ] || { echo "no GGUF_PACK_VERSION in CMakeLists.txt" >&2; exit 1; }
NAME=radiance-gguf-pack-$VER-gfx1201
H=$B/radiance_home
for so in architectures/gguf_exact.so architectures/gguf_exact_qwen4.so kernels/ggx_r4d.so kernels/ggx_host.so quantizers/ggx_import.so; do
  [ -f "$H/$so" ] || { echo "missing $H/$so (build with ROCm for ggx_r4d)" >&2; exit 1; }
done
grep -q 'build rc=0' "$B/build.rc" && ! grep -q 'ctest rc=[1-9]' "$B/build.rc" \
  || { echo "$B/build.rc: the build or its host tests did not pass" >&2; exit 1; }

mkdir -p "$DIST"; DIST=$(cd "$DIST" && pwd)
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
R=$STAGE/$NAME
mkdir -p "$R/architectures" "$R/kernels" "$R/quantizers" "$R/tools" "$R/examples" "$R/docs" "$R/LICENSES"
cp "$H/architectures/gguf_exact.so" "$H/architectures/gguf_exact_qwen4.so" "$R/architectures/"
cp "$H/kernels/ggx_r4d.so" "$H/kernels/ggx_host.so" "$R/kernels/"
cp "$H/quantizers/ggx_import.so" "$R/quantizers/"
cp "$PACK/tools/gguf-exact-convert.py" "$R/tools/"
cp "$PACK/examples/serve-docker.sh" "$R/examples/"
cp "$PACK/README.md" "$PACK/CHANGELOG.md" "$PACK/LICENSE" "$PACK/NOTICE" "$PACK/radiance-target.json" "$R/"
cp "$PACK/docs/RESULTS.md" "$R/docs/"
cp "$PACK/LICENSES/"* "$R/LICENSES/"
COMMIT=$(git -C "$PACK" rev-parse --short=8 HEAD 2>/dev/null || echo unknown)
DIRTY=$(git -C "$PACK" status --porcelain -- . 2>/dev/null | head -1)
[ -z "$DIRTY" ] || COMMIT="$COMMIT-dirty"
{
  printf '{\n  "name": "radiance-gguf-pack",\n  "version": "%s",\n  "source_commit": "%s",\n' "$VER" "$COMMIT"
  printf '  "radiance_version": "2.14.0",\n  "radiance_abi": 54,\n  "radiance_image": "stilldeadcode/radiance:2.14.0",\n'
  printf '  "gpu_targets": ["gfx1201"],\n  "container_quant": "gguf_exact",\n  "plugins": [\n'
  first=1
  for so in architectures/gguf_exact.so architectures/gguf_exact_qwen4.so kernels/ggx_r4d.so kernels/ggx_host.so quantizers/ggx_import.so; do
    [ $first = 1 ] || printf ',\n'; first=0
    printf '    { "path": "%s", "sha256": "%s" }' "$so" "$(sha256sum "$R/$so" | cut -d' ' -f1)"
  done
  printf '\n  ]\n}\n'
} > "$R/plugin-manifest.json"
(cd "$R" && find . -type f ! -name SHA256SUMS -printf '%P\n' | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
# Reproducible archive: fixed owner, order and mtime (the commit's time where there is one).
MT=$(git -C "$PACK" log -1 --format=%ct 2>/dev/null || date +%s)
tar --sort=name --owner=0 --group=0 --numeric-owner --mtime="@$MT" -C "$STAGE" -cf - "$NAME" \
  | xz -9e -T1 -c > "$DIST/$NAME.tar.xz"
(cd "$DIST" && sha256sum "$NAME.tar.xz" > "$NAME.tar.xz.sha256")
echo "$DIST/$NAME.tar.xz ($COMMIT)"
cat "$DIST/$NAME.tar.xz.sha256"
