#!/bin/bash
# SPDX-License-Identifier: Apache-2.0
# build.sh BUILD_DIR -- build the pack against the SDK of a stock Radiance image, in a ROCm builder
# image, and run its host tests. Nothing is built against Radiance's sources.
#
#   1. The SDK: /opt/radiance of the stock image (abi/ and arch/common/ headers, lib/cmake/radiance,
#      the HIP build facts, and the stock binaries the symbol check reads), extracted once into
#      $SDK with `docker create` + `docker export` (radiance-ktq's docs/BUILD.md, option A).
#   2. cmake + ninja in $BUILDER, the pack source and the SDK read-only, -DCMAKE_PREFIX_PATH=/sdk.
#   3. ctest -L host.
#
# Output: BUILD_DIR/radiance_home/{architectures,kernels,quantizers}/*.so, the plugin directory to mount, and
# BUILD_DIR/{configure,build,ctest}.log, build.rc.
#
# Environment (defaults in brackets):
#   IMAGE    the stock image the SDK comes from        [stilldeadcode/radiance:2.14.0]
#   SDK      where the SDK is extracted                [BUILD_DIR/../sdk-2.14.0]
#   BUILDER  an image with ROCm (clang for gfx1201), cmake >= 3.21, ninja, g++ >= 13, python3
#            [sage/rocm-build-deps:glm5: Ubuntu 24.04, ROCm 10.1, the image our 2.14.0 engine
#            builds use]
#   JOBS     parallel compile jobs                     [8]
#   DOCKER_OPTS  extra `docker run` options (e.g. --cpuset-cpus 20-39,60-79)
#   CMAKE_ARGS   extra cmake options (e.g. -DGGUF_PACK_RADIANCE_SRC=/rsrc with a source tree mounted
#            there by DOCKER_OPTS: the graph lint tests)
#   TIMEOUT  seconds before the build container is stopped [3600]
set -u
B=${1:?usage: build.sh BUILD_DIR}
PACK=$(cd "$(dirname "$0")/.." && pwd)
mkdir -p "$B"; B=$(cd "$B" && pwd)
IMAGE=${IMAGE:-stilldeadcode/radiance:2.14.0}
SDK=${SDK:-$(dirname "$B")/sdk-2.14.0}
BUILDER=${BUILDER:-sage/rocm-build-deps:glm5}
JOBS=${JOBS:-8}
TIMEOUT=${TIMEOUT:-3600}
NAME=gguf-pack-build-$(basename "$B")

if [ ! -f "$SDK/lib/cmake/radiance/radiance-config.cmake" ]; then
  echo "extracting the SDK of $IMAGE into $SDK"
  mkdir -p "$SDK"
  cid=$(docker create "$IMAGE") || exit 1
  docker export "$cid" | tar -x -C "$SDK" --strip-components=2 opt/radiance
  rc=$?
  docker rm -f "$cid" > /dev/null
  [ $rc = 0 ] && [ -f "$SDK/lib/cmake/radiance/radiance-config.cmake" ] || { echo "SDK extraction failed"; exit 1; }
fi
# Stock's tools link FFmpeg, which the builder image does not have. It and its codecs go into the SDK's lib/media; only the
# test that runs stock rad-convert reads them (tests/CMakeLists.txt).
if [ ! -d "$SDK/lib/media" ]; then
  mkdir -p "$SDK/lib/media.part"
  cid=$(docker create "$IMAGE") || exit 1
  docker export "$cid" | tar -x -C "$SDK/lib/media.part" --strip-components=3 --wildcards \
    'usr/lib/*/libav*.so.*' 'usr/lib/*/libsw*.so.*' 'usr/lib/*/libdav1d.so.*' 'usr/lib/*/libopenh264.so.*' \
    'usr/lib/*/libwebp*.so.*' 'usr/lib/*/libsharpyuv.so.*'
  docker rm -f "$cid" > /dev/null
  [ -n "$(ls "$SDK/lib/media.part")" ] || { echo "no FFmpeg libraries in $IMAGE"; exit 1; }
  mv "$SDK/lib/media.part" "$SDK/lib/media"
fi

docker rm -f "$NAME" > /dev/null 2>&1
# shellcheck disable=SC2086
timeout -k 120 "$TIMEOUT" docker run --rm --init --name "$NAME" --network none ${DOCKER_OPTS:-} \
  -u "$(id -u):$(id -g)" -e HOME=/tmp -e RAD_TEST_CPU_BUDGET_SCALE="${RAD_TEST_CPU_BUDGET_SCALE:-1}" \
  -v "$PACK":/src:ro -v "$SDK":/sdk:ro -v "$B":/build -w /build "$BUILDER" bash -c "
export ROCM_PATH=/opt/rocm HIP_PATH=/opt/rocm
rc=0
cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/sdk \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 ${CMAKE_ARGS:-} > /build/configure.log 2>&1 || rc=\$?
[ \$rc = 0 ] && { cmake --build /build -j $JOBS > /build/build.log 2>&1 || rc=\$?; }
echo \"build rc=\$rc\" > /build/build.rc
if [ \$rc = 0 ]; then ctest --test-dir /build -L host --output-on-failure > /build/ctest.log 2>&1; echo \"ctest rc=\$?\" >> /build/build.rc; fi"
drc=$?
docker rm -f "$NAME" > /dev/null 2>&1
echo "docker rc=$drc; $(tr '\n' ' ' < "$B/build.rc" 2>/dev/null)"
grep -q 'build rc=0' "$B/build.rc" 2>/dev/null && ! grep -q 'ctest rc=[1-9]' "$B/build.rc"
