#!/bin/bash
# build-pack.sh (pack trial, 2026-12-17): build /NVME/llm/radiance-pack/pack against the SDK extracted from
# stilldeadcode/radiance:2.10.1, in our 2.10.1 builder image, host code only. CPUs 20-39,60-79, nice/ionice.
set -u
W=/NVME/llm/radiance-pack-work; L=$W/logs; tag=${1:-b1}
mkdir -p $W/build-$tag
timeout -k 120 1800 docker run --rm --init --name pack-build-$tag --network none --cpuset-cpus 20-39,60-79 \
  -v /NVME/llm/radiance-pack/pack:/src:ro -v $W/sdk:/sdk:ro -v $W/build-$tag:/build -v $L:/out -w /build \
  sage/rocm-build-deps:glm5 bash -c "
rc=0
nice -n 15 ionice -c3 cmake -S /src -B /build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_PREFIX_PATH=/sdk \
  -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14 > /out/$tag-configure.log 2>&1 || rc=\$?
[ \$rc -eq 0 ] && { nice -n 15 ionice -c3 cmake --build /build -j 8 > /out/$tag-build.log 2>&1 || rc=\$?; }
echo \"build rc=\$rc\" > /out/$tag-build.rc
chown -R 1000:1000 /build /out"
rc=$?
docker rm -f pack-build-$tag > /dev/null 2>&1
echo "docker rc=$rc; $(cat $L/$tag-build.rc 2>/dev/null)"
