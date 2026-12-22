#!/bin/bash
# stock-run.sh NAME BUILD ENTRYPOINT ARGS...: run a stock 2.12.1 tool, host backend only (no /dev/kfd),
# with the pack's radiance_home first on RADIANCE_HOME, models read-only, /out = work/out.
set -u
W=/NVME/llm/radiance-pack-work; name=$1; build=$2; ep=$3; shift 3
timeout -k 60 ${PACK_TIMEOUT:-900} docker run --rm --init --user 1000:1000 --name pack-$name --network none \
  --cpuset-cpus 20-39,60-79 -v $W/$build/radiance_home:/plugins:ro \
  -e RADIANCE_HOME=/plugins:/opt/radiance/share/radiance \
  -v ${MODELS:-/NVME/llm/models/SmolLM2-135M-Instruct-GGUF}:/models:ro -v $W/out:/out \
  --entrypoint $ep stilldeadcode/radiance:2.12.1 "$@"
rc=$?
docker rm -f pack-$name > /dev/null 2>&1
exit $rc
