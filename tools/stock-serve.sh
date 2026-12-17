#!/bin/bash
# serve.sh NAME BUILD CFG PORT: stock 2.10.1 radiance, host backend, pack home first, 127.0.0.1:PORT only.
set -u
W=/NVME/llm/radiance-pack-work; name=$1; build=$2; cfg=$3; port=$4
docker rm -f pack-$name > /dev/null 2>&1
docker run -d --init --user 1000:1000 --name pack-$name --cpuset-cpus 20-39,60-79 \
  -p 127.0.0.1:$port:8000 -e RADIANCE_API_KEY=packtrial \
  -v $W/$build/radiance_home:/plugins:ro -v $W/out:/out:ro -v $W/cfg:/cfg:ro \
  stilldeadcode/radiance:2.10.1 --config /cfg/$cfg
