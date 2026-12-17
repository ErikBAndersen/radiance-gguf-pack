#!/bin/bash
# pair.sh TAG BUILD: serve cfg/TAG (pack on stock) on :18731 and cfg/fork-TAG (fork image) on :18733, greedy both, compare, stop both.
set -u
W=/NVME/llm/radiance-pack-work; tag=$1; build=$2
$W/scripts/serve.sh p-$tag $build $tag.radiance.yaml 18731 > /dev/null
docker rm -f pack-f-$tag > /dev/null 2>&1
docker run -d --init --user 1000:1000 --name pack-f-$tag --cpuset-cpus 20-39,60-79 -p 127.0.0.1:18733:8000 \
  -e RADIANCE_API_KEY=packtrial -v $W/out:/out:ro -v $W/cfg:/cfg:ro \
  sage/radiance:2.10.1-gllama-dfa82605 --config /cfg/fork-$tag.radiance.yaml > /dev/null
for p in 18731 18733; do
  for i in $(seq 1 300); do curl -s -m 2 http://127.0.0.1:$p/health 2>/dev/null | grep -q resident && break; sleep 2; done
done
python3 -I $W/scripts/greedy.py http://127.0.0.1:18731 packtrial $W/greedy/pack-$tag.jsonl
python3 -I $W/scripts/greedy.py http://127.0.0.1:18733 packtrial $W/greedy/fork-$tag.jsonl > /dev/null
python3 -I $W/scripts/cmp_greedy.py $W/greedy/pack-$tag.jsonl $W/greedy/fork-$tag.jsonl
docker logs pack-p-$tag > $W/logs/p2-serve-$tag.log 2>&1; docker logs pack-f-$tag > $W/logs/p2-fork-$tag.log 2>&1
docker rm -f pack-p-$tag pack-f-$tag > /dev/null
