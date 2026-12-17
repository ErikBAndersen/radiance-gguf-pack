#!/bin/sh
# SPDX-License-Identifier: Apache-2.0
# serve-docker.sh PACK_DIR MODELS_DIR CONTAINER.rad [PORT]
#
# Serve an exact GGUF container on the stock Radiance 2.10.1 image with this pack mounted:
# the pack's directory goes ahead of the image's on radiance-home, so its architecture claims the
# container's gguf_exact stamp and its kernel library serves the GGUF block ops on the card.
#
#   tar xzf radiance-gguf-pack-2.10.1-r0.1.0-gfx1201.tar.gz
#   P=radiance-gguf-pack-2.10.1-r0.1.0-gfx1201
#   python3 $P/tools/gguf-exact-convert.py --plugins $P \
#       /srv/models/Llama-3.2-1B-Instruct-Q4_K_M.gguf -o /srv/models/llama-3.2-1b-q4_k_m.exact.rad
#   RADIANCE_API_KEY=... $P/examples/serve-docker.sh $P /srv/models llama-3.2-1b-q4_k_m.exact.rad 8000
#
# RADIANCE_DS41_CHAIN=1 (set below) lets the GGUF decode GEMVs chain with the step's other launches
# (stock libr4d's opt-in for these rows, which this pack's rows follow). The output is bit-identical
# with and without it, re-checked on this release; on Mistral-7B Q4_K_M decode measured 114.8 tok/s
# against 109.4 without (README, source [4]). The port is bound to 127.0.0.1.
set -eu
PACK=$(cd "${1:?usage: serve-docker.sh PACK_DIR MODELS_DIR CONTAINER.rad [PORT]}" && pwd)
MODELS=$(cd "${2:?models directory}" && pwd)
RAD=${3:?container file name, inside MODELS_DIR}
PORT=${4:-8000}
IMAGE=${IMAGE:-stilldeadcode/radiance:2.10.1}
: "${RADIANCE_API_KEY:?set RADIANCE_API_KEY (the key clients send)}"
# The card's groups by number: the image need not have groups of these names.
GROUPS_ADD=""
for g in video render; do
  gid=$(getent group "$g" | cut -d: -f3)
  [ -n "$gid" ] && GROUPS_ADD="$GROUPS_ADD --group-add $gid"
done
CFG=$(mktemp -d)
trap 'rm -rf "$CFG"' EXIT
cat > "$CFG/serve.yaml" <<YAML
server:
  host: 0.0.0.0
  port: 8000
  api-key-env: RADIANCE_API_KEY
  radiance-home: /plugins:/opt/radiance/share/radiance
models:
  model:
    model: /models/$RAD
    tp: 1
    max-num-seqs: 1
    max-model-len: ${MAX_LEN:-8192}
YAML
docker run --rm --init --name "radiance-gguf-$PORT" \
  --device /dev/kfd --device /dev/dri $GROUPS_ADD \
  --security-opt seccomp=unconfined --ulimit memlock=-1 \
  -p "127.0.0.1:$PORT:8000" \
  -v "$PACK:/plugins:ro" -v "$MODELS:/models:ro" -v "$CFG:/cfg:ro" \
  -e RADIANCE_DS41_CHAIN=1 -e RADIANCE_API_KEY \
  "$IMAGE" --config /cfg/serve.yaml
