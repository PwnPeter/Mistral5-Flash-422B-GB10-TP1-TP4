#!/bin/bash
# Build and validate locally by default. Only --push distributes to other hosts.
# All stages use the preloaded, digest-pinned base. Budget 70 GiB on the builder.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

name=${ML5_TEST_NAME:-ml5-spark}
[[ $name =~ ^ml5-[a-z0-9][a-z0-9-]*$ ]] || { echo "Invalid ML5_TEST_NAME" >&2; exit 2; }
port=${ML5_REGISTRY_PORT:-15000}
repository=127.0.0.1:$port/$name
push=0
case "${1:---local}" in
  --local) [ "$#" -le 1 ] || { echo "usage: $0 [--local | --push [layout]]" >&2; exit 2; } ;;
  --push) shift; push=1; ./launch.sh print --model-dir / "$@" >/dev/null ;;
  *) echo "usage: $0 [--local | --push [layout]]" >&2; exit 2 ;;
esac
base=$(sed -n 's/^ARG BASE=//p' Dockerfile)
docker image inspect "$base" --format '{{.Id}}' >/dev/null || {
  echo "Missing pinned base in the local Docker store: $base" >&2
  exit 1
}
parts=$(sed -nE 's/^FROM .* AS (p[0-9]+)$/\1/p' Dockerfile) # in order; the last one is the image

for part in $parts; do
  docker build --network=none --target "$part" --tag "$repository:$part" .
done
# Publish the final tag only when the exact p8 image passes the GPU checks.
docker run --rm --pull never --gpus all --network none --volume "$PWD:/ml5:ro" --entrypoint python3 "$repository:$part" /ml5/tests/image_check.py
docker tag "$repository:$part" "$name:latest"
[ "$push" = 1 ] || exit 0

# Only this node reaches the registry. The others go through an ssh tunnel over the cables.
docker rm --force "$name-registry" >/dev/null 2>&1 || true
docker run --detach --rm --pull never --name "$name-registry" --publish "127.0.0.1:$port:5000" \
  registry:2@sha256:a3d8aaa63ed8681a604f1dea0aa03f100d5895b6a58ace528858a7b332415373 >/dev/null
trap 'docker rm --force "$name-registry" >/dev/null' EXIT
for _ in {1..150}; do # Docker opens the port before the registry listens
  ! curl --fail --silent --noproxy '*' --output /dev/null "http://127.0.0.1:$port/v2/" || break
  sleep 0.2
done
for part in $parts; do
  docker push --quiet "$repository:$part"
done
./launch.sh push "$@"
for part in $parts; do
  docker rmi "$repository:$part" >/dev/null
done
