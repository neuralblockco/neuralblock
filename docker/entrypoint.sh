#!/bin/sh
# Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
# Entrypoint of the node image. `run` (the default) starts a node from the environment; any other command is run as given,
# for example `nb-node --genesis` or `nb-wallet new`.
#
#   NB_NETWORK        mainnet (default), testnet or regtest
#   NB_LANES_DIR      directory of the lane files (default $NB_DATA_DIR/lanes)
#   NB_MINER_ADDRESS  neu1q... (testnet: tneu1q...) address that receives the rewards of the jobs of this node (or NB_MINER_LOCK, 64 hex)
#   NB_SEEDS          comma-separated HOST:PORT peers that the node keeps dialled
#   NB_MAX_PEERS      peer sessions, inbound and outbound together
#   NB_LISTEN         peer bind address (default 0.0.0.0)
#   NB_P2P_PORT       peer port (nb-node --port; default the network's)
#   NB_WORK_PORT      work-service port on the loopback interface (nb-node --work-port; default the network's)
#   NB_RPC_PORT       JSON-RPC port on the loopback interface (nb-node --rpc-port; default the network's)
#   NB_EXTRA_ARGS     more arguments for nb-node, split on spaces
#   NB_LANES_URL      URLs (space-separated) of lane files compressed with zstd (NAME.lane.zst), fetched into the lanes
#                     directory on first start when NAME.lane is missing; NB_LANES_SHA256 (required with it) lists the
#                     SHA-256 of each .zst file in the same order,
#                     and a mismatch stops the container. The node checks the lane file against its pinned hash as well.
#   NB_LANES_TOKEN    optional bearer token for NB_LANES_URL (a private mirror); curl does not
#                     pass it on to the host a download is redirected to.
set -eu

if [ "${1:-run}" != "run" ]; then
  exec "$@"
fi

data="${NB_DATA_DIR:-/data}"
lanes="${NB_LANES_DIR:-$data/lanes}"

# One or more lane files: NB_LANES_URL and NB_LANES_SHA256 are space-separated lists in the same order (testnet: the
# root-A file and the easy-data warm-up file).
fetch_lane() { # url sha256
  name="$(basename "$1" .zst)"
  [ -s "$lanes/$name" ] && return 0
  mkdir -p "$lanes"
  # The URL is not printed (it may carry a token in its query), and the bearer token goes to curl as a config on
  # stdin (printf is a shell builtin), so it is in no argument list that `ps` shows.
  echo "nb: fetching $name"
  if [ -n "${NB_LANES_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$NB_LANES_TOKEN" |
      curl -fL --retry 5 --retry-delay 10 -C - -K - -o "$lanes/$name.zst.part" "$1"
  else
    curl -fL --retry 5 --retry-delay 10 -C - -o "$lanes/$name.zst.part" "$1"
  fi
  echo "$2  $lanes/$name.zst.part" | sha256sum -c - >/dev/null || {
    echo "nb: $name.zst does not match its SHA-256; removed" >&2; rm -f "$lanes/$name.zst.part"; exit 65; }
  zstd -q -d -f "$lanes/$name.zst.part" -o "$lanes/$name.part" && mv "$lanes/$name.part" "$lanes/$name" \
    && rm -f "$lanes/$name.zst.part"
  echo "nb: $name ready"
}
if [ -n "${NB_LANES_URL:-}" ]; then
  [ -n "${NB_LANES_SHA256:-}" ] || { echo "nb: NB_LANES_URL needs NB_LANES_SHA256" >&2; exit 64; }
  set -- $NB_LANES_SHA256
  for url in $NB_LANES_URL; do
    [ $# -gt 0 ] || { echo "nb: NB_LANES_SHA256 has fewer entries than NB_LANES_URL" >&2; exit 64; }
    fetch_lane "$url" "$1"
    shift
  done
  [ $# -eq 0 ] || { echo "nb: NB_LANES_SHA256 has more entries than NB_LANES_URL" >&2; exit 64; }
fi

if [ -n "${NB_MINER_ADDRESS:-}" ]; then
  NB_MINER_LOCK="$(nb-wallet lock-of "$NB_MINER_ADDRESS")"
fi

set -- nb-node --run --datadir "$data/chain" --lanes "$lanes" --listen "${NB_LISTEN:-0.0.0.0}" --color never
case "${NB_NETWORK:-mainnet}" in
  mainnet) ;;
  testnet) set -- "$@" --testnet ;;
  regtest) set -- "$@" --regtest ;;
  *) echo "nb: NB_NETWORK must be mainnet, testnet or regtest" >&2; exit 64 ;;
esac
# Ports per network (the consensus rules): mainnet 7350-7352, testnet 17350-17352, regtest 27350-27352. compose.yaml
# passes the mainnet ports unless told otherwise; a test network on them would not meet its peers.
if [ "${NB_NETWORK:-mainnet}" != mainnet ]; then
  for p in "${NB_P2P_PORT:-}" "${NB_WORK_PORT:-}" "${NB_RPC_PORT:-}"; do
    case "$p" in 7350|7351|7352)
      echo "nb: ${NB_NETWORK} uses its own ports (testnet 17350-17352, regtest 27350-27352): set NB_P2P_PORT," \
        "NB_WORK_PORT and NB_RPC_PORT" >&2
      exit 64 ;;
    esac
  done
fi
[ -z "${NB_MINER_LOCK:-}" ] || set -- "$@" --miner-lock "$NB_MINER_LOCK"
[ -z "${NB_MAX_PEERS:-}" ] || set -- "$@" --max-peers "$NB_MAX_PEERS"
[ -z "${NB_P2P_PORT:-}" ] || set -- "$@" --port "$NB_P2P_PORT"
[ -z "${NB_WORK_PORT:-}" ] || set -- "$@" --work-port "$NB_WORK_PORT"
[ -z "${NB_RPC_PORT:-}" ] || set -- "$@" --rpc-port "$NB_RPC_PORT"
if [ -n "${NB_SEEDS:-}" ]; then
  old_ifs="$IFS"; IFS=','
  for seed in $NB_SEEDS; do set -- "$@" --seed "$seed"; done
  IFS="$old_ifs"
fi
# shellcheck disable=SC2086
exec "$@" ${NB_EXTRA_ARGS:-}
