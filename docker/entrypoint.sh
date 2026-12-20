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

# One or more lane files (testnet: the root-A file and the easy-data warm-up file): docker/lanes.sh.
. /usr/local/lib/nb/lanes.sh
fetch_lanes

# The network's flag for nb-node and nb-wallet (nb-wallet decodes an address with the network's prefix: neu, tneu,
# rneu).
case "${NB_NETWORK:-mainnet}" in
  mainnet) netflag= ;;
  testnet) netflag=--testnet ;;
  regtest) netflag=--regtest ;;
  *) echo "nb: NB_NETWORK must be mainnet, testnet or regtest" >&2; exit 64 ;;
esac

if [ -n "${NB_MINER_ADDRESS:-}" ]; then
  # shellcheck disable=SC2086
  NB_MINER_LOCK="$(nb-wallet $netflag lock-of "$NB_MINER_ADDRESS")" || {
    echo "nb: NB_MINER_ADDRESS is not a ${NB_NETWORK:-mainnet} address" >&2; exit 64; }
fi

set -- nb-node --run --datadir "$data/chain" --lanes "$lanes" --listen "${NB_LISTEN:-0.0.0.0}" --color never
[ -z "$netflag" ] || set -- "$@" "$netflag"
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
