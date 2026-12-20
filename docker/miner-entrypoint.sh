#!/bin/sh
# Entry point of the miner images (nb-miner-cpu, nb-miner-gpu). Runs the miner named first with the other arguments.
#
#   NB_POOL           HOST:PORT of a pool (or of a node's work service). When set, the miner runs on its own, without
#                     a node: "--node NB_POOL --data /data/lanes" plus the options below. When unset, the command line
#                     given (compose's attached miners, docker run arguments) is used as it is.
#   NB_POOL_USER      ADDRESS.WORKER: the payout address and this machine's name (pool mining)
#   NB_DEVICES        GPUs to use, for example 0,1 (GPU miner; default all)
#   NB_MINER_ARGS     more miner options, split on spaces (for example --workers 2)
#   NB_NETWORK        regtest: mines the local regtest chain, which uses built-in test data ("--data DIR" becomes
#                     "--regtest"); other networks need the lane files (NB_LANES_URL and NB_LANES_SHA256: lanes.sh)
set -eu
miner=$1
shift
lanes="${NB_LANES_DIR:-/data/lanes}"
if [ -n "${NB_POOL:-}" ]; then
  set -- --node "$NB_POOL" --data "$lanes" --plain
  [ -z "${NB_POOL_USER:-}" ] || set -- "$@" --user "$NB_POOL_USER"
  [ -z "${NB_DEVICES:-}" ] || set -- "$@" --devices "$NB_DEVICES"
  # shellcheck disable=SC2086
  set -- "$@" ${NB_MINER_ARGS:-}
fi
if [ $# -eq 0 ]; then
  echo "nb: set NB_POOL=HOST:PORT (and NB_POOL_USER=ADDRESS.WORKER), or give the miner's options" >&2
  exit 64
fi
if [ "${NB_NETWORK:-}" = regtest ]; then
  n=$#
  i=0
  while [ "$i" -lt "$n" ]; do
    a=$1
    shift
    i=$((i + 1))
    if [ "$a" = --data ] && [ "$i" -lt "$n" ]; then
      shift
      i=$((i + 1))
      set -- "$@" --regtest
    else
      set -- "$@" "$a"
    fi
  done
else
  . /usr/local/lib/nb/lanes.sh
  fetch_lanes
fi
exec "$miner" "$@"
