# Shared by the node and miner entry points (sourced): fetches the network's lane files into $lanes on first start.
#   NB_LANES_URL      URLs (space-separated) of lane files compressed with zstd (NAME.lane.zst), fetched when NAME.lane
#                     is missing, and of plain files (tokenizer.json, which the node loads for askmodel), kept as they
#                     are; NB_LANES_SHA256 (required with it) lists the SHA-256 of each downloaded file in the same
#                     order, and a mismatch stops the container. The node and the miners check each lane file against
#                     the hash built into them as well.
#   NB_LANES_TOKEN    optional bearer token for NB_LANES_URL (a private mirror); curl does not pass it on to the host a
#                     download is redirected to.
fetch_lane() { # url sha256
  name="$(basename "$1" .zst)"
  [ -s "$lanes/$name" ] && return 0
  case "$1" in *.zst) packed=1 ;; *) packed=0 ;; esac
  mkdir -p "$lanes"
  # The URL is not printed (it may carry a token in its query), and the bearer token goes to curl as a config on
  # stdin (printf is a shell builtin), so it is in no argument list that `ps` shows.
  echo "nb: fetching $name"
  if [ -n "${NB_LANES_TOKEN:-}" ]; then
    printf 'header = "Authorization: Bearer %s"\n' "$NB_LANES_TOKEN" |
      curl -fL --retry 5 --retry-delay 10 -C - -K - -o "$lanes/$name.dl.part" "$1"
  else
    curl -fL --retry 5 --retry-delay 10 -C - -o "$lanes/$name.dl.part" "$1"
  fi
  echo "$2  $lanes/$name.dl.part" | sha256sum -c - >/dev/null || {
    echo "nb: $(basename "$1") does not match its SHA-256; removed" >&2; rm -f "$lanes/$name.dl.part"; exit 65; }
  if [ "$packed" = 1 ]; then
    zstd -q -d -f "$lanes/$name.dl.part" -o "$lanes/$name.part" && mv "$lanes/$name.part" "$lanes/$name" \
      && rm -f "$lanes/$name.dl.part"
  else
    mv "$lanes/$name.dl.part" "$lanes/$name"
  fi
  echo "nb: $name ready"
}
fetch_lanes() {
  [ -n "${NB_LANES_URL:-}" ] || return 0
  [ -n "${NB_LANES_SHA256:-}" ] || { echo "nb: NB_LANES_URL needs NB_LANES_SHA256" >&2; exit 64; }
  set -- $NB_LANES_SHA256
  for url in $NB_LANES_URL; do
    [ $# -gt 0 ] || { echo "nb: NB_LANES_SHA256 has fewer entries than NB_LANES_URL" >&2; exit 64; }
    fetch_lane "$url" "$1"
    shift
  done
  [ $# -eq 0 ] || { echo "nb: NB_LANES_SHA256 has more entries than NB_LANES_URL" >&2; exit 64; }
}
