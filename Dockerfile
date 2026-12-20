# syntax=docker/dockerfile:1.7
# Modified by the NeuralBlock project (2026): derived from NEB (github.com/SilasEigen/neb), Apache-2.0.
#
# Container images of the NeuralBlock node and of the CPU miner.
#
#   docker build --target node -t nb-node .
#   docker build --target miner-cpu -t nb-miner-cpu .
#
# A CUDA miner image follows with the GPU kernels. Configuration: docker/entrypoint.sh.

# Rust 1.99.1, the toolchain of CI (.github/workflows). TODO: pin the digest of rust:1.99.1-bookworm (not recorded in
# the repository yet; the 1.96 image before it was pinned by digest).
ARG RUST_IMAGE=rust:1.99.1-bookworm
ARG RUNTIME_IMAGE=debian:bookworm-slim@sha256:99c0b25c46d0214d5a2091092e7908907dcaecd6a962cde0ac700acee222b6f3

# Build: the release profile of the workspace, built as the release archives are (scripts/release-build.sh).
FROM ${RUST_IMAGE} AS build
WORKDIR /src
COPY scripts/release-build.sh scripts/release-build.sh
COPY vectors vectors
COPY params params
COPY pow pow
COPY node node
RUN --mount=type=cache,target=/usr/local/cargo/registry \
    --mount=type=cache,target=/src/node/target \
    bash scripts/release-build.sh \
 && install -d /out \
 && cp node/target/release/nb-node node/target/release/nb-wallet node/target/release/nb-miner-cpu /out/

# Runtime base: no toolchain, an unprivileged user and the data directory.
FROM ${RUNTIME_IMAGE} AS runtime
RUN apt-get update \
 && apt-get install -y --no-install-recommends ca-certificates curl zstd \
 && rm -rf /var/lib/apt/lists/* \
 && groupadd --system --gid 10001 nb \
 && useradd --system --uid 10001 --gid nb --home-dir /data --shell /usr/sbin/nologin nb \
 && install -d -o nb -g nb /data
LABEL org.opencontainers.image.title="NeuralBlock" \
      org.opencontainers.image.licenses="Apache-2.0"
USER nb:nb
WORKDIR /data

# Node and wallet. The node listens for peers on 7350 (mainnet); the work service (7351) and the JSON-RPC (7352) stay on
# the loopback interface of the container, so a miner reaches them from the same network namespace.
FROM runtime AS node
LABEL org.opencontainers.image.title="nb-node"
COPY --from=build /out/nb-node /out/nb-wallet /usr/local/bin/
COPY --chmod=0755 docker/entrypoint.sh /usr/local/bin/docker-entrypoint.sh
COPY --chmod=0644 docker/lanes.sh /usr/local/bin/nb-lanes.sh
ENV NB_DATA_DIR=/data
VOLUME ["/data"]
EXPOSE 7350 17350 27350
HEALTHCHECK --interval=30s --timeout=5s --start-period=180s --retries=3 \
  CMD ["bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/${NB_RPC_PORT:-7352}"]
ENTRYPOINT ["docker-entrypoint.sh"]
CMD ["run"]

# CPU miner. It reads the lane files from /data/lanes and talks to a pool or a node's work service; on its own (NB_POOL)
# it fetches the lane files itself (docker/miner-entrypoint.sh).
FROM runtime AS miner-cpu
LABEL org.opencontainers.image.title="nb-miner-cpu"
COPY --from=build /out/nb-miner-cpu /usr/local/bin/
COPY --chmod=0755 docker/miner-entrypoint.sh /usr/local/bin/nb-miner-entry
COPY --chmod=0644 docker/lanes.sh /usr/local/bin/nb-lanes.sh
ENTRYPOINT ["nb-miner-entry", "nb-miner-cpu"]
CMD ["--node", "127.0.0.1:7351", "--data", "/data/lanes", "--plain"]
