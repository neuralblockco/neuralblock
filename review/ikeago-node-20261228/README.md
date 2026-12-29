# Deployed node source for Rector's review

This is a **historical source snapshot for review**, not an upgrade proposal. It captures the custom `nb-node-upgrade410` deployment checked on December 28, 2026. Nothing changes the repository's top-level node, miners, consensus parameters, build workflows or production services.

Start with [CHANGE-INVENTORY.md](CHANGE-INVENTORY.md). It separates public contributions already adopted, outstanding PRs, private additions, and operating policies. The earlier claim that every deployed change had already been submitted was too broad.

## Contents

- **[source/](source/)**: complete upstream repository source at `9a75a474ee92492a54fdfd1682dda77c2ba3586e`, overlaid with all tracked `node/`, `pow/`, `params/` and `vectors/` files from the retained deployed build tree. 309 files, 18 changed relative to that base. Auxiliary root documentation and scripts come from the stated upstream base.
- **[deployed-changes.patch](deployed-changes.patch)**: the exact 18-file change against that source base, for a compact review. Apply with `patch -p1` to that base in an isolated checkout.
- **[comparison-with-main.patch](comparison-with-main.patch)**: comparison against main `fe5894a200833df74d44d73c5993e3f50ec0fea7`. It includes newer upstream changes absent from the old deployment and must not be treated as an upgrade patch.
- **[SOURCE-SHA256.json](SOURCE-SHA256.json)**: SHA-256 for every file in the archived source.
- **[PROVENANCE.json](PROVENANCE.json)**: pinned base/main, executable hash, scope, and changed-file inventory.
- **[operations/](operations/)**: a review-only copy of the separate mining gate plus operating notes. No service installation is included.

The retained build executable and the running `/proc/PID/exe` both had SHA-256:

```text
28ec6d112962342b20c0193e6c02d0d50138c93eeb43f472ceaca915d51f41b7
```

This match establishes retained-binary provenance. No reproducible CUDA rebuild has been performed for this review, so it is not proof that the present source reproduces that binary byte-for-byte.

## Build context

The recorded deployment used Linux/WSL, CUDA toolkit 13.2, `NB_CUDA_ARCHS=120`, GCC/libgomp, and the locked Rust workspace. With a compatible toolchain and CUDA installed:

```bash
cd review/ikeago-node-20261228/source/node
NB_PARALLEL_STEP=1 NB_CUDA_ARCHS=120 \
  cargo build --locked --release -p nb-node --features cuda --bin nb-node
```

Use a separate build directory and offline/non-production data for review. The snapshot intentionally preserves historical formatting and implementation; it has not been rebased to the newest memory fixes. Workload data, wallets, chain state, credentials, invitation codes and binaries are not included. Newer private standalone-miner experiments are not part of this full-node build.

## Review priorities

1. Guest/finder payout routing and payout-aware job reuse.
2. Private relay retry/dead-thread handling and warm-session dispatch priority.
3. CUDA short-list rebuild, the local catch-up budget variant, and unconditional local-tip submission handling.
4. Reconciliation with already merged fixes and newer memory/shutdown behavior.
5. The external gate's conditional branch invalidation policy; it is not a consensus-code modification, but it can affect the operator's selected chain. Its session authorization marker was absent at inspection.

Existing individual PRs should remain the preferred route for focused production changes. This snapshot makes the complete historical source and the remaining differences available for inspection together.
