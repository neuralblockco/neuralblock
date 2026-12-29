# Operating policy review

`solo-gate.py.txt` is a text-only copy of the separate operating gate observed on December 28, 2026. It is not an installer or part of the node build. Its runtime cookie is read from a file; no cookie value or authentication credential is included. Only loopback endpoints appear in this source.

Review `Follow.poll()` carefully: it can invalidate a local branch after repeated reference checks, a stored validated competing path and bounded reorganization checks, but only in paused mode with `/run/nb-resume355` present. That session marker was **absent** at inspection. This operator intervention must be distinguished from the full node's normal branch-selection rules.

The gate also checks reference freshness, explicit historical block hashes and peer handshakes before forwarding work. Hard-coded public historical hashes and local service paths are retained for accurate review. This is deployment-specific policy, not a suggested upstream default.

Other relay, firewall, reference-fetching, invitation, monitoring, storage and host-management configuration is described in `../CHANGE-INVENTORY.md`. Machine credentials, invitation codes, chain files, wallets and service installers are excluded.

Observed node feature flags were `NB_FINDER=1`, `NB_BACKGROUND_CHECKPOINT=1`, `NB_KEEP_GRANDPARENT=1`, `NB_SHORT_LIST_REPLAY=1`, two loopback `NB_SYNC_RELAYS`, and explicit local discovery/fallback retry intervals. GPU-priority and recovery helpers were inactive. The custom full node remained active.
