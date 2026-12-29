# NeuralBlock node and GitHub change audit

Checked December 28, 2026, approximately 7:05–7:12 PM Central (December 29 UTC).

**The running node is a custom build, not an exact official build. Most general-purpose node improvements were submitted to GitHub, but the complete deployed source and operational setup were not. Some submitted changes are already in official `main` even though their original PRs remain open.**

This corrects the earlier thread's overly broad statement that “all our node improvements” had been pushed. That statement referred to a particular batch of public contributions; it does not describe the entire current deployment.

## What was verified

- Read the relevant NeuralBlock deployment, submission, wallet and miner discussions in **Check NS4 Mining Pearl Connection**, plus its local operating notes and patch files.
- Queried the live NS7 node process without restarting or changing it.
- Matched its running executable to the retained build executable in `~/nb-opt410/server/node/target/release/nb-node` in the retained build environment.
- Compared the associated build source with the documented upstream base `9a75a47`, official release tag `v1.1.2`, and current official `main`.
- Read the actual GitHub PR metadata and file patches, the public fork's branch list, and current main history. PR status alone was not used to decide whether code had been incorporated.
- Inspected the active mining gate and relevant runtime flags. Checked NS4's secondary-node service state.
- No node, miner, wallet, chain database or GitHub content was changed. No new performance/correctness tests were run; historical test results are not presented as new verification.

## Running build and comparison targets

| Item | Verified value |
|---|---|
| Primary full node | NS7, `nb-pull-node`, active |
| Executable | `/usr/local/lib/nb-pull/nb-node-upgrade410` |
| Running executable SHA-256 | `28ec6d112962342b20c0193e6c02d0d50138c93eeb43f472ceaca915d51f41b7` |
| Retained local build executable | Same SHA-256 |
| Associated source | NS3 WSL `~/nb-opt410/server` |
| Documented upstream source base | `9a75a474ee92492a54fdfd1682dda77c2ba3586e` |
| Official main checked | `fe5894a200833df74d44d73c5993e3f50ec0fea7` |
| GitHub latest published release endpoint | `v1.1.2`, commit `1dff6368bed0fa513a23c5b0be5c71e8d1639498` |
| Live status at 01:10 UTC | Mainnet, height 563, initial sync false, seven completed peer handshakes |
| NS4 secondary ledger service | Inactive; MainPID 0, no loaded fragment |

Official `main` contains the v1.1.3 release merge, but GitHub's latest published release endpoint still reports v1.1.2. Those are different comparison targets. The additional seed-relay implementation/assigned ports in our source relative to the v1.1.2 tag came from official commits after that tag; they are not our private inventions.

The associated build tree differs in **18 tracked files** from its documented official source base. Compared with current `main`, **26 existing files differ** and three upstream test files are absent from this build-tree copy. The latter count covers the shared source tree, including standalone miner code, so it is not a count of 26 modifications linked into the running node. It includes upstream changes missing locally as well as local changes absent upstream.

Matching the retained executable to the live process provides strong build provenance. It is not a reproducible rebuild proving that every present source file was unchanged since compilation.

## What was submitted, and what official main contains

There are **19 PRs by `ikeago`: four formally merged and fifteen still open** at the check. The public fork has corresponding feature branches; no additional branch containing the complete private deployment was found.

| PR | Change | GitHub status | Current official main / local relevance |
|---|---|---|---|
| [16](https://github.com/neuralblockco/neuralblock/pull/16) | Peer-selection and sync documentation | Merged | Documentation in main. |
| [17](https://github.com/neuralblockco/neuralblock/pull/17) | Handshake failure diagnostics and timeout handling | Open | Code incorporated through release merge #31; also in our node. |
| [18](https://github.com/neuralblockco/neuralblock/pull/18) | Wake silent peer writer before joining test thread | Open | Test cleanup; corresponding test still differs from main. Not a runtime feature. |
| [19](https://github.com/neuralblockco/neuralblock/pull/19) | Require a completed seed handshake; try alternate addresses | Open | Public fix incorporated through #31. Our node adds further private retry and dead-thread handling. |
| [20](https://github.com/neuralblockco/neuralblock/pull/20) | Test assigned mainnet relay ports | Open | Main independently contains the port-test correction at `1e37085`. No new peer protocol from this PR. |
| [21](https://github.com/neuralblockco/neuralblock/pull/21) | Background checkpoints during catch-up | Open | Incorporated through #31; enabled locally. Our older local variant lacks main's explicit shutdown wait for the background writer. |
| [22](https://github.com/neuralblockco/neuralblock/pull/22) | Optional save-tip-on-stop | Open | Its `NB_SAVE_TIP_ON_STOP` option is absent in both compared trees. The live official v1.1.2 line already implemented tip saving on shutdown separately (`9fdf64d`), inherited by our build. Do not describe this PR's exact optional implementation as deployed. |
| [23](https://github.com/neuralblockco/neuralblock/pull/23) | Optional historical catch-up relay budget | Open | Public implementation in main through #31. Local implementation uses different configuration and burst sizing; see below. |
| [24](https://github.com/neuralblockco/neuralblock/pull/24) | Reset stale CUDA worker stream before model/binding uploads | Open | Present in our node's CUDA source; absent from current main. |
| [25](https://github.com/neuralblockco/neuralblock/pull/25) | Prepare fork replay outside the main chain lock | Open | Incorporated through #31. Local version predates the public boxed-prefix cleanup. |
| [26](https://github.com/neuralblockco/neuralblock/pull/26) | Optional OpenMP CPU validation steps | Open | Incorporated through #31. Local build links `libgomp`; build records specify `NB_PARALLEL_STEP=1`. |
| [27](https://github.com/neuralblockco/neuralblock/pull/27) | Overlap bound preparation, cache verified model identity, share frames and bound concurrent delivery | Open | Core optimization is in our node and published in this PR, but absent from main. Local version additionally supports private guest payouts and warm-client priority, and lacks the PR's later `NB_LOW_RAM` check. |
| [28](https://github.com/neuralblockco/neuralblock/pull/28) | Announce verified block before dispatching miner jobs | Open | Incorporated through #31; present locally. |
| [29](https://github.com/neuralblockco/neuralblock/pull/29) | Serialize local submissions and reject superseded parent jobs | Open | Public version incorporated through #31 behind `NB_LOCAL_TIP_ONLY=1`. Our work-socket path applies it unconditionally. |
| [30](https://github.com/neuralblockco/neuralblock/pull/30) | Release idle verifier resources on miner reconnect | Open | Standalone miner repair; historical rollout documented separately. Not part of the old source tree used to build the NS7 node. |
| [32](https://github.com/neuralblockco/neuralblock/pull/32) | Retain grandparent state to avoid competing-tip replay | Merged | Main has it; local older variant enabled with `NB_KEEP_GRANDPARENT=1`. |
| [33](https://github.com/neuralblockco/neuralblock/pull/33) | Startup progress and missing/unusable training-file diagnostics | Merged | Standalone miners. New upstream source is not in the older NS7 build tree. |
| [34](https://github.com/neuralblockco/neuralblock/pull/34) | Lower host RAM in model transfers, readback and reference audits | Merged | Main has it. The NS7 build lacks these later changes in shared node/PoW code. |
| [35](https://github.com/neuralblockco/neuralblock/pull/35) | Wallet handling, balance verification and payment confirmation | Open | Separate wallet contribution; thread records a local wallet rollout. Not the running node executable. |

**Why open PRs can already be upstream:** [release PR #31](https://github.com/neuralblockco/neuralblock/pull/31) was squash-merged as `09112f7`. Its description only names #21, #23 and #28, but its actual patch also includes #17, #19, #25, #26 and #29. The relevant source was inspected, and the nontrivial added lines of #17, #19, #21, #25, #26, #28 and #29 all occur in that release patch. The original PR pages remaining open does not mean all those fixes are still missing from main.

## Deployed differences not fully represented by those public PRs

| Local change | Files / settings | Publication finding and behavior |
|---|---|---|
| Guest/finder payout service | `nb-node/src/{daemon,miners,node,shares}.rs`; `NB_FINDER=1` | Private dedicated work listener with per-session payout/lane, address parsing, payout checks on submitted work, and payout-aware job reuse. Public #27 explicitly excludes custom payout paths. This changes job construction and who a guest's found block pays; it is not merely a speed tweak. |
| Local relay retry pacing | `daemon.rs`; `NB_LOCAL_RELAY_INTERVALS` | Private implementation. Discovery relays wait 3,600 seconds between attempts and fallback relay 180 seconds. An observation/comment was posted on #19; that is not publication of this full patch. |
| Faster detection of dead seed workers | `daemon.rs`, `p2p.rs`; `nb-opt410/server.patch` | Private follow-up using the dial worker's completion status and 50 ms polling. The submitted #19 version uses different disconnect detection. |
| Warm miner delivery priority | `miners.rs`; `nb-opt410/server.patch` | Private addition: send to sessions already holding a model before cold sessions need full encoding. Not included in the inspected #27 patch. |
| Rebuild short resident share lists | `nb-pow/src/cuda/eval.rs`; `NB_SHORT_LIST_REPLAY=1` | Private optimization: reset/recompute when held items exceed `2 * listed + 32` and the new list is nonempty. No counterpart in the inspected public PRs or main. Historical GPU/reference testing is recorded in `tune405`; not rerun here. |
| Different catch-up policy | `p2p.rs`; `NB_SYNC_RELAYS` | Public #23 represents the general idea, not this exact deployment. Local permits two named outbound loopback relays, with a 4,004-attempt burst and approximately 100 attempts/sec refill. Public/main uses one exact `NB_CATCHUP_RELAY` and configurable rate with a one-second bucket. |
| Always-on local submission policy | `daemon.rs`, `node.rs` | General implementation submitted in #29, but our build directly calls `submit_current_work` for work-socket block submissions. Main makes this optional. It can decline a local sibling solution after another submission advances the tip. Peer validation is a separate path. |
| Local versions of publicly submitted optimizations | Model preparation, cached identity, fork replay, grandparent cache and timing logs | The ideas and much of the code are submitted. Local source is not identical to final PR revisions. For example, the local #27-derived code lacks its later low-RAM control. |

These are findings about the inspected public repositories and PRs, not a claim to have searched every possible private repository or deleted historical branch.

## Operational changes outside the node source

These also belong in an honest answer to “everything changed on your node.” They were not shipped as a complete upstream deployment package.

- **Peer routing and access:** loopback-only node listeners, `--no-seeds`, explicit local peer/discovery/fallback relays, restricted gateway/WireGuard/SSH paths and guest routing. The process uses `--max-peers 18` and `--pow-budget 8008`.
- **Mining gate:** an active separate service compares local history with reference sources, checks explicit historical hashes and peer health, and opens/closes miner access. This changes when miners receive work, independently of the node's built-in rules.
- **Custom branch-return policy:** the gate's `Follow.poll()` can call `invalidateblock` on a local branch after repeated matching reference observations and bounded competing-branch checks. This is an operator-level chain-selection intervention and must be disclosed; describing the entire setup as “only performance changes” would be inaccurate. **At inspection `/run/nb-resume355` was absent, so this action's required session authorization condition was not satisfied.** The gate was active; the recovery service was inactive. No branch was invalidated during this audit.
- **GPU prioritization:** historical helper temporarily yielded NS7 miner GPU0 to node verification, with a timeout/thaw safeguard. It was **inactive** at inspection. The full node still uses GPU0.
- **Storage and process management:** chain placement on the second SSD via a bind mount, backup/rollback copies, systemd overrides, startup GPU device mapping, watchdogs and session-specific recovery tooling.
- **Monitoring:** private/public read-only dashboards, validation/distribution timing logs, reference collectors, and fleet status tooling.
- **Miner-host operations:** connection limits, rental/retirement guards, network tuning, workload switching and miner kernels are separate from the full-node executable. Old notes describe historical policies; they are not all still active.

## What “matches the official node” can and cannot mean

- **Exact software/configuration match: no.** The executable and settings above establish a custom deployment.
- **Same network at the time of inspection: yes, the node reports mainnet with completed handshakes and no initial sync.** A cached dashboard observation earlier in this audit matched the reference through height 561. That is a dated observation, not a claim that every node's latest tip or software matches now.
- **Unchanged core network parameters:** the compared network parameter files match current main; no local genesis/reward/target parameter edit was found in this source comparison. Validation execution, caching, work submission, job payout selection and external branch policy do differ. This was not a formal consensus-equivalence proof.
- **Everything published: no.** General improvements were split into PRs. Private node extensions, exact operating settings, and later miner optimizations were not included wholesale.
- **All newer official fixes deployed: no.** The running build predates current main's memory improvements and explicit background-checkpoint shutdown wait. This audit identified the difference; it did not change production software.

## Separate miner and wallet work

The thread also contains work that should not be attributed to the full node:

- Public Ikeago Pool miner releases through beta3.2, including optimized CUDA kernels, memory work, pool restriction and a disclosed developer fee. Publishing a compiled miner release is not publication of every source change to the official node repository.
- Private standalone-miner tuning and kernels; NS3's later stale-job/model-upload protection; private buffer reuse, batch processing, instrumentation and worker-notification experiments. The latest Miner0 experiments were still running in the other thread during this review. They are not part of `nb-node-upgrade410`.
- Submitted miner fixes #30, #33 and #34, and separate wallet changes #35. Thread records are the deployment evidence for the wallet and historical miner rollouts; this audit did not inventory every current miner binary or open wallet files.

## Review package scope

The source directory is an archival, buildable repository snapshot. The top-level current upstream source is unchanged. deployed-changes.patch provides the 18-file change against the documented source base; comparison-with-main.patch includes both local additions and newer upstream fixes absent locally and is not a merge recommendation. SOURCE-SHA256.json inventories every archived source file. PROVENANCE.json pins the source base, compared main and observed executable hash.

Machine operating scripts are documented above, not packaged as an installer. No wallet, chain database, credential, invitation code, compiled binary or runtime cookie is included. Later private standalone miner experiments are outside this full-node snapshot. Nothing in this PR deploys or enables the archived source or operational policies.
