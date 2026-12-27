# NeuralBlock mainnet

Every mining attempt on NeuralBlock is one exact integer training step of the chain's language model: shares train the
model, and every full node checks every share by replaying it. The mainnet model starts as **S6**: 6 layers of width
1,024 with a 64,128-token vocabulary, 206.9M parameters, trained from scratch from weights derived from the genesis block.
Nothing is pretrained and nothing was mined before the launch.

| Event | When |
| --- | --- |
| Easy-data warm-up | blocks 1-57 (children's stories and simple explainers, simple English, simple chat) |
| Main data (root-A) | every block after 57 |
| Stack event (6 layers repeated 4 times, S6 to S24, 433M parameters) | after 20B trained tokens |
| First lane split | after about 35B tokens |
| Each later split | every 1B tokens per lane |

| Network | Value |
| --- | --- |
| Genesis block id (chain id) | `53a8eac48bd9e0f933dc49f7afc5988ca1e25fb2e899cfdf7e0cf7bb5d8a56d6` |
| Addresses | start with `neu1` |
| Ports | peer-to-peer 7350, work service (miners) 7351, JSON-RPC 7352 (local only) |

`nb-node --genesis` prints the same values, so you can check a build before it joins. Block 1 is valid only from the genesis time
announced for the launch; a node started earlier waits for it.

## Hardware

| Role | Needs | Notes |
| --- | --- | --- |
| **Miner** | Any NVIDIA GPU from Pascal (GTX 10-series) on, 8 GB or more; CPU mining works but is slow | Mines through a node or a pool; a pool may also give it a share of verification work (at most a quarter of the GPU) |
| **Full node** | NVIDIA RTX 30-series or newer with **12 GB or more** to mine on the same card (RTX 3060 12 GB, 4070, 5070, L4 and up) | Replays every listed share; mining on the same card uses the rest. **8 GB cards: mine through a pool** (pool miners never replay shares); a release after launch lets a full node and its miner share an 8 GB card |
| **Ledger node** | No GPU | For exchanges, wallets and explorers: checks every transaction and each block's winning attempt, follows the valid chain with the most work, cannot mine |

Disk: about 8 GB for the two lane files, about 8 GB more for the node's memory-mapped copy of them (written once, beside
the files, in `.nbcache`), plus the chain: 25 GB free is comfortable. Memory: 16 GB of RAM for a full node. The lane files
are memory-mapped, so they cost page cache rather than process memory, and the GPU holds only the records of the attempts
it is running, whatever the size of the files.

## Data

The model trains on two lane files, fetched once and checked against hashes built into the node (any other file is
refused, so a mirror works as well as the original). They live in NeuralBlock's dataset repository on Hugging Face,
`neuralblockco/mainnet-lanes`, each with a manifest naming every source, its pinned revision, the filters applied and
the per-source token counts; each URL names a fixed commit, so the files never change.

| File | Used for | Size | SHA-256 of the `.zst` |
| --- | --- | --- | --- |
| `mainnet-warmup.lane` | blocks 1-57 | 346 MB, 860 MB unpacked | `b8c0d0b33e9147a04f8e8fe5a3f8b1628092ff326a346bfb0bdd88ba9baa69a8` |
| `mainnet-root-a.lane` | every later block | 3.1 GB, 7.0 GB unpacked | `4f4a901a80fd8dbac7d67ca0efd74d3251f624885873c1e23a181eb45c68207b` |
| `tokenizer.json` | `askmodel` (optional; the Comma v0.1 tokenizer) | 4.5 MB | `76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a` |

```sh
mkdir -p lanes && cd lanes
B=https://huggingface.co/datasets/neuralblockco
curl -fLO $B/mainnet-lanes/resolve/4fa46a2d8755df44eb5127ca4624c5fd8f41e32f/warmup/mainnet-warmup.lane.zst
curl -fLO $B/mainnet-lanes/resolve/ee2f5838b526579e7b5185c5f630fb9d05805aaf/root-a/mainnet-root-a.lane.zst
curl -fLO $B/testnet-lanes/resolve/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json
sha256sum -c <<'EOF'
b8c0d0b33e9147a04f8e8fe5a3f8b1628092ff326a346bfb0bdd88ba9baa69a8  mainnet-warmup.lane.zst
4f4a901a80fd8dbac7d67ca0efd74d3251f624885873c1e23a181eb45c68207b  mainnet-root-a.lane.zst
76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a  tokenizer.json
EOF
zstd -d mainnet-warmup.lane.zst && zstd -d mainnet-root-a.lane.zst && rm -f *.lane.zst && cd ..
```

The node checks the unpacked files itself (BLAKE3 `26b8afc0f55a50e0e22da86b7abf96292822d24b7942520f98a923b2c1226a06`
for the warm-up, `1775dc47a0afbef3c374a63fe83f30e072b17465e6a93c04ffb16af7aee216ff` for root-A; `b3sum` shows the same
values). On its first start it writes the memory-mapped copy into `lanes/.nbcache` and re-checks that copy by hash on
every start: a damaged copy is rebuilt, never used. A node started with `--lanes` also loads `tokenizer.json` from there
when its hash matches, and answers `askmodel`.

## Peers

Check the defaults for the version you run. The [v1.1.2 release](https://github.com/neuralblockco/neuralblock/releases/tag/v1.1.2)
uses protocol 3 and these mainnet endpoints.

| Role | Default TCP endpoints in v1.1.2 |
|---|---|
| Peer discovery | `seed1.neuralblockco.fun:32704`, `seed2.neuralblockco.fun:49343` |
| Full nodes | `node.neuralblockco.fun:7350`, `node2.neuralblockco.fun:7350` |

Earlier protocol 2 builds used port 7350 for all four hosts. A failed connection to a discovery
host on 7350 says nothing about its assigned relay port. Two names can resolve to the same machine.
Check `Network::default_seeds` in `node/crates/nb-node/src/params.rs` for your build.

- **Custom seeds:** `--seed HOST:PORT` (alias `--addnode`) replaces the built-in list. Repeat the flag for
  each seed you want to keep, including any built-in ones. In Docker, set `NB_SEEDS` to a comma-separated
  list of `HOST:PORT` entries. The node still tries peers from its address book.
- **Explicit peers:** `--connect HOST:7350` dials that peer and disables both the built-in seeds and automatic
  dialing from the address book. Repeat `--connect` to dial multiple peers.
- **No automatic discovery:** `--no-seeds` disables the built-in seeds and address-book dialing.
  Explicit `--seed` entries still apply with either `--connect` or `--no-seeds`.

### If sync appears stuck

Use the local JSON-RPC interface to check progress. A working pool connection does not establish that
the node can reach a peer on port 7350.

1. Check `getpeerinfo` for a peer with `handshake` set to `true`. If none appear, check the selected
   endpoints and outbound connectivity before changing chain data.
2. Compare `getinfo.blocks` over time with the heights reported by those peers. A `synctarget` of
   zero means there is no pending sync point. It does not establish that the node has caught up.
3. To check for a possible fork, call `getblockhash` at the same height on both nodes, at or below
   the lower tip. Different hashes show that the nodes disagree at that height. Height alone cannot
   tell you which branch to follow.

## Quick start with Docker

```sh
git clone https://github.com/neuralblockco/neuralblock.git neuralblock && cd neuralblock
export NB_NETWORK=mainnet NB_P2P_PORT=7350 NB_WORK_PORT=7351 NB_RPC_PORT=7352
export NB_MINER_ADDRESS=neu1q...           # make one with: docker run --rm nb-node:local nb-wallet new
B=https://huggingface.co/datasets/neuralblockco
export NB_LANES_URL="$B/mainnet-lanes/resolve/ee2f5838b526579e7b5185c5f630fb9d05805aaf/root-a/mainnet-root-a.lane.zst $B/mainnet-lanes/resolve/4fa46a2d8755df44eb5127ca4624c5fd8f41e32f/warmup/mainnet-warmup.lane.zst $B/testnet-lanes/resolve/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json"
export NB_LANES_SHA256="4f4a901a80fd8dbac7d67ca0efd74d3251f624885873c1e23a181eb45c68207b b8c0d0b33e9147a04f8e8fe5a3f8b1628092ff326a346bfb0bdd88ba9baa69a8 76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a"
docker compose --profile gpu up -d node miner-gpu    # or --profile cpu for the CPU miner
docker compose logs -f
```

The GPU miner tests every GPU against the reference implementation before it mines, and refuses a GPU that disagrees;
check a machine with `docker run --rm --gpus all nb-miner-gpu:local --selftest`.

## From source or prebuilt binaries

```sh
cd node
cargo build --release                                   # node, wallet, CPU miner (ledger nodes need nothing more)
cargo build --release -p nb-node -p nb-gpuminer --features nb-node/cuda,nb-gpuminer/cuda   # full node + GPU miner (CUDA 12.8 or 12.9)
./target/release/nb-wallet new                                               # a neu1q... address
./target/release/nb-node --run --lanes ../lanes --gpu 0 --miner-lock <address> # full node, replay on GPU 0
./target/release/nb-node --run --lanes ../lanes --ledger                       # ledger node, no GPU
./target/release/nb-miner-gpu --node 127.0.0.1:7351 --data ../lanes             # every GPU by default; --devices 0,1 picks some
```

A node that starts from the genesis block first calibrates the model's gradient scales on the main data, a few minutes
of one CPU core; later starts read the saved state instead. A solo miner gets no work while its node is still syncing (as
Bitcoin Core): until the node's tip is at most 24 hours old and it has passed the release's last checkpoint. The node
logs `mining work held: ...` and `getinfo` shows the reason in `workheld`; work starts by itself once the node has
caught up.

Prebuilt binaries are attached to each release: the plain build (node, wallet, CPU miner) for Linux, macOS and Windows,
and the CUDA build (full node and GPU miner) for Linux x86_64. On Windows, run a full node or the GPU miner in WSL2 with
the Linux CUDA build; the plain Windows build runs ledger nodes, wallets and the CPU miner. Check every download against
the release's signed `SHA256SUMS`.

## Mining through a pool

The full guide (supported GPUs and drivers, Windows and macOS, several GPUs, tuning, troubleshooting) is
[MINING.md](MINING.md).

Point the GPU miner at a pool instead of a node: `nb-miner-gpu --node <pool host>:<port> --user <neu1q... address>.<rig name>`.
The pool runs the full node; a connected GPU miner may be given small verification jobs (never more than about a quarter
of its GPU) and is credited for them. The community pool is `pool.neuralblockco.fun:7400` (2% fee, payouts every 10
blocks; site and statistics at https://pool.neuralblockco.fun); other pools announce their own addresses.

```sh
nb-miner-gpu --node pool.neuralblockco.fun:7400 --data lanes --user <neu1q... address>.<rig name>
```

## Asking the model

The chain's model is usable from the node and the wallet while it trains:

```sh
nb-wallet ask "What is NeuralBlock?"      # or the node RPC method askmodel
nb-wallet model                           # size and its measured level on the evaluation suite
```

Early answers are poor by design: the model starts from random weights at genesis, learns words before sentences, and
sentences before facts.

## Supply and the developer treasury

Block rewards start at 75 NEU and step down by 3/5 at each epoch, for a total of exactly 20,996,644.26378240 NEU; a block's
reward can be spent after 200 blocks. A developer treasury receives 10% of every block reward, fixed in the consensus rules
(2,099,663.18 NEU over the chain's life), at the address
`neu1qu5ezc4f84khjqek55lme6m0hg0krhvm50vax3n9vchg4qj6vjmxsag34cg`. Every payment from it is a proposal approved by the
community, and everything it receives and spends is public on the explorer.

### Optional catch-up budget for a local relay

Full nodes dialing a trusted local relay can set both `NB_CATCHUP_RELAY` (one exact loopback IP and port)
and `NB_CATCHUP_ATTEMPTS_PER_SEC` (a positive integer). Leave both unset for the default policy.
The dedicated per-session bucket holds one second of attempts. It applies to blocks extending the current
tip when the relay reports a lead of more than five blocks. Inbound peers, other destinations, live shares
and competing branches keep the normal budget. This controls scheduling only. All checks still run.

Only use a relay you control. A remote source behind the relay can exaggerate its height and consume this
additional allowance. Choose a rate your hardware can sustain alongside the normal peer budget.
