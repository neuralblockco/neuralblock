# NeuralBlock testnet

The testnet runs the full protocol with test coins that have no value: every mining attempt is one exact integer
training step of the chain's language model, shares train the model, and every full node checks every share by
replaying it. The testnet model is a smaller profile than mainnet's: **P6**, 6 layers of width 512 with the mainnet
vocabulary (64,128 tokens), 84.6M parameters, trained from scratch from weights derived from the genesis block. It grows
on a schedule 100 times shorter than mainnet's, so the growth events can be seen within days:

| Event | Testnet | Mainnet |
| --- | --- | --- |
| Easy-data warm-up | blocks 1-288 (Simple English Wikipedia and easy public-domain books) | as testnet, at full size |
| Stack event (6 layers repeated 4 times, P6 to P24) | after 97,656 attempts (about 100M tokens) | after 20B tokens |
| First lane split | after 146,484 attempts (about 150M tokens) | after about 35B tokens |
| Each later split | every 9,766 attempts per lane (about 10M tokens) | every 1B tokens per lane |

Addresses start with `tneu1`. Ports: peer-to-peer 17350, work service (miners) 17351, JSON-RPC 17352 (local only).

## Hardware

| Role | Needs | Notes |
| --- | --- | --- |
| **Miner** | Any NVIDIA GPU from Pascal (GTX 10-series) on, 8 GB or more; CPU mining works but is slow | Mines through a node or a pool; a pool may also give it a share of verification work (at most a quarter of the GPU) |
| **Full node** | NVIDIA RTX 30-series or newer (RTX 3060 / 4060 / 5060 class and up), 8 GB+ | Replays every listed share; mining on the same card uses the rest |
| **Ledger node** | No GPU | For exchanges, wallets and explorers: checks every transaction and each block's winning attempt, follows the valid chain with the most work, cannot mine |

Disk: about 1 GB for the two lane files plus the chain. Memory: 16 GB of RAM for a full node.

## Data

The model trains on two lane files, fetched once and checked against hashes built into the node (any other file is
refused, so a mirror works as well as the original). They live in NeuralBlock's dataset repository on Hugging Face,
`neuralblockco/testnet-lanes`, with a manifest naming the source and licence of every record; each URL names a fixed
commit, so the files never change.

| File | Used for | Size | SHA-256 of the `.zst` |
| --- | --- | --- | --- |
| `testnet-warmup.lane` | blocks 1-288 | 469 MB unpacked | `7bf843936fbdbf90a272f8665962f763bcfe13c027615a46798f48e9fd4e48ec` |
| `testnet-root-a.lane` | every later block | about 214 MB, 444 MB unpacked | `b462b8dda6e0bf31b22623d67a90b1cff8b8e85e1a10b05be1908ab53071d0aa` |
| `tokenizer.json` | `askmodel` (optional; the Comma v0.1 tokenizer) | 4.5 MB | `76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a` |

```sh
mkdir -p lanes && cd lanes
B=https://huggingface.co/datasets/neuralblockco/testnet-lanes/resolve
curl -fLO $B/d4e6d88f085aa8ec82e3414ae54a56c99e1e55bc/testnet-warmup.lane.zst
curl -fLO $B/13d56db8bc8090a3716f58333846a002e0b005f9/testnet-root-a.lane.zst
curl -fLO $B/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json
sha256sum -c <<'EOF'
7bf843936fbdbf90a272f8665962f763bcfe13c027615a46798f48e9fd4e48ec  testnet-warmup.lane.zst
b462b8dda6e0bf31b22623d67a90b1cff8b8e85e1a10b05be1908ab53071d0aa  testnet-root-a.lane.zst
76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a  tokenizer.json
EOF
zstd -d testnet-warmup.lane.zst && zstd -d testnet-root-a.lane.zst && cd ..
```

The Docker images do this by themselves (below). A node started with `--lanes` loads `tokenizer.json` from there when
its hash matches, and answers `askmodel` (the chain's model is young: its answers are noise until it has trained for a
while).

## Peers

A node with no `--connect` or `--seed` finds its peers by itself: it dials the DNS seeds `seed1.neuralblockco.fun` and
`seed2.neuralblockco.fun` (each answers with several reachable nodes), and the public nodes `node.neuralblockco.fun` and
`node2.neuralblockco.fun`, all on port 17350. `--seed <host>:17350` (repeatable; `NB_SEEDS` with Docker) adds others.

## Quick start with Docker

```sh
git clone https://github.com/neuralblockco/neuralblock.git neuralblock && cd neuralblock
export NB_NETWORK=testnet NB_P2P_PORT=17350 NB_WORK_PORT=17351 NB_RPC_PORT=17352
export NB_MINER_ADDRESS=tneu1q...          # make one with: docker run --rm nb-node:local nb-wallet --testnet new
B=https://huggingface.co/datasets/neuralblockco/testnet-lanes/resolve
export NB_LANES_URL="$B/13d56db8bc8090a3716f58333846a002e0b005f9/testnet-root-a.lane.zst $B/d4e6d88f085aa8ec82e3414ae54a56c99e1e55bc/testnet-warmup.lane.zst $B/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json"
export NB_LANES_SHA256="b462b8dda6e0bf31b22623d67a90b1cff8b8e85e1a10b05be1908ab53071d0aa 7bf843936fbdbf90a272f8665962f763bcfe13c027615a46798f48e9fd4e48ec 76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a"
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
./target/release/nb-wallet --testnet new                                                    # a tneu1q... address
./target/release/nb-node --run --testnet --lanes ../lanes --gpu 0 --miner-lock <lock> # full node, replay on GPU 0
./target/release/nb-node --run --testnet --lanes ../lanes --ledger # ledger node, no GPU
./target/release/nb-miner-gpu --node 127.0.0.1:17351 --data ../lanes   # every GPU by default; --devices 0,1 picks some
```

A solo miner gets no work while its node is still syncing (as Bitcoin Core): until the node's tip is at most 24 hours
old and it has passed the release's last checkpoint. The node logs `mining work held: ...` and `getinfo` shows the reason in `workheld`; work starts by itself once the node has
caught up. `--mine-while-behind` overrides this (only for a network whose miners all stopped for more than a day).

Prebuilt binaries are attached to each release: the plain build (node, wallet, CPU miner) for Linux, macOS and Windows,
and the CUDA build (full node and GPU miner) for Linux x86_64. On Windows, run a full node or the GPU miner in WSL2 with
the Linux CUDA build; the plain Windows build runs ledger nodes, wallets and the CPU miner.

## Mining through a pool

The full guide (supported GPUs and drivers, Windows and macOS, several GPUs, tuning, troubleshooting) is
[MINING.md](MINING.md).


Point the GPU miner at a pool instead of a node: `nb-miner-gpu --node <pool host>:<port> --user <tneu1q... address>.<rig name>`.
The pool runs the full node; a connected GPU miner may be given small verification jobs (never more than about a quarter
of its GPU) and is credited for them. The testnet pool's address is given in the launch announcement.

## Asking the model

The chain's model is usable from the node and the wallet while it trains:

```sh
nb-wallet --testnet ask "What is NeuralBlock?"      # or the node RPC method askmodel
nb-wallet --testnet model                           # size and its measured level on the evaluation suite
```

Early answers are poor by design: the model starts from random weights at genesis.

## What is being tested, and what to report

The testnet is where the following are proven at scale, with many independent machines:

- **Block times and difficulty:** about 600 s on average once the easy start is over; no long stalls.
- **Replay on real cards:** the time your full node needs to replay a block's shares (the node logs it per block), and
  whether a full node on an RTX 30-series card keeps up.
- **Growth events:** the switch from the warm-up file to the main file after block 288, the stack event, and the first
  lane split: every node must agree on the model before and after.
- **Restarts and catch-up:** a node stopped (or killed) and started again, and a new node joining late, must reach the tip
  and agree with everyone else.
- **Reorganisations:** short forks resolve to the chain with the most work on every node.
- **Pools:** pool mining, verification jobs given to pool miners, payouts.
- **Ledger nodes:** wallets and explorers on a node with no GPU stay on the right chain.

Please report crashes, rejected blocks, a GPU that fails its self-test, replay times on your card, a node that falls
behind and does not catch up, and anything that disagrees between nodes. Include the GPU model, driver version and the
node's log lines around the event.

Test coins have no value and the testnet may be reset.
