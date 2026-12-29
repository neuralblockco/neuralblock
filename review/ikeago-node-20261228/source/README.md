<p align="center">
  <strong>NeuralBlock</strong><br>
  Proof-of-work in which every hash attempt is one training step of a language model the chain owns.
</p>

<p align="center">
  <a href="https://neuralblockco.fun">Website</a> ·
  <a href="https://neuralblockco.fun/docs.html">Documentation</a> ·
  <a href="https://github.com/neuralblockco/neuralblock/releases">Releases</a> ·
  <a href="TESTNET.md">Testnet</a> ·
  <a href="MINING.md">Mining</a> ·
  <a href="https://huggingface.co/neuralblockco">Hugging Face</a> ·
  <a href="https://x.com/neuralblockco">X</a>
</p>

---

## Overview

NeuralBlock (token **NEU**) is a proof-of-work blockchain. Each mining attempt is one deterministic, integer-only
training step of the chain's language model on a sequence selected by the attempt's nonce. Shares that miners find
are listed in blocks and train the model; every full node checks every listed share by replaying it.

The model is trained from scratch by mining. It starts from weights derived from the genesis block (no pretrained
checkpoint), grows deeper by stacking its layers at a fixed token count, and later splits into expert lanes
(text, code, chat, then automatically clustered specialists).

Genesis message: *"NeuralBlock: the first decentralised, community-built model"*.

## Highlights

| | |
| --- | --- |
| **Useful proof-of-work** | NeuralHash: one exact int8 training step per attempt (forward, backward, gradient sums), reproducible bit for bit on every supported CPU and GPU |
| **Verification** | Full nodes replay every share; ledger nodes check each block's winning attempt and the model update without a GPU; compact fraud proofs |
| **Post-quantum keys** | ML-DSA-65 (FIPS 204) is the only key type; m-of-n multisig with keys as Merkle leaves |
| **Open data** | Openly licensed training data (Common Pile), pinned by hash and published on Hugging Face |
| **Usable model** | The chain's model answers questions from the node and the wallets while it trains |
| **Fair launch** | No premine, no developer allocation, no token sale |

## Status

**Public testnet**, release `v1.1.0-pre-mainnet.1`. The testnet runs the full protocol with a smaller model
(P6, 84.6M parameters) on a growth schedule 100 times shorter than mainnet's. Test coins have no value, and the
testnet may be reset. Mainnet launches after the testnet.

## Getting started

| To | See |
| --- | --- |
| Download binaries and wallet installers | [Releases](https://github.com/neuralblockco/neuralblock/releases) (verify them as described in [SECURITY.md](SECURITY.md)) |
| Run a node (full or ledger) | [TESTNET.md](TESTNET.md) |
| Mine (pool or solo), supported GPUs and systems, Docker | [MINING.md](MINING.md) |
| Use the desktop wallet | [neuralblockco/neuralblock-wallet](https://github.com/neuralblockco/neuralblock-wallet) |
| Read about the design | [Documentation](https://neuralblockco.fun/docs.html) |

### Training data

The testnet's lane files are published on Hugging Face at
[neuralblockco/testnet-lanes](https://huggingface.co/datasets/neuralblockco/testnet-lanes), with a manifest naming the
source and licence of every record. Nodes and miners fetch them from pinned commits and check each file against the
hash built into the software.

## Supply and treasury

Block rewards decay by epochs: 75 NEU per block for the first 6,756 blocks, then × 3/5 per epoch while epochs double
up to 6,918,144 blocks, for a total of exactly 20,996,644.26378240 NEU. Every NEU is issued to block finders, except
a treasury share of 10% of each block reward at every height (2,099,663.18 NEU over the chain's life), paid to a
treasury address fixed in the network parameters.

## Building from source

```sh
cd node
cargo build --release                                   # node, wallet, CPU miner, seeder
cargo build --release -p nb-node -p nb-gpuminer --features nb-node/cuda,nb-gpuminer/cuda   # GPU build (CUDA 12.8 or 12.9)
```

Release binaries are built with `scripts/release-build.sh`. See [CONTRIBUTING.md](CONTRIBUTING.md) for the
repository layout, the checks a change must pass, and the rules for consensus code.

## Repository layout

| Path | Contents |
| --- | --- |
| `node/` | Rust workspace: node, chain rules, wallet and keystore, CPU and GPU miners, DNS seeder, work service, store |
| `pow/` | NeuralHash: C reference, independent Python oracle, CUDA kernels, CPU kernels |
| `params/` | Model profiles of each network, pinned by hash |
| `vectors/` | Test vectors shared by the implementations |
| `data/` | The NeuralBlock knowledge corpus the model trains on |
| `docker/`, `Dockerfile*`, `compose.yaml` | Container images and Compose setups |
| `scripts/` | Release build and build helpers |

## Security

Report vulnerabilities privately, as described in [SECURITY.md](SECURITY.md). Releases are signed with the project's
release key, published there.

## Licence

Apache-2.0 (see [LICENSE](LICENSE)). NeuralBlock's node, proof-of-work reference and tooling are derived from NEB
(github.com/SilasEigen/neb); see [NOTICE](NOTICE).
