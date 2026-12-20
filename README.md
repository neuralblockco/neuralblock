# NeuralBlock

NeuralBlock (token **NEU**) is a proof-of-work blockchain in which every hash attempt is one deterministic integer training step of a language model that the chain owns. The model starts from random weights derived from the genesis block and is trained entirely by mining: 207M parameters at launch, stacked to 433M after about 20B tokens, then split into expert lanes (text, code, chat, then automatic specialists).

Genesis message: *"NeuralBlock: the first decentralised, community-built model"*.

## Status

Public testnet. The node, wallet, CPU and GPU (CUDA) miners and the pool protocol are complete; the testnet trains a smaller model (P6, 84.6M parameters) on a shortened growth schedule. See [`TESTNET.md`](TESTNET.md) to run a node or mine. There is no mainnet yet, no token sale and no premine.

## Supply and treasury

Block rewards decay by epochs: 75 NEU per block for the first 6,756 blocks, then × 3/5 per epoch while epochs double up to 6,918,144 blocks, for a total of exactly 20,996,644.26378240 NEU. Every NEU is issued to block finders, except a treasury share of 10% of each block reward, at every height (2,099,663.18 NEU over the chain's life), paid to a treasury address fixed in the network parameters. There is no premine, no developer allocation and no sale.

**Treasury disclaimer.** The treasury rule is enforced by consensus, but how treasury funds are governed and spent has not been reviewed by lawyers, and nothing in this repository is legal, financial or tax advice. Treasury funds are intended for dataset curation, the reference implementation, upgrades and external reviews. Whether mining, holding or receiving NEU or treasury funds has legal or tax consequences depends on your jurisdiction; seek your own advice.

## Licence and attribution

Apache-2.0 (see [`LICENSE`](LICENSE)). NeuralBlock's node, proof-of-work reference and tooling are derived from NEB (github.com/SilasEigen/neb); see [`NOTICE`](NOTICE).
