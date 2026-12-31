# Mining NEU

Each NeuralBlock mining attempt is one integer training step of the chain's language model. Mining therefore needs
the training data (the lane files) next to the miner, and the miner checks its hardware against the reference
implementation before it starts.

This guide covers the downloads, supported hardware, mining through a pool, mining solo with your own node, several
GPUs, tuning and troubleshooting. Network-specific details (ports, lane files, the testnet's model) are in
[TESTNET.md](TESTNET.md).

## 1. Choose how to mine

| | Pool | Solo |
| --- | --- | --- |
| What you run | `nb-miner-gpu` (or `nb-miner-cpu`) pointed at a pool | a full node (`nb-node` with a GPU) and a miner pointed at it |
| Hardware | any supported GPU; no node, little disk | a GPU for the node's share replay plus the mining GPU (they can be the same card) |
| Rewards | shared by the pool's rules, paid to your address | the whole block reward when you find a block |
| Extra work | the pool may give your GPU small verification jobs (at most about a quarter of its time), credited to you | your node replays every share listed in each block |

## 2. Downloads

Every release publishes one archive per platform, a `SHA256SUMS` file and its signature. Verify before running
(the commands and the release key are in [SECURITY.md](SECURITY.md)).

| Archive | Contains | For |
| --- | --- | --- |
| `neuralblock-<version>-linux-x86_64-cuda.tar.gz` | `nb-node` (with GPU replay), `nb-miner-gpu` | NVIDIA GPUs on Linux, and on Windows through WSL2 |
| `neuralblock-<version>-linux-x86_64.tar.gz` | `nb-node`, `nb-wallet`, `nb-miner-cpu`, `nb-seeder` | Linux, x86_64 |
| `neuralblock-<version>-linux-arm64.tar.gz` | the same | Linux, ARM64 |
| `neuralblock-<version>-macos-arm64.tar.gz` | the same | macOS, Apple silicon |
| `neuralblock-<version>-macos-x86_64.tar.gz` | the same | macOS, Intel |
| `neuralblock-<version>-windows-x86_64.zip` | the same (`.exe`) | Windows |

Container images are also published for the node and the CPU miner, and the code builds from source (see
[TESTNET.md](TESTNET.md)).

## 3. Supported hardware

### NVIDIA GPUs

The GPU miner runs on every NVIDIA GPU from the Pascal generation on. At start it tests each GPU against the reference
implementation and refuses any GPU whose results differ.

| Generation | Examples | Compute capability | Kernel path |
| --- | --- | --- | --- |
| Pascal | GTX 1060-1080 Ti, Tesla P4 / P40 | 6.1 | `dp4a` |
| Turing | RTX 2060-2080 Ti, GTX 16 series, T4 | 7.5 | tensor cores (`tc`) |
| Ampere | RTX 3060-3090, A10, A100 | 8.0 / 8.6 | tensor cores |
| Ada Lovelace | RTX 4060-4090, L4, L40S | 8.9 | tensor cores |
| Hopper | H100, H200 | 9.0 | tensor cores |
| Blackwell | B200 (10.0), RTX 5060-5090 (12.0) | 10.0 / 12.0 | tensor cores |

- **Memory:** 8 GB of GPU memory or more.
- **Driver:** a current NVIDIA driver with CUDA 12 support. RTX 50 cards need driver 570 or newer. The CUDA toolkit
  itself is not needed; the binaries carry what they use.
- **Full nodes** (solo mining) replay every share in every block. That needs an RTX 30-series card or newer, and
  takes up to about half of one such card's time. Older cards can mine through a pool.

### Desktop GPUs, laptop GPUs and external GPUs

Any NVIDIA GPU in the table above works, whether it sits in a desktop, a laptop or an external enclosure, as long as it
has 8 GB of memory or more.

- **Desktops:** one card or several in the same machine. The miner uses every GPU it finds; `--devices` picks some of
  them (section 8).
- **Laptops** (for example RTX 3060-3080 Laptop, RTX 4060-4090 Laptop, RTX 5060-5090 Laptop): check the GPU's memory
  first; some laptop models have 6 GB or less. Run on mains power with the performance power mode, and keep the vents
  clear: laptop GPUs lower their clocks when hot or on battery. On laptops with both integrated and NVIDIA graphics,
  the miner uses the NVIDIA GPU through CUDA directly; nothing needs to be switched. On Linux, install the NVIDIA
  driver (the open-source `nouveau` driver does not run CUDA).
- **External GPUs** (Thunderbolt or OCuLink enclosures): on Windows and Linux an external NVIDIA card appears to CUDA
  like an internal one. The enclosure's link is slower than a desktop slot, which matters little for mining: the model
  is loaded once per block and the attempts run on the card.

Check what the miner sees with `nvidia-smi` (it lists every NVIDIA GPU and its memory) and `nb-miner-gpu --selftest`.

### CPUs

`nb-miner-cpu` runs on any 64-bit CPU and picks the fastest engine at start: AVX-512 VNNI, AVX-512 or AVX2 on x86_64,
NEON on ARM64 (Apple silicon included). It is much slower than a GPU and is mainly useful for testing. CPU miners do not
take verification jobs.

### Operating systems

| System | GPU mining | CPU mining | Full node with GPU replay |
| --- | --- | --- | --- |
| Linux (x86_64) | yes, natively | yes | yes |
| Windows 10 / 11 | yes, through WSL2 with the Linux CUDA archive (desktop, laptop and external NVIDIA GPUs alike) | yes (native `.exe`) | through WSL2 |
| macOS | no (no NVIDIA support) | yes | no |

**Linux:** install the NVIDIA driver from your distribution (for example `sudo ubuntu-drivers install` on Ubuntu) or
from NVIDIA, reboot, and check `nvidia-smi`. Then unpack the CUDA archive and run the miner; no CUDA toolkit is needed.

**Windows (WSL2):** the GPU miner runs in WSL2, the Linux environment built into Windows 10 (21H2 and later) and
Windows 11:
1. Install the current NVIDIA driver for your GPU on Windows itself (the normal Game Ready or Studio driver).
2. In PowerShell as administrator: `wsl --install -d Ubuntu`, then restart and open "Ubuntu" from the Start menu.
3. Inside Ubuntu, `nvidia-smi` lists your GPU. Do not install a Linux NVIDIA driver inside WSL2: Windows provides it.
4. Download the Linux CUDA archive inside Ubuntu, unpack it, and run `nb-miner-gpu` there as on Linux. The lane files
   belong inside Ubuntu's own folders (for example `~/lanes`), which are much faster than the Windows drives under
   `/mnt/c`.

## 4. Lane files

Every miner needs the network's lane files in one folder, passed with `--data`. Download and check them as described
in [TESTNET.md](TESTNET.md). The miner checks each file against the hash built into it and refuses any other.

## 5. Mining through a pool

1. Make an address:
   ```sh
   nb-wallet --testnet new            # prints a tneu1q... address; keep the wallet file and its password safe
   ```
2. Test the GPUs:
   ```sh
   nb-miner-gpu --selftest
   ```
3. Start mining. `<address>.<worker>` gives the payout address and a name for this machine:
   ```sh
   nb-miner-gpu --node <pool host>:<port> --data ./lanes --user tneu1q....rig1
   ```
   On a machine without an NVIDIA GPU:
   ```sh
   nb-miner-cpu --node <pool host>:<port> --data ./lanes --user tneu1q....rig1
   ```

The pool's address and its rules (fee, payout threshold, payout interval) are on the pool's website.

## 6. Mining solo

1. Run a full node that replays shares on a GPU and pays block rewards to your address:
   ```sh
   nb-wallet --testnet lock                     # prints the lock (64 hex) of your wallet's address
   nb-node --run --testnet --lanes ./lanes --gpu 0 --miner-lock <lock>
   ```
2. Point the miner at the node's work port (17351 on testnet):
   ```sh
   nb-miner-gpu --node 127.0.0.1:17351 --data ./lanes
   ```

The node and the miner can share one GPU; the node's replay takes priority over mining time. With several GPUs, give
the node one card and mine on the others.

### Optional share-only handoff

Set `NB_SHARE_HANDOFF=1` on the full node to check for enough eligible shares on each work refresh tick.
While the node prepares the commitment, miners can continue their current share-only job. That job cannot
produce a block. The node checks the tip and the minimum share count before issuing a block job.
The regular 30-second refresh remains in effect, so a slow commitment can still cause a pause.
Leave the variable unset to use periodic refresh alone. No miner changes are required.

## 7. Docker

The repository's `compose.yaml` runs a miner on its own for a pool (no node), or a node with an attached miner.

**Miner alone, for a pool.** It downloads and checks the lane files on first start and keeps them in a volume:

```sh
git clone https://github.com/neuralblockco/neuralblock.git && cd neuralblock
export NB_NETWORK=testnet NB_POOL=<pool host>:<port> NB_POOL_USER=tneu1q....rig1
B=https://huggingface.co/datasets/neuralblockco/testnet-lanes/resolve
export NB_LANES_URL="$B/13d56db8bc8090a3716f58333846a002e0b005f9/testnet-root-a.lane.zst $B/d4e6d88f085aa8ec82e3414ae54a56c99e1e55bc/testnet-warmup.lane.zst $B/9ad8c6d5fa987fffbd2c4e0ad6cae6b8e485ff8e/tokenizer.json"
export NB_LANES_SHA256="b462b8dda6e0bf31b22623d67a90b1cff8b8e85e1a10b05be1908ab53071d0aa 7bf843936fbdbf90a272f8665962f763bcfe13c027615a46798f48e9fd4e48ec 76d0632a5107c94f5e64b8bb40d5091d72b8452cf514189d9a569bc0a10f649a"
docker compose --profile pool-gpu up -d        # NVIDIA GPUs; --profile pool-cpu for the CPU miner
docker compose logs -f
```

Optional: `NB_DEVICES=0,1` (which GPUs) and `NB_MINER_ARGS="--workers 2"` (more options, section 8).

GPU containers need the **NVIDIA Container Toolkit** on the host (Linux, or WSL2 on Windows with Docker Desktop's WSL2
backend). Check it with `docker run --rm --gpus all nvidia/cuda:12.9.1-base-ubuntu22.04 nvidia-smi`.

**Node with an attached miner** (solo mining): see the Docker quick start in [TESTNET.md](TESTNET.md)
(`docker compose --profile gpu up -d node miner-gpu`).

## 8. Several GPUs and tuning

| Option | Default | Use |
| --- | --- | --- |
| `--devices 0,1,3` | all | which GPUs to mine on |
| `--kernel tc` or `dp4a` | per GPU (`tc` from Turing on, `dp4a` on Pascal) | force a kernel path |
| `--workers N` | 1 | workers per GPU, each with its own buffers; 2 can raise use on large cards |
| `--batch N` | 8 | attempts per launch (lowered automatically when memory is short) |
| `--reserve-mib N` | 512 | GPU memory left free, for example for a display or another program |
| `--audit-every N` | 64 | one attempt in N is recomputed by the reference in the background |
| `--once` | off | exit when the node or pool closes the session, instead of reconnecting |

For the CPU miner: `--threads N` (mining threads), `--engine auto|avx512vnni|avx512|avx2|neon|scalar|reference`
and `--engine-threads N`.

### Optional early delivery from a full node

On a node built with the prepared-frame cache and shared miner delivery from PR #27,
set `NB_STAGE_VERIFIED_TIP=1` on the **node** to try sending verified data during
the wait for a required share-list commitment. The option is off by default.
Remove the variable or set it to `0` and restart the node to disable it.

A miner holding the parent model can receive STOP followed by cached model and
bound-sum updates. It must still wait for the normal job before mining. If the
cache is busy or lacks the exact update, delivery follows the normal path.
Check time from STOP to the first completed batch across multiple tip changes.
Watch for slower job dispatch with slow receivers, since the node waits for writes.

## 9. Troubleshooting

| Symptom | What to check |
| --- | --- |
| A GPU fails its self-test | update the NVIDIA driver; check clocks and temperatures (overclocks and memory errors cause wrong results); the miner never mines on a failing GPU |
| `no CUDA device` | `nvidia-smi` must list the card; on WSL2, update the Windows NVIDIA driver |
| Out of GPU memory | lower `--batch`, or raise `--reserve-mib` if another program uses the card |
| The miner keeps reconnecting | the node or pool address and port; the node's log; firewall rules |
| A lane file is refused | download it again and check its SHA-256; it must be the file the release names |
| Low or uneven speed | another program on the GPU, thermal or power limits |

When reporting a problem, include the GPU model, driver version, operating system, release version, and the log lines
around the event.
