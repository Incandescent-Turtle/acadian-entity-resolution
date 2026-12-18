# Hardware

Target: an NVIDIA **Pascal** GPU with 6-8 GB (GTX 1060/1070, compute capability
**6.1 / sm_61**) for training and inference. All tests are **CPU-only**.

## PyTorch and CUDA for Pascal

- PyTorch's CUDA 12.8 and 12.9 builds dropped Maxwell and Pascal starting with 2.8.
  The CUDA 13 builds don't support them either.
- The **CUDA 12.6 (`cu126`) wheels** still include sm_50, sm_60 and sm_61.
- PyTorch has announced that **2.14 is the last release with `cu126` wheels**. From
  2.15, Pascal needs a source build.

So we pin **`torch==2.14.1` from the `cu126` index**, and `pyproject.toml` allows
`torch>=2.14,<2.15`.

Expected on a Pascal card (the setup was checked on a GTX 1070 and on a GTX 1060):
```
torch 2.14.1+cu126, cuda available: True, device capability (6, 1)
arch list: sm_50 sm_60 sm_61 sm_70 sm_75 sm_80 sm_86 sm_90
```

### Install

```bash
uv sync
uv run python -c "import torch; print(torch.__version__, torch.cuda.is_available(), torch.cuda.get_device_capability(0))"
```

`pyproject.toml` (`[tool.uv.sources]` / `[[tool.uv.index]]`) takes `torch` from the
**cu126** index on Windows and Linux (including WSL2). `uv.lock` records it. Plain PyPI
would give CPU-only torch on Windows and cu128+ (no Pascal) on Linux. The NVIDIA driver
must support CUDA 12.6 (driver ≥ 560). On CPU-only machines the cu126 wheels still work
for tests (CUDA is just unavailable), but are a multi-GB download.

Without uv, install torch from the cu126 index **first**, then the project:
`pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu126`, then
`pip install -e . --group dev` (pip ≥ 25.1).

Sources:
- [PyTorch dev-discuss: Maxwell and Pascal removed from CUDA 12.8/12.9 builds](https://dev-discuss.pytorch.org/t/cuda-toolkit-version-and-architecture-support-update-maxwell-and-pascal-architecture-support-removed-in-cuda-12-8-and-12-9-builds/3128)
- [PyTorch dev-discuss: CUDA 12.6 wheels no longer published from 2.15](https://dev-discuss.pytorch.org/t/notice-cuda-12-6-wheels-will-no-longer-be-published-from-pytorch-2-15-drops-maxwell-pascal-volta/3432)
- [pytorch/pytorch#157517](https://github.com/pytorch/pytorch/issues/157517) (sm_61 on CUDA 12.8 builds)
- the `https://download.pytorch.org/whl/cu126/torch/` index, which lists `2.14.1+cu126` for cp313 / win_amd64

## PyTorch Geometric

- `torch-geometric==2.8.1` is pure Python and needs no compiled extensions.
- `RGCNConv` works without `pyg-lib` or `torch-sparse`: it falls back to a per-relation
  loop, which is fine with 3 relations.
- We don't use PyG's `NeighborLoader`, which needs `pyg-lib` or `torch-sparse` and has
  fragile Windows / Python 3.13 wheels. Mini-batches are per-centre k-hop ego subgraphs
  built from a CSR adjacency (`graph/ego.py`, ADR 0003).

## Memory and time

Measured on a GTX 1070 (8 GB) with `dev_synthetic.yaml`: 42k people, 168k directed edges,
batch 256, 20k anchors per epoch, 3 epochs. A full RQ1 run on the real data
(`rq1_webtrees.yaml`, clone depth 1) took about 14 minutes on a GTX 1060 (6 GB).

| | k=0 | k=1 | k=2 |
| --- | --- | --- | --- |
| time per epoch | ~5 s | ~21 s | ~61 s |
| peak GPU memory | < 100 MB for all |  |  |

- Family neighbourhoods are small, so a 256-centre batch at k=2 is a few thousand nodes.
- The **bottleneck is the CPU**: augmenting and featurising records in Python. The GPU
  is barely used.
- 150k people fit easily. Epoch time depends on `anchors_per_epoch`, not on the graph size.
- If training gets too slow on real data, cache base features and augment at the
  feature level, or use DataLoader workers. That's a performance change, not a modelling one.

## Linux and WSL2

`pyproject.toml` takes torch from the **cu126** index on Linux as well as Windows, and lists
torch's NVIDIA runtime wheels explicitly for Linux (uv locks torch's dependencies from the
Windows wheel's metadata, so without them `import torch` fails). Under WSL2 the Windows
NVIDIA driver is used (`/usr/lib/wsl/lib/nvidia-smi` shows the GPU); no Linux driver is
needed. Check with `uv run python scripts/check_setup.py`.

WSL2 gets about half of the machine's RAM by default; 12 GB or more is advised for the real
graph (see the README, "GPU and local LLM setup"). The CPU, not the GPU, is the training
bottleneck. Measure peak RAM per stage with `/usr/bin/time -v` ("Maximum resident set size")
on the first real runs.

## RQ2 local models (Ollama, 6-8 GB)

A 7–8B instruct model at 4-bit quantisation (e.g. `qwen2.5:7b-instruct`, about 5 GB)
fits in 6-8 GB VRAM with a 4–8k context. Ollama's default context window is small and it
truncates silently, so `rq2.backend.num_ctx` is set (8192 in `rq2_ollama.yaml`) and the
backend raises if a prompt fills the window. Measured over the 190 RQ2 pairs (approximate tokens,
median / max): k=0 427 / 624, k=1 896 / 3,072, k=2 2,532 / 8,797, k=3 6,451 / 37,849. So k=0..1
fit an 8k window, k=2 mostly does (7 pairs exceed about 7,000 tokens) and k=3 does not: k=3 is
hosted-only. An 8B Q4 model with an 8k context needs about 0.5 GB of KV cache on top of the
weights, and on a 6 GB card part of the model may run on the CPU, which is slower. Larger models
go through the `openai_compat` backend (OpenRouter or a cluster). Model choices: [RQ2.md](RQ2.md).
