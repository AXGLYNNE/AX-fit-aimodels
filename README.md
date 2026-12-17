<p align="center">
  <a href="https://axglynne.com">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="./assets/glynne-logo-dark.svg" />
      <source media="(prefers-color-scheme: light)" srcset="./assets/glynne-logo-light.svg" />
      <img src="./assets/glynne-logo-dark.svg" alt="AXGLYNNE Logo" width="110" />
    </picture>
  </a>
</p>

<h1 align="center">glynne-ax-fit</h1>

<p align="center">
  <strong>Deterministic Local Hardware Analyzer &amp; Open-Weights GGUF Recommender</strong><br />
  Engineered by <a href="https://axglynne.com">AXGLYNNE (GLYNNE S.A.S.)</a> · Sovereign AI Infrastructure<br />
  Official Documentation &amp; Interactive Guide: <a href="https://axglynne.com/AXfit_hardware_evaluator"><strong>https://axglynne.com/AXfit_hardware_evaluator</strong></a>
</p>

<p align="center">
  <a href="https://pypi.org/project/glynne-ax-fit/"><img src="https://img.shields.io/pypi/v/glynne-ax-fit?color=06b6d4&label=PyPI" alt="PyPI Version" /></a>
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-18181b.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-3b82f6.svg" alt="Python 3.9+" />
  <a href="https://axglynne.com/AXfit_hardware_evaluator"><img src="https://img.shields.io/badge/Docs-axglynne.com-111111.svg" alt="Official Docs" /></a>
  <a href="https://huggingface.co/AXGLYNNE-AI"><img src="https://img.shields.io/badge/Hugging%20Face-AXGLYNNE--AI-FFD21E.svg" alt="Hugging Face" /></a>
</p>

---

## Why `glynne-ax-fit`?

Deploying open-weights LLMs locally or in air-gapped enterprise environments often fails due to guesswork: downloading 15–40 GB weight files only to hit **Out-Of-Memory (OOM)** crashes, unexpected KV-cache overflows, or unusable token-per-second throughput.

`glynne-ax-fit` eliminates hardware guesswork before a single byte is downloaded:
- **Deterministic Memory Math:** Calculates `Weights + KV Cache + Runtime Overhead` against your actual free RAM and GPU/Metal VRAM.
- **Exact Quantization Fit (`Q8_0` → `IQ1_M`):** Ranks **30+ open-weights models** (1B to 123B, dense and MoE) with exact `Mem%`, execution mode (`VRAM`, `Hybrid`, `OOM`), and estimated `tok/s`.
- **Standardized Team Workflows:** Export structured `--json` hardware profiles for CI/CD pipelines, developer onboarding, and private-cloud capacity planning.

---

## Architecture & Evaluation Pipeline

| Stage | Capability | Technical Details |
| :--- | :--- | :--- |
| **01 // Local Scan** | Hardware & Bandwidth Audit | Detects CPU cores, SIMD extensions (`NEON`, `AVX2`, `AMX`), free RAM, GPU VRAM (NVIDIA CUDA, AMD ROCm, Apple Metal Unified), and measures sustained memory bandwidth (GB/s). |
| **02 // 30+ Models** | Open-Weights Benchmarking | Evaluates your physical capacity against dense and MoE architectures (`DeepSeek`, `Qwen 2.5`, `Llama 3.2/3.3`, `Phi-4`, `Mistral`) mapped to `.gguf` files in [`/Librarymodel`](https://axglynne.com/Librarymodel). |
| **03 // Bit & % Math** | Zero-OOM Fit Scoring | Computes `Mem%` across target context windows (`4K`, `8K`, `16K+`) and classifies each model as `OPTIMAL`, `TIGHT`, or `NO FIT`. |
| **04 // Ecosystem** | Download, API & QLoRA | Downloads `.gguf` files directly, generates Ollama commands, or bridges to [`Unified API Gateway`](https://axglynne.com/models_provider) and [`QLoRA Studio`](https://axglynne.com/TrainModel). |

---

## Quick Installation

### Option 1: `pipx` (Recommended — Isolated Global CLI)

```bash
pipx install glynne-ax-fit
```

> **Need `pipx`?**
> - **macOS:** `brew install pipx && pipx ensurepath && source ~/.zshrc`
> - **Ubuntu / Debian:** `sudo apt update && sudo apt install -y pipx && pipx ensurepath`
> - **Windows (PowerShell):** `python -m pip install --user pipx && python -m pipx ensurepath`

### Option 2: `pip` (Python 3.9+)

```bash
pip install glynne-ax-fit
```

### Option 3: Ephemeral Run (No Permanent Install)

```bash
pipx run glynne-ax-fit
```

---

## Full Terminal Execution Example

Running `glynne-ax-fit` produces a color-coded Rich diagnostic directly in your terminal:

```text
╭─────────────────────── GLYNNE AX-FIT v0.1.0 · HARDWARE INSPECTOR ───────────────────────╮
│ System: Darwin arm64 | CPU: Apple M3 Pro (12C/12T · NEON)                               │
│ RAM: 36.0 GB total (24.8 GB free) | RAM BW: ~150.0 GB/s                                 │
│ GPU: Apple Silicon Metal Unified · 27.0 GB allocatable                                  │
│ Local runtimes: ollama, llama.cpp                                                       │
╰─────────────────────────────────────────────────────────────────────────────────────────╯

          Open-Weights Evaluation (30 models · 8 Optimal · 19 Tight · 3 OOM)
┏━━━━━━━━━━━━━━━━━━━━━━━━━━┳━━━━━━━━┳━━━━━━━┳━━━━━━┳━━━━━━━┳━━━━━┳━━━━━━━┳━━━━━━━┳━━━━━━━━━┓
┃ Model                    ┃ Quant. ┃  Size ┃ Mem% ┃  Mode ┃ Ctx ┃ tok/s ┃ Score ┃  Status ┃
┡━━━━━━━━━━━━━━━━━━━━━━━━━━╇━━━━━━━━╇━━━━━━━╇━━━━━━╇━━━━━━━╇━━━━━╇━━━━━━━╇━━━━━━━╇━━━━━━━━━┩
│ DeepSeek V2 Lite MoE     │ Q8_0   │ 16.7G │  92% │  VRAM │  8K │  21.5 │    84 │ OPTIMAL │
│ Qwen 2.5 Coder 7B        │ Q8_0   │  8.1G │  49% │  VRAM │  8K │  34.2 │    81 │ OPTIMAL │
│ Llama 3.2 3B             │ Q8_0   │  3.4G │  23% │  VRAM │  8K │  56.1 │    76 │ OPTIMAL │
│ Phi-4 14B Reasoning      │ Q8_0   │ 15.6G │  91% │  VRAM │  8K │  14.5 │    74 │  TIGHT  │
│ Qwen 2.5 Coder 32B       │ Q3_K_M │ 15.9G │  96% │  VRAM │  8K │   9.2 │    69 │  TIGHT  │
│ Llama 3.3 70B            │ IQ1_M  │ 15.6G │  97% │  VRAM │  8K │   5.5 │    59 │  TIGHT  │
│ Qwen 2.5 72B             │ Q3_K_M │ 35.1G │ 202% │  OOM  │  4K │     - │     - │ NO FIT  │
└──────────────────────────┴────────┴───────┴──────┴───────┴─────┴───────┴───────┴─────────┘

╭──────────────────────────────── GLYNNE SMART DIAGNOSTICS ───────────────────────────────╮
│ Your best balanced option today is DeepSeek V2 Lite (16B MoE) in Q8_0 (16.70 GB),       │
│ achieving ~21.5 tok/s with an 8192-token context window.                                │
│                                                                                         │
│ How to proceed:                                                                         │
│ 1. glynne-ax-fit download DeepSeek-V2-Lite-Chat-Q8_0.gguf                               │
│ 2. ollama create glynne-local -f Modelfile && ollama run glynne-local                   │
╰─────────────────────────────────────────────────────────────────────────────────────────╯

╭─────────────────── GLYNNE ECOSYSTEM · FREE API & QLORA FINE-TUNING ─────────────────────╮
│ • Unified API Gateway: https://axglynne.com/models_provider                             │
│ • QLoRA Fine-Tuning Studio: https://axglynne.com/TrainModel                             │
╰─────────────────────────────────────────────────────────────────────────────────────────╯

╭───────────────────────────── GLYNNE OPEN-WEIGHTS LIBRARY ───────────────────────────────╮
│ Explore all repositories, quantized weights (.gguf), and direct downloads:              │
│                                                                                         │
│   https://axglynne.com/Librarymodel    [  ↗ OPEN LIBRARYMODEL  ]                        │
│                                                                                         │
│ Cmd+Click / Click the button or run: glynne-ax-fit open                                 │
╰─────────────────────────────────────────────────────────────────────────────────────────╯
```

---

## CLI Command Reference

| Command | Description |
| :--- | :--- |
| `glynne-ax-fit` | Runs the full local hardware audit and 30+ model compatibility table. |
| `glynne-ax-fit recommend --use-case coding --context 8192` | Filters recommendations by workload (`all`, `coding`, `reasoning`, `chat`) and context window. |
| `glynne-ax-fit doctor` | Prints detailed CPU, SIMD, RAM/VRAM, memory bandwidth, and runtime (`ollama` / `llama.cpp`) diagnostics. |
| `glynne-ax-fit search <query>` | Searches live GGUF repositories (e.g., `llama`, `qwen`, `deepseek`) via the GLYNNE Bridge. |
| `glynne-ax-fit download <file> --out ./models` | Downloads a recommended `.gguf` file directly to your target folder. |
| `glynne-ax-fit open` | Opens `https://axglynne.com/Librarymodel` in your default browser. |
| `glynne-ax-fit --offline --json` | Runs offline against the embedded catalog and outputs structured JSON. |

### JSON Automation Output (`--offline --json`)

```json
{
  "tool": "glynne-ax-fit",
  "version": "0.1.0",
  "hardware": {
    "os": "Darwin arm64",
    "cpu": "Apple M3 Pro (12 cores)",
    "gpu": "Apple Silicon Metal",
    "allocatable_vram_gb": 27.0,
    "bandwidth_gb_s": 150.4
  },
  "top_recommendation": {
    "model": "DeepSeek V2 Lite MoE",
    "quant": "Q8_0",
    "mem_usage_pct": 92.0,
    "est_tok_s": 21.5,
    "status": "OPTIMAL"
  }
}
```

---

## AXGLYNNE Enterprise Ecosystem

- **Official Platform:** https://axglynne.com
- **AX-FIT Hardware Evaluator Guide:** https://axglynne.com/AXfit_hardware_evaluator
- **Open-Weights GGUF Library:** https://axglynne.com/Librarymodel
- **AI Models Directory & Benchmarks:** https://axglynne.com/ia_vailable
- **Unified API Gateway:** https://axglynne.com/models_provider
- **QLoRA Fine-Tuning Studio:** https://axglynne.com/TrainModel
- **PyPI Package:** https://pypi.org/project/glynne-ax-fit/
- **Hugging Face:** https://huggingface.co/AXGLYNNE-AI
- **Crunchbase:** https://www.crunchbase.com/organization/axglynne
- **Clutch:** https://clutch.co/profile/axglynne
- **LinkedIn:** https://www.linkedin.com/company/axglynne/

## License

Released under the **MIT License** by **GLYNNE S.A.S. (AXGLYNNE)**. See [LICENSE](./LICENSE).
