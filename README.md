<p align="center">
  <a href="https://axglynne.com">
    <img src="https://axglynne.com/logos/GLYNNE.png" alt="AXGLYNNE Logo" width="120" />
  </a>
</p>

<h1 align="center">glynne-ax-fit</h1>

<p align="center">
  <strong>Local Hardware Analyzer &amp; Open-Weights LLM Quantization Recommender</strong><br />
  Engineered by <a href="https://axglynne.com">AXGLYNNE (GLYNNE S.A.S.)</a>
</p>

<p align="center">
  <a href="./LICENSE"><img src="https://img.shields.io/badge/License-MIT-black.svg" alt="License: MIT" /></a>
  <img src="https://img.shields.io/badge/Python-3.9%2B-blue.svg" alt="Python 3.9+" />
  <a href="https://axglynne.com"><img src="https://img.shields.io/badge/Website-axglynne.com-111111.svg" alt="Website" /></a>
  <a href="https://huggingface.co/AXGLYNNE-AI"><img src="https://img.shields.io/badge/Hugging%20Face-AXGLYNNE--AI-FFD21E.svg" alt="Hugging Face" /></a>
</p>

---

## Overview

`glynne-ax-fit` is an open-source CLI utility that audits your local **GPU VRAM, system RAM, CPU architecture, and memory bandwidth** to calculate exact `.gguf` quantization compatibility and prevent Out-Of-Memory (OOM) failures before downloading model weights.

Designed for AI engineers, DevOps teams, and air-gapped enterprise deployments running local inference via `llama.cpp`, Ollama, or LM Studio.

---

## Installation

### Prerequisites
- **Python 3.9+**
- **`pipx`** (recommended for isolated global CLI installation) or `pip`

### 1. Install `pipx` (if not installed)

**macOS (Homebrew):**
```bash
brew install pipx
pipx ensurepath
```

**Linux (Ubuntu / Debian):**
```bash
sudo apt update && sudo apt install -y pipx
pipx ensurepath
```

**Windows (PowerShell):**
```powershell
python -m pip install --user pipx
python -m pipx ensurepath
```

### 2. Install `glynne-ax-fit` from PyPI

```bash
pipx install glynne-ax-fit
```

Or using standard `pip`:
```bash
pip install glynne-ax-fit
```

Or install directly from GitHub source:
```bash
pipx install git+https://github.com/AXGLYNNE/AX-fit-aimodels.git
```

### 3. Verify Installation

```bash
glynne-ax-fit doctor
```

---

## CLI Usage & Reference

### Quick Scan (Default)
Audits local hardware and prints a ranked compatibility table of open-weights models:
```bash
glynne-ax-fit
```

### Recommend by Use Case & Context Window
Filter recommendations by workload (`all`, `coding`, `reasoning`, `chat`) and target context length:
```bash
glynne-ax-fit recommend --use-case coding --context 8192
```

### Hardware & Runtime Diagnostics
Inspect detected CPU, RAM, GPU/VRAM, Apple Silicon unified memory, and local runtimes:
```bash
glynne-ax-fit doctor
```

### Search & Download Open-Weights `.gguf` Models
Search GGUF repositories and download recommended quantizations directly:
```bash
glynne-ax-fit search llama
glynne-ax-fit download Qwen2.5-Coder-7B-Instruct-Q4_K_M.gguf --out ./models
```

### Offline & JSON Automation Mode
Run without network access using the embedded catalog, or emit structured JSON for CI/CD scripts:
```bash
glynne-ax-fit --offline --json
```

### Open Web Library
```bash
glynne-ax-fit open
```

---

## Sample Terminal Output

```text
AX-FIT // LOCAL HARDWARE PROFILE
  CPU        : Apple M3 Pro (12 cores)
  RAM        : 36.0 GB Unified Memory (24.8 GB available)
  GPU / VRAM : Apple Silicon MPS · 27.0 GB allocatable
  Bandwidth  : ~150 GB/s

RECOMMENDED OPEN-WEIGHTS MODELS (8K CONTEXT)
  Model                              Quant     Est. VRAM   Fit      Est. Speed
  ------------------------------------------------------------------------------
  Qwen2.5-Coder-14B-Instruct         Q4_K_M     9.8 GB     OPTIMAL  ~15 tok/s
  Llama-3.1-8B-Instruct              Q6_K       7.4 GB     OPTIMAL  ~21 tok/s
  DeepSeek-R1-Distill-Qwen-32B       Q4_K_M    20.4 GB     TIGHT    ~7 tok/s
```

---

## AXGLYNNE Ecosystem

- **Official Platform:** https://axglynne.com
- **Open-Weights GGUF Library:** https://axglynne.com/Librarymodel
- **AI Models Directory:** https://axglynne.com/ia_vailable
- **Hardware Evaluator Guide:** https://axglynne.com/AXfit_hardware_evaluator
- **Unified API Gateway:** https://axglynne.com/models_provider
- **Hugging Face:** https://huggingface.co/AXGLYNNE-AI
- **LinkedIn:** https://www.linkedin.com/company/axglynne/

## License

Released under the **MIT License**. See [LICENSE](./LICENSE) for details.
