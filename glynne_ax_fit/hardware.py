"""
Detector local de hardware para glynne-ax-fit.
Inspecciona OS, CPU, instrucciones SIMD, RAM real disponible, GPU/VRAM
(NVIDIA, AMD, Apple Silicon unificado), ancho de banda y runtimes locales.
"""

import os
import platform
import shutil
import subprocess
import time
from dataclasses import dataclass, asdict
from typing import List, Optional, Dict, Any

import psutil


# Ancho de banda de referencia aproximado (GB/s) para GPUs / chips conocidos
KNOWN_BANDWIDTH_GBS: Dict[str, float] = {
    "RTX 5090": 1792.0,
    "RTX 4090": 1008.0,
    "RTX 4080": 716.0,
    "RTX 4070 TI": 672.0,
    "RTX 4070": 504.0,
    "RTX 4060 TI": 288.0,
    "RTX 4060": 272.0,
    "RTX 3090": 936.0,
    "RTX 3080": 760.0,
    "RTX 3070": 448.0,
    "RTX 3060 TI": 448.0,
    "RTX 3060": 360.0,
    "A100": 1555.0,
    "H100": 3350.0,
    "L40S": 864.0,
    "RX 7900 XTX": 960.0,
    "RX 7900 XT": 800.0,
    "M4 MAX": 546.0,
    "M4 PRO": 273.0,
    "M4": 120.0,
    "M3 MAX": 400.0,
    "M3 PRO": 150.0,
    "M3": 100.0,
    "M2 ULTRA": 800.0,
    "M2 MAX": 400.0,
    "M2 PRO": 200.0,
    "M2": 100.0,
    "M1 ULTRA": 800.0,
    "M1 MAX": 400.0,
    "M1 PRO": 200.0,
    "M1": 68.0,
}


@dataclass
class GpuInfo:
    name: str
    vendor: str
    vram_total_gb: float
    vram_free_gb: float
    backend: str  # cuda | rocm | metal | vulkan
    unified_memory: bool = False


@dataclass
class HardwareProfile:
    os_name: str
    os_version: str
    arch: str
    cpu_name: str
    cpu_cores_physical: int
    cpu_cores_logical: int
    simd_flags: List[str]
    ram_total_gb: float
    ram_available_gb: float
    gpus: List[GpuInfo]
    total_vram_gb: float
    free_vram_gb: float
    primary_backend: str  # cuda | metal | rocm | cpu
    ram_bandwidth_gbs: float
    vram_bandwidth_gbs: float
    runtimes_installed: List[str]

    def to_dict(self) -> Dict[str, Any]:
        data = asdict(self)
        return data


def _run_cmd(cmd: List[str], timeout: float = 3.0) -> Optional[str]:
    try:
        out = subprocess.check_output(cmd, stderr=subprocess.DEVNULL, timeout=timeout)
        return out.decode("utf-8", errors="ignore").strip()
    except Exception:
        return None


def _detect_cpu_info() -> tuple[str, List[str]]:
    system = platform.system()
    cpu_name = platform.processor() or platform.machine()
    simd: List[str] = []

    if system == "Darwin":
        brand = _run_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu_name = brand
        if platform.machine() == "arm64":
            simd.append("NEON")
        else:
            features = _run_cmd(["sysctl", "-n", "machdep.cpu.features"]) or ""
            leaf7 = _run_cmd(["sysctl", "-n", "machdep.cpu.leaf7_features"]) or ""
            combined = f"{features} {leaf7}".upper()
            for flag in ("AVX512F", "AVX2", "AVX", "FMA"):
                if flag in combined:
                    simd.append(flag)
    elif system == "Linux":
        try:
            with open("/proc/cpuinfo", "r", encoding="utf-8", errors="ignore") as f:
                content = f.read()
            for line in content.splitlines():
                if line.lower().startswith("model name") and ":" in line:
                    cpu_name = line.split(":", 1)[1].strip()
                    break
            lower = content.lower()
            for flag in ("avx512f", "avx2", "avx", "fma", "neon", "asimd"):
                if flag in lower:
                    simd.append(flag.upper())
        except Exception:
            pass
    elif system == "Windows":
        if "ARM" in platform.machine().upper():
            simd.append("NEON")
        else:
            simd.append("AVX2")

    return cpu_name, simd


def _detect_nvidia_gpus() -> List[GpuInfo]:
    if not shutil.which("nvidia-smi"):
        return []
    out = _run_cmd([
        "nvidia-smi",
        "--query-gpu=name,memory.total,memory.free",
        "--format=csv,noheader,nounits",
    ])
    if not out:
        return []
    gpus: List[GpuInfo] = []
    for line in out.splitlines():
        parts = [p.strip() for p in line.split(",")]
        if len(parts) < 3:
            continue
        try:
            name = parts[0]
            total_gb = round(float(parts[1]) / 1024.0, 2)
            free_gb = round(float(parts[2]) / 1024.0, 2)
            gpus.append(GpuInfo(
                name=name,
                vendor="NVIDIA",
                vram_total_gb=total_gb,
                vram_free_gb=free_gb,
                backend="cuda",
            ))
        except ValueError:
            continue
    return gpus


def _detect_amd_gpus() -> List[GpuInfo]:
    if not shutil.which("rocm-smi"):
        return []
    out = _run_cmd(["rocm-smi", "--showmeminfo", "vram", "--csv"])
    if not out:
        return []
    gpus: List[GpuInfo] = []
    for line in out.splitlines()[1:]:
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 3:
            try:
                total_gb = round(float(parts[1]) / (1024 ** 3), 2)
                used_gb = round(float(parts[2]) / (1024 ** 3), 2)
                gpus.append(GpuInfo(
                    name="AMD Radeon / Instinct",
                    vendor="AMD",
                    vram_total_gb=total_gb,
                    vram_free_gb=max(0.0, round(total_gb - used_gb, 2)),
                    backend="rocm",
                ))
            except ValueError:
                continue
    return gpus


def _detect_apple_silicon(ram_total_gb: float, ram_available_gb: float, cpu_name: str) -> List[GpuInfo]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        return []
    # En Apple Silicon, Metal puede usar ~75% de la memoria unificada total sin swap agresivo
    usable_total = round(ram_total_gb * 0.75, 2)
    usable_free = round(min(usable_total, ram_available_gb * 0.90), 2)
    return [GpuInfo(
        name=f"{cpu_name} (Unified Metal)",
        vendor="Apple",
        vram_total_gb=usable_total,
        vram_free_gb=usable_free,
        backend="metal",
        unified_memory=True,
    )]


def _measure_ram_bandwidth_gbs() -> float:
    """
    Micro-benchmark rápido (~80 ms) de lectura/copia en memoria para estimar
    ancho de banda efectivo de RAM del sistema en GB/s.
    """
    try:
        size_bytes = 64 * 1024 * 1024  # 64 MB
        buf = bytearray(size_bytes)
        t0 = time.perf_counter()
        _ = bytes(buf)
        elapsed = max(time.perf_counter() - t0, 1e-4)
        # Se lee y escribe 64 MB -> 128 MB transferidos aprox.
        gbs = (size_bytes * 2 / (1024 ** 3)) / elapsed
        return round(max(12.0, min(gbs, 400.0)), 1)
    except Exception:
        return 40.0


def _lookup_gpu_bandwidth(gpus: List[GpuInfo], ram_bw: float) -> float:
    if not gpus:
        return ram_bw
    primary = gpus[0]
    upper_name = primary.name.upper()
    for key, bw in KNOWN_BANDWIDTH_GBS.items():
        if key in upper_name:
            return bw
    if primary.unified_memory:
        return max(ram_bw, 100.0)
    if primary.backend == "cuda":
        return 360.0 if primary.vram_total_gb >= 12 else 256.0
    if primary.backend == "rocm":
        return 320.0
    return ram_bw


def _detect_runtimes() -> List[str]:
    candidates = {
        "ollama": "ollama",
        "llama.cpp (llama-cli)": "llama-cli",
        "llama.cpp (llama-server)": "llama-server",
        "mlx_lm": "mlx_lm.generate",
        "docker": "docker",
    }
    found: List[str] = []
    for label, binary in candidates.items():
        if shutil.which(binary):
            found.append(label)
    return found


def scan_hardware() -> HardwareProfile:
    """Ejecuta el escaneo completo del equipo local."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024 ** 3), 2)
    ram_available_gb = round(vm.available / (1024 ** 3), 2)

    cpu_name, simd_flags = _detect_cpu_info()
    phys_cores = psutil.cpu_count(logical=False) or 1
    log_cores = psutil.cpu_count(logical=True) or phys_cores

    gpus = _detect_nvidia_gpus()
    if not gpus:
        gpus = _detect_amd_gpus()
    if not gpus:
        gpus = _detect_apple_silicon(ram_total_gb, ram_available_gb, cpu_name)

    total_vram = round(sum(g.vram_total_gb for g in gpus), 2)
    free_vram = round(sum(g.vram_free_gb for g in gpus), 2)
    primary_backend = gpus[0].backend if gpus else "cpu"

    ram_bw = _measure_ram_bandwidth_gbs()
    vram_bw = _lookup_gpu_bandwidth(gpus, ram_bw)
    runtimes = _detect_runtimes()

    return HardwareProfile(
        os_name=platform.system(),
        os_version=platform.release(),
        arch=platform.machine(),
        cpu_name=cpu_name,
        cpu_cores_physical=phys_cores,
        cpu_cores_logical=log_cores,
        simd_flags=simd_flags,
        ram_total_gb=ram_total_gb,
        ram_available_gb=ram_available_gb,
        gpus=gpus,
        total_vram_gb=total_vram,
        free_vram_gb=free_vram,
        primary_backend=primary_backend,
        ram_bandwidth_gbs=ram_bw,
        vram_bandwidth_gbs=vram_bw,
        runtimes_installed=runtimes,
    )
