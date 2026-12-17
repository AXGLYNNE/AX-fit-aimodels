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


def _read_cgroup_ram_limit_gb() -> Optional[float]:
    """Lee el límite de RAM en contenedores Linux (cgroup v2 / v1)."""
    if platform.system() != "Linux":
        return None
    for path in (
        "/sys/fs/cgroup/memory.max",
        "/sys/fs/cgroup/memory/memory.limit_in_bytes",
    ):
        try:
            with open(path, "r", encoding="utf-8") as f:
                raw = f.read().strip()
            if not raw or raw == "max":
                continue
            val = int(raw)
            # Valores cercanos a 2^63 indican "sin límite" en cgroup v1
            if val > 0 and val < (1 << 60):
                return round(val / (1024 ** 3), 2)
        except Exception:
            continue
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
                lower_line = line.lower()
                if (lower_line.startswith("model name") or lower_line.startswith("hardware")) and ":" in line:
                    cpu_name = line.split(":", 1)[1].strip()
                    break
            lower = content.lower()
            for flag in ("avx512f", "avx2", "avx", "fma", "neon", "asimd"):
                if flag in lower:
                    simd.append(flag.upper())
        except Exception:
            pass
    elif system == "Windows":
        try:
            import winreg  # type: ignore

            with winreg.OpenKey(
                winreg.HKEY_LOCAL_MACHINE,
                r"HARDWARE\DESCRIPTION\System\CentralProcessor\0",
            ) as key:
                val, _ = winreg.QueryValueEx(key, "ProcessorNameString")
                if val:
                    cpu_name = str(val).strip()
        except Exception:
            pass
        arch_upper = platform.machine().upper()
        if "ARM" in arch_upper:
            simd.append("NEON")
        else:
            # Detectar AVX2/AVX vía ctypes IsProcessorFeaturePresent en Windows si está disponible
            try:
                import ctypes

                kernel32 = ctypes.windll.kernel32  # type: ignore[attr-defined]
                if kernel32.IsProcessorFeaturePresent(40):  # PF_AVX2_INSTRUCTIONS_AVAILABLE
                    simd.append("AVX2")
                if kernel32.IsProcessorFeaturePresent(39):  # PF_AVX_INSTRUCTIONS_AVAILABLE
                    simd.append("AVX")
            except Exception:
                simd.append("AVX2")

    return cpu_name, simd


def _find_nvidia_smi() -> Optional[str]:
    found = shutil.which("nvidia-smi")
    if found:
        return found
    for candidate in (
        "/usr/lib/wsl/lib/nvidia-smi",
        r"C:\Windows\System32\nvidia-smi.exe",
        r"C:\Program Files\NVIDIA Corporation\NVSMI\nvidia-smi.exe",
    ):
        if os.path.isfile(candidate):
            return candidate
    return None


def _detect_nvidia_gpus() -> List[GpuInfo]:
    smi = _find_nvidia_smi()
    if not smi:
        return []
    out = _run_cmd([
        smi,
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
    # En Apple Silicon, Metal puede usar ~75% de la memoria unificada total salvo que iogpu.wired_limit_mb indique otro tope
    usable_total = round(ram_total_gb * 0.75, 2)
    wired_mb = _run_cmd(["sysctl", "-n", "iogpu.wired_limit_mb"])
    if wired_mb and wired_mb.isdigit() and int(wired_mb) > 0:
        usable_total = round(int(wired_mb) / 1024.0, 2)
    usable_free = round(min(usable_total, ram_available_gb * 0.90), 2)
    return [GpuInfo(
        name=f"{cpu_name} (Unified Metal)",
        vendor="Apple",
        vram_total_gb=usable_total,
        vram_free_gb=usable_free,
        backend="metal",
        unified_memory=True,
    )]


def _detect_jetson_gpus(ram_total_gb: float, ram_available_gb: float) -> List[GpuInfo]:
    if platform.system() != "Linux" or not os.path.isfile("/etc/nv_tegra_release"):
        return []
    usable_total = round(ram_total_gb * 0.75, 2)
    usable_free = round(min(usable_total, ram_available_gb * 0.85), 2)
    return [GpuInfo(
        name="NVIDIA Jetson Tegra (Unified CUDA)",
        vendor="NVIDIA",
        vram_total_gb=usable_total,
        vram_free_gb=usable_free,
        backend="cuda",
        unified_memory=True,
    )]


def _detect_vulkan_or_windows_gpus() -> List[GpuInfo]:
    """Fallback para GPUs AMD/Intel en Windows o sistemas con Vulkan sin CUDA/ROCm."""
    gpus: List[GpuInfo] = []
    if platform.system() == "Windows":
        out = _run_cmd([
            "powershell",
            "-NoProfile",
            "-Command",
            "Get-CimInstance Win32_VideoController | Select-Object Name,AdapterRAM | ConvertTo-Csv -NoTypeInformation",
        ], timeout=4.0)
        if out:
            for line in out.splitlines()[1:]:
                parts = [p.strip().strip('"') for p in line.split(",")]
                if len(parts) < 2:
                    continue
                name = parts[0]
                if not name or "BASIC DISPLAY" in name.upper():
                    continue
                try:
                    ram_bytes = int(parts[1]) if parts[1].isdigit() else 0
                except ValueError:
                    ram_bytes = 0
                # Win32_VideoController AdapterRAM suele truncar a 4 GB (uint32); solo usar si > 512 MB
                vram_gb = round(ram_bytes / (1024 ** 3), 2) if ram_bytes > 512 * 1024 * 1024 else 4.0
                upper = name.upper()
                vendor = "AMD" if ("AMD" in upper or "RADEON" in upper) else ("Intel" if "INTEL" in upper else "GPU")
                gpus.append(GpuInfo(
                    name=name,
                    vendor=vendor,
                    vram_total_gb=vram_gb,
                    vram_free_gb=round(vram_gb * 0.85, 2),
                    backend="vulkan",
                ))
        if gpus:
            return gpus

    if shutil.which("vulkaninfo"):
        out = _run_cmd(["vulkaninfo", "--summary"], timeout=4.0)
        if out:
            for line in out.splitlines():
                if "deviceName" in line and "=" in line:
                    name = line.split("=", 1)[1].strip()
                    if "llvmpipe" in name.lower():
                        continue
                    upper = name.upper()
                    vendor = "AMD" if ("AMD" in upper or "RADEON" in upper) else ("Intel" if "INTEL" in upper else "GPU")
                    gpus.append(GpuInfo(
                        name=name,
                        vendor=vendor,
                        vram_total_gb=4.0,
                        vram_free_gb=3.5,
                        backend="vulkan",
                    ))
                    break
    return gpus


def _measure_ram_bandwidth_gbs(ram_available_gb: float = 8.0) -> float:
    """
    Micro-benchmark rápido de lectura/copia en memoria para estimar
    ancho de banda efectivo de RAM del sistema en GB/s.
    Ajusta el buffer en equipos con poca RAM para evitar presión de memoria.
    """
    try:
        mb = 16 if ram_available_gb < 4.5 else 64
        size_bytes = mb * 1024 * 1024
        buf = bytearray(size_bytes)
        t0 = time.perf_counter()
        _ = bytes(buf)
        elapsed = max(time.perf_counter() - t0, 1e-4)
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
    if primary.backend == "vulkan":
        return max(ram_bw, 180.0) if primary.vram_total_gb >= 6 else max(ram_bw, 90.0)
    return ram_bw


def _detect_runtimes() -> List[str]:
    candidates = {
        "ollama": "ollama",
        "llama.cpp (llama-cli)": "llama-cli",
        "llama.cpp (llama-server)": "llama-server",
        "mlx_lm": "mlx_lm.generate",
        "vllm": "vllm",
        "koboldcpp": "koboldcpp",
        "docker": "docker",
    }
    found: List[str] = []
    for label, binary in candidates.items():
        if shutil.which(binary):
            found.append(label)
    if os.path.isdir(os.path.expanduser("~/.cache/lm-studio")) or shutil.which("lms"):
        found.append("lm-studio")
    return found


def scan_hardware() -> HardwareProfile:
    """Ejecuta el escaneo completo del equipo local."""
    vm = psutil.virtual_memory()
    ram_total_gb = round(vm.total / (1024 ** 3), 2)
    ram_available_gb = round(vm.available / (1024 ** 3), 2)

    cgroup_limit = _read_cgroup_ram_limit_gb()
    if cgroup_limit is not None and cgroup_limit < ram_total_gb:
        ram_total_gb = cgroup_limit
        ram_available_gb = min(ram_available_gb, cgroup_limit)

    cpu_name, simd_flags = _detect_cpu_info()
    phys_cores = psutil.cpu_count(logical=False) or 1
    log_cores = psutil.cpu_count(logical=True) or phys_cores

    gpus = _detect_nvidia_gpus()
    if not gpus:
        gpus = _detect_amd_gpus()
    if not gpus:
        gpus = _detect_jetson_gpus(ram_total_gb, ram_available_gb)
    if not gpus:
        gpus = _detect_apple_silicon(ram_total_gb, ram_available_gb, cpu_name)
    if not gpus:
        gpus = _detect_vulkan_or_windows_gpus()

    total_vram = round(sum(g.vram_total_gb for g in gpus), 2)
    free_vram = round(sum(g.vram_free_gb for g in gpus), 2)
    primary_backend = gpus[0].backend if gpus else "cpu"

    ram_bw = _measure_ram_bandwidth_gbs(ram_available_gb)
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
