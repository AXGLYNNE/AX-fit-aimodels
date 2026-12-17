import json
import os
import tempfile
import unittest
from unittest.mock import patch

from glynne_ax_fit.cli import main as cli_main
from glynne_ax_fit.engine import (
    _compute_hybrid_ngl,
    _estimate_kv_cache_gb,
    apply_hardware_simulation,
    evaluate_catalog,
    generate_modelfile,
)
from glynne_ax_fit.hardware import GpuInfo, HardwareProfile, _read_cgroup_ram_limit_gb


def _sample_hw(
    vram_total: float = 8.0,
    vram_free: float = 8.0,
    ram_total: float = 16.0,
    ram_avail: float = 12.0,
    backend: str = "cuda",
    runtimes=None,
) -> HardwareProfile:
    gpus = (
        [
            GpuInfo(
                name="Test GPU",
                vendor="NVIDIA",
                vram_total_gb=vram_total,
                vram_free_gb=vram_free,
                backend=backend,
                unified_memory=(backend == "metal"),
            )
        ]
        if vram_total > 0
        else []
    )
    return HardwareProfile(
        os_name="Linux",
        os_version="6.8",
        arch="x86_64",
        cpu_name="Test CPU",
        cpu_cores_physical=8,
        cpu_cores_logical=16,
        simd_flags=["AVX2"],
        ram_total_gb=ram_total,
        ram_available_gb=ram_avail,
        gpus=gpus,
        total_vram_gb=vram_total,
        free_vram_gb=vram_free,
        primary_backend=backend if gpus else "cpu",
        ram_bandwidth_gbs=50.0,
        vram_bandwidth_gbs=360.0 if gpus else 50.0,
        runtimes_installed=runtimes or ["llama.cpp (llama-cli)"],
    )


class TestEngineAndHardware(unittest.TestCase):
    def test_zero_free_vram_does_not_fallback_to_total(self):
        hw = _sample_hw(vram_total=12.0, vram_free=0.0, ram_total=32.0, ram_avail=24.0, backend="cuda")
        evals = evaluate_catalog(hw)
        # Con 0.0 GB de VRAM libre, ningún modelo debe marcarse como ejecutado 100% en VRAM
        self.assertFalse(any(e.run_mode == "VRAM" for e in evals))

    def test_hybrid_ngl_scales_with_vram(self):
        ngl_small = _compute_hybrid_ngl(vram_pool=4.0, file_gb=10.0, kv_gb=0.5, overhead_gb=0.7, params_b=14.0)
        ngl_large = _compute_hybrid_ngl(vram_pool=8.0, file_gb=10.0, kv_gb=0.5, overhead_gb=0.7, params_b=14.0)
        self.assertGreater(ngl_small, 0)
        self.assertGreater(ngl_large, ngl_small)

    def test_kv_quant_reduces_memory(self):
        kv_f16 = _estimate_kv_cache_gb(14.0, 8192, kv_quant="f16")
        kv_q8 = _estimate_kv_cache_gb(14.0, 8192, kv_quant="q8_0")
        kv_q4 = _estimate_kv_cache_gb(14.0, 8192, kv_quant="q4_0")
        self.assertLess(kv_q8, kv_f16)
        self.assertLess(kv_q4, kv_q8)

    def test_simulation_and_modelfile(self):
        base = _sample_hw(vram_total=0.0, vram_free=0.0, backend="cpu")
        sim = apply_hardware_simulation(base, sim_vram_gb=24.0, sim_ram_gb=64.0)
        self.assertEqual(sim.total_vram_gb, 24.0)
        self.assertEqual(sim.ram_total_gb, 64.0)
        evals = evaluate_catalog(sim)
        mf = generate_modelfile(evals[0])
        self.assertIn("FROM ./", mf)
        self.assertIn("PARAMETER num_ctx", mf)

    def test_cgroup_ram_limit_parsing(self):
        real_open = open
        with tempfile.NamedTemporaryFile("w", delete=False) as tmp:
            tmp.write(str(4 * 1024 ** 3))
            tmp_path = tmp.name
        try:
            with patch("glynne_ax_fit.hardware.platform.system", return_value="Linux"), patch(
                "builtins.open",
                side_effect=lambda p, *a, **kw: real_open(tmp_path, *a, **kw) if "cgroup" in p else real_open(p, *a, **kw),
            ):
                limit = _read_cgroup_ram_limit_gb()
                self.assertEqual(limit, 4.0)
        finally:
            os.remove(tmp_path)

    def test_cli_offline_json_and_export(self):
        import io
        from contextlib import redirect_stdout

        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = cli_main(["--offline", "--json", "--vram", "16", "recommend", "--limit", "3"])
        self.assertEqual(rc, 0)
        data = json.loads(buf.getvalue())
        self.assertIn("hardware", data)
        self.assertIn("recommendations", data)
        self.assertEqual(len(data["recommendations"]), 3)

        buf2 = io.StringIO()
        with redirect_stdout(buf2):
            rc2 = cli_main(["--offline", "export", "Llama 3.2 3B", "--format", "modelfile"])
        self.assertEqual(rc2, 0)
        self.assertIn("FROM ./Llama-3.2-3B-Instruct-", buf2.getvalue())


if __name__ == "__main__":
    unittest.main()
