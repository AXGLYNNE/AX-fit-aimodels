"""
Motor de análisis y recomendación estilo llmfit para glynne-ax-fit.
Evalúa cada modelo y cuantización .gguf contra el HardwareProfile real del usuario,
calcula Fit, Quality, Speed (tok/s), Context y genera un diagnóstico estilo asistente IA.
"""

from dataclasses import dataclass, asdict
from typing import List, Dict, Any, Optional

from .catalog_data import EMBEDDED_CATALOG, QUANT_HIERARCHY, QUANT_BPW_MAP
from .hardware import HardwareProfile


@dataclass
class ModelEvaluation:
    model_id: str
    name: str
    author: str
    category: str
    params_b: float
    use_case: str
    best_quant: str
    filename: str
    file_size_gb: float
    required_mem_gb: float
    mem_usage_pct: float
    context_tokens: int
    run_mode: str          # "VRAM" | "Híbrido (VRAM+RAM)" | "CPU (RAM)" | "OOM"
    fit_status: str        # "ÓPTIMO" | "AJUSTADO" | "LENTO" | "NO CABE"
    est_tok_s: float
    score_fit: float
    score_quality: float
    score_speed: float
    score_context: float
    total_score: float
    download_url: str
    run_command: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _estimate_kv_cache_gb(
    params_b: float,
    context_tokens: int,
    kv_quant: str = "f16",
    is_moe: bool = False,
) -> float:
    """
    Aproximación del KV cache según tamaño del modelo, arquitectura (GQA/MoE),
    ventana de contexto y cuantización del KV cache (f16, q8_0, q4_0).
    """
    if params_b >= 60:
        gb_per_1k = 0.12
    elif params_b >= 28:
        gb_per_1k = 0.08
    elif params_b >= 12:
        gb_per_1k = 0.05
    else:
        gb_per_1k = 0.025

    # Modelos MoE / GQA modernos suelen reducir el KV cache efectivo
    if is_moe:
        gb_per_1k *= 0.7

    quant_scale = {"f16": 1.0, "q8_0": 0.55, "q4_0": 0.30}.get(kv_quant.lower(), 1.0)
    return round((context_tokens / 1000.0) * gb_per_1k * quant_scale, 2)


def _estimate_total_layers(params_b: float) -> int:
    if params_b >= 65:
        return 80
    if params_b >= 28:
        return 64
    if params_b >= 12:
        return 40
    if params_b >= 6:
        return 32
    return 24


def _compute_hybrid_ngl(
    vram_pool: float,
    file_gb: float,
    kv_gb: float,
    overhead_gb: float,
    params_b: float,
) -> int:
    total_layers = _estimate_total_layers(params_b)
    if vram_pool <= overhead_gb + kv_gb or file_gb <= 0:
        return 0
    usable_for_weights = max(0.0, vram_pool - overhead_gb - kv_gb)
    ratio = min(1.0, usable_for_weights / file_gb)
    return max(1, int(total_layers * ratio))


def _build_filename(model: Dict[str, Any], quant: str) -> str:
    tpl = model.get("file_template", "{quant}.gguf")
    return tpl.format(quant=quant, quant_lower=quant.lower())


def _build_run_command(
    filename: str,
    hw: HardwareProfile,
    context_tokens: int,
    run_mode: str,
    ngl: int = 99,
    kv_quant: str = "f16",
    model_id: str = "",
) -> str:
    kv_flags = ""
    if kv_quant.lower() in ("q8_0", "q4_0"):
        kv_flags = f" -ctk {kv_quant.lower()} -ctv {kv_quant.lower()}"

    if any("llama-cli" in r for r in hw.runtimes_installed):
        return f"llama-cli -m {filename} -ngl {ngl} -c {context_tokens}{kv_flags} -cnv"
    if any("llama-server" in r for r in hw.runtimes_installed):
        return f"llama-server -m {filename} -ngl {ngl} -c {context_tokens}{kv_flags}"
    if "ollama" in hw.runtimes_installed and model_id:
        return f"ollama run hf.co/{model_id}"
    return f"llama-cli -m {filename} -ngl {ngl} -c {context_tokens}{kv_flags} -cnv"


def evaluate_catalog(
    hw: HardwareProfile,
    catalog: Optional[List[Dict[str, Any]]] = None,
    backend_url: str = "https://ax-zyxe.onrender.com",
    use_case_filter: Optional[str] = None,
    target_context: int = 8192,
    kv_quant: str = "f16",
) -> List[ModelEvaluation]:
    """
    Evalúa todo el catálogo de modelos contra el hardware detectado.
    """
    models = catalog or EMBEDDED_CATALOG
    evaluations: List[ModelEvaluation] = []

    has_gpu = hw.total_vram_gb > 0.5
    if hw.primary_backend == "metal":
        vram_pool = hw.total_vram_gb
    elif hw.gpus:
        vram_pool = hw.free_vram_gb
    else:
        vram_pool = 0.0
    ram_pool = hw.ram_available_gb if hw.ram_available_gb > 1.0 else hw.ram_total_gb
    combined_pool = vram_pool + (0.0 if hw.primary_backend == "metal" else ram_pool * 0.85)

    for m in models:
        if use_case_filter and use_case_filter.lower() != "all":
            if m.get("category", "").lower() != use_case_filter.lower():
                continue

        known_quants: Dict[str, float] = m.get("known_quants", {})
        params_b = float(m.get("params_b", 7.0))
        active_b = float(m.get("active_params_b", params_b))
        is_moe = bool(m.get("is_moe", False))
        max_ctx = int(m.get("max_context", 8192))

        chosen = None
        # Recorrer jerarquía de cuantización de mayor a menor calidad
        for q_info in QUANT_HIERARCHY:
            q_name = q_info["name"]
            if q_name not in known_quants:
                continue
            size_gb = known_quants[q_name]

            for ctx in (min(target_context, max_ctx), min(4096, max_ctx), 2048):
                kv_gb = _estimate_kv_cache_gb(params_b, ctx, kv_quant=kv_quant, is_moe=is_moe)
                overhead_gb = 0.8 if params_b >= 14 else 0.5
                req_mem = round(size_gb + kv_gb + overhead_gb, 2)

                if has_gpu and req_mem <= vram_pool:
                    chosen = (q_name, size_gb, req_mem, ctx, "VRAM", kv_gb, overhead_gb)
                    break
            if chosen:
                break

        # Si nada cupo en VRAM pura, buscar el mejor que quepa en Híbrido o CPU
        if not chosen:
            for q_info in QUANT_HIERARCHY:
                q_name = q_info["name"]
                if q_name not in known_quants:
                    continue
                size_gb = known_quants[q_name]
                ctx = min(4096, max_ctx)
                kv_gb = _estimate_kv_cache_gb(params_b, ctx, kv_quant=kv_quant, is_moe=is_moe)
                overhead_gb = 0.7
                req_mem = round(size_gb + kv_gb + overhead_gb, 2)

                if has_gpu and not (hw.primary_backend == "metal") and req_mem <= combined_pool:
                    chosen = (q_name, size_gb, req_mem, ctx, "Híbrido (VRAM+RAM)", kv_gb, overhead_gb)
                    break
                elif req_mem <= ram_pool * 0.88:
                    mode = "CPU (RAM)" if not has_gpu else "Híbrido (VRAM+RAM)"
                    chosen = (q_name, size_gb, req_mem, ctx, mode, kv_gb, overhead_gb)
                    break

        # Si ni la cuantización más pequeña cabe, reportar como OOM con la más liviana
        if not chosen:
            smallest_q = min(known_quants.items(), key=lambda x: x[1])
            q_name, size_gb = smallest_q
            ctx = min(4096, max_ctx)
            kv_gb = _estimate_kv_cache_gb(params_b, ctx, kv_quant=kv_quant, is_moe=is_moe)
            overhead_gb = 0.7
            req_mem = round(size_gb + kv_gb + overhead_gb, 2)
            chosen = (q_name, size_gb, req_mem, ctx, "OOM", kv_gb, overhead_gb)

        best_q, file_gb, req_mem, ctx_used, run_mode, kv_gb_used, overhead_used = chosen
        filename = _build_filename(m, best_q)

        # Velocidad estimada (tok/s) basada en ancho de banda (llmfit physics model)
        active_ratio = active_b / params_b if params_b > 0 else 1.0
        effective_stream_gb = max(0.5, file_gb * active_ratio)

        if run_mode == "VRAM":
            bw = hw.vram_bandwidth_gbs
            efficiency = 0.55
            est_tok_s = round((bw / effective_stream_gb) * efficiency, 1)
        elif "Híbrido" in run_mode:
            # Cuello de botella por offload a RAM/PCIe
            bw = min(hw.ram_bandwidth_gbs, hw.vram_bandwidth_gbs * 0.35)
            est_tok_s = round((bw / effective_stream_gb) * 0.40, 1)
        elif run_mode == "CPU (RAM)":
            est_tok_s = round((hw.ram_bandwidth_gbs / effective_stream_gb) * 0.35, 1)
        else:
            est_tok_s = 0.0

        # Scoring 0-100 en 4 dimensiones
        if run_mode == "OOM":
            score_fit = 0.0
            fit_status = "NO CABE"
        elif run_mode == "VRAM":
            util = req_mem / max(vram_pool, 0.1)
            score_fit = 98.0 if 0.35 <= util <= 0.85 else 85.0
            fit_status = "ÓPTIMO" if est_tok_s >= 10.0 else "AJUSTADO"
        elif "Híbrido" in run_mode:
            score_fit = 60.0
            fit_status = "AJUSTADO" if est_tok_s >= 5.0 else "LENTO"
        else:
            score_fit = 45.0
            fit_status = "LENTO" if est_tok_s < 6.0 else "AJUSTADO"

        q_penalty = QUANT_BPW_MAP.get(best_q, {}).get("quality_penalty", 10.0)
        score_quality = max(10.0, round(float(m.get("base_quality", 80.0)) - q_penalty, 1))
        score_speed = min(100.0, round((est_tok_s / 25.0) * 100.0, 1))
        score_context = min(100.0, round((ctx_used / 8192.0) * 100.0, 1))

        if run_mode == "OOM":
            total_score = 0.0
        else:
            total_score = round(
                score_quality * 0.42 + score_fit * 0.28 + score_speed * 0.20 + score_context * 0.10,
                1,
            )

        from urllib.parse import quote
        dl_url = (
            f"{backend_url.rstrip('/')}/api/library/download_proxy"
            f"?model_id={quote(m['id'], safe='/')}&filename={quote(filename)}"
        )

        if run_mode == "VRAM":
            ngl = 99
        elif "Híbrido" in run_mode:
            ngl = _compute_hybrid_ngl(vram_pool, file_gb, kv_gb_used, overhead_used, params_b)
        else:
            ngl = 0
        run_cmd = _build_run_command(
            filename=filename,
            hw=hw,
            context_tokens=ctx_used,
            run_mode=run_mode,
            ngl=ngl,
            kv_quant=kv_quant,
            model_id=m["id"],
        )

        if run_mode == "VRAM" and vram_pool > 0:
            mem_pct = round((req_mem / vram_pool) * 100.0, 1)
        elif "Híbrido" in run_mode and combined_pool > 0:
            mem_pct = round((req_mem / combined_pool) * 100.0, 1)
        elif run_mode == "CPU (RAM)" and ram_pool > 0:
            mem_pct = round((req_mem / ram_pool) * 100.0, 1)
        else:
            ref_pool = vram_pool if has_gpu else ram_pool
            mem_pct = round((req_mem / max(ref_pool, 0.1)) * 100.0, 1)

        evaluations.append(ModelEvaluation(
            model_id=m["id"],
            name=m["name"],
            author=m["author"],
            category=m["category"],
            params_b=params_b,
            use_case=m["use_case"],
            best_quant=best_q,
            filename=filename,
            file_size_gb=file_gb,
            required_mem_gb=req_mem,
            mem_usage_pct=mem_pct,
            context_tokens=ctx_used,
            run_mode=run_mode,
            fit_status=fit_status,
            est_tok_s=est_tok_s,
            score_fit=score_fit,
            score_quality=score_quality,
            score_speed=score_speed,
            score_context=score_context,
            total_score=total_score,
            download_url=dl_url,
            run_command=run_cmd,
        ))

    evaluations.sort(key=lambda e: (e.run_mode != "OOM", e.total_score), reverse=True)
    return evaluations


def build_ai_diagnostic_narrative(hw: HardwareProfile, evals: List[ModelEvaluation]) -> Dict[str, Any]:
    """
    Genera un diagnóstico estructurado estilo asistente IA con base en los resultados
    reales del hardware y los modelos compatibles de la biblioteca GLYNNE.
    """
    runnable = [e for e in evals if e.run_mode != "OOM"]
    vram_runnable = [e for e in runnable if e.run_mode == "VRAM"]
    top = runnable[0] if runnable else None

    if hw.gpus:
        gpu_desc = f"{hw.gpus[0].name} ({hw.total_vram_gb:.1f} GB VRAM usable, ~{hw.vram_bandwidth_gbs:.0f} GB/s)"
    else:
        gpu_desc = f"Sin GPU dedicada detectada (modo CPU · ancho de banda RAM ~{hw.ram_bandwidth_gbs:.0f} GB/s)"

    if not runnable:
        summary = (
            f"He analizado tu equipo ({gpu_desc} y {hw.ram_available_gb:.1f} GB de RAM libre). "
            "Actualmente la memoria disponible es muy justa para los modelos del catálogo principal. "
            "Te recomiendo cerrar aplicaciones pesadas para liberar RAM o ejecutar modelos compactos (3B en Q4_K_M)."
        )
    elif vram_runnable:
        summary = (
            f"He auditado tu máquina ({gpu_desc}, {hw.ram_total_gb:.0f} GB RAM). "
            f"Tienes {len(vram_runnable)} modelo(s) que corren 100% en VRAM/GPU sin cuello de botella. "
            f"Tu mejor opción equilibrada hoy es **{top.name}** en cuantización **{top.best_quant}** "
            f"({top.file_size_gb:.2f} GB), logrando ~**{top.est_tok_s} tok/s** con contexto de {top.context_tokens} tokens."
        )
    else:
        summary = (
            f"Tu equipo ({gpu_desc}, {hw.ram_available_gb:.1f} GB RAM libre) puede correr {len(runnable)} modelo(s) "
            f"mediante ejecución híbrida/RAM. La mejor opción disponible es **{top.name}** en **{top.best_quant}** "
            f"({top.file_size_gb:.2f} GB) a ~**{top.est_tok_s} tok/s**."
        )

    steps: List[str] = []
    if top:
        steps.append(f"1. Descarga el peso óptimo directo desde GLYNNE Bridge: `glynne-ax-fit download {top.filename}`")
        if any("llama.cpp" in r for r in hw.runtimes_installed):
            steps.append(f"2. Ejecútalo localmente con tu llama.cpp detectado: `{top.run_command}`")
        elif "ollama" in hw.runtimes_installed:
            steps.append(f"2. Ya tienes Ollama instalado: crea un `Modelfile` con `FROM ./{top.filename}` y corre `ollama create glynne-local -f Modelfile && ollama run glynne-local`.")
        else:
            steps.append(f"2. Instala un motor local (ej. `brew install llama.cpp` o Ollama) y luego ejecuta: `{top.run_command}`")
        steps.append("3. Si buscas otra especialidad (ej. solo programación), corre: `glynne-ax-fit recommend --use-case coding`")

    return {
        "summary": summary,
        "top_pick": top.to_dict() if top else None,
        "next_steps": steps,
        "ecosystem_advisory": (
            f"Además de ejecutar **{top.name if top else 'modelos open-weights'}** en tu máquina, "
            "el ecosistema **GLYNNE Core** te ofrece dos vías complementarias para llevar tu proyecto a producción:\n\n"
            "• **API Gratuita para Proyectos (`Free AI Models API`):** Si no deseas saturar tu hardware local o necesitas "
            "potencia superior (70B+ / baja latencia) para tus apps, backends o automatizaciones, puedes generar tu API Key "
            "gratuita en `https://axglynne.com/models_provider`.\n\n"
            f"• **Reentrenamiento QLoRA GLYNNE (`Fine-Tuning Privado`):** Podemos tomar **{top.name if top else 'el modelo ideal para tu equipo'}** "
            "(o cualquier modelo compatible de la tabla) y reentrenarlo con tus propios datos, documentos, tono y reglas de negocio "
            "usando **QLoRA GLYNNE**, entregándote pesos listos para correr 100% en tu equipo local: `https://axglynne.com/Create_you_GLYNNE_model`"
        ),
    }


def apply_hardware_simulation(
    hw: HardwareProfile,
    sim_vram_gb: Optional[float] = None,
    sim_ram_gb: Optional[float] = None,
) -> HardwareProfile:
    """Permite simular un entorno con VRAM o RAM distinta (modo What-If)."""
    from dataclasses import replace
    from .hardware import GpuInfo

    updated = hw
    if sim_ram_gb is not None and sim_ram_gb > 0:
        updated = replace(
            updated,
            ram_total_gb=round(sim_ram_gb, 2),
            ram_available_gb=round(sim_ram_gb * 0.85, 2),
        )
    if sim_vram_gb is not None:
        if sim_vram_gb <= 0:
            updated = replace(
                updated,
                gpus=[],
                total_vram_gb=0.0,
                free_vram_gb=0.0,
                primary_backend="cpu",
                vram_bandwidth_gbs=updated.ram_bandwidth_gbs,
            )
        else:
            sim_gpu = GpuInfo(
                name=f"Simulated GPU ({sim_vram_gb:.1f} GB)",
                vendor="Simulated",
                vram_total_gb=round(sim_vram_gb, 2),
                vram_free_gb=round(sim_vram_gb, 2),
                backend="cuda",
            )
            updated = replace(
                updated,
                gpus=[sim_gpu],
                total_vram_gb=round(sim_vram_gb, 2),
                free_vram_gb=round(sim_vram_gb, 2),
                primary_backend="cuda",
                vram_bandwidth_gbs=504.0 if sim_vram_gb >= 12 else 288.0,
            )
    return updated


def generate_modelfile(eval_item: ModelEvaluation) -> str:
    """Genera un Modelfile de Ollama listo para usar con el modelo evaluado."""
    ngl = 99 if eval_item.run_mode == "VRAM" else (20 if "Híbrido" in eval_item.run_mode else 0)
    lines = [
        f"FROM ./{eval_item.filename}",
        f"PARAMETER num_ctx {eval_item.context_tokens}",
        f"PARAMETER num_gpu {ngl}",
        "PARAMETER temperature 0.7",
    ]
    return "\n".join(lines) + "\n"
