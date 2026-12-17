"""
Interfaz CLI / TUI para glynne-ax-fit.
Muestra el análisis de hardware, la tabla estilo llmfit, un diagnóstico
estilo asistente IA y acciones directas de descarga/ejecución.
"""

import argparse
import json
import os
import sys
import webbrowser
from typing import List, Optional

import requests
from rich import box
from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.progress import Progress, BarColumn, DownloadColumn, TransferSpeedColumn, TimeRemainingColumn
from rich.table import Table

from . import __version__
from .catalog_data import EMBEDDED_CATALOG
from .client import DEFAULT_BACKEND_URL, fetch_live_manifest, search_remote_models
from .engine import ModelEvaluation, build_ai_diagnostic_narrative, evaluate_catalog
from .hardware import HardwareProfile, scan_hardware

console = Console()


def _status_style(status: str) -> str:
    if status == "ÓPTIMO":
        return "[bold green]ÓPTIMO[/bold green]"
    if status == "AJUSTADO":
        return "[bold yellow]AJUSTADO[/bold yellow]"
    if status == "LENTO":
        return "[yellow]LENTO[/yellow]"
    return "[bold red]NO CABE[/bold red]"


def _render_hardware_panel(hw: HardwareProfile) -> None:
    gpu_lines = []
    if hw.gpus:
        for g in hw.gpus:
            mem_tag = "Unificada" if g.unified_memory else "VRAM"
            gpu_lines.append(f"[cyan]{g.name}[/cyan] · {g.vram_total_gb:.1f} GB {mem_tag} ({g.vram_free_gb:.1f} GB libres)")
    else:
        gpu_lines.append("[dim]Sin GPU dedicada detectada (modo CPU)[/dim]")

    runtimes = ", ".join(hw.runtimes_installed) if hw.runtimes_installed else "Ninguno detectado (se sugerirá instalación)"
    simd = " ".join(hw.simd_flags) if hw.simd_flags else "Estándar"

    body = (
        f"[bold]Sistema:[/bold] {hw.os_name} {hw.arch}  |  [bold]CPU:[/bold] {hw.cpu_name} ({hw.cpu_cores_physical}C/{hw.cpu_cores_logical}T · {simd})\n"
        f"[bold]RAM:[/bold] {hw.ram_total_gb:.1f} GB total ({hw.ram_available_gb:.1f} GB libres)  |  [bold]Ancho de banda RAM:[/bold] ~{hw.ram_bandwidth_gbs:.1f} GB/s\n"
        f"[bold]GPU / Backend:[/bold] {' ; '.join(gpu_lines)}  |  [bold]BW efectivo:[/bold] ~{hw.vram_bandwidth_gbs:.0f} GB/s ({hw.primary_backend.upper()})\n"
        f"[bold]Runtimes locales:[/bold] {runtimes}"
    )
    console.print(Panel(body, title=f"[bold white]GLYNNE AX-FIT v{__version__} · INSPECTOR DE HARDWARE[/bold white]", border_style="cyan"))


def _mem_pct_style(pct: float, run_mode: str) -> str:
    if run_mode == "OOM" or pct > 100.0:
        return f"[bold red]{pct:.0f}%[/bold red]"
    if pct <= 70.0:
        return f"[bold green]{pct:.0f}%[/bold green]"
    return f"[bold yellow]{pct:.0f}%[/bold yellow]"


def _render_models_table(evals: List[ModelEvaluation], limit: int = 50) -> None:
    total_count = len(evals)
    opt_count = sum(1 for e in evals if e.fit_status == "ÓPTIMO")
    adj_count = sum(1 for e in evals if e.fit_status in ("AJUSTADO", "LENTO"))
    oom_count = sum(1 for e in evals if e.run_mode == "OOM")

    table = Table(
        title=(
            f"Evaluación Open-Weights ({total_count} modelos analizados · "
            f"[green]{opt_count} Óptimos[/green] · [yellow]{adj_count} Ajustados[/yellow] · [red]{oom_count} No caben[/red])"
        ),
        box=box.ROUNDED,
        header_style="bold cyan",
        show_lines=False,
    )
    table.add_column("Modelo", style="bold white", max_width=24)
    table.add_column("Cuant.", style="magenta", no_wrap=True)
    table.add_column("Peso", justify="right", no_wrap=True)
    table.add_column("Mem%", justify="right", no_wrap=True)
    table.add_column("Modo", justify="center", no_wrap=True)
    table.add_column("Ctx", justify="right", no_wrap=True)
    table.add_column("tok/s", justify="right", no_wrap=True)
    table.add_column("Score", justify="right", no_wrap=True)
    table.add_column("Estado", justify="center", no_wrap=True)

    for ev in evals[:limit]:
        tok_str = f"{ev.est_tok_s:.1f}" if ev.est_tok_s > 0 else "-"
        score_str = f"{ev.total_score:.0f}" if ev.total_score > 0 else "-"
        mode_short = "Híbrido" if "Híbrido" in ev.run_mode else ev.run_mode
        table.add_row(
            ev.name,
            ev.best_quant,
            f"{ev.file_size_gb:.1f}G",
            _mem_pct_style(ev.mem_usage_pct, ev.run_mode),
            mode_short,
            f"{ev.context_tokens // 1024}K" if ev.context_tokens >= 1024 else str(ev.context_tokens),
            tok_str,
            score_str,
            _status_style(ev.fit_status),
        )
    console.print(table)


def _render_ai_narrative(hw: HardwareProfile, evals: List[ModelEvaluation]) -> None:
    narrative = build_ai_diagnostic_narrative(hw, evals)
    md_text = f"{narrative['summary']}\n\n**Cómo proceder:**\n" + "\n".join(narrative["next_steps"])
    console.print(
        Panel(
            Markdown(md_text),
            title="[bold green]DIAGNÓSTICO INTELIGENTE GLYNNE[/bold green]",
            border_style="green",
        )
    )
    console.print(
        Panel(
            Markdown(narrative["ecosystem_advisory"]),
            title="[bold magenta]ECOSISTEMA GLYNNE · API GRATUITA & REENTRENAMIENTO QLORA[/bold magenta]",
            border_style="magenta",
        )
    )


LIBRARY_URL = "https://axglynne.com/Librarymodel"


def _render_library_panel() -> None:
    body = (
        "Explora todos los repositorios, pesos cuantizados (.gguf) y descargas directas:\n\n"
        f"  [bold cyan underline][link={LIBRARY_URL}]{LIBRARY_URL}[/link][/bold cyan underline]    "
        f"[link={LIBRARY_URL}][bold black on cyan]  ↗ ABRIR LIBRARYMODEL  [/bold black on cyan][/link]\n\n"
        "[dim]Haz Cmd+Click / Click en el botón o ejecuta:[/dim] [bold white]glynne-ax-fit open[/bold white]"
    )
    console.print(
        Panel(
            body,
            title="[bold cyan]BIBLIOTECA OPEN-WEIGHTS GLYNNE[/bold cyan]",
            border_style="cyan",
        )
    )


def _download_file(eval_item: ModelEvaluation, out_dir: str = ".") -> None:
    os.makedirs(out_dir, exist_ok=True)
    dest_path = os.path.join(out_dir, eval_item.filename)
    console.print(f"\n[cyan]Conectando con GLYNNE Download Proxy:[/cyan] {eval_item.filename} ({eval_item.file_size_gb:.2f} GB)")

    with requests.get(eval_item.download_url, stream=True, timeout=30) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with Progress(
            "[progress.description]{task.description}",
            BarColumn(),
            DownloadColumn(),
            TransferSpeedColumn(),
            TimeRemainingColumn(),
            console=console,
        ) as progress:
            task = progress.add_task(f"Descargando {eval_item.filename}", total=total or None)
            with open(dest_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=1024 * 256):
                    if chunk:
                        f.write(chunk)
                        progress.update(task, advance=len(chunk))

    console.print(f"\n[bold green]Descarga completada:[/bold green] {os.path.abspath(dest_path)}")
    console.print(f"[bold]Ejecútalo con:[/bold] [cyan]{eval_item.run_command}[/cyan]")


def _load_catalog(backend_url: str, offline: bool) -> List[dict]:
    if not offline:
        live = fetch_live_manifest(backend_url=backend_url)
        if live:
            return live
    return EMBEDDED_CATALOG


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="glynne-ax-fit",
        description="Analizador de hardware y recomendador de LLMs para GLYNNE Library.",
    )
    parser.add_argument("--backend", default=DEFAULT_BACKEND_URL, help="URL del backend GLYNNE")
    parser.add_argument("--offline", action="store_true", help="Usar solo el catálogo embebido sin consultar red")
    parser.add_argument("--json", action="store_true", dest="as_json", help="Salida estructurada en JSON")

    sub = parser.add_subparsers(dest="command")

    rec_p = sub.add_parser("recommend", help="Recomendar modelos según caso de uso")
    rec_p.add_argument("--use-case", default="all", choices=["all", "coding", "reasoning", "chat"])
    rec_p.add_argument("--context", type=int, default=8192)
    rec_p.add_argument("--limit", type=int, default=50)

    sub.add_parser("doctor", help="Mostrar diagnóstico detallado de hardware y runtimes")

    search_p = sub.add_parser("search", help="Buscar modelos en Hugging Face vía GLYNNE Bridge")
    search_p.add_argument("query", help="Texto a buscar (ej. llama, qwen, deepseek)")

    dl_p = sub.add_parser("download", help="Descargar un archivo .gguf recomendado vía GLYNNE Proxy")
    dl_p.add_argument("target", help="Nombre de archivo .gguf o parte del nombre del modelo")
    dl_p.add_argument("--out", default=".", help="Carpeta destino (por defecto directorio actual)")

    sub.add_parser("open", help="Abrir https://axglynne.com/Librarymodel en el navegador")

    args = parser.parse_args(argv)

    if args.command == "open":
        console.print(f"[cyan]Abriendo:[/cyan] {LIBRARY_URL}")
        webbrowser.open(LIBRARY_URL)
        return 0

    hw = scan_hardware()
    catalog = _load_catalog(args.backend, args.offline)

    if args.command == "doctor":
        if args.as_json:
            print(json.dumps(hw.to_dict(), indent=2, ensure_ascii=False))
        else:
            _render_hardware_panel(hw)
        return 0

    if args.command == "search":
        try:
            results = search_remote_models(args.query, backend_url=args.backend)
            if args.as_json:
                print(json.dumps({"hardware": hw.to_dict(), "results": results}, indent=2, ensure_ascii=False))
                return 0
            table = Table(title=f"Resultados GLYNNE Bridge para '{args.query}'", box=box.ROUNDED)
            table.add_column("ID Repositorio", style="bold cyan")
            table.add_column("Descargas", justify="right")
            table.add_column("Likes", justify="right")
            for item in results[:12]:
                table.add_row(str(item.get("id", "")), str(item.get("downloads", 0)), str(item.get("likes", 0)))
            console.print(table)
            console.print("[dim]Usa `glynne-ax-fit recommend` para ver compatibilidad exacta con tu hardware.[/dim]")
        except Exception as e:
            console.print(f"[red]Error buscando modelos:[/red] {e}")
            return 1
        return 0

    use_case = getattr(args, "use_case", "all")
    context = getattr(args, "context", 8192)
    limit = getattr(args, "limit", 50)
    evals = evaluate_catalog(hw, catalog=catalog, backend_url=args.backend, use_case_filter=use_case, target_context=context)

    if args.command == "download":
        target_lower = args.target.lower()
        match = next(
            (e for e in evals if target_lower in e.filename.lower() or target_lower in e.name.lower() or target_lower in e.model_id.lower()),
            None,
        )
        if not match:
            console.print(f"[red]No se encontró ningún modelo/archivo que coincida con '{args.target}'.[/red]")
            return 1
        _download_file(match, out_dir=args.out)
        return 0

    if args.as_json:
        narrative = build_ai_diagnostic_narrative(hw, evals)
        payload = {
            "hardware": hw.to_dict(),
            "diagnostic": narrative,
            "recommendations": [e.to_dict() for e in evals[:limit]],
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return 0

    _render_hardware_panel(hw)
    _render_models_table(evals, limit=limit)
    _render_ai_narrative(hw, evals)
    _render_library_panel()
    return 0


if __name__ == "__main__":
    sys.exit(main())
