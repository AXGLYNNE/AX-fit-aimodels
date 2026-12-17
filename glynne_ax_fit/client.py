"""
Cliente HTTP ligero para sincronizar catálogo en vivo con GLYNNE Backend
y descargar archivos .gguf a través de /api/library/download_proxy.
"""

import os
from typing import List, Dict, Any, Optional
import requests

DEFAULT_BACKEND_URL = os.environ.get("GLYNNE_BACKEND_URL", "https://ax-zyxe.onrender.com")


def fetch_live_manifest(backend_url: str = DEFAULT_BACKEND_URL, timeout: float = 4.0) -> Optional[List[Dict[str, Any]]]:
    """
    Intenta obtener el manifiesto en vivo desde /api/fit/manifest.
    Si el servidor está dormido o no hay internet, retorna None para usar el catálogo embebido.
    """
    try:
        url = f"{backend_url.rstrip('/')}/api/fit/manifest"
        resp = requests.get(url, timeout=timeout, headers={"User-Agent": "glynne-ax-fit/0.1.0"})
        if resp.status_code == 200:
            data = resp.json()
            if isinstance(data, dict) and isinstance(data.get("models"), list) and data["models"]:
                return data["models"]
    except Exception:
        pass
    return None


def search_remote_models(query: str, backend_url: str = DEFAULT_BACKEND_URL, limit: int = 12) -> List[Dict[str, Any]]:
    """Busca modelos en vivo vía /api/library/search."""
    url = f"{backend_url.rstrip('/')}/api/library/search"
    resp = requests.get(
        url,
        params={"q": query, "filter_tag": "gguf", "limit": limit},
        timeout=10.0,
        headers={"User-Agent": "glynne-ax-fit/0.1.0"},
    )
    resp.raise_for_status()
    return resp.json().get("models", [])


def fetch_remote_files(model_id: str, backend_url: str = DEFAULT_BACKEND_URL) -> List[Dict[str, Any]]:
    """Obtiene archivos .gguf reales de un repositorio vía /api/library/files."""
    url = f"{backend_url.rstrip('/')}/api/library/files"
    resp = requests.get(
        url,
        params={"model_id": model_id},
        timeout=12.0,
        headers={"User-Agent": "glynne-ax-fit/0.1.0"},
    )
    resp.raise_for_status()
    return resp.json().get("files", [])
