"""Constantes globales y rutas del pipeline.

Compartido por las tres partes (A/B/C). Lo específico de cada parte vive en
`pipeline/parte_<x>/config.py`; aquí solo lo transversal: semilla, ventana de la
media móvil de las curvas y rutas de salida.
"""
from __future__ import annotations

from pathlib import Path

# ── Reproducibilidad ─────────────────────────────────────────────────────────
RANDOM_STATE = 42
MOVING_AVG_WINDOW = 100   # media móvil exigida por el enunciado para las curvas

# ── Rutas ────────────────────────────────────────────────────────────────────
# Este archivo vive en pipeline/common/, así que la raíz del repo son 3 niveles.
ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DOCS_DIR = ROOT / "docs"
FIGURES_DIR = DOCS_DIR / "figuras"
RESULTADOS_JSON = DATA_DIR / "resultados.json"
