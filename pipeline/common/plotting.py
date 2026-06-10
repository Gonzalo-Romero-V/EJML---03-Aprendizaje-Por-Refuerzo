"""Visualización compartida: helpers comunes a las tres partes.

Cada parte tiene sus figuras propias en `pipeline/parte_<x>/plots.py`; aquí
viven los bloques reutilizados: media móvil, guardado a PNG (backend headless) y
la curva de aprendizaje genérica. La media móvil (100 ep.) es obligatoria por el
enunciado (las curvas crudas son ilegibles por el ruido).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .config import FIGURES_DIR, MOVING_AVG_WINDOW


def moving_average(x, window=MOVING_AVG_WINDOW):
    x = np.asarray(x, dtype=float)
    if len(x) < window:
        return x.copy()
    return np.convolve(x, np.ones(window) / window, mode="valid")


def save(fig, filename):
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURES_DIR / filename
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)
    return path


def plot_learning_curve(rewards, filename, title, window=MOVING_AVG_WINDOW,
                        color="#2471a3", ylabel=None):
    """Curva de aprendizaje genérica con media móvil (MountainCar / entorno propio)."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(rewards, color=color, alpha=0.25, linewidth=0.6, label="Por episodio")
    m = moving_average(rewards, window)
    ax.plot(np.arange(len(m)) + window, m, color=color, linewidth=1.9,
            label=f"Media móvil {window} ep.")
    ax.set_xlabel("Episodio")
    ax.set_ylabel(ylabel or "Recompensa")
    ax.set_title(title)
    ax.legend(loc="best")
    ax.grid(alpha=0.3)
    return save(fig, filename)
