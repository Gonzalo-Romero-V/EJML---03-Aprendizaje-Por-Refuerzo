"""Figuras propias de la Parte A."""
from __future__ import annotations

import numpy as np

from ..common.config import MOVING_AVG_WINDOW
from ..common.plotting import moving_average, plt, save


def plot_broken_vs_corrected(broken, corrected, filename="parteA_roto_vs_corregido.png",
                             window=MOVING_AVG_WINDOW):
    """Curvas de aprendizaje roto vs corregido (media móvil) en una misma figura."""
    fig, ax = plt.subplots(figsize=(8, 4.5))
    mb, mc = moving_average(broken, window), moving_average(corrected, window)
    xb = np.arange(len(mb)) + window
    xc = np.arange(len(mc)) + window
    ax.plot(xb, mb, color="#c0392b", label="Agente roto", linewidth=1.8)
    ax.plot(xc, mc, color="#1e8449", label="Agente corregido", linewidth=1.8)
    ax.set_xlabel("Episodio")
    ax.set_ylabel(f"Recompensa (media móvil {window} ep.)")
    ax.set_title("Parte A — CartPole: agente roto vs corregido")
    ax.legend(loc="upper left")
    ax.grid(alpha=0.3)
    return save(fig, filename)
