"""Figuras propias de la Parte C — gestión energética.

Figura doble: curva de aprendizaje (recompensa diaria, media móvil) + mapa de la
política aprendida (acción greedy por franja y nivel de batería).
"""
from __future__ import annotations

import numpy as np
from matplotlib.colors import ListedColormap

from ..common.config import MOVING_AVG_WINDOW
from ..common.plotting import moving_average, plt, save
from . import config as C
from .gestion_energetica import politica_por_franja

# un color por acción (orden = índice de C_ACCIONES)
_COLORES_ACCION = ["#f1c40f", "#27ae60", "#c0392b", "#2980b9"]


def plot_curva_y_politica(rewards, agent, filename="parteC_entorno_propio.png",
                          window=MOVING_AVG_WINDOW):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))

    # ── curva de aprendizaje ──────────────────────────────────────────────────
    ax1.plot(rewards, color="#117a65", alpha=0.25, linewidth=0.6, label="Por día")
    m = moving_average(rewards, window)
    ax1.plot(np.arange(len(m)) + window, m, color="#117a65", linewidth=1.9,
             label=f"Media móvil {window} días")
    ax1.set_xlabel("Episodio (día)")
    ax1.set_ylabel("Recompensa diaria")
    ax1.set_title("Gestión energética — curva de aprendizaje")
    ax1.legend(loc="best")
    ax1.grid(alpha=0.3)

    # ── política aprendida: acción por franja × banda de batería ─────────────
    pol = politica_por_franja(agent)  # (franja, banda_SoC)
    cmap = ListedColormap(_COLORES_ACCION)
    im = ax2.imshow(pol.T, aspect="auto", cmap=cmap, vmin=-0.5,
                    vmax=C.C_N_ACCIONES - 0.5, origin="lower")
    ax2.set_xticks(range(C.C_N_FRANJAS))
    ax2.set_xticklabels(C.C_FRANJAS, rotation=40, ha="right", fontsize=8)
    ax2.set_yticks(range(len(C.C_SOC_LABELS)))
    ax2.set_yticklabels(C.C_SOC_LABELS, fontsize=8)
    ax2.set_xlabel("Franja del día")
    ax2.set_ylabel("Nivel de batería")
    ax2.set_title("Política aprendida (acción greedy)")
    cbar = fig.colorbar(im, ax=ax2, ticks=range(C.C_N_ACCIONES))
    cbar.ax.set_yticklabels(C.C_ACCIONES, fontsize=7)
    return save(fig, filename)
