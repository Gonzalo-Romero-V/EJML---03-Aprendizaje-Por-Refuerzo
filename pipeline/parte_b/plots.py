"""Figuras propias de la Parte B. La curva de aprendizaje usa el helper
genérico de `common.plotting`; aquí va el mapa de la función de valor."""
from __future__ import annotations

from ..common.plotting import plt, save


def plot_mountaincar_value(agent, limites, filename="parteB_qtable.png"):
    """Mapa de la función de valor V(pos,vel)=máxₐ Q sobre el estado discretizado."""
    V = agent.Q.max(axis=-1)  # (n_bins, n_bins): valor del mejor control por celda
    (pos_lo, pos_hi), (vel_lo, vel_hi) = limites
    fig, ax = plt.subplots(figsize=(6.4, 5))
    im = ax.imshow(V.T, origin="lower", aspect="auto", cmap="viridis",
                   extent=[pos_lo, pos_hi, vel_lo, vel_hi])
    ax.set_xlabel("Posición")
    ax.set_ylabel("Velocidad")
    ax.set_title(f"Parte B — Q-table de MountainCar: V(s)=máxₐ Q\n"
                 f"{V.shape[0]}×{V.shape[1]} estados × {agent.n_actions} acciones "
                 f"= {agent.n_entradas} entradas")
    fig.colorbar(im, ax=ax, label="Valor estimado")
    return save(fig, filename)
