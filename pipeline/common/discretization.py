"""Discretización de estados continuos para Q-Learning tabular.

CartPole y MountainCar entregan observaciones continuas; la Q-table tabular
exige estados discretos. Cada dimensión del estado se parte en N_BINS tramos y
np.digitize asigna cada observación a su celda. Se replica el esquema del código
entregado en la Parte A (linspace con N_BINS-1 cortes ⇒ índices en [0, N_BINS-1]).
"""
from __future__ import annotations

import numpy as np


def make_discretizer(limites, n_bins):
    """Construye un discretizador para los límites dados.

    Parameters
    ----------
    limites : list[tuple[float, float]]
        (low, high) por cada dimensión del estado.
    n_bins : int
        Número de tramos por dimensión.

    Returns
    -------
    disc : callable
        disc(obs) -> tupla de índices enteros, uno por dimensión.
    shape : tuple[int, ...]
        n_bins por dimensión (forma de la Q-table sin el eje de acciones).
    """
    bins = [np.linspace(low, high, n_bins - 1) for (low, high) in limites]

    def disc(obs):
        return tuple(int(np.digitize(obs[i], bins[i])) for i in range(len(limites)))

    shape = tuple(n_bins for _ in limites)
    return disc, shape
