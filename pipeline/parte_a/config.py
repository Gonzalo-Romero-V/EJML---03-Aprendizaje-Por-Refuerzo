"""Hiperparámetros y entorno de la Parte A — CartPole-v1.

La discretización y N_BINS replican EXACTAMENTE el código roto entregado, para
que la única diferencia entre roto y corregido sean los 4 errores conceptuales.
Los valores rotos (GAMMA=0.0, EPS_DECAY=1.0) se hardcodean en `diagnostico.py`.
"""
from __future__ import annotations

A_ENV_ID = "CartPole-v1"
A_N_BINS = 10
A_LIMITES = [(-2.4, 2.4), (-3.0, 3.0), (-0.3, 0.3), (-3.0, 3.0)]
A_EPISODES = 3000
A_EVAL_EPISODES = 20

# Hiperparámetros corregidos.
A_ALPHA = 0.1
A_GAMMA = 0.99
A_EPSILON_INI = 1.0
A_EPSILON_MIN = 0.01
A_EPS_DECAY = 0.995
