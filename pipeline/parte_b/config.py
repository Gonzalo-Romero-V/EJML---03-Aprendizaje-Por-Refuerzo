"""Hiperparámetros y entorno de la Parte B — MountainCar-v0.

Por qué difieren de CartPole (Parte A):
  - γ alto (0.99): el único refuerzo distinto está en la meta, muy lejana; con γ
    bajo su valor no se propaga hacia atrás y el agente no aprende a alcanzarla.
  - ε con decaimiento lento (0.9995): la meta casi nunca se ve por azar, así que
    hace falta explorar durante miles de episodios antes de explotar.
"""
from __future__ import annotations

B_ENV_ID = "MountainCar-v0"
B_N_BINS = 40                  # por dimensión (posición, velocidad) → Q de 40×40×3
B_EPISODES = 15000
B_EVAL_EPISODES = 20
B_RANDOM_EPISODES = 5          # exploración inicial (agente aleatorio)

B_ALPHA = 0.15
B_GAMMA = 0.99                 # alto: la meta da el único refuerzo y queda lejos
B_EPSILON_INI = 1.0
B_EPSILON_MIN = 0.01
B_EPS_DECAY = 0.9995           # ε→0.01 cerca del episodio ~9000 (de 15000)
