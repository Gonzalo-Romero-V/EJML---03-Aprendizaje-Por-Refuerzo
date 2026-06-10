"""Parte C — Entorno propio: gestión energética de una batería solar.

Constantes del MDP de negocio (sin Gymnasium): perfiles de generación solar y de
demanda por franja horaria, parámetros de la batería, umbrales de discretización
del estado, pesos de la recompensa e hiperparámetros del Q-Learning.
"""
from __future__ import annotations

import numpy as np

# ── Estructura temporal: el día se parte en 6 franjas; un episodio = un día ──
C_FRANJAS = ["madrugada", "mañana", "mediodía", "tarde", "anochecer", "noche"]
C_N_FRANJAS = len(C_FRANJAS)

# ── Acciones discretas: de qué fuente cubrir la demanda de la franja ─────────
C_ACCIONES = ["usar_solar", "usar_batería", "usar_red", "reducir_consumo"]
C_N_ACCIONES = len(C_ACCIONES)

# ── Perfiles base por franja (kWh) ───────────────────────────────────────────
# Generación solar: campana diurna (cero de noche, pico al mediodía).
C_SOLAR_BASE = np.array([0.0, 3.0, 5.5, 3.5, 1.0, 0.0])
# Demanda del laboratorio: picos de mañana y tarde, consumo aún relevante de noche.
C_DEMANDA_BASE = np.array([1.0, 3.0, 2.5, 3.0, 2.5, 1.5])
# Estocasticidad: nubosidad (reduce solar) y ruido de demanda.
C_NUBOSIDAD = (0.5, 1.0)        # factor multiplicativo uniforme sobre el solar
C_RUIDO_DEMANDA = (0.85, 1.15)

# ── Batería ──────────────────────────────────────────────────────────────────
C_BAT_CAP = 8.0       # capacidad (kWh)
C_BAT_INI = 4.0       # carga al empezar el día (kWh)
C_BAT_CRIT = 2.0      # reserva mínima; por debajo = zona crítica (kWh)

# Acción "reducir_consumo": fracción de la demanda que se mantiene.
C_REDUCE_FACTOR = 0.6

# ── Pesos de la función de recompensa (documentados en la nota de dominio) ───
C_W_SERVED = 1.0      # + por kWh de demanda atendida
C_W_UNMET = 3.0       # − por kWh de demanda NO cubierta (apagón)
C_W_GRID = 2.0        # − por kWh comprado a la red (energía cara)
C_W_WASTE = 0.3       # − por kWh de generación solar desperdiciada
C_W_CRIT = 2.0        # − fijo si la batería queda por debajo de la reserva
C_W_COMFORT = 0.7     # − por kWh recortado al reducir consumo

# ── Discretización del estado (SoC × solar × demanda × franja) ───────────────
C_SOC_BINS = [0.2, 0.4, 0.6, 0.8]    # fracción SoC/cap → 5 bandas
C_SOLAR_BINS = [0.1, 2.0, 4.0]       # kWh → 4 bandas
C_DEMANDA_BINS = [1.5, 2.5, 3.2]     # kWh → 4 bandas
C_SOC_LABELS = ["crítico", "bajo", "medio", "alto", "lleno"]
C_SOLAR_LABELS = ["nula", "baja", "media", "alta"]
C_DEMANDA_LABELS = ["baja", "media", "alta", "pico"]
# Forma de la Q-table (sin eje de acciones): SoC × solar × demanda × franja.
C_Q_SHAPE = (len(C_SOC_BINS) + 1, len(C_SOLAR_BINS) + 1,
             len(C_DEMANDA_BINS) + 1, C_N_FRANJAS)

# ── Hiperparámetros del Q-Learning ───────────────────────────────────────────
C_EPISODES = 20000
C_EVAL_EPISODES = 30
C_ALPHA = 0.1
C_GAMMA = 0.95        # las decisiones de cada franja afectan las siguientes del día
C_EPSILON_INI = 1.0
C_EPSILON_MIN = 0.01
C_EPS_DECAY = 0.9995
