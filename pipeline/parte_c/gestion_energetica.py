"""Parte C — Entorno propio: gestión energética de una batería solar (H4/H5).

MDP en Python puro (sin Gymnasium). Un laboratorio con paneles solares y una
batería debe cubrir su demanda eléctrica a lo largo del día, decidiendo en cada
franja horaria de qué fuente tomar la energía. Cumple la interfaz pedida por el
enunciado: `reset()` y `step(action)` → `(estado, recompensa, done)`.

Definición formal del MDP
--------------------------
S (estado, discreto): (banda_SoC, banda_solar, banda_demanda, franja).
    - banda_SoC (5): carga de la batería relativa a su capacidad
      (crítico/bajo/medio/alto/lleno).
    - banda_solar (4): generación solar disponible esta franja (nula/baja/media/alta).
    - banda_demanda (4): consumo del laboratorio esta franja (baja/media/alta/pico).
    - franja (6): momento del día (madrugada…noche).
    → 5×4×4×6 = 480 estados.
A (acción, 4 discretas): de qué fuente cubrir la demanda de la franja.
    0 usar_solar · 1 usar_batería · 2 usar_red · 3 reducir_consumo.
R (recompensa): premia cubrir la demanda (+) y penaliza la demanda no cubierta,
    la energía comprada a la red, el desperdicio de generación solar y dejar la
    batería en zona crítica; reducir el consumo tiene un costo de confort.
γ: 0.95 — lo que se hace al mediodía (p.ej. no malgastar la batería) condiciona
    si se llega con energía a la noche; hay crédito temporal real dentro del día.

Dinámica
--------
Cada franja se genera una cantidad de solar S (campana diurna × nubosidad) y una
demanda D (perfil del laboratorio × ruido). La acción elige la fuente primaria
para cubrir D; el excedente solar que no se usa para la demanda carga la batería
(hasta su capacidad) y lo que no entra se desperdicia. El episodio es un día
completo (6 franjas) y la batería se reinicia cada día (estado terminal al
cerrar el día, sin valor de continuación).
"""
from __future__ import annotations

import numpy as np

from ..common.config import RANDOM_STATE
from ..common.qlearning import QLearningAgent
from . import config as C


def _banda(valor, bins):
    """Índice de banda discreta de `valor` según los cortes `bins` (np.digitize)."""
    return int(np.digitize(valor, bins))


class GestionEnergetica:
    """Entorno MDP de gestión de una batería solar. Estado y acciones discretos."""

    N_FRANJAS = C.C_N_FRANJAS
    N_ACCIONES = C.C_N_ACCIONES

    def __init__(self, seed=42):
        self.rng = np.random.default_rng(seed)
        self.cap = C.C_BAT_CAP
        self.crit = C.C_BAT_CRIT
        self.soc = C.C_BAT_INI
        self.t = 0
        self.S = 0.0
        self.D = 0.0
        self.ultimo = {}

    # ── muestreo de la franja actual ─────────────────────────────────────────
    def _muestrear_franja(self):
        nub = self.rng.uniform(*C.C_NUBOSIDAD)
        self.S = float(C.C_SOLAR_BASE[self.t] * nub)
        ruido = self.rng.uniform(*C.C_RUIDO_DEMANDA)
        self.D = float(C.C_DEMANDA_BASE[self.t] * ruido)

    def _estado(self):
        return (_banda(self.soc / self.cap, C.C_SOC_BINS),
                _banda(self.S, C.C_SOLAR_BINS),
                _banda(self.D, C.C_DEMANDA_BINS),
                self.t)

    # ── interfaz MDP ─────────────────────────────────────────────────────────
    def reset(self):
        """Reinicia el día. Devuelve el estado inicial (tupla de 4 índices)."""
        self.soc = C.C_BAT_INI
        self.t = 0
        self._muestrear_franja()
        return self._estado()

    def step(self, action):
        """Aplica `action` en la franja actual. Devuelve (estado, recompensa, done)."""
        S, D = self.S, self.D
        action = int(action)
        grid = unmet = shed = served = solar_a_demanda = 0.0

        if action == 0:                       # usar solar directa
            solar_a_demanda = min(S, D)
            served = solar_a_demanda
            unmet = D - served
        elif action == 1:                     # usar batería
            desde_bat = min(self.soc, D)
            self.soc -= desde_bat
            served = desde_bat
            unmet = D - served
        elif action == 2:                     # usar red eléctrica
            grid = D
            served = D
        else:                                 # reducir consumo (cubrir lo justo con red)
            d_red = C.C_REDUCE_FACTOR * D
            shed = D - d_red
            grid = d_red
            served = d_red

        # el excedente solar (no usado para la demanda) carga la batería
        excedente = S - solar_a_demanda
        espacio = self.cap - self.soc
        cargado = min(excedente, espacio)
        self.soc += cargado
        desperdicio = excedente - cargado

        reward = (C.C_W_SERVED * served - C.C_W_UNMET * unmet - C.C_W_GRID * grid
                  - C.C_W_WASTE * desperdicio - C.C_W_COMFORT * shed)
        if self.soc < self.crit:
            reward -= C.C_W_CRIT

        self.ultimo = {"served": served, "unmet": unmet, "grid": grid,
                       "desperdicio": desperdicio, "shed": shed, "soc": self.soc,
                       "demanda": D, "solar": S}

        self.t += 1
        done = self.t >= self.N_FRANJAS
        if not done:
            self._muestrear_franja()
        return self._estado(), float(reward), done


# ── Entrenamiento / evaluación / demo ────────────────────────────────────────
def train(seed=RANDOM_STATE):
    """Entrena Q-Learning (agente genérico) en la gestión energética.

    Returns (rewards, agent, env). La Q-table tiene forma C_Q_SHAPE + (4,).
    """
    env = GestionEnergetica(seed=seed)
    agent = QLearningAgent(C.C_Q_SHAPE, GestionEnergetica.N_ACCIONES,
                           alpha=C.C_ALPHA, gamma=C.C_GAMMA, epsilon=C.C_EPSILON_INI,
                           epsilon_min=C.C_EPSILON_MIN, eps_decay=C.C_EPS_DECAY, seed=seed)
    rewards = []
    for _ in range(C.C_EPISODES):
        s = env.reset(); total = 0.0; done = False
        while not done:
            a = agent.select_action(s)
            s2, r, done = env.step(a)
            agent.update(s, a, r, s2, done)   # fin del día = terminal, sin continuación
            s = s2; total += r
        agent.decay_epsilon()
        rewards.append(total)
    return rewards, agent, env


def evaluate(agent, episodes=C.C_EVAL_EPISODES, seed=RANDOM_STATE + 777):
    """Evalúa la política greedy: recompensa diaria y métricas energéticas."""
    env = GestionEnergetica(seed=seed)
    rewards = []
    servida = demanda = red = desperdiciada = 0.0
    for _ in range(episodes):
        s = env.reset(); total = 0.0; done = False
        while not done:
            a = agent.select_action(s, greedy=True)
            s, r, done = env.step(a); total += r
            inf = env.ultimo
            servida += inf["served"]
            demanda += inf["served"] + inf["unmet"] + inf["shed"]
            red += inf["grid"]
            desperdiciada += inf["desperdicio"]
        rewards.append(total)
    r = np.asarray(rewards, dtype=float)
    return {"promedio": float(r.mean()), "max": float(r.max()), "min": float(r.min()),
            "cobertura_demanda": float(servida / demanda) if demanda else 0.0,
            "energia_red": float(red / episodes),
            "solar_desperdiciada": float(desperdiciada / episodes),
            "rewards": [float(x) for x in r]}


def run_episode_verbose(agent, seed=RANDOM_STATE + 99):
    """Ejecuta un día greedy registrando franja, fuentes y recompensa (demo en vivo)."""
    env = GestionEnergetica(seed=seed)
    s = env.reset(); done = False; traza = []; total = 0.0
    while not done:
        a = agent.select_action(s, greedy=True)
        franja = C.C_FRANJAS[env.t]; solar = env.S; demanda = env.D; soc_ini = env.soc
        s2, r, done = env.step(a)
        inf = env.ultimo
        traza.append({"franja": franja, "solar": round(solar, 2),
                      "demanda": round(demanda, 2), "soc_ini": round(soc_ini, 2),
                      "accion": C.C_ACCIONES[a], "recompensa": round(float(r), 2),
                      "soc_fin": round(inf["soc"], 2), "red": round(inf["grid"], 2),
                      "no_cubierto": round(inf["unmet"], 2)})
        s = s2; total += r
    return {"traza": traza, "total": float(total)}


def politica_por_franja(agent):
    """Matriz (franja × banda_SoC) con la acción greedy, fijando solar/demanda a la
    banda típica de cada franja. Sirve para visualizar e inspeccionar la política."""
    n_soc = len(C.C_SOC_BINS) + 1
    pol = np.zeros((C.C_N_FRANJAS, n_soc), dtype=int)
    for t in range(C.C_N_FRANJAS):
        sb = _banda(C.C_SOLAR_BASE[t], C.C_SOLAR_BINS)
        db = _banda(C.C_DEMANDA_BASE[t], C.C_DEMANDA_BINS)
        for soc in range(n_soc):
            pol[t, soc] = int(np.argmax(agent.Q[soc, sb, db, t]))
    return pol


def politica_legible(agent):
    """Política por franja (con batería a nivel medio) como dict franja→acción,
    para el resumen de consola."""
    pol = politica_por_franja(agent)
    soc_medio = 2  # banda "medio"
    return {C.C_FRANJAS[t]: C.C_ACCIONES[int(pol[t, soc_medio])]
            for t in range(C.C_N_FRANJAS)}


def politica_matriz(agent):
    """Política completa como dict anidado {franja: {banda_SoC: acción}}, para el
    informe/JSON (mucho más rica que el resumen a batería media)."""
    pol = politica_por_franja(agent)
    return {C.C_FRANJAS[t]: {C.C_SOC_LABELS[s]: C.C_ACCIONES[int(pol[t, s])]
                             for s in range(len(C.C_SOC_LABELS))}
            for t in range(C.C_N_FRANJAS)}
