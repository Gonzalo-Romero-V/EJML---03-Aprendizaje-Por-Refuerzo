"""Parte A — Diagnóstico del agente roto.

Reproduce TEXTUALMENTE el Q-Learning con 4 errores conceptuales entregado en el
enunciado (BROKEN_CODE) y lo entrena tal cual para obtener su curva. Luego
entrena la versión corregida, que cambia EXACTAMENTE esos 4 errores y nada más,
para que el contraste sea atribuible solo a ellos. Ambos usan la misma
discretización (config.A_*) y el mismo nº de episodios.

Los 4 errores (ver ERRORES) y el elemento del MDP que viola cada uno:
  1. GAMMA=0.0                  → retorno / función de valor (sin futuro).
  2. a = np.argmax(Q[s])        → política / exploración (nunca explora).
  3. Q[s][a] = α·(...)          → función Q (pisa el valor previo en vez de sumarlo).
  4. EPS_DECAY=1.0              → exploración (ε nunca decae; además ε no se usaba).
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from ..common.config import RANDOM_STATE
from ..common.discretization import make_discretizer
from ..common.qlearning import QLearningAgent
from .config import (A_ALPHA, A_ENV_ID, A_EPISODES, A_EPS_DECAY, A_EPSILON_INI,
                     A_EPSILON_MIN, A_EVAL_EPISODES, A_GAMMA, A_LIMITES, A_N_BINS)

# Código con errores — transcrito EXACTAMENTE del enunciado (para mostrarlo en el
# informe y el notebook). Su lógica se replica en train_broken().
BROKEN_CODE = '''import gymnasium as gym, numpy as np
env = gym.make('CartPole-v1')
N_BINS = 10
limites = [(-2.4,2.4),(-3.0,3.0),(-0.3,0.3),(-3.0,3.0)]
bins = [np.linspace(l,h,N_BINS-1) for l,h in limites]
def disc(obs): return tuple(int(np.digitize(obs[i],bins[i])) for i in range(4))
Q = np.zeros([N_BINS]*4+[2])
ALPHA=0.1; GAMMA=0.0; EPSILON=1.0; EPS_MIN=0.01; EPS_DECAY=1.0
for ep in range(3000):
    obs,_=env.reset(); s=disc(obs); total=0; done=False
    while not done:
        a = np.argmax(Q[s])                                  # siempre explotar
        obs2,r,done,trunc,_=env.step(a)
        s2=disc(obs2); done=done or trunc
        Q[s][a] = ALPHA*(r + GAMMA*np.max(Q[s2]) - Q[s][a])  # error aqui
        s=s2; total+=r
env.close()'''

ERRORES = [
    {
        "n": 1,
        "linea": "GAMMA = 0.0",
        "elemento": "Retorno (función de valor)",
        "problema": ("Con γ=0 el retorno se reduce a la recompensa inmediata "
                     "Gₜ = rₜ; el agente es totalmente miope y no propaga el "
                     "valor de estados futuros, por lo que no puede aprender que "
                     "ciertas acciones de hoy evitan la caída del poste mañana."),
        "correccion": "γ ≈ 0.99 (horizonte largo).",
    },
    {
        "n": 2,
        "linea": "a = np.argmax(Q[s])   # siempre explotar",
        "elemento": "Política / exploración",
        "problema": ("La acción se toma siempre de forma greedy sobre una Q-table "
                     "inicializada en ceros: el agente nunca explora y queda "
                     "atrapado en la primera acción, sin descubrir mejores "
                     "estrategias. No hay ε-greedy real (ε ni siquiera se usa)."),
        "correccion": "Selección ε-greedy usando EPSILON.",
    },
    {
        "n": 3,
        "linea": "Q[s][a] = ALPHA*(r + GAMMA*np.max(Q[s2]) - Q[s][a])",
        "elemento": "Función Q (regla de actualización)",
        "problema": ("Usa '=' en vez de '+=': asigna el incremento como nuevo "
                     "valor y BORRA el valor previo de Q[s,a]. La regla correcta "
                     "suma el incremento al valor acumulado; tal como está, Q "
                     "nunca acumula aprendizaje."),
        "correccion": "Q[s][a] += ALPHA*(r + GAMMA*np.max(Q[s2]) - Q[s][a]).",
    },
    {
        "n": 4,
        "linea": "EPS_DECAY = 1.0",
        "elemento": "Exploración (schedule de ε)",
        "problema": ("Con factor 1.0 ε nunca decae: si se usara ε-greedy, el "
                     "agente exploraría al 100 % para siempre y jamás explotaría "
                     "lo aprendido. Falta la transición exploración→explotación."),
        "correccion": "EPS_DECAY < 1 (p.ej. 0.995) con ε = max(ε_min, ε·decay).",
    },
]


def _stats(rewards):
    r = np.asarray(rewards, dtype=float)
    return {"promedio": float(r.mean()), "max": float(r.max()),
            "min": float(r.min()), "rewards": [float(x) for x in r]}


def train_broken(seed=RANDOM_STATE):
    """Entrena el agente ROTO replicando el código entregado tal cual.

    Returns (rewards, Q, disc): curva por episodio, Q-table final y discretizador.
    """
    env = gym.make(A_ENV_ID)
    disc, shape = make_discretizer(A_LIMITES, A_N_BINS)
    Q = np.zeros(list(shape) + [env.action_space.n])
    ALPHA, GAMMA = A_ALPHA, 0.0          # ← error 1
    rewards = []
    env.reset(seed=seed)
    for _ in range(A_EPISODES):
        obs, _ = env.reset()
        s = disc(obs); total = 0.0; done = False
        while not done:
            a = int(np.argmax(Q[s]))                          # ← error 2
            obs2, r, term, trunc, _ = env.step(a)
            s2 = disc(obs2); done = term or trunc
            Q[s][a] = ALPHA * (r + GAMMA * np.max(Q[s2]) - Q[s][a])   # ← error 3
            s = s2; total += r
        # ← error 4: no se actualiza ε (EPS_DECAY=1.0), de hecho ε no se usa.
        rewards.append(total)
    env.close()
    return rewards, Q, disc


def train_corrected(seed=RANDOM_STATE):
    """Entrena la versión CORREGIDA (mismos N_BINS y episodios; 4 errores resueltos).

    Returns (rewards, epsilons, agent, disc).
    """
    env = gym.make(A_ENV_ID)
    disc, shape = make_discretizer(A_LIMITES, A_N_BINS)
    agent = QLearningAgent(shape, env.action_space.n, alpha=A_ALPHA, gamma=A_GAMMA,
                           epsilon=A_EPSILON_INI, epsilon_min=A_EPSILON_MIN,
                           eps_decay=A_EPS_DECAY, seed=seed)
    rewards, epsilons = [], []
    env.reset(seed=seed)
    for _ in range(A_EPISODES):
        obs, _ = env.reset()
        s = disc(obs); total = 0.0; done = False
        while not done:
            a = agent.select_action(s)                        # ε-greedy real
            obs2, r, term, trunc, _ = env.step(a)
            s2 = disc(obs2); done = term or trunc
            agent.update(s, a, r, s2, term)                   # += y bootstrap correcto
            s = s2; total += r
        agent.decay_epsilon()                                 # ε decae
        rewards.append(total); epsilons.append(agent.epsilon)
    env.close()
    return rewards, epsilons, agent, disc


def _evaluate(policy_fn, episodes=A_EVAL_EPISODES, seed=RANDOM_STATE + 777):
    """Evalúa una política (sin exploración) en `episodes` episodios."""
    env = gym.make(A_ENV_ID)
    disc, _ = make_discretizer(A_LIMITES, A_N_BINS)
    env.reset(seed=seed)
    rewards = []
    for _ in range(episodes):
        obs, _ = env.reset()
        s = disc(obs); total = 0.0; done = False
        while not done:
            a = policy_fn(s)
            obs2, r, term, trunc, _ = env.step(a)
            s = disc(obs2); done = term or trunc; total += r
        rewards.append(total)
    env.close()
    return _stats(rewards)


def evaluate_broken(Q, episodes=A_EVAL_EPISODES):
    return _evaluate(lambda s: int(np.argmax(Q[s])), episodes)


def evaluate_corrected(agent, episodes=A_EVAL_EPISODES):
    return _evaluate(lambda s: agent.select_action(s, greedy=True), episodes)
