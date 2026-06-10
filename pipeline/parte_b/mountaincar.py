"""Parte B — MountainCar-v0.

MountainCar entrega recompensa -1 en cada paso hasta alcanzar la meta (posición
≥ 0.5), lo que vuelve la exploración mucho más difícil que en CartPole. Este
módulo explora el entorno con un agente aleatorio, entrena Q-Learning tabular
sobre el estado discretizado (posición, velocidad) y evalúa cuántas veces el
agente llega realmente a la meta.
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np

from ..common.config import RANDOM_STATE
from ..common.discretization import make_discretizer
from ..common.qlearning import QLearningAgent
from .config import (B_ALPHA, B_ENV_ID, B_EPISODES, B_EPS_DECAY, B_EPSILON_INI,
                     B_EPSILON_MIN, B_EVAL_EPISODES, B_GAMMA, B_N_BINS,
                     B_RANDOM_EPISODES)

GOAL_POSITION = 0.5   # MountainCar: terminación = llegar a la cima derecha


def _limites(env):
    low = env.observation_space.low
    high = env.observation_space.high
    return list(zip([float(x) for x in low], [float(x) for x in high]))


def explore(seed=RANDOM_STATE):
    """Explora el entorno: espacios e información, y `B_RANDOM_EPISODES` episodios
    de un agente aleatorio (recompensa típica)."""
    env = gym.make(B_ENV_ID)
    info = {
        "obs_space": str(env.observation_space),
        "obs_low": [float(x) for x in env.observation_space.low],
        "obs_high": [float(x) for x in env.observation_space.high],
        "act_space": str(env.action_space),
        "n_acciones": int(env.action_space.n),
    }
    env.reset(seed=seed)
    env.action_space.seed(seed)
    rews, llegadas = [], 0
    for _ in range(B_RANDOM_EPISODES):
        obs, _ = env.reset(); total = 0.0; done = False
        while not done:
            obs2, r, term, trunc, _ = env.step(env.action_space.sample())
            done = term or trunc; total += r
            if term:
                llegadas += 1
        rews.append(total)
    env.close()
    info["random_rewards"] = [float(x) for x in rews]
    info["random_mean"] = float(np.mean(rews))
    info["random_llegadas_meta"] = int(llegadas)
    return info


def train(seed=RANDOM_STATE):
    """Entrena Q-Learning en MountainCar por B_EPISODES episodios.

    Returns (rewards, agent, disc, shape, limites).
    """
    env = gym.make(B_ENV_ID)
    limites = _limites(env)
    disc, shape = make_discretizer(limites, B_N_BINS)
    agent = QLearningAgent(shape, env.action_space.n, alpha=B_ALPHA, gamma=B_GAMMA,
                           epsilon=B_EPSILON_INI, epsilon_min=B_EPSILON_MIN,
                           eps_decay=B_EPS_DECAY, seed=seed)
    rewards = []
    env.reset(seed=seed)
    for _ in range(B_EPISODES):
        obs, _ = env.reset()
        s = disc(obs); total = 0.0; done = False
        while not done:
            a = agent.select_action(s)
            obs2, r, term, trunc, _ = env.step(a)
            s2 = disc(obs2); done = term or trunc
            agent.update(s, a, r, s2, term)
            s = s2; total += r
        agent.decay_epsilon()
        rewards.append(total)
    env.close()
    return rewards, agent, disc, shape, limites


def evaluate(agent, disc, episodes=B_EVAL_EPISODES, seed=RANDOM_STATE + 777):
    """Evalúa la política greedy: recompensa y tasa de llegada a la meta."""
    env = gym.make(B_ENV_ID)
    env.reset(seed=seed)
    rewards, llegadas = [], 0
    for _ in range(episodes):
        obs, _ = env.reset()
        s = disc(obs); total = 0.0; done = False
        while not done:
            a = agent.select_action(s, greedy=True)
            obs2, r, term, trunc, _ = env.step(a)
            s = disc(obs2); done = term or trunc; total += r
            if term:
                llegadas += 1
        rewards.append(total)
    env.close()
    r = np.asarray(rewards, dtype=float)
    return {"promedio": float(r.mean()), "max": float(r.max()), "min": float(r.min()),
            "llegadas_meta": int(llegadas), "episodios": int(episodes),
            "tasa_exito": float(llegadas / episodes), "rewards": [float(x) for x in r]}
