"""Agente Q-Learning tabular genérico.

Una sola clase, reutilizable por las tres partes del ejercicio (CartPole,
MountainCar y el entorno propio), parametrizada por la forma de la Q-table y el
número de acciones. Que el método sea el mismo en A, B y C demuestra que
Q-Learning es general: lo único que cambia es el entorno y sus hiperparámetros.

Implementa exploración ε-greedy con decaimiento y la regla de actualización
correcta de Q-Learning (off-policy):

    Q[s,a] ← Q[s,a] + α · (r + γ · maxₐ' Q[s',a'] − Q[s,a])

El término de bootstrap usa el máximo sobre las acciones del estado siguiente
(política greedy), por eso Q-Learning es off-policy. En un estado terminal real
no hay futuro, así que ese término se anula (done=True ⇒ best_next=0).
"""
from __future__ import annotations

import numpy as np


class QLearningAgent:
    """Q-Learning tabular con ε-greedy y decaimiento de ε.

    Parameters
    ----------
    q_shape : tuple[int, ...]
        Forma de la Q-table SIN el eje de acciones (p.ej. (10,10,10,10) para
        CartPole discretizado, (40,40) para MountainCar, (5,4,4,6) para la
        gestión energética).
    n_actions : int
        Número de acciones discretas.
    """

    def __init__(self, q_shape, n_actions, *, alpha, gamma,
                 epsilon=1.0, epsilon_min=0.01, eps_decay=0.995, seed=42):
        self.Q = np.zeros(tuple(q_shape) + (n_actions,), dtype=np.float64)
        self.n_actions = int(n_actions)
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.epsilon = float(epsilon)
        self.epsilon_min = float(epsilon_min)
        self.eps_decay = float(eps_decay)
        self.rng = np.random.default_rng(seed)

    def select_action(self, state, *, greedy=False):
        """Acción ε-greedy. Con greedy=True (evaluación) siempre explota."""
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.Q[state]))

    def update(self, state, action, reward, next_state, done):
        """Actualización de Q-Learning. Suma el incremento al valor previo
        (regla correcta) y anula el bootstrap si el estado siguiente es terminal."""
        best_next = 0.0 if done else float(np.max(self.Q[next_state]))
        td_target = reward + self.gamma * best_next
        self.Q[state][action] += self.alpha * (td_target - self.Q[state][action])

    def decay_epsilon(self):
        """Reduce ε de forma multiplicativa hasta el piso epsilon_min."""
        self.epsilon = max(self.epsilon_min, self.epsilon * self.eps_decay)

    @property
    def n_entradas(self) -> int:
        """Número total de entradas de la Q-table (estados × acciones)."""
        return int(self.Q.size)
