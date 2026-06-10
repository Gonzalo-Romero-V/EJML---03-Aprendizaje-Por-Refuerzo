"""Pipeline del Ejercicio 3 — Aprendizaje por Refuerzo.

Organizado en tres bloques independientes (las tres partes del enunciado), más
un paquete `common/` con el motor compartido:

    common/   → configuración global, agente Q-Learning genérico, discretización,
                helpers de ploteo (media móvil, guardado).
    parte_a/  → diagnóstico del agente roto en CartPole-v1.
    parte_b/  → Q-Learning en MountainCar-v0.
    parte_c/  → entorno propio: gestión energética de una batería solar.

El agente `QLearningAgent` vive en `common/` y se reutiliza en las tres partes
(invariante de diseño: el método es el mismo, cambia el entorno).
"""
