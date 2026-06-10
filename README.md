# Aprendizaje por Refuerzo — Q-Learning tabular en tres entornos

Ejercicio de aprendizaje por refuerzo resuelto íntegramente con **Q-Learning
tabular**. El mismo agente (motor compartido en `pipeline/common`) se aplica a
tres entornos distintos —las tres partes del enunciado—, cambiando solo la
discretización del estado y los hiperparámetros: el método es invariante, el
entorno es lo que varía.

## Contenido

- **Parte A — CartPole-v1 (diagnóstico):** se parte de un agente "roto" con
  cuatro errores conceptuales documentados (`pipeline/parte_a/diagnostico.py`),
  se corrige y se compara el desempeño del agente roto vs. el corregido.
- **Parte B — MountainCar-v0:** entorno de exploración difícil (recompensa
  dispersa). Se explora el espacio, se entrena el agente sobre el estado
  discretizado (posición, velocidad) y se evalúa la tasa de llegadas a la meta.
- **Parte C — Entorno propio (gestión energética de una batería solar):** MDP
  diseñado desde cero (sin Gymnasium) con `reset()` y `step(action)`. El estado
  combina nivel de batería, generación solar, demanda y franja horaria; el
  agente aprende cuándo cargar, descargar o vender energía a la red.
- **Curvas de aprendizaje** con media móvil (ventana 100, exigida por el
  enunciado), mapa de la función de valor y política aprendida legible.

## Estructura

```
.
├── main.py                       # Orquesta las tres partes de punta a punta (headless)
├── pipeline/
│   ├── common/                   # Motor compartido por las tres partes
│   │   ├── config.py             # Semilla, ventana de media móvil y rutas
│   │   ├── qlearning.py          # Agente Q-Learning tabular genérico
│   │   ├── discretization.py     # Discretización de estados continuos
│   │   └── plotting.py           # Helpers de visualización comunes
│   ├── parte_a/                  # CartPole-v1: diagnóstico agente roto vs. corregido
│   ├── parte_b/                  # MountainCar-v0: entrenamiento y evaluación
│   └── parte_c/                  # Entorno propio: gestión energética solar
├── notebooks/
│   └── informe_refuerzo.ipynb    # Análisis ejecutable en Jupyter
├── data/                         # Resumen de resultados (resultados.json; no versionado)
├── docs/figuras/                 # Figuras generadas por main.py (no versionadas)
└── requirements.txt
```

Cada parte vive en su propio paquete (`pipeline/parte_a|b|c`) con su `config.py`,
su lógica y sus `plots.py`. El agente `QLearningAgent` se reutiliza en las tres.

## Instalación

```bash
python -m venv venv
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate
pip install -r requirements.txt
```

## Uso

Ejecutar el pipeline completo (corre las tres partes, entrena los agentes, guarda
las figuras en `docs/figuras/` y un resumen en `data/resultados.json` para que el
notebook y el informe los consuman sin reentrenar):

```bash
python main.py
```

También se puede recorrer paso a paso en el notebook
`notebooks/informe_refuerzo.ipynb`.

## Reproducibilidad

Toda la aleatoriedad está fijada con `RANDOM_STATE = 42`
(`pipeline/common/config.py`) y las versiones de las dependencias están ancladas
en `requirements.txt`. Los artefactos derivados —las figuras y el
`resultados.json`— no se versionan: se regeneran de forma determinista al
ejecutar `python main.py`, produciendo siempre los mismos resultados.
