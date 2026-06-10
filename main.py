"""Punto de entrada del Ejercicio 3 — Aprendizaje por Refuerzo.

Corre las tres partes de punta a punta (headless), genera las figuras en
docs/figuras/ y guarda un resumen en data/resultados.json para que el notebook y
el informe los consuman sin reentrenar.

    Parte A — CartPole: agente roto vs corregido + evaluación.
    Parte B — MountainCar-v0: exploración, entrenamiento (~15 000 ep.), evaluación.
    Parte C — Entorno propio (gestión energética de batería solar): entreno + demo.

Cada parte vive en su propio paquete (pipeline/parte_a|b|c); el motor común
(agente Q-Learning, discretización, ploteo) está en pipeline/common.

Uso:  python main.py
"""
from __future__ import annotations

import json
import sys
import time

# La consola de Windows usa cp1252 por defecto y no puede imprimir ε, —, ·, etc.
# Forzamos UTF-8 en la salida para que el pipeline corra igual en cualquier shell.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from pipeline.common import config, plotting as cplt
from pipeline.parte_a import config as cfg_a, diagnostico as A, plots as plt_a
from pipeline.parte_b import config as cfg_b, mountaincar as B, plots as plt_b
from pipeline.parte_c import config as cfg_c, gestion_energetica as Cc, plots as plt_c


def _fmt(stats):
    return (f"promedio={stats['promedio']:.1f}  máx={stats['max']:.1f}  "
            f"mín={stats['min']:.1f}")


def main() -> None:
    t0 = time.time()
    config.FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    resultados = {}

    # ── Parte A ───────────────────────────────────────────────────────────────
    print("\n[Parte A] CartPole — diagnóstico del agente roto")
    print("  · Los 4 errores conceptuales del código entregado:")
    for e in A.ERRORES:
        print(f"    {e['n']}. [{e['elemento']}] {e['linea']}")
    print("  · Entrenando agente ROTO…")
    broken_rewards, Q_broken, _ = A.train_broken()
    print("  · Entrenando agente CORREGIDO…")
    corr_rewards, epsilons, agent_corr, _ = A.train_corrected()
    fig_a = plt_a.plot_broken_vs_corrected(broken_rewards, corr_rewards)
    print(f"    figura → {fig_a.relative_to(config.ROOT)}")
    eval_broken = A.evaluate_broken(Q_broken)
    eval_corr = A.evaluate_corrected(agent_corr)
    print("  · Evaluación (20 ep., sin exploración):")
    print(f"      roto      → {_fmt(eval_broken)}")
    print(f"      corregido → {_fmt(eval_corr)}")
    resultados["parte_a"] = {
        "errores": A.ERRORES,
        "eval_roto": {k: eval_broken[k] for k in ("promedio", "max", "min")},
        "eval_corregido": {k: eval_corr[k] for k in ("promedio", "max", "min")},
        "episodios": cfg_a.A_EPISODES,
        "n_bins": cfg_a.A_N_BINS,
    }

    # ── Parte B ───────────────────────────────────────────────────────────────
    print("\n[Parte B] MountainCar-v0")
    info = B.explore()
    print(f"  · Observación: {info['obs_space']}  |  Acción: {info['act_space']}")
    print(f"  · Agente aleatorio ({cfg_b.B_RANDOM_EPISODES} ep.): "
          f"recompensa media {info['random_mean']:.1f}, "
          f"llegadas a meta {info['random_llegadas_meta']}")
    print(f"  · Entrenando Q-Learning ({cfg_b.B_EPISODES} episodios)…")
    b_rewards, agent_b, disc_b, shape_b, limites_b = B.train()
    fig_b1 = cplt.plot_learning_curve(
        b_rewards, "parteB_mountaincar.png",
        "Parte B — MountainCar: curva de aprendizaje", color="#b9770e")
    fig_b2 = plt_b.plot_mountaincar_value(agent_b, limites_b)
    print(f"    figuras → {fig_b1.relative_to(config.ROOT)}, "
          f"{fig_b2.relative_to(config.ROOT)}")
    eval_b = B.evaluate(agent_b, disc_b)
    print(f"  · Evaluación (20 ep.): {_fmt(eval_b)}  | "
          f"llegadas a meta {eval_b['llegadas_meta']}/{eval_b['episodios']} "
          f"({eval_b['tasa_exito']*100:.0f}%)")
    resultados["parte_b"] = {
        "obs_space": info["obs_space"], "act_space": info["act_space"],
        "random_mean": info["random_mean"],
        "random_rewards": info["random_rewards"],
        "n_bins": cfg_b.B_N_BINS, "q_entradas": agent_b.n_entradas,
        "q_shape": list(agent_b.Q.shape), "episodios": cfg_b.B_EPISODES,
        "gamma": cfg_b.B_GAMMA,
        "eval": {k: eval_b[k] for k in ("promedio", "max", "min",
                                        "llegadas_meta", "episodios", "tasa_exito")},
    }

    # ── Parte C ───────────────────────────────────────────────────────────────
    print("\n[Parte C] Entorno propio — gestión energética de batería solar")
    print(f"  · Entrenando Q-Learning ({cfg_c.C_EPISODES} episodios = días)…")
    c_rewards, agent_c, _ = Cc.train()
    fig_c = plt_c.plot_curva_y_politica(c_rewards, agent_c)
    print(f"    figura → {fig_c.relative_to(config.ROOT)}")
    eval_c = Cc.evaluate(agent_c)
    print(f"  · Evaluación ({cfg_c.C_EVAL_EPISODES} días): {_fmt(eval_c)}  | "
          f"cobertura demanda {eval_c['cobertura_demanda']*100:.0f}%  | "
          f"red {eval_c['energia_red']:.1f} kWh/día  | "
          f"solar desperdiciada {eval_c['solar_desperdiciada']:.1f} kWh/día")
    politica = Cc.politica_legible(agent_c)
    print("  · Política aprendida (franja → acción greedy, batería a nivel medio):")
    for franja, acc in politica.items():
        print(f"      {franja:<10} → {acc}")
    demo = Cc.run_episode_verbose(agent_c)
    print("  · Demo en vivo (un día, política greedy):")
    for f in demo["traza"]:
        print(f"      {f['franja']:<10} solar={f['solar']:>5} demanda={f['demanda']:>5} "
              f"SoC {f['soc_ini']:>5}→{f['soc_fin']:<5} | {f['accion']:<16} "
              f"r={f['recompensa']:+.2f}")
    print(f"      recompensa total del día: {demo['total']:.2f}")
    resultados["parte_c"] = {
        "franjas": cfg_c.C_FRANJAS, "acciones": cfg_c.C_ACCIONES,
        "episodios": cfg_c.C_EPISODES, "gamma": cfg_c.C_GAMMA,
        "q_shape": list(agent_c.Q.shape), "q_entradas": agent_c.n_entradas,
        "politica_aprendida": politica,
        "politica_matriz": Cc.politica_matriz(agent_c),
        "eval": {k: eval_c[k] for k in ("promedio", "max", "min",
                                        "cobertura_demanda", "energia_red",
                                        "solar_desperdiciada")},
        "demo_total": demo["total"], "demo_traza": demo["traza"],
    }

    # ── Guardar resumen ─────────────────────────────────────────────────────────
    with open(config.RESULTADOS_JSON, "w", encoding="utf-8") as f:
        json.dump(resultados, f, ensure_ascii=False, indent=2)
    print(f"\n✓ Pipeline completado en {time.time()-t0:.0f}s. "
          f"Resumen → {config.RESULTADOS_JSON.relative_to(config.ROOT)}")


if __name__ == "__main__":
    main()
