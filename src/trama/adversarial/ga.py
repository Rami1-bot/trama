"""FASE 3 · Prueba adversaria con algoritmo genético (DEAP).

Idea: un "estafador evolutivo" modifica los anillos de fraude para bajar su índice de riesgo.
Las variantes que logran evadir a TRAMA se agregan al entrenamiento y se repite el ciclo.
El resultado clave es el gráfico de la "carrera armamentista": % de evasión por ronda.

Genoma de un anillo (cada gen con su rango):
  ids_per_device   1 .. 8     cuántas identidades comparten un dispositivo
  window_days      1 .. 60    en cuántos días se reparten las solicitudes
  camouflage_rate  0 .. 0.9   proporción de vínculos hacia clientes limpios
  cross_refs       0 .. 1     1 = referencias en círculo, 0 = sin referencias cruzadas
  new_identity     0 .. 1     proporción de teléfonos o dispositivos recién creados

Aptitud (a minimizar):  índice de riesgo del caso
  + penalización si el fraude "deja de ser rentable" (menos de 4 solicitudes o ventana > 45 días).

Instalar:  pip install -e ".[ga]"
"""

from __future__ import annotations

import random
from dataclasses import dataclass

GENES = {
    "ids_per_device": (1, 8),
    "window_days": (1, 60),
    "camouflage_rate": (0.0, 0.9),
    "cross_refs": (0.0, 1.0),
    "new_identity": (0.0, 1.0),
}


@dataclass
class GAConfig:
    population: int = 50
    generations: int = 30
    crossover_prob: float = 0.7
    mutation_prob: float = 0.2
    seed: int = 42


def random_genome(rng: random.Random) -> list[float]:
    return [rng.uniform(lo, hi) for lo, hi in GENES.values()]


def decode(genome: list[float]) -> dict:
    out = {}
    for (name, (lo, hi)), value in zip(GENES.items(), genome):
        value = min(max(value, lo), hi)
        out[name] = round(value) if isinstance(lo, int) else value
    return out


def fitness(genome: list[float], scorer) -> tuple[float]:
    """scorer(params) -> índice de riesgo del anillo generado con esos parámetros.

    TODO (Fase 3): implementar `scorer` así:
      1. Generar un anillo con `decode(genome)` sobre la población base ya generada.
      2. Pasar la población por clean → build (o una versión incremental solo del subgrafo).
      3. Devolver el risk_index del caso que contiene al anillo.
    """
    params = decode(genome)
    risk = scorer(params)
    penalty = 0.0
    if params["window_days"] > 45:
        penalty += 50  # demasiado lento: deja de ser rentable
    return (risk + penalty,)


def run(scorer, cfg: GAConfig | None = None):
    """Evoluciona anillos que intentan evadir a TRAMA. Devuelve (población final, historial)."""
    from deap import algorithms, base, creator, tools

    cfg = cfg or GAConfig()
    rng = random.Random(cfg.seed)
    if not hasattr(creator, "FitnessMin"):
        creator.create("FitnessMin", base.Fitness, weights=(-1.0,))
        creator.create("Individual", list, fitness=creator.FitnessMin)

    tb = base.Toolbox()
    tb.register("individual", tools.initIterate, creator.Individual, lambda: random_genome(rng))
    tb.register("population", tools.initRepeat, list, tb.individual)
    tb.register("evaluate", fitness, scorer=scorer)
    tb.register("mate", tools.cxBlend, alpha=0.3)
    tb.register("mutate", tools.mutGaussian, mu=0, sigma=0.5, indpb=0.3)
    tb.register("select", tools.selTournament, tournsize=3)

    pop = tb.population(n=cfg.population)
    stats = tools.Statistics(lambda ind: ind.fitness.values[0])
    stats.register("min", min)
    stats.register("avg", lambda xs: sum(xs) / len(xs))
    pop, log = algorithms.eaSimple(pop, tb, cfg.crossover_prob, cfg.mutation_prob,
                                   cfg.generations, stats=stats, verbose=False)
    return pop, log


# TODO (Fase 3): arms_race(rounds=5) → por cada ronda: run(), tomar los anillos que evaden
# (risk_index < umbral), agregarlos al entrenamiento, reentrenar el modelo de la Fase 2,
# y registrar el % de evasión. Guardar el historial en data/gold/arms_race.json.
