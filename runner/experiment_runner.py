import numpy as np
import csv
import time
import multiprocessing as mp
from itertools import product
from dataclasses import dataclass

from functions.benchmark_functions import FUNCTIONS, FUNCTION_BOUNDS, FUNCTION_OPTIMA
from metrics.metrics import compute_metrics

# Umbrales de exito por funcion para la metrica SB
SB_THRESHOLDS = {
    "sphere":    1e-4,
    "rastrigin": 1e-2,
    "peaks":     1e-1,   # umbral empirico, ver nota en benchmark_functions.py
    "ackley":    1e-4,
}

# Importar todos los algoritmos
from algorithms.random_search       import RandomSearch
from algorithms.hill_climbing       import HillClimbing
from algorithms.local_search        import LocalSearch
from algorithms.hs                  import HarmonySearch
from algorithms.ga                  import GeneticAlgorithm
from algorithms.pso                 import PSO
from algorithms.abc                 import ABC
from algorithms.fa                  import FireflyAlgorithm
from algorithms.aco                 import ACO
from algorithms.de                  import DifferentialEvolution
from algorithms.sa                  import SimulatedAnnealing

# Registro de algoritmos: (nombre legible, clase)
ALGORITHMS = {
    "Random Search":       RandomSearch,
    "Hill Climbing":       HillClimbing,
    "Local Search":        LocalSearch,
    "Harmony Search":      HarmonySearch,
    "Genetic Algorithm":   GeneticAlgorithm,
    "PSO":                 PSO,
    "ABC":                 ABC,
    "Firefly":             FireflyAlgorithm,
    "ACO":                 ACO,
    "DE":                  DifferentialEvolution,
    "Simulated Annealing": SimulatedAnnealing,
}

# Configuracion global del experimento
N_RUNS   = 30
MAX_ITER = 500
POP_SIZE = 30
DIMS     = [3, 10, 20]
INITS    = ["uniform", "lhs"]


@dataclass
class ExperimentConfig:
    """Representa una combinacion unica de experimento."""
    algo_name:  str
    func_name:  str
    n_dims:     int
    init_method: str


def _run_single(args: tuple) -> tuple[ExperimentConfig, list[float]]:
    """
    Ejecuta N_RUNS corridas para una configuracion dada.
    Funcion standalone necesaria para compatibilidad con multiprocessing.

    Returns:
        (config, best_values) donde best_values tiene N_RUNS elementos.
    """
    config, algo_class = args
    lb, ub = FUNCTION_BOUNDS[config.func_name]
    fn     = FUNCTIONS[config.func_name]

    best_values = []
    for run_idx in range(N_RUNS):
        algo = algo_class(
            fn,
            config.n_dims,
            lb, ub,
            pop_size    = POP_SIZE,
            max_iter    = MAX_ITER,
            init_method = config.init_method,
            seed        = run_idx,
        )
        best_values.append(algo.run())

    return config, best_values


def run_experiments(
    output_csv: str = "results.csv",
    parallel:   bool = True,
    n_workers:  int | None = None,
) -> list[dict]:
    """
    Ejecuta todos los experimentos y guarda los resultados en CSV.

    Args:
        output_csv: Ruta del archivo CSV de salida.
        parallel:   Si True, usa multiprocessing para paralelizar.
        n_workers:  Numero de procesos paralelos. None = usar todos los nucleos.

    Returns:
        Lista de diccionarios con los resultados de cada configuracion.
    """
    # Construir todas las combinaciones de experimentos
    configs = [
        (ExperimentConfig(algo_name, func_name, n_dims, init_method),
         ALGORITHMS[algo_name])
        for algo_name, func_name, n_dims, init_method
        in product(ALGORITHMS.keys(), FUNCTIONS.keys(), DIMS, INITS)
    ]

    total    = len(configs)
    results  = []
    start_ts = time.time()

    print(f"\n{'='*70}")
    print(f"  EXPERIMENTO DE ALGORITMOS METAHEURiSTICOS")
    print(f"{'='*70}")
    print(f"  Algoritmos:     {len(ALGORITHMS)}")
    print(f"  Funciones:      {len(FUNCTIONS)}")
    print(f"  Dimensiones:    {DIMS}")
    print(f"  Inicializadores:{INITS}")
    print(f"  Corridas/config:{N_RUNS}")
    print(f"  Total configs:  {total}")
    print(f"  Paralelo:       {parallel}")
    print(f"{'='*70}\n")

    if parallel:
        workers = n_workers or mp.cpu_count()
        print(f"  Usando {workers} procesos paralelos...\n")
        with mp.Pool(processes=workers) as pool:
            for i, (config, best_values) in enumerate(
                pool.imap_unordered(_run_single, configs), start=1
            ):
                row = _build_result_row(config, best_values)
                results.append(row)
                _print_progress(i, total, row, start_ts)
    else:
        for i, args in enumerate(configs, start=1):
            config, best_values = _run_single(args)
            row = _build_result_row(config, best_values)
            results.append(row)
            _print_progress(i, total, row, start_ts)

    # Ordenar resultados para salida consistente
    results.sort(key=lambda r: (
        r["algorithm"], r["function"], r["dimensions"], r["init_method"]
    ))

    _save_csv(results, output_csv)
    _print_summary(results, time.time() - start_ts, output_csv)

    return results


def _build_result_row(config: ExperimentConfig, best_values: list[float]) -> dict:
    """Calcula metricas y construye el diccionario de resultado."""
    threshold = SB_THRESHOLDS[config.func_name]
    metrics   = compute_metrics(best_values, threshold)
    return {
        "algorithm":  config.algo_name,
        "function":   config.func_name,
        "dimensions": config.n_dims,
        "init_method": config.init_method,
        "AB":         metrics["AB"],
        "MD":         metrics["MD"],
        "SB":         metrics["SB"],
        "best_overall": min(best_values),
        "worst_overall": max(best_values),
    }


def _print_progress(
    i: int, total: int, row: dict, start_ts: float
) -> None:
    """Imprime una linea de progreso por cada configuracion completada."""
    elapsed  = time.time() - start_ts
    eta      = (elapsed / i) * (total - i) if i > 0 else 0
    pct      = i / total * 100
    print(
        f"  [{i:4d}/{total}] {pct:5.1f}% | "
        f"{row['algorithm']:20s} | {row['function']:9s} | "
        f"n={row['dimensions']:2d} | {row['init_method']:7s} | "
        f"AB={row['AB']:.4f} MD={row['MD']:.4f} SB={row['SB']:6.2f}% | "
        f"ETA: {eta:5.0f}s"
    )


def _save_csv(results: list[dict], path: str) -> None:
    """Guarda los resultados en un archivo CSV."""
    fieldnames = [
        "algorithm", "function", "dimensions", "init_method",
        "AB", "MD", "SB", "best_overall", "worst_overall",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def _print_summary(results: list[dict], elapsed: float, csv_path: str) -> None:
    """Imprime tabla resumen agrupada por funcion y dimension."""
    print(f"\n{'='*70}")
    print(f"  RESUMEN DE RESULTADOS")
    print(f"  Tiempo total: {elapsed:.1f}s ({elapsed/60:.1f} min)")
    print(f"  CSV guardado: {csv_path}")
    print(f"{'='*70}")

    for func_name in FUNCTIONS.keys():
        for n_dims in DIMS:
            print(f"\n  Funcion: {func_name.upper()} | Dimensiones: {n_dims}")
            print(f"  {'Algoritmo':20s} {'Init':7s} {'AB':>12s} {'MD':>12s} {'SB':>8s}")
            print(f"  {'-'*65}")
            subset = [
                r for r in results
                if r["function"] == func_name and r["dimensions"] == n_dims
            ]
            # Ordenar por AB ascendente para ver el ranking
            subset.sort(key=lambda r: r["AB"])
            for r in subset:
                print(
                    f"  {r['algorithm']:20s} {r['init_method']:7s} "
                    f"{r['AB']:>12.6f} {r['MD']:>12.6f} {r['SB']:>7.2f}%"
                )
                