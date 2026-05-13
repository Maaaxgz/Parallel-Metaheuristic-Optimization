import multiprocessing as mp
import time
import csv
import sys
import os
from itertools import product

# Asegurar imports desde la raíz del proyecto
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from functions.benchmark_functions import FUNCTIONS
from runner.experiment_runner import (
    ALGORITHMS, DIMS, INITS, N_RUNS, MAX_ITER, POP_SIZE,
    _run_single, _build_result_row,
)
from concurrency.worker import Task
from concurrency.parallel_runner import run_parallel, run_sequential


# Configuraciones de workers a evaluar (requerido por el PDF)
WORKER_CONFIGS = [1, 2, 4, 8]


def _build_tasks() -> list:
    """Construye la lista completa de tareas del experimento."""
    return [
        (Task(i, algo_name, func_name, n_dims, init_method), ALGORITHMS[algo_name])
        for i, (algo_name, func_name, n_dims, init_method)
        in enumerate(product(ALGORITHMS.keys(), FUNCTIONS.keys(), DIMS, INITS))
    ]


def measure_sequential() -> float:
    """
    Mide el tiempo de ejecución de la versión secuencial.

    Returns:
        Tiempo en segundos.
    """
    tasks = _build_tasks()
    start = time.perf_counter()
    for args in tasks:
        _run_single(args)
    return time.perf_counter() - start


def measure_parallel(n_workers: int) -> float:
    """
    Mide el tiempo de ejecución de la versión paralela con n_workers procesos.

    Args:
        n_workers: Número de procesos worker.

    Returns:
        Tiempo en segundos.
    """
    tasks = _build_tasks()
    start = time.perf_counter()

    with mp.Pool(processes=n_workers) as pool:
        list(pool.imap_unordered(_run_single, tasks))

    return time.perf_counter() - start


def run_speedup_benchmark(
    output_csv: str = "speedup_results.csv",
) -> list[dict]:
    """
    Ejecuta el benchmark completo de speedup midiendo tiempos secuencial
    y paralelo para 1, 2, 4 y 8 workers.

    Calcula:
        Speedup(n) = T(secuencial) / T(paralelo con n workers)
        Eficiencia(n) = Speedup(n) / n

    La eficiencia ideal es 1.0 (100%). En la práctica es menor debido al
    overhead de comunicación entre procesos (Ley de Amdahl).

    Args:
        output_csv: Ruta del CSV de salida con resultados del benchmark.

    Returns:
        Lista de diccionarios con métricas por configuración de workers.
    """
    results = []

    print(f"\n{'='*60}")
    print(f"  BENCHMARK DE SPEEDUP")
    print(f"{'='*60}")
    print(f"  Workers a evaluar: {WORKER_CONFIGS}")
    print(f"  CPUs disponibles:  {mp.cpu_count()}")
    print(f"{'='*60}\n")

    # --- Medir versión secuencial ---
    print("  Midiendo versión secuencial...", end=" ", flush=True)
    t_sequential = measure_sequential()
    print(f"{t_sequential:.2f}s")

    # --- Medir versión paralela para cada configuración de workers ---
    for n_workers in WORKER_CONFIGS:
        # Si se piden más workers de los disponibles, usar los disponibles
        effective_workers = min(n_workers, mp.cpu_count())

        print(f"  Midiendo {n_workers} workers (efectivos: {effective_workers})...", end=" ", flush=True)
        t_parallel = measure_parallel(effective_workers)
        print(f"{t_parallel:.2f}s")

        speedup    = t_sequential / t_parallel
        efficiency = speedup / effective_workers

        results.append({
            "n_workers":         n_workers,
            "effective_workers": effective_workers,
            "t_sequential":      round(t_sequential, 4),
            "t_parallel":        round(t_parallel, 4),
            "speedup":           round(speedup, 4),
            "efficiency":        round(efficiency, 4),
        })

    # --- Guardar CSV ---
    _save_speedup_csv(results, output_csv)

    # --- Imprimir tabla en consola ---
    _print_speedup_table(results, t_sequential, output_csv)

    return results


def _save_speedup_csv(results: list[dict], path: str) -> None:
    """Guarda los resultados del benchmark en un CSV."""
    fieldnames = [
        "n_workers", "effective_workers",
        "t_sequential", "t_parallel",
        "speedup", "efficiency",
    ]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def _print_speedup_table(
    results: list[dict],
    t_sequential: float,
    csv_path: str,
) -> None:
    """Imprime la tabla de speedup formateada en consola."""
    print(f"\n{'='*60}")
    print(f"  TABLA DE SPEEDUP")
    print(f"  T(secuencial) = {t_sequential:.2f}s")
    print(f"{'='*60}")
    print(f"  {'Workers':>8} {'T(paralelo)':>12} {'Speedup':>10} {'Eficiencia':>12}")
    print(f"  {'-'*50}")

    for r in results:
        # Indicar si se usaron menos workers de los pedidos
        workers_label = str(r["n_workers"])
        if r["effective_workers"] < r["n_workers"]:
            workers_label += f"→{r['effective_workers']}"

        print(
            f"  {workers_label:>8} "
            f"{r['t_parallel']:>11.2f}s "
            f"{r['speedup']:>10.4f} "
            f"{r['efficiency']:>11.4f}"
        )

    print(f"\n  CSV guardado: {csv_path}")
    print(f"{'='*60}")
    print(f"\n  Nota: Eficiencia ideal = 1.0. Valores menores reflejan")
    print(f"  overhead de comunicación entre procesos (Ley de Amdahl).")
    