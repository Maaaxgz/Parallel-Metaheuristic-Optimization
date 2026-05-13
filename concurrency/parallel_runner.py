import multiprocessing as mp
import time
from itertools import product

from functions.benchmark_functions import FUNCTIONS
from runner.experiment_runner import ALGORITHMS, DIMS, INITS, N_RUNS, MAX_ITER, POP_SIZE
from runner.experiment_runner import _print_summary
from concurrency.worker import Task, worker_process
from concurrency.coordinator import coordinator_process


def run_parallel(
    output_csv:  str = "results_parallel.csv",
    n_workers:   int | None = None,
) -> list[dict]:
    """
    Ejecuta todos los experimentos usando el patrón Producer-Consumer.

    Mecanismos de sincronización utilizados:
        - mp.Queue (task_queue):   Canal de comunicación del proceso principal
                                   hacia los workers. Contiene objetos Task.
        - mp.Queue (result_queue): Canal de comunicación de workers hacia el
                                   coordinador. Contiene objetos Result.
        - mp.Lock (csv_lock):      Garantiza acceso exclusivo al archivo CSV.
                                   Previene race conditions en escritura.
        - mp.Semaphore:            Limita cuántos workers ejecutan trabajo
                                   pesado simultáneamente.
        - mp.Event (stop_event):   Señal de terminación broadcast a todos
                                   los workers cuando el experimento termina.

    Args:
        output_csv: Ruta del CSV de salida.
        n_workers:  Número de procesos worker. None = núcleos disponibles.

    Returns:
        Lista de diccionarios con resultados de todas las configuraciones.
    """
    n_workers  = n_workers or mp.cpu_count()
    start_time = time.time()

    # --- Construir lista de tareas ---
    tasks = [
        Task(
            task_id     = i,
            algo_name   = algo_name,
            func_name   = func_name,
            n_dims      = n_dims,
            init_method = init_method,
        )
        for i, (algo_name, func_name, n_dims, init_method)
        in enumerate(product(ALGORITHMS.keys(), FUNCTIONS.keys(), DIMS, INITS))
    ]
    total_tasks = len(tasks)

    # --- Inicializar primitivas de sincronización ---
    task_queue   = mp.Queue()   # workers leen de aquí
    result_queue = mp.Queue()   # workers escriben aquí
    csv_lock     = mp.Lock()    # acceso exclusivo al CSV
    semaphore    = mp.Semaphore(n_workers)  # limita concurrencia
    stop_event   = mp.Event()   # señal de terminación

    # --- Imprimir encabezado ---
    print(f"\n{'='*70}")
    print(f"  EXPERIMENTO PARALELO — PRODUCER/CONSUMER")
    print(f"{'='*70}")
    print(f"  Workers:        {n_workers}")
    print(f"  Total tareas:   {total_tasks}")
    print(f"  Corridas/tarea: {N_RUNS}")
    print(f"  Mecanismos:     Queue × 2 | Lock | Semaphore | Event")
    print(f"{'='*70}\n")

    # --- Llenar task_queue con todas las tareas (Producer) ---
    for task in tasks:
        task_queue.put(task)

    # Agregar señales de terminación (poison pills) — una por worker
    for _ in range(n_workers):
        task_queue.put(None)

    # --- Lanzar procesos worker ---
    workers = []
    for _ in range(n_workers):
        p = mp.Process(
            target = worker_process,
            args   = (
                task_queue,
                result_queue,
                semaphore,
                stop_event,
                N_RUNS,
                MAX_ITER,
                POP_SIZE,
            ),
        )
        p.start()
        workers.append(p)
        print(f"  Worker lanzado: PID={p.pid}")

    print()

    # --- Coordinador: recolecta resultados y escribe CSV (Consumer) ---
    # Corre en el proceso principal para acceso directo a consola
    results = coordinator_process(
        result_queue = result_queue,
        csv_lock     = csv_lock,
        total_tasks  = total_tasks,
        output_csv   = output_csv,
        start_time   = start_time,
    )

    # --- Señalar terminación y esperar workers ---
    stop_event.set()
    for p in workers:
        p.join()

    # --- Ordenar y mostrar resumen final ---
    results.sort(key=lambda r: (
        r["algorithm"], r["function"], r["dimensions"], r["init_method"]
    ))
    _print_summary(results, time.time() - start_time, output_csv)

    return results


def run_sequential(
    output_csv: str = "results_sequential.csv",
) -> list[dict]:
    """
    Ejecuta todos los experimentos de forma secuencial (un hilo, un proceso).
    Versión de referencia para calcular speedup vs run_parallel().

    Returns:
        Lista de diccionarios con resultados de todas las configuraciones.
    """
    from runner.experiment_runner import run_experiments
    return run_experiments(output_csv=output_csv, parallel=False)
