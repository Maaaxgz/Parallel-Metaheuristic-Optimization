import multiprocessing as mp
import csv
import time
import os
from typing import Any
from concurrency.worker import Result


def coordinator_process(
    result_queue: mp.Queue,
    csv_lock:     Any,
    total_tasks:  int,
    output_csv:   str,
    start_time:   float,
) -> list[dict]:
    """
    Proceso coordinador. Responsabilidades:

    1. Escuchar result_queue hasta recibir todos los resultados esperados.
    2. Usar csv_lock para garantizar acceso exclusivo al archivo CSV
       (evita race conditions si múltiples procesos intentaran escribir).
    3. Imprimir progreso en consola.
    4. Retornar lista de resultados al proceso principal.

    El coordinador es el único proceso que escribe en el CSV — esto
    elimina la necesidad de sincronización adicional para el archivo.

    Args:
        result_queue: Cola de entrada con objetos Result de los workers.
        csv_lock:     Lock para acceso exclusivo al CSV.
        total_tasks:  Número total de tareas esperadas.
        output_csv:   Ruta del archivo CSV de salida.
        start_time:   Timestamp de inicio del experimento.

    Returns:
        Lista de diccionarios con todos los resultados.
    """
    results     = []
    received    = 0
    errors      = 0

    # Inicializar CSV con encabezados (acceso exclusivo via lock)
    _init_csv(output_csv, csv_lock)

    while received < total_tasks:
        # Esperar resultado del siguiente worker
        result: Result = result_queue.get()
        received += 1

        if result.error:
            errors += 1
            print(
                f"  [ERROR] {result.algo_name} | {result.func_name} | "
                f"n={result.n_dims} | {result.init_method} | "
                f"PID={result.worker_pid} | {result.error}"
            )
        else:
            row = _result_to_dict(result)
            results.append(row)

            # Escribir al CSV con lock para acceso exclusivo
            _append_csv_row(row, output_csv, csv_lock)

            # Reportar progreso
            elapsed = time.time() - start_time
            eta     = (elapsed / received) * (total_tasks - received)
            pct     = received / total_tasks * 100
            print(
                f"  [{received:4d}/{total_tasks}] {pct:5.1f}% | "
                f"PID={result.worker_pid:6d} | "
                f"{result.algo_name:20s} | {result.func_name:9s} | "
                f"n={result.n_dims:2d} | {result.init_method:7s} | "
                f"AB={result.AB:.4f} MD={result.MD:.4f} SB={result.SB:6.2f}% | "
                f"ETA: {eta:5.0f}s"
            )

    if errors > 0:
        print(f"\n  ADVERTENCIA: {errors} tareas fallaron. Revisa los mensajes de error.")

    return results


def _result_to_dict(result: Result) -> dict:
    """Convierte un objeto Result a diccionario para CSV."""
    return {
        "algorithm":    result.algo_name,
        "function":     result.func_name,
        "dimensions":   result.n_dims,
        "init_method":  result.init_method,
        "AB":           result.AB,
        "MD":           result.MD,
        "SB":           result.SB,
        "best_overall": result.best_overall,
        "worst_overall":result.worst_overall,
        "worker_pid":   result.worker_pid,
    }


def _init_csv(path: str, lock: Any) -> None:
    """Inicializa el CSV con encabezados usando acceso exclusivo via lock."""
    fieldnames = [
        "algorithm", "function", "dimensions", "init_method",
        "AB", "MD", "SB", "best_overall", "worst_overall", "worker_pid",
    ]
    lock.acquire()
    try:
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
    finally:
        lock.release()


def _append_csv_row(row: dict, path: str, lock: Any) -> None:
    """
    Escribe una fila al CSV con acceso exclusivo via Lock.
    Esto previene race conditions si múltiples procesos intentaran
    escribir simultáneamente.
    """
    fieldnames = [
        "algorithm", "function", "dimensions", "init_method",
        "AB", "MD", "SB", "best_overall", "worst_overall", "worker_pid",
    ]
    lock.acquire()
    try:
        with open(path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writerow(row)
    finally:
        lock.release()