import multiprocessing as mp
from typing import Any
from dataclasses import dataclass


@dataclass
class Task:
    """
    Unidad de trabajo enviada desde el coordinador a un worker.
    Representa una configuración única de experimento.
    """
    task_id:     int
    algo_name:   str
    func_name:   str
    n_dims:      int
    init_method: str


@dataclass
class Result:
    """
    Resultado producido por un worker y enviado al coordinador.
    Contiene las métricas calculadas para una configuración.
    """
    task_id:      int
    algo_name:    str
    func_name:    str
    n_dims:       int
    init_method:  str
    AB:           float
    MD:           float
    SB:           float
    best_overall: float
    worst_overall: float
    worker_pid:   int    # PID del proceso que ejecutó la tarea (para trazabilidad)
    error:        str | None = None  # None si la tarea fue exitosa


def worker_process(
    task_queue:   mp.Queue,
    result_queue: mp.Queue,
    semaphore:    Any,
    stop_event:   Any,
    n_runs:       int,
    max_iter:     int,
    pop_size:     int,
) -> None:
    """
    Proceso trabajador. Ciclo de vida:

    1. Adquirir semáforo (limita cuántos workers corren en paralelo).
    2. Leer una tarea de task_queue.
    3. Ejecutar n_runs corridas del algoritmo especificado.
    4. Calcular métricas AB, MD, SB.
    5. Enviar resultado a result_queue.
    6. Liberar semáforo.
    7. Repetir hasta recibir señal de parada (None en task_queue).

    Args:
        task_queue:   Cola de entrada con objetos Task.
        result_queue: Cola de salida con objetos Result.
        semaphore:    Semáforo que limita la concurrencia máxima.
        stop_event:   Evento que señala terminación de todos los workers.
        n_runs:       Número de corridas por tarea.
        max_iter:     Iteraciones máximas por corrida.
        pop_size:     Tamaño de población por corrida.
    """
    import sys, os
    # Asegurar imports relativos desde la raíz del proyecto
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

    from functions.benchmark_functions import FUNCTIONS, FUNCTION_BOUNDS
    from metrics.metrics import compute_metrics
    from concurrency.worker import Task, Result
    from runner.experiment_runner import ALGORITHMS, SB_THRESHOLDS

    pid = os.getpid()

    while not stop_event.is_set():
        # Bloquear hasta que haya una tarea disponible
        task = task_queue.get()

        # None es la señal de terminación (poison pill)
        if task is None:
            break

        # Adquirir semáforo antes de ejecutar trabajo pesado
        semaphore.acquire()
        try:
            lb, ub   = FUNCTION_BOUNDS[task.func_name]
            fn       = FUNCTIONS[task.func_name]
            AlgoClass = ALGORITHMS[task.algo_name]
            threshold = SB_THRESHOLDS[task.func_name]

            best_values = []
            for run_idx in range(n_runs):
                algo = AlgoClass(
                    fn,
                    task.n_dims,
                    lb, ub,
                    pop_size    = pop_size,
                    max_iter    = max_iter,
                    init_method = task.init_method,
                    seed        = run_idx,
                )
                best_values.append(algo.run())

            metrics = compute_metrics(best_values, threshold)

            result = Result(
                task_id       = task.task_id,
                algo_name     = task.algo_name,
                func_name     = task.func_name,
                n_dims        = task.n_dims,
                init_method   = task.init_method,
                AB            = metrics["AB"],
                MD            = metrics["MD"],
                SB            = metrics["SB"],
                best_overall  = min(best_values),
                worst_overall = max(best_values),
                worker_pid    = pid,
                error         = None,
            )

        except Exception as e:
            # Capturar errores sin matar el worker — reportar al coordinador
            result = Result(
                task_id       = task.task_id,
                algo_name     = task.algo_name,
                func_name     = task.func_name,
                n_dims        = task.n_dims,
                init_method   = task.init_method,
                AB            = float("inf"),
                MD            = float("inf"),
                SB            = 0.0,
                best_overall  = float("inf"),
                worst_overall = float("inf"),
                worker_pid    = pid,
                error         = str(e),
            )

        finally:
            # Siempre liberar el semáforo, incluso si hubo error
            semaphore.release()

        result_queue.put(result)