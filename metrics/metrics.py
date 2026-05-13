import numpy as np


def average_best(best_values: list[float]) -> float:
    """
    AB - Average Best.
    Promedio del mejor valor encontrado en cada corrida.

    Args:
        best_values: Lista con el mejor valor de cada corrida.

    Returns:
        Promedio aritmetico de los valores.
    """
    return float(np.mean(best_values))


def mean_deviation(best_values: list[float]) -> float:
    """
    MD - Mean Deviation.
    Desviacion estandar de los mejores valores entre corridas.
    Mide la consistencia del algoritmo: menor MD indica mayor estabilidad.

    Args:
        best_values: Lista con el mejor valor de cada corrida.

    Returns:
        Desviacion estandar muestral (ddof=1) de los valores.
    """
    # ddof=1 para desviacion estandar muestral (n-1 en denominador)
    return float(np.std(best_values, ddof=1))


def success_best(best_values: list[float], threshold: float) -> float:
    """
    SB - Success Best.
    Porcentaje de corridas que alcanzaron un valor menor o igual al umbral.

    Args:
        best_values: Lista con el mejor valor de cada corrida.
        threshold:   Valor umbral de exito. Una corrida es exitosa si
                     best_value <= threshold.

    Returns:
        Porcentaje de exito en rango [0.0, 100.0].
    """
    n_runs    = len(best_values)
    n_success = sum(1 for v in best_values if v <= threshold)
    return float(n_success / n_runs * 100)


def compute_metrics(
    best_values: list[float],
    threshold: float,
) -> dict[str, float]:
    """
    Calcula las tres metricas AB, MD y SB a partir de los resultados
    de multiples corridas.

    Args:
        best_values: Lista con el mejor valor encontrado en cada corrida.
                     Se esperan 30 valores (una por corrida).
        threshold:   Umbral de exito para SB.

    Returns:
        Diccionario con claves 'AB', 'MD', 'SB'.
    """
    if len(best_values) == 0:
        raise ValueError("best_values no puede estar vacio.")

    return {
        "AB": average_best(best_values),
        "MD": mean_deviation(best_values),
        "SB": success_best(best_values, threshold),
    }