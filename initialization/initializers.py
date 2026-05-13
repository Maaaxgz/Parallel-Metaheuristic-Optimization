import numpy as np


def uniform_random(
    pop_size: int,
    n_dims: int,
    lower_bound: float,
    upper_bound: float,
    seed: int | None = None,
) -> np.ndarray:
    """
    Inicializacion uniforme aleatoria.

    Genera `pop_size` soluciones donde cada dimension se muestrea
    de forma independiente desde U(lower_bound, upper_bound).

    Args:
        pop_size:    Numero de soluciones (individuos/particulas).
        n_dims:      Numero de dimensiones del problema.
        lower_bound: Limite inferior del espacio de busqueda.
        upper_bound: Limite superior del espacio de busqueda.
        seed:        Semilla para reproducibilidad (opcional).

    Returns:
        np.ndarray de forma (pop_size, n_dims).
    """
    rng = np.random.default_rng(seed)
    return rng.uniform(lower_bound, upper_bound, size=(pop_size, n_dims))


def latin_hypercube(
    pop_size: int,
    n_dims: int,
    lower_bound: float,
    upper_bound: float,
    seed: int | None = None,
) -> np.ndarray:
    """
    Inicializacion por Latin Hypercube Sampling (LHS).

    Divide cada dimension en `pop_size` intervalos iguales y garantiza
    que exactamente una muestra caiga en cada intervalo por dimension.
    Esto produce una cobertura mas uniforme del espacio de busqueda
    comparado con la inicializacion uniforme aleatoria.

    Args:
        pop_size:    Numero de soluciones (individuos/particulas).
        n_dims:      Numero de dimensiones del problema.
        lower_bound: Limite inferior del espacio de busqueda.
        upper_bound: Limite superior del espacio de busqueda.
        seed:        Semilla para reproducibilidad (opcional).

    Returns:
        np.ndarray de forma (pop_size, n_dims).
    """
    rng = np.random.default_rng(seed)
    interval_size = 1.0 / pop_size

    # Para cada dimension: generar una permutacion de los pop_size intervalos
    # y muestrear aleatoriamente dentro de cada intervalo
    samples = np.zeros((pop_size, n_dims))
    for d in range(n_dims):
        # Punto aleatorio dentro de cada intervalo [k/n, (k+1)/n)
        points = (rng.permutation(pop_size) + rng.uniform(size=pop_size)) * interval_size
        samples[:, d] = points

    # Escalar de [0, 1] al dominio [lower_bound, upper_bound]
    return lower_bound + samples * (upper_bound - lower_bound)


# Mapa de nombre a funcion para acceso dinamico desde los algoritmos
INITIALIZERS = {
    "uniform": uniform_random,
    "lhs":     latin_hypercube,
}

