import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class LocalSearch(BaseAlgorithm):
    """
    Busqueda Local.

    A diferencia de Hill Climbing, en cada iteracion evalua multiples
    vecinos (neighborhood_size) y se mueve al mejor de ellos, siempre
    que mejore la solucion actual. Si ningun vecino mejora, reinicia
    desde una solucion aleatoria (restart) para escapar de optimos locales.

    Parametros adicionales:
        step_size:         Desviacion estandar del ruido gaussiano para
                           generar vecinos.
        neighborhood_size: Numero de vecinos evaluados por iteracion.
    """

    def __init__(self, *args, step_size: float = 0.1, neighborhood_size: int = 5, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_size         = step_size
        self.neighborhood_size = neighborhood_size

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Usar la primera solucion de la poblacion inicial como punto de partida
        population    = self._initialize_population()
        current       = population[0].copy()
        current_value = self._evaluate(current)

        for _ in range(self.max_iter):
            # Generar neighborhood_size vecinos y quedarse con el mejor
            best_neighbor       = None
            best_neighbor_value = float("inf")

            for _ in range(self.neighborhood_size):
                neighbor = self._clip(
                    current + rng.normal(0, self.step_size, size=self.n_dims)
                )
                neighbor_value = self._evaluate(neighbor)

                if neighbor_value < best_neighbor_value:
                    best_neighbor       = neighbor.copy()
                    best_neighbor_value = neighbor_value

            # Moverse al mejor vecino si mejora la solucion actual
            if best_neighbor_value < current_value:
                current       = best_neighbor.copy()
                current_value = best_neighbor_value
            else:
                # Reinicio aleatorio para escapar del optimo local
                current       = rng.uniform(self.lower_bound, self.upper_bound, size=self.n_dims)
                current_value = self._evaluate(current)

            self.convergence_history.append(self.best_value)

        return self.best_value