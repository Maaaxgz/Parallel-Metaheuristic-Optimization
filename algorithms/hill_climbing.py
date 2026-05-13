import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class HillClimbing(BaseAlgorithm):
    """
    Hill Climbing.

    Parte de una solucion inicial y en cada iteracion genera un vecino
    perturbando la solucion actual con ruido gaussiano. Solo acepta el
    vecino si mejora el valor actual (estrategia de ascenso estricto).

    Parametros adicionales:
        step_size: Desviacion estandar del ruido gaussiano usado para
                   generar vecinos. Controla el tamaño del paso de busqueda.
    """

    def __init__(self, *args, step_size: float = 0.1, **kwargs):
        super().__init__(*args, **kwargs)
        self.step_size = step_size

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Usar la primera solucion de la poblacion inicial como punto de partida
        population = self._initialize_population()
        current    = population[0].copy()
        current_value = self._evaluate(current)

        for _ in range(self.max_iter):
            # Generar vecino perturbando la solucion actual con ruido gaussiano
            neighbor = self._clip(current + rng.normal(0, self.step_size, size=self.n_dims))
            neighbor_value = self._evaluate(neighbor)

            # Aceptar el vecino solo si mejora la solucion actual
            if neighbor_value < current_value:
                current       = neighbor.copy()
                current_value = neighbor_value

            self.convergence_history.append(self.best_value)

        return self.best_value