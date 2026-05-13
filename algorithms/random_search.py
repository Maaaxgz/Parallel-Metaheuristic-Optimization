import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class RandomSearch(BaseAlgorithm):
    """
    Busqueda Aleatoria.

    En cada iteracion genera una solucion aleatoria dentro del espacio
    de busqueda y la evalua. No usa memoria ni estructura de ningun tipo.
    Sirve como baseline para comparar el resto de algoritmos.
    """

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Evaluar poblacion inicial
        population = self._initialize_population()
        for individual in population:
            self._evaluate(individual)

        # Generar y evaluar soluciones aleatorias en cada iteracion
        for _ in range(self.max_iter):
            x = rng.uniform(self.lower_bound, self.upper_bound, size=self.n_dims)
            self._evaluate(x)
            self.convergence_history.append(self.best_value)

        return self.best_value