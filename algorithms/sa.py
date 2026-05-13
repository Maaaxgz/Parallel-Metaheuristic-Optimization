import numpy as np
from algorithms.base_algorithm import BaseAlgorithm

class SimulatedAnnealing(BaseAlgorithm):
    def __init__(self, *args, T_init=100.0, T_min=1e-3, cooling=0.95, **kwargs):
        super().__init__(*args, **kwargs)
        self.T_init  = T_init
        self.T_min   = T_min
        self.cooling = cooling

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)
        population    = self._initialize_population()
        current       = population[0].copy()
        current_value = self._evaluate(current)
        T             = self.T_init

        for _ in range(self.max_iter):
            neighbor       = self._clip(current + rng.normal(0, 0.1, size=self.n_dims))
            neighbor_value = self._evaluate(neighbor)
            delta          = neighbor_value - current_value

            # Aceptar si mejora, o con probabilidad exp(-delta/T) si empeora
            if delta < 0 or rng.random() < np.exp(-delta / max(T, 1e-10)):
                current       = neighbor.copy()
                current_value = neighbor_value

            T = max(T * self.cooling, self.T_min)
            self.convergence_history.append(self.best_value)

        return self.best_value