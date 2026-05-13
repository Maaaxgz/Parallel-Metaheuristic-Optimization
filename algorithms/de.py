import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class DifferentialEvolution(BaseAlgorithm):
    """
    Differential Evolution (DE).

    Algoritmo evolutivo diseñado nativamente para espacios continuos.
    En cada generacion, para cada individuo (target vector) se genera
    un vector candidato (trial vector) mediante dos operaciones:

    1. Mutacion (DE/rand/1): se seleccionan 3 individuos distintos
       aleatorios (a, b, c) y se genera un vector mutante:
           mutant = a + F * (b - c)
       donde F es el factor de escala que controla la amplitud de
       la diferencia.

    2. Cruce binomial: se genera el trial vector combinando el target
       y el mutant dimension a dimension. Cada dimension se toma del
       mutant con probabilidad CR, y del target con probabilidad (1-CR).
       Al menos una dimension siempre proviene del mutant.

    3. Seleccion greedy: el trial vector reemplaza al target solo si
       tiene igual o mejor valor de funcion objetivo.

    Parametros adicionales:
        F:  Factor de escala de mutacion [0, 2]. Controla la amplitud
            del vector diferencia. Valores tipicos: 0.4 - 1.0.
        CR: Tasa de cruce [0, 1]. Probabilidad de que cada dimension
            provenga del mutante. Valores tipicos: 0.1 - 0.9.
    """

    def __init__(
        self,
        *args,
        F:  float = 0.8,
        CR: float = 0.9,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.F  = F
        self.CR = CR

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar poblacion y evaluar
        population = self._initialize_population()                         # (pop_size, n_dims)
        values     = np.array([self._evaluate(ind) for ind in population]) # (pop_size,)

        for _ in range(self.max_iter):
            for i in range(self.pop_size):
                # Seleccionar 3 indices distintos entre si y distintos de i
                candidates = [j for j in range(self.pop_size) if j != i]
                a, b, c    = rng.choice(candidates, size=3, replace=False)

                # Mutacion DE/rand/1: vector mutante
                mutant = self._clip(population[a] + self.F * (population[b] - population[c]))

                # Cruce binomial: construir trial vector
                cross_mask = rng.random(size=self.n_dims) < self.CR

                # Garantizar al menos una dimension del mutante
                if not cross_mask.any():
                    cross_mask[rng.integers(0, self.n_dims)] = True

                trial = np.where(cross_mask, mutant, population[i])

                # Seleccion greedy: aceptar trial solo si mejora al target
                trial_value = self._evaluate(trial)
                if trial_value <= values[i]:
                    population[i] = trial
                    values[i]     = trial_value

            self.convergence_history.append(self.best_value)

        return self.best_value