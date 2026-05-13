import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class ABC(BaseAlgorithm):
    """
    Artificial Bee Colony (ABC).

    Simula el comportamiento de una colonia de abejas buscando alimento.
    La colonia se divide en tres tipos de abejas:

    1. Abejas empleadas (employed): una por fuente de alimento. Exploran
       la vecindad de su fuente generando una nueva solucion y la aceptan
       si mejora (seleccion greedy).

    2. Abejas observadoras (onlooker): seleccionan una fuente de alimento
       con probabilidad proporcional a su calidad (seleccion por ruleta)
       y realizan la misma exploracion que las empleadas.

    3. Abejas exploradoras (scout): si una fuente no mejora despues de
       'limit' intentos, se abandona y la abeja empleada correspondiente
       se convierte en exploradora, generando una nueva fuente aleatoria.

    El numero de fuentes de alimento es pop_size // 2. Las abejas
    empleadas y observadoras comparten el mismo numero de fuentes.

    Parametros adicionales:
        limit: Numero maximo de intentos sin mejora antes de abandonar
               una fuente de alimento y enviar una abeja exploradora.
    """

    def __init__(self, *args, limit: int = 50, **kwargs):
        super().__init__(*args, **kwargs)
        self.limit    = limit
        # Numero de fuentes de alimento: mitad del tamaño de poblacion
        self.n_foods  = max(1, self.pop_size // 2)

    def _generate_neighbor(
        self,
        foods: np.ndarray,
        idx: int,
        rng: np.random.Generator,
    ) -> np.ndarray:
        """
        Genera un vecino de la fuente `idx` perturbando una dimension
        aleatoria usando otra fuente aleatoria distinta como referencia.

        Formula: neighbor[d] = food[d] + phi * (food[d] - other[d])
        donde phi es un numero aleatorio en [-1, 1].
        """
        # Seleccionar una fuente distinta aleatoriamente
        candidates = [j for j in range(self.n_foods) if j != idx]
        other_idx  = rng.choice(candidates)

        # Dimension aleatoria a perturbar
        d   = rng.integers(0, self.n_dims)
        phi = rng.uniform(-1, 1)

        neighbor    = foods[idx].copy()
        neighbor[d] = foods[idx, d] + phi * (foods[idx, d] - foods[other_idx, d])

        return self._clip(neighbor)

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar fuentes de alimento desde los primeros n_foods individuos
        population = self._initialize_population()
        foods      = population[:self.n_foods].copy()             # (n_foods, n_dims)
        values     = np.array([self._evaluate(f) for f in foods]) # (n_foods,)
        trials     = np.zeros(self.n_foods, dtype=int)            # intentos sin mejora

        for _ in range(self.max_iter):

            # --- Fase de abejas empleadas ---
            for i in range(self.n_foods):
                neighbor       = self._generate_neighbor(foods, i, rng)
                neighbor_value = self._evaluate(neighbor)

                if neighbor_value < values[i]:
                    foods[i]  = neighbor
                    values[i] = neighbor_value
                    trials[i] = 0
                else:
                    trials[i] += 1

            # --- Fase de abejas observadoras ---
            # Probabilidad de seleccion proporcional a la calidad (fitness).
            # Desplazamos los valores al rango positivo antes de transformar
            # para manejar funciones que retornan valores negativos (ej. Peaks).
            shifted = values - values.min()          # minimo en 0, resto >= 0
            fitness = 1.0 / (1.0 + shifted)          # ahora siempre positivo
            probs   = fitness / fitness.sum()
            selected     = rng.choice(self.n_foods, size=self.n_foods, p=probs)

            for i in selected:
                neighbor       = self._generate_neighbor(foods, i, rng)
                neighbor_value = self._evaluate(neighbor)

                if neighbor_value < values[i]:
                    foods[i]  = neighbor
                    values[i] = neighbor_value
                    trials[i] = 0
                else:
                    trials[i] += 1

            # --- Fase de abejas exploradoras ---
            # Abandonar fuentes que superaron el limite de intentos sin mejora
            for i in range(self.n_foods):
                if trials[i] >= self.limit:
                    foods[i]  = rng.uniform(self.lower_bound, self.upper_bound, size=self.n_dims)
                    values[i] = self._evaluate(foods[i])
                    trials[i] = 0

            self.convergence_history.append(self.best_value)

        return self.best_value