import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class GeneticAlgorithm(BaseAlgorithm):
    """
    Genetic Algorithm (GA).

    Algoritmo evolutivo basado en seleccion natural. Opera sobre una
    poblacion aplicando tres operadores en cada generacion:

    1. Seleccion por torneo: se eligen dos padres compitiendo en grupos
       de tamaño tournament_size. El de menor valor gana.
    2. Cruce aritmetico (BLX-alpha): genera dos hijos interpolando y
       extrapolando entre los dos padres con factor alpha.
    3. Mutacion gaussiana: con probabilidad mutation_rate, cada gen
       del hijo se perturba con ruido gaussiano de escala mutation_scale.

    Parametros adicionales:
        crossover_rate:  Probabilidad de aplicar cruce entre dos padres.
                         Si no hay cruce, los hijos son copias de los padres.
        mutation_rate:   Probabilidad de mutar cada gen individualmente.
        mutation_scale:  Desviacion estandar del ruido gaussiano de mutacion.
        tournament_size: Numero de individuos que compiten en cada torneo.
        elitism:         Si True, el mejor individuo de la generacion actual
                         siempre pasa a la siguiente (elitismo).
    """

    def __init__(
        self,
        *args,
        crossover_rate:  float = 0.8,
        mutation_rate:   float = 0.1,
        mutation_scale:  float = 0.1,
        tournament_size: int   = 3,
        elitism:         bool  = True,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.crossover_rate  = crossover_rate
        self.mutation_rate   = mutation_rate
        self.mutation_scale  = mutation_scale
        self.tournament_size = tournament_size
        self.elitism         = elitism

    def _tournament_select(
        self, population: np.ndarray, values: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """
        Seleccion por torneo: elige tournament_size individuos al azar
        y retorna el de menor valor (mejor en minimizacion).
        """
        candidates = rng.choice(len(population), size=self.tournament_size, replace=False)
        winner     = candidates[np.argmin(values[candidates])]
        return population[winner].copy()

    def _crossover(
        self, parent_a: np.ndarray, parent_b: np.ndarray, rng: np.random.Generator
    ) -> tuple[np.ndarray, np.ndarray]:
        """
        Cruce aritmetico uniforme: cada gen del hijo se toma aleatoriamente
        de uno de los dos padres con igual probabilidad.
        """
        if rng.random() > self.crossover_rate:
            return parent_a.copy(), parent_b.copy()

        # Mascara binaria: True = tomar de parent_a, False = tomar de parent_b
        mask    = rng.random(size=self.n_dims) < 0.5
        child_a = np.where(mask, parent_a, parent_b)
        child_b = np.where(mask, parent_b, parent_a)
        return child_a, child_b

    def _mutate(self, individual: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """
        Mutacion gaussiana gen a gen: cada gen se perturba con probabilidad
        mutation_rate usando ruido N(0, mutation_scale).
        """
        mask     = rng.random(size=self.n_dims) < self.mutation_rate
        noise    = rng.normal(0, self.mutation_scale, size=self.n_dims)
        mutated  = individual + mask * noise
        return self._clip(mutated)

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar poblacion y evaluar
        population = self._initialize_population()
        values     = np.array([self._evaluate(ind) for ind in population])

        for _ in range(self.max_iter):
            new_population = []

            # Elitismo: preservar el mejor individuo de la generacion actual
            if self.elitism:
                best_idx = np.argmin(values)
                new_population.append(population[best_idx].copy())

            # Generar nueva poblacion por pares hasta completar pop_size
            while len(new_population) < self.pop_size:
                # Seleccion de dos padres por torneo
                parent_a = self._tournament_select(population, values, rng)
                parent_b = self._tournament_select(population, values, rng)

                # Cruce y mutacion
                child_a, child_b = self._crossover(parent_a, parent_b, rng)
                child_a = self._mutate(child_a, rng)
                child_b = self._mutate(child_b, rng)

                new_population.append(child_a)
                if len(new_population) < self.pop_size:
                    new_population.append(child_b)

            # Reemplazar poblacion y reevaluar
            population = np.array(new_population)
            values     = np.array([self._evaluate(ind) for ind in population])

            self.convergence_history.append(self.best_value)

        return self.best_value