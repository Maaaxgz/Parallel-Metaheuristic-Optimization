import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class FireflyAlgorithm(BaseAlgorithm):
    """
    Firefly Algorithm (FA) — implementacion vectorizada.

    Inspirado en el comportamiento de luciernagas que se atraen entre si
    segun su brillo. En optimizacion, el brillo de una luciernaga es
    inversamente proporcional al valor de la funcion objetivo (menor
    valor = mayor brillo en minimizacion).

    En cada iteracion, cada luciernaga i se mueve hacia toda luciernaga j
    que sea mas brillante (mejor valor). La atraccion decrece con la
    distancia segun una funcion gaussiana.

    Ecuacion de movimiento:
        x_i = x_i + beta * exp(-gamma * r²) * (x_j - x_i) + alpha * epsilon

    Donde:
        beta:    Atraccion maxima (en distancia cero).
        gamma:   Coeficiente de absorcion de luz. Controla que tan rapido
                 decrece la atraccion con la distancia.
        alpha:   Escala del termino aleatorio (exploracion).
        epsilon: Vector aleatorio en [-0.5, 0.5] por dimension.
        r:       Distancia euclidiana entre luciernagas i y j.

    Implementacion vectorizada: el doble loop sobre pares se reemplaza
    por operaciones matriciales de NumPy, eliminando el overhead de Python
    y haciendo la implementacion viable para pop_size=30, max_iter=500.

    Parametros adicionales:
        alpha: Escala del movimiento aleatorio.
        beta:  Atraccion maxima entre luciernagas.
        gamma: Coeficiente de absorcion de luz.
    """

    def __init__(
        self,
        *args,
        alpha: float = 0.5,
        beta:  float = 1.0,
        gamma: float = 1.0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.alpha = alpha
        self.beta  = beta
        self.gamma = gamma

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar poblacion y evaluar
        fireflies = self._initialize_population()                      # (pop_size, n_dims)
        values    = np.array([self._evaluate(f) for f in fireflies])  # (pop_size,)

        for _ in range(self.max_iter):
            # --- Construccion vectorizada de movimientos ---

            # Diferencias entre todos los pares: diff[i,j] = firefly[j] - firefly[i]
            # Shape: (pop_size, pop_size, n_dims)
            diff = fireflies[np.newaxis, :, :] - fireflies[:, np.newaxis, :]

            # Distancia euclidiana al cuadrado entre todos los pares
            # Shape: (pop_size, pop_size)
            r_sq = np.sum(diff ** 2, axis=2)

            # Atraccion con decaimiento gaussiano para cada par
            # Shape: (pop_size, pop_size)
            attractiveness = self.beta * np.exp(-self.gamma * r_sq)

            # Mascara: j atrae a i solo si values[j] < values[i]
            # Shape: (pop_size, pop_size) — mask[i,j] = True si j es mejor que i
            better_mask = values[np.newaxis, :] < values[:, np.newaxis]

            # Movimiento neto de i: suma de contribuciones de todos los j mas brillantes
            # attraction_move[i] = sum_j( mask[i,j] * attr[i,j] * diff[i,j] )
            # Shape: (pop_size, n_dims)
            weighted     = attractiveness[:, :, np.newaxis] * diff * better_mask[:, :, np.newaxis]
            move_attract = weighted.sum(axis=1)

            # Termino de exploracion aleatoria por luciernaga
            # Shape: (pop_size, n_dims)
            epsilon = rng.uniform(-0.5, 0.5, size=(self.pop_size, self.n_dims))

            # Actualizar todas las posiciones simultaneamente
            fireflies = self._clip(fireflies + move_attract + self.alpha * epsilon)

            # Reevaluar todas las luciernagas
            values = np.array([self._evaluate(fireflies[i]) for i in range(self.pop_size)])

            self.convergence_history.append(self.best_value)

        return self.best_value