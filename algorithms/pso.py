import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class PSO(BaseAlgorithm):
    """
    Particle Swarm Optimization (PSO).

    Cada particula mantiene su posicion, velocidad, y la mejor posicion
    que ha visitado (pbest). El enjambre mantiene la mejor posicion global
    encontrada por cualquier particula (gbest).

    En cada iteracion, la velocidad de cada particula se actualiza usando:
        v = w*v + c1*r1*(pbest - x) + c2*r2*(gbest - x)

    Donde:
        w:  Inercia — controla cuanto se conserva la velocidad anterior.
        c1: Coeficiente cognitivo — atraccion hacia el pbest propio.
        c2: Coeficiente social — atraccion hacia el gbest del enjambre.
        r1, r2: Numeros aleatorios en [0, 1] por dimension y particula.

    La velocidad se limita a [-v_max, v_max] para evitar divergencia.

    Parametros adicionales:
        w:     Peso de inercia.
        c1:    Coeficiente cognitivo.
        c2:    Coeficiente social.
        v_max: Velocidad maxima permitida. Por defecto es el 20% del rango.
    """

    def __init__(
        self,
        *args,
        w:     float = 0.7,
        c1:    float = 1.5,
        c2:    float = 1.5,
        v_max: float | None = None,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.w     = w
        self.c1    = c1
        self.c2    = c2
        # v_max por defecto: 20% del rango del espacio de busqueda
        self.v_max = v_max if v_max is not None else 0.2 * (self.upper_bound - self.lower_bound)

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar posiciones desde el inicializador configurado
        positions = self._initialize_population()                          # (pop_size, n_dims)

        # Inicializar velocidades uniformemente en [-v_max, v_max]
        velocities = rng.uniform(-self.v_max, self.v_max, size=(self.pop_size, self.n_dims))

        # Evaluar posiciones iniciales
        values = np.array([self._evaluate(positions[i]) for i in range(self.pop_size)])

        # Inicializar pbest con las posiciones iniciales
        pbest        = positions.copy()
        pbest_values = values.copy()

        # gbest: mejor posicion global del enjambre
        gbest_idx   = np.argmin(pbest_values)
        gbest       = pbest[gbest_idx].copy()
        gbest_value = pbest_values[gbest_idx]

        for _ in range(self.max_iter):
            r1 = rng.random(size=(self.pop_size, self.n_dims))
            r2 = rng.random(size=(self.pop_size, self.n_dims))

            # Actualizar velocidades
            velocities = (
                self.w  * velocities
                + self.c1 * r1 * (pbest - positions)
                + self.c2 * r2 * (gbest  - positions)
            )

            # Limitar velocidades para evitar divergencia
            velocities = np.clip(velocities, -self.v_max, self.v_max)

            # Actualizar posiciones y aplicar bounds
            positions = self._clip(positions + velocities)

            # Evaluar nuevas posiciones y actualizar pbest
            for i in range(self.pop_size):
                val = self._evaluate(positions[i])
                if val < pbest_values[i]:
                    pbest[i]        = positions[i].copy()
                    pbest_values[i] = val

                    # Actualizar gbest si esta particula es la mejor global
                    if val < gbest_value:
                        gbest       = positions[i].copy()
                        gbest_value = val

            self.convergence_history.append(self.best_value)

        return self.best_value