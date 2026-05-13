import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class HarmonySearch(BaseAlgorithm):
    """
    Harmony Search (HS).

    Inspirado en la improvisacion musical. Mantiene una memoria de
    soluciones (Harmony Memory) y genera nuevas soluciones combinando
    tres mecanismos:

    1. Memory consideration (HMCR): con probabilidad HMCR, el nuevo
       valor en la dimension d se toma de una solucion aleatoria de la HM.
    2. Pitch adjustment (PAR): si se uso memory consideration, con
       probabilidad PAR se perturba el valor con ruido gaussiano.
    3. Random selection: con probabilidad (1 - HMCR), el valor se
       genera aleatoriamente dentro del dominio.

    Si la nueva armonia es mejor que la peor en la HM, la reemplaza.

    Parametros adicionales:
        hmcr: Harmony Memory Considering Rate [0, 1].
              Probabilidad de usar la memoria para generar un valor.
        par:  Pitch Adjusting Rate [0, 1].
              Probabilidad de perturbar un valor tomado de la memoria.
        bw:   Bandwidth. Desviacion estandar del ruido gaussiano
              usado en el pitch adjustment.
    """

    def __init__(self, *args, hmcr: float = 0.9, par: float = 0.3, bw: float = 0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.hmcr = hmcr
        self.par  = par
        self.bw   = bw

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar Harmony Memory con la poblacion inicial
        hm = self._initialize_population()                        # (pop_size, n_dims)
        hm_values = np.array([self._evaluate(h) for h in hm])    # (pop_size,)

        for _ in range(self.max_iter):
            # Generar nueva armonia dimension por dimension
            new_harmony = np.empty(self.n_dims)

            for d in range(self.n_dims):
                if rng.random() < self.hmcr:
                    # Memory consideration: tomar valor de una armonia aleatoria de la HM
                    idx = rng.integers(0, self.pop_size)
                    new_harmony[d] = hm[idx, d]

                    # Pitch adjustment: perturbar el valor con ruido gaussiano
                    if rng.random() < self.par:
                        new_harmony[d] += rng.normal(0, self.bw)
                else:
                    # Random selection: valor aleatorio en el dominio
                    new_harmony[d] = rng.uniform(self.lower_bound, self.upper_bound)

            # Asegurar que la nueva armonia este dentro de los bounds
            new_harmony = self._clip(new_harmony)
            new_value   = self._evaluate(new_harmony)

            # Reemplazar la peor armonia si la nueva es mejor
            worst_idx = np.argmax(hm_values)
            if new_value < hm_values[worst_idx]:
                hm[worst_idx]        = new_harmony
                hm_values[worst_idx] = new_value

            self.convergence_history.append(self.best_value)

        return self.best_value