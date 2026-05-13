import numpy as np
from algorithms.base_algorithm import BaseAlgorithm


class ACO(BaseAlgorithm):
    """
    Ant Colony Optimization para dominios continuos (ACO-R).

    Adaptacion de ACO para espacios continuos propuesta por Socha y Dorigo
    (2008). En lugar de una tabla de feromonas discreta, mantiene un archivo
    de las mejores k soluciones encontradas. Nuevas soluciones se generan
    muestreando desde una mezcla de gaussianas centradas en las soluciones
    del archivo.

    Mecanismo:
    1. Archivo de soluciones (T): se mantienen las k mejores soluciones
       ordenadas por calidad.
    2. Seleccion ponderada: cada solucion del archivo tiene un peso
       proporcional a su rango (mejor solucion = mayor peso).
    3. Generacion de nuevas soluciones: cada hormiga selecciona una
       solucion del archivo como centro y muestrea desde una gaussiana
       cuya desviacion estandar depende de la dispersion del archivo.
    4. Actualizacion del archivo: si una nueva solucion es mejor que la
       peor en el archivo, la reemplaza.

    Parametros adicionales:
        archive_size: Numero de soluciones mantenidas en el archivo (k).
        q:            Parametro de localizacion. Controla que tan concentrada
                      es la seleccion hacia las mejores soluciones del archivo.
                      Valores pequeños favorecen fuertemente al mejor.
        xi:           Velocidad de convergencia. Escala la desviacion estandar
                      de las gaussianas. Valores menores = convergencia mas
                      rapida pero menor diversidad.
    """

    def __init__(
        self,
        *args,
        archive_size: int   = 10,
        q:            float = 0.5,
        xi:           float = 0.85,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.archive_size = archive_size
        self.q            = q
        self.xi           = xi

    def _compute_weights(self) -> np.ndarray:
        """
        Calcula los pesos de seleccion para cada solucion del archivo.
        Usa una funcion gaussiana sobre los rangos: la mejor solucion
        (rango 1) recibe el mayor peso.

        w_l = exp(-((l-1)^2) / (2*q^2*k^2)), luego normalizado.
        """
        k       = self.archive_size
        ranks   = np.arange(1, k + 1, dtype=float)
        weights = np.exp(-((ranks - 1) ** 2) / (2 * self.q ** 2 * k ** 2))
        return weights / weights.sum()

    def _compute_sigmas(self, archive: np.ndarray) -> np.ndarray:
        """
        Calcula la desviacion estandar para cada solucion del archivo
        y cada dimension.

        sigma_l_d = xi * sum_m(|archive[l,d] - archive[m,d]|) / (k-1)

        Representa la dispersion promedio de cada solucion respecto al
        resto del archivo en cada dimension.
        """
        k = self.archive_size
        if k == 1:
            return np.full_like(archive, 0.1)

        # Diferencias absolutas entre todas las soluciones por dimension
        # Shape: (k, k, n_dims)
        diff = np.abs(archive[:, np.newaxis, :] - archive[np.newaxis, :, :])

        # Promedio de diferencias para cada solucion: shape (k, n_dims)
        sigmas = self.xi * diff.sum(axis=1) / (k - 1)

        # Evitar sigmas de cero para prevenir errores numericos
        return np.maximum(sigmas, 1e-10)

    def optimize(self) -> float:
        rng = np.random.default_rng(self.seed)

        # Inicializar archivo con las primeras archive_size soluciones
        population = self._initialize_population()
        archive    = population[:self.archive_size].copy()
        arc_values = np.array([self._evaluate(s) for s in archive])

        # Ordenar archivo por calidad ascendente (mejor primero)
        order      = np.argsort(arc_values)
        archive    = archive[order]
        arc_values = arc_values[order]

        for _ in range(self.max_iter):
            weights = self._compute_weights()
            sigmas  = self._compute_sigmas(archive)

            # Generar pop_size nuevas soluciones (una por hormiga)
            for _ in range(self.pop_size):
                # Seleccionar solucion del archivo como centro
                chosen_idx = rng.choice(self.archive_size, p=weights)

                # Muestrear nueva solucion desde gaussiana centrada en chosen
                new_solution = rng.normal(
                    loc   = archive[chosen_idx],
                    scale = sigmas[chosen_idx],
                )
                new_solution = self._clip(new_solution)
                new_value    = self._evaluate(new_solution)

                # Reemplazar la peor solucion si la nueva es mejor
                worst_idx = np.argmax(arc_values)
                if new_value < arc_values[worst_idx]:
                    archive[worst_idx]    = new_solution
                    arc_values[worst_idx] = new_value

                    # Reordenar para mantener ranking correcto
                    order      = np.argsort(arc_values)
                    archive    = archive[order]
                    arc_values = arc_values[order]

            self.convergence_history.append(self.best_value)

        return self.best_value