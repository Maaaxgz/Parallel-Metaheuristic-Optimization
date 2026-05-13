import numpy as np
from abc import ABC, abstractmethod
from typing import Callable

from initialization.initializers import INITIALIZERS


class BaseAlgorithm(ABC):
    """
    Clase base abstracta para todos los algoritmos metaheuristicos.

    Define el contrato comun que cada algoritmo debe implementar,
    garantizando que el runner pueda ejecutarlos de forma uniforme.

    Parametros compartidos por todos los algoritmos:
        obj_func:     Funcion objetivo a minimizar. Recibe np.ndarray, retorna float.
        n_dims:       Numero de dimensiones del problema.
        lower_bound:  Limite inferior del espacio de busqueda.
        upper_bound:  Limite superior del espacio de busqueda.
        pop_size:     Numero de soluciones en la poblacion.
        max_iter:     Numero maximo de iteraciones.
        init_method:  Metodo de inicializacion: 'uniform' o 'lhs'.
        seed:         Semilla para reproducibilidad.
    """

    def __init__(
        self,
        obj_func: Callable[[np.ndarray], float],
        n_dims: int,
        lower_bound: float,
        upper_bound: float,
        pop_size: int = 30,
        max_iter: int = 500,
        init_method: str = "uniform",
        seed: int | None = None,
    ):
        if init_method not in INITIALIZERS:
            raise ValueError(
                f"Metodo de inicializacion '{init_method}' no valido. "
                f"Opciones: {list(INITIALIZERS.keys())}"
            )

        self.obj_func    = obj_func
        self.n_dims      = n_dims
        self.lower_bound = lower_bound
        self.upper_bound = upper_bound
        self.pop_size    = pop_size
        self.max_iter    = max_iter
        self.init_method = init_method
        self.seed        = seed

        # Historial del mejor valor por iteracion (poblado durante optimize())
        self.convergence_history: list[float] = []

        # Mejor solucion encontrada (vector) y su valor
        self.best_solution: np.ndarray | None = None
        self.best_value: float = float("inf")

    def _initialize_population(self) -> np.ndarray:
        """
        Genera la poblacion inicial usando el metodo configurado.
        Retorna np.ndarray de forma (pop_size, n_dims).
        """
        init_fn = INITIALIZERS[self.init_method]
        return init_fn(
            self.pop_size,
            self.n_dims,
            self.lower_bound,
            self.upper_bound,
            seed=self.seed,
        )

    def _clip(self, x: np.ndarray) -> np.ndarray:
        """
        Restringe un vector (o matriz) al espacio de busqueda [lower_bound, upper_bound].
        Todos los algoritmos deben usar esto para mantener soluciones validas.
        """
        return np.clip(x, self.lower_bound, self.upper_bound)

    def _evaluate(self, x: np.ndarray) -> float:
        """
        Evalua la funcion objetivo y actualiza best_solution/best_value si mejora.
        Centralizar la evaluacion aqui garantiza que best_value siempre sea correcto.
        """
        value = self.obj_func(x)
        if value < self.best_value:
            self.best_value    = value
            self.best_solution = x.copy()
        return value

    def _reset(self) -> None:
        """
        Reinicia el estado interno antes de cada corrida.
        El runner llama esto automaticamente antes de optimize().
        """
        self.convergence_history = []
        self.best_solution       = None
        self.best_value          = float("inf")

    @abstractmethod
    def optimize(self) -> float:
        """
        Ejecuta el algoritmo completo.

        Cada subclase debe:
        1. Llamar self._initialize_population() para obtener la poblacion inicial.
        2. Iterar hasta max_iter.
        3. Llamar self._evaluate(x) para evaluar cada solucion.
        4. Agregar el mejor valor de cada iteracion a self.convergence_history.
        5. Retornar self.best_value al finalizar.

        Returns:
            El mejor valor encontrado durante la optimizacion (float).
        """
        ...

    def run(self) -> float:
        """
        Punto de entrada publico para una sola corrida.
        Reinicia el estado y ejecuta optimize().

        Returns:
            El mejor valor encontrado (float).
        """
        self._reset()
        return self.optimize()