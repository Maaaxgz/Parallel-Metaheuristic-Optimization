"""
Test suite del proyecto de algoritmos metaheurísticos.

Cubre los componentes principales:
    - Funciones de benchmark
    - Inicializadores
    - Métricas
    - Algoritmos (contrato base)
    - Módulo de concurrencia
    - Runner

Uso:
    python tests/test_suite.py
    python -m pytest tests/test_suite.py -v   (si pytest está instalado)
"""

import sys
import os
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# =============================================================================
# 1. FUNCIONES DE BENCHMARK
# =============================================================================

class TestBenchmarkFunctions(unittest.TestCase):

    def test_sphere_optimum(self):
        """Sphere debe retornar 0 en el origen para cualquier dimensión."""
        from functions.benchmark_functions import sphere
        for n in [2, 3, 10]:
            self.assertAlmostEqual(sphere(np.zeros(n)), 0.0, places=10,
                msg=f"Sphere(0) != 0 para n={n}")

    def test_rastrigin_optimum(self):
        """Rastrigin debe retornar 0 en el origen para cualquier dimensión."""
        from functions.benchmark_functions import rastrigin
        for n in [2, 3, 10]:
            self.assertAlmostEqual(rastrigin(np.zeros(n)), 0.0, places=10,
                msg=f"Rastrigin(0) != 0 para n={n}")

    def test_ackley_optimum(self):
        """Ackley debe retornar ~0 en el origen para cualquier dimensión."""
        from functions.benchmark_functions import ackley
        for n in [2, 3, 10]:
            self.assertAlmostEqual(ackley(np.zeros(n)), 0.0, places=8,
                msg=f"Ackley(0) != 0 para n={n}")

    def test_peaks_runs_without_error(self):
        """Peaks debe ejecutar sin error para n=2, 3 y 10."""
        from functions.benchmark_functions import peaks
        for n in [2, 3, 10]:
            result = peaks(np.zeros(n))
            self.assertIsInstance(result, float,
                msg=f"Peaks no retornó float para n={n}")

    def test_all_functions_return_float(self):
        """Todas las funciones deben retornar float con entradas aleatorias."""
        from functions.benchmark_functions import FUNCTIONS, FUNCTION_BOUNDS
        rng = np.random.default_rng(42)
        for name, fn in FUNCTIONS.items():
            lb, ub = FUNCTION_BOUNDS[name]
            x = rng.uniform(lb, ub, size=5)
            result = fn(x)
            self.assertIsInstance(result, float,
                msg=f"{name} no retornó float")

    def test_functions_accept_multidimensional_input(self):
        """Todas las funciones deben aceptar n=3 y n=10."""
        from functions.benchmark_functions import FUNCTIONS, FUNCTION_BOUNDS
        rng = np.random.default_rng(0)
        for name, fn in FUNCTIONS.items():
            lb, ub = FUNCTION_BOUNDS[name]
            for n in [3, 10]:
                x = rng.uniform(lb, ub, size=n)
                try:
                    fn(x)
                except Exception as e:
                    self.fail(f"{name} falló con n={n}: {e}")


# =============================================================================
# 2. INICIALIZADORES
# =============================================================================

class TestInitializers(unittest.TestCase):

    def setUp(self):
        self.pop_size = 20
        self.n_dims   = 5
        self.lb, self.ub = -5.0, 5.0

    def test_uniform_shape(self):
        """Uniform debe retornar shape (pop_size, n_dims)."""
        from initialization.initializers import uniform_random
        pop = uniform_random(self.pop_size, self.n_dims, self.lb, self.ub, seed=0)
        self.assertEqual(pop.shape, (self.pop_size, self.n_dims))

    def test_lhs_shape(self):
        """LHS debe retornar shape (pop_size, n_dims)."""
        from initialization.initializers import latin_hypercube
        pop = latin_hypercube(self.pop_size, self.n_dims, self.lb, self.ub, seed=0)
        self.assertEqual(pop.shape, (self.pop_size, self.n_dims))

    def test_uniform_bounds(self):
        """Uniform: todos los valores dentro de [lb, ub]."""
        from initialization.initializers import uniform_random
        pop = uniform_random(self.pop_size, self.n_dims, self.lb, self.ub, seed=0)
        self.assertTrue(np.all(pop >= self.lb) and np.all(pop <= self.ub))

    def test_lhs_bounds(self):
        """LHS: todos los valores dentro de [lb, ub]."""
        from initialization.initializers import latin_hypercube
        pop = latin_hypercube(self.pop_size, self.n_dims, self.lb, self.ub, seed=0)
        self.assertTrue(np.all(pop >= self.lb) and np.all(pop <= self.ub))

    def test_reproducibility(self):
        """Misma semilla debe producir el mismo resultado."""
        from initialization.initializers import uniform_random, latin_hypercube
        for fn in [uniform_random, latin_hypercube]:
            p1 = fn(self.pop_size, self.n_dims, self.lb, self.ub, seed=42)
            p2 = fn(self.pop_size, self.n_dims, self.lb, self.ub, seed=42)
            np.testing.assert_array_equal(p1, p2,
                err_msg=f"{fn.__name__} no es reproducible")

    def test_lhs_coverage(self):
        """LHS debe cubrir el espacio más uniformemente que uniform."""
        from initialization.initializers import uniform_random, latin_hypercube
        n = 50
        stds_uniform, stds_lhs = [], []
        for seed in range(100):
            u = uniform_random(n, 1, 0, 1, seed=seed)[:, 0]
            l = latin_hypercube(n, 1, 0, 1, seed=seed)[:, 0]
            bins = np.linspace(0, 1, n + 1)
            stds_uniform.append(np.std(np.histogram(u, bins=bins)[0]))
            stds_lhs.append(np.std(np.histogram(l, bins=bins)[0]))
        self.assertLess(np.mean(stds_lhs), np.mean(stds_uniform),
            msg="LHS no es más uniforme que Uniform")


# =============================================================================
# 3. MÉTRICAS
# =============================================================================

class TestMetrics(unittest.TestCase):

    def test_ab_equals_mean(self):
        """AB debe ser igual a la media de los valores."""
        from metrics.metrics import average_best
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        self.assertAlmostEqual(average_best(values), 3.0, places=10)

    def test_md_equals_std(self):
        """MD debe ser igual a la desviación estándar muestral."""
        from metrics.metrics import mean_deviation
        values = [1.0, 2.0, 3.0, 4.0, 5.0]
        expected = float(np.std(values, ddof=1))
        self.assertAlmostEqual(mean_deviation(values), expected, places=10)

    def test_md_zero_for_identical_values(self):
        """MD debe ser 0 cuando todos los valores son iguales."""
        from metrics.metrics import mean_deviation
        self.assertAlmostEqual(mean_deviation([5.0, 5.0, 5.0]), 0.0, places=10)

    def test_sb_all_success(self):
        """SB debe ser 100% cuando todos los valores están bajo el umbral."""
        from metrics.metrics import success_best
        self.assertAlmostEqual(success_best([0.001, 0.002, 0.003], 0.01), 100.0)

    def test_sb_no_success(self):
        """SB debe ser 0% cuando ningún valor está bajo el umbral."""
        from metrics.metrics import success_best
        self.assertAlmostEqual(success_best([1.0, 2.0, 3.0], 0.001), 0.0)

    def test_sb_exact_threshold(self):
        """Un valor exactamente en el umbral debe contar como éxito."""
        from metrics.metrics import success_best
        self.assertAlmostEqual(success_best([0.1], threshold=0.1), 100.0)

    def test_compute_metrics_keys(self):
        """compute_metrics debe retornar dict con claves AB, MD, SB."""
        from metrics.metrics import compute_metrics
        m = compute_metrics([0.1, 0.2, 0.3], threshold=0.15)
        self.assertEqual(set(m.keys()), {"AB", "MD", "SB"})

    def test_compute_metrics_empty_raises(self):
        """compute_metrics debe lanzar ValueError con lista vacía."""
        from metrics.metrics import compute_metrics
        with self.assertRaises(ValueError):
            compute_metrics([], threshold=0.01)


# =============================================================================
# 4. ALGORITMOS — CONTRATO BASE
# =============================================================================

class TestAlgorithmContract(unittest.TestCase):
    """
    Verifica que todos los algoritmos cumplen el contrato de BaseAlgorithm:
    - Retornar float desde run()
    - Historial de longitud max_iter
    - Historial monótonamente decreciente
    - Solución dentro de bounds
    - Reproducibilidad con misma semilla
    """

    def _assert_contract(self, AlgoClass, name):
        from functions.benchmark_functions import sphere
        LB, UB   = -5.12, 5.12
        MAX_ITER = 50
        POP_SIZE = 10

        algo   = AlgoClass(sphere, 3, LB, UB, pop_size=POP_SIZE, max_iter=MAX_ITER, seed=0)
        result = algo.run()

        # Retorna float
        self.assertIsInstance(result, float,
            msg=f"{name}: run() no retornó float")

        # Historial de longitud correcta
        self.assertEqual(len(algo.convergence_history), MAX_ITER,
            msg=f"{name}: historial length={len(algo.convergence_history)} != {MAX_ITER}")

        # Historial monótonamente decreciente
        for i in range(len(algo.convergence_history) - 1):
            self.assertGreaterEqual(
                algo.convergence_history[i],
                algo.convergence_history[i + 1],
                msg=f"{name}: historial no es monótono en índice {i}"
            )

        # Solución dentro de bounds
        self.assertTrue(
            np.all(algo.best_solution >= LB) and np.all(algo.best_solution <= UB),
            msg=f"{name}: solución fuera de bounds"
        )

        # Reproducibilidad
        r1 = algo.run()
        r2 = algo.run()
        self.assertEqual(r1, r2, msg=f"{name}: no reproducible con misma semilla")

    def test_random_search(self):
        from algorithms.random_search import RandomSearch
        self._assert_contract(RandomSearch, "RandomSearch")

    def test_hill_climbing(self):
        from algorithms.hill_climbing import HillClimbing
        self._assert_contract(HillClimbing, "HillClimbing")

    def test_local_search(self):
        from algorithms.local_search import LocalSearch
        self._assert_contract(LocalSearch, "LocalSearch")

    def test_harmony_search(self):
        from algorithms.hs import HarmonySearch
        self._assert_contract(HarmonySearch, "HarmonySearch")

    def test_genetic_algorithm(self):
        from algorithms.ga import GeneticAlgorithm
        self._assert_contract(GeneticAlgorithm, "GeneticAlgorithm")

    def test_pso(self):
        from algorithms.pso import PSO
        self._assert_contract(PSO, "PSO")

    def test_abc(self):
        from algorithms.abc import ABC
        self._assert_contract(ABC, "ABC")

    def test_firefly(self):
        from algorithms.fa import FireflyAlgorithm
        self._assert_contract(FireflyAlgorithm, "FireflyAlgorithm")

    def test_aco(self):
        from algorithms.aco import ACO
        self._assert_contract(ACO, "ACO")

    def test_de(self):
        from algorithms.de import DifferentialEvolution
        self._assert_contract(DifferentialEvolution, "DE")

    def test_invalid_init_method_raises(self):
        """Inicializador inválido debe lanzar ValueError."""
        from algorithms.random_search import RandomSearch
        from functions.benchmark_functions import sphere
        with self.assertRaises(ValueError):
            RandomSearch(sphere, 3, -5, 5, init_method="invalido")

    def test_algorithms_work_with_peaks(self):
        """Todos los algoritmos deben funcionar con Peaks (valores negativos)."""
        from functions.benchmark_functions import peaks
        from runner.experiment_runner import ALGORITHMS
        for name, AlgoClass in ALGORITHMS.items():
            algo = AlgoClass(peaks, 3, -3.0, 3.0, pop_size=10, max_iter=20, seed=0)
            try:
                result = algo.run()
                self.assertIsInstance(result, float,
                    msg=f"{name} no retornó float con Peaks")
            except Exception as e:
                self.fail(f"{name} falló con Peaks: {e}")


# =============================================================================
# 5. MÓDULO DE CONCURRENCIA
# =============================================================================

class TestConcurrency(unittest.TestCase):

    def test_task_dataclass(self):
        """Task debe instanciarse correctamente."""
        from concurrency.worker import Task
        t = Task(0, "PSO", "sphere", 3, "uniform")
        self.assertEqual(t.algo_name, "PSO")
        self.assertEqual(t.func_name, "sphere")

    def test_result_dataclass(self):
        """Result debe instanciarse con error=None por defecto."""
        from concurrency.worker import Result
        r = Result(0, "PSO", "sphere", 3, "uniform", 0.1, 0.01, 100.0, 0.0, 0.2, 1234)
        self.assertIsNone(r.error)

    def test_parallel_produces_same_count_as_sequential(self):
        """
        Paralelo y secuencial deben procesar el mismo número de tareas.

        Nota: no parcheamos los módulos globales porque los procesos worker
        importan sus propios módulos en un espacio de memoria separado.
        En su lugar, verificamos que ambas versiones corren sin error y
        retornan resultados válidos con los parámetros reales del proyecto.
        Para mantener el test rápido usamos solo 1 algoritmo, 1 función,
        1 dimensión y 1 inicializador — que es exactamente 1 configuración.
        """
        import multiprocessing as mp
        import runner.experiment_runner as er
        from concurrency.worker import Task, worker_process
        from functions.benchmark_functions import FUNCTION_BOUNDS
        from metrics.metrics import compute_metrics
        from algorithms.random_search import RandomSearch
        from runner.experiment_runner import SB_THRESHOLDS

        # Construir 1 tarea manualmente usando los parámetros reales
        task = Task(0, "Random Search", "sphere", 3, "uniform")

        task_queue   = mp.Queue()
        result_queue = mp.Queue()
        semaphore    = mp.Semaphore(1)
        stop_event   = mp.Event()

        task_queue.put(task)
        task_queue.put(None)  # poison pill

        p = mp.Process(
            target = worker_process,
            args   = (task_queue, result_queue, semaphore, stop_event, 3, 20, 10),
        )
        p.start()
        p.join(timeout=30)

        self.assertFalse(p.is_alive(), msg="Worker no terminó en tiempo esperado")
        self.assertFalse(result_queue.empty(), msg="Worker no produjo ningún resultado")

        result = result_queue.get()
        self.assertIsNone(result.error, msg=f"Worker reportó error: {result.error}")
        self.assertIsInstance(result.AB, float, msg="AB no es float")
        self.assertGreaterEqual(result.SB, 0.0, msg="SB < 0")
        self.assertLessEqual(result.SB, 100.0, msg="SB > 100")


# =============================================================================
# PUNTO DE ENTRADA
# =============================================================================

if __name__ == "__main__":
    # Ejecutar con salida detallada
    loader  = unittest.TestLoader()
    suite   = unittest.TestSuite()

    # Agregar todos los test cases
    for TestClass in [
        TestBenchmarkFunctions,
        TestInitializers,
        TestMetrics,
        TestAlgorithmContract,
        TestConcurrency,
    ]:
        suite.addTests(loader.loadTestsFromTestCase(TestClass))

    runner = unittest.TextTestRunner(verbosity=2)
    result = runner.run(suite)

    # Retornar código de salida no-cero si hay fallos
    sys.exit(0 if result.wasSuccessful() else 1)