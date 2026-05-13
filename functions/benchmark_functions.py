import numpy as np


# --- Bounds recomendados por funcion ---
# Sphere:   [-5.12, 5.12]
# Rastrigin:[-5.12, 5.12]
# Peaks:    [-3, 3]
# Ackley:   [-32.768, 32.768]

FUNCTION_BOUNDS = {
    "sphere":    (-5.12, 5.12),
    "rastrigin": (-5.12, 5.12),
    "peaks":     (-3.0,  3.0),
    "ackley":    (-32.768, 32.768),
}

# optimos globales conocidos (valor minimo de la funcion)
# Usados para calcular la metrica SB (umbral de exito)
FUNCTION_OPTIMA = {
    "sphere":    0.0,
    "rastrigin": 0.0,
    "peaks":     -6.5511,   # optimo aproximado de la funcion Peaks 2D base
    "ackley":    0.0,
}


def sphere(x: np.ndarray) -> float:
    """
    Funcion Sphere: f(x) = sum(x_i^2)
    Minimo global: f(0,...,0) = 0
    Dominio recomendado: [-5.12, 5.12]^n
    """
    return float(np.sum(x ** 2))


def rastrigin(x: np.ndarray) -> float:
    """
    Funcion Rastrigin: f(x) = 10n + sum(x_i^2 - 10*cos(2*pi*x_i))
    Minimo global: f(0,...,0) = 0
    Dominio recomendado: [-5.12, 5.12]^n
    """
    n = len(x)
    return float(10 * n + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def _peaks_2d(x: float, y: float) -> float:
    """
    Funcion Peaks clasica en 2D.
    Minimo global aproximado: -6.5511
    Dominio recomendado: [-3, 3]^2
    """
    term1 = 3 * (1 - x) ** 2 * np.exp(-(x ** 2) - (y + 1) ** 2)
    term2 = -10 * (x / 5 - x ** 3 - y ** 5) * np.exp(-x ** 2 - y ** 2)
    term3 = -1 / 3 * np.exp(-(x + 1) ** 2 - y ** 2)
    return float(term1 + term2 + term3)


def peaks(x: np.ndarray) -> float:
    """
    Extension multidimensional de Peaks mediante suma de pares consecutivos.
    Para n dimensiones: f(x) = sum(_peaks_2d(x_i, x_{i+1})) para i par.
    Si n es impar, el ultimo elemento se empareja con el primero (x_{n-1}, x_0).

    Decision de diseño: esta extension no es estandar en la literatura.
    Dominio recomendado: [-3, 3]^n
    """
    n = len(x)
    total = 0.0

    # Iterar sobre pares consecutivos (indices pares)
    i = 0
    while i < n - 1:
        total += _peaks_2d(x[i], x[i + 1])
        i += 2

    # Si n es impar, emparejar el ultimo elemento con el primero
    if n % 2 != 0:
        total += _peaks_2d(x[n - 1], x[0])

    return total


def ackley(x: np.ndarray) -> float:
    """
    Funcion Ackley: multimodal, ampliamente usada en benchmarks.
    Minimo global: f(0,...,0) = 0
    Dominio recomendado: [-32.768, 32.768]^n
    """
    n = len(x)
    a, b, c = 20, 0.2, 2 * np.pi

    sum_sq   = np.sum(x ** 2)
    sum_cos  = np.sum(np.cos(c * x))

    term1 = -a * np.exp(-b * np.sqrt(sum_sq / n))
    term2 = -np.exp(sum_cos / n)

    return float(term1 + term2 + a + np.e)


# Mapa de nombre a funcion para acceso dinamico desde el runner
FUNCTIONS = {
    "sphere":    sphere,
    "rastrigin": rastrigin,
    "peaks":     peaks,
    "ackley":    ackley,
}