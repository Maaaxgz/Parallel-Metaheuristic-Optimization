import sys
import os

# Asegurar que el directorio raíz esté en el path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def main():
    """
    Punto de entrada del proyecto.

    Modos disponibles:
        python main.py sequential   — Ejecuta versión secuencial
        python main.py parallel     — Ejecuta versión paralela (Producer/Consumer)
        python main.py speedup      — Ejecuta benchmark de speedup
        python main.py              — Ejecuta versión secuencial por defecto
    """
    mode = sys.argv[1] if len(sys.argv) > 1 else "sequential"

    if mode == "sequential":
        from concurrency.parallel_runner import run_sequential
        run_sequential(output_csv="results_sequential.csv")

    elif mode == "parallel":
        from concurrency.parallel_runner import run_parallel
        run_parallel(output_csv="results_parallel.csv")

    elif mode == "speedup":
        from benchmarks.speedup import run_speedup_benchmark
        run_speedup_benchmark(output_csv="speedup_results.csv")

    else:
        print(f"Modo desconocido: '{mode}'")
        print("Uso: python main.py [sequential | parallel | speedup]")
        sys.exit(1)


if __name__ == "__main__":
    main()
