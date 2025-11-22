import time
import numpy as np
from scipy.io import mmread

# ==============================================
# Cargar matriz desde la ruta relativa
# (estamos en src/, subimos a ../data/)
# ==============================================

MTX_PATH = "../data/mc2depi/mc2depi.mtx"

print("Cargando matriz desde:", MTX_PATH)
A = mmread(MTX_PATH).tocsr()
print("Matriz cargada:", A.shape, "nnz =", A.nnz)

# Crear vector denso aleatorio
x = np.random.rand(A.shape[1])

# ==============================================
# Benchmark base CSR
# ==============================================

def benchmark_spmv(A, x, reps=5):
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = A @ x
        tiempos.append(time.perf_counter() - t0)

    t = min(tiempos)        # usamos el mejor tiempo
    gflops = (2 * A.nnz) / t / 1e9  # 2 ops por no-cero

    print("\n===== Resultados SpMV (CSR) =====")
    print(f"Tiempo mínimo: {t*1000:.2f} ms")
    print(f"Rendimiento: {gflops:.4f} GFLOP/s")

benchmark_spmv(A, x)
