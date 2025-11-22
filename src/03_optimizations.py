import time
import numpy as np
from scipy.io import mmread
from scipy import sparse
from scipy.sparse.csgraph import reverse_cuthill_mckee

# ==========================================
# Cargar matriz
# ==========================================

MTX_PATH = "../data/mc2depi/mc2depi.mtx"

print("Cargando matriz desde:", MTX_PATH)
A = mmread(MTX_PATH).tocsr()
n = A.shape[0]
print("Matriz cargada:", A.shape, "nnz =", A.nnz)

# Vector aleatorio
x = np.random.rand(n)

# ==========================================
# Función de benchmark
# ==========================================

def benchmark(A, x, reps=5):
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = A @ x
        tiempos.append(time.perf_counter() - t0)
    t = min(tiempos)
    gflops = (2 * A.nnz) / t / 1e9
    return t, gflops

# ==========================================
# O0 → Baseline CSR
# ==========================================

print("\n==== O0: CSR BASELINE ====")
t0, g0 = benchmark(A, x)
print(f"Tiempo: {t0*1000:.3f} ms | {g0:.4f} GFLOP/s")

# ==========================================
# O1 → FLOAT32 (reduce tráfico de memoria)
# ==========================================

print("\n==== O1: CSR FLOAT32 ====")
A32 = A.astype(np.float32)
x32 = x.astype(np.float32)
t1, g1 = benchmark(A32, x32)
print(f"Tiempo: {t1*1000:.3f} ms | {g1:.4f} GFLOP/s")

# ==========================================
# O2 → RCM (Reverse Cuthill–McKee)
# ==========================================

print("\n==== O2: RCM REORDERING ====")
perm = reverse_cuthill_mckee(A)
A_rcm = A[perm, :][:, perm]
x_rcm = x[perm]
t2, g2 = benchmark(A_rcm, x_rcm)
print(f"Tiempo: {t2*1000:.3f} ms | {g2:.4f} GFLOP/s")

# ==========================================
# O3 → BSR BLOCK FORMAT
# ==========================================

print("\n==== O3: BSR (blocksize test) ====")

block_sizes = [(1,1), (1,2), (2,1)]

for bs in block_sizes:
    try:
        print(f"Probando blocksize={bs} ...")
        A_bsr = A.tobsr(blocksize=bs)
        t, g = benchmark(A_bsr, x)
        print(f"BSR {bs}: {t*1000:.3f} ms | {g:.4f} GFLOP/s")
    except Exception as e:
        print(f"BSR {bs} falló: {e}")


# ==========================================
# O4 → SPMM (multiplicar varios vectores)
# ==========================================

print("\n==== O4: SPMM (k=8 vectores) ====")
k = 8
X = np.random.rand(n, k)
t0 = time.perf_counter()
Y = A @ X
t4 = time.perf_counter() - t0
g4 = (2 * A.nnz * k) / t4 / 1e9
print(f"Tiempo: {t4*1000:.3f} ms | {g4:.4f} GFLOP/s")
