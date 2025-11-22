import numpy as np
import matplotlib.pyplot as plt
from scipy.io import mmread
from scipy.sparse.csgraph import reverse_cuthill_mckee
from scipy import sparse
import time

# ---------------------------------------------
# Cargar matriz
# ---------------------------------------------
A = mmread("../data/mc2depi/mc2depi.mtx").tocsr()
n = A.shape[0]
x = np.random.rand(n)

def benchmark(A, x, reps=5):
    tiempos = []
    for _ in range(reps):
        t0 = time.perf_counter()
        y = A @ x
        tiempos.append(time.perf_counter() - t0)
    t = min(tiempos)
    gflops = (2 * A.nnz) / t / 1e9
    return t, gflops

# ---------------------------------------------
# REALIZAR TODAS LAS OPTIMIZACIONES
# ---------------------------------------------

labels = ["CSR", "float32", "RCM", "BSR(1x1)", "SpMM(k=8)"]
times = []
flops = []

# O0 CSR
t0, g0 = benchmark(A, x)
times.append(t0)
flops.append(g0)

# O1 float32
A32 = A.astype(np.float32)
x32 = x.astype(np.float32)
t1, g1 = benchmark(A32, x32)
times.append(t1)
flops.append(g1)

# O2 RCM
perm = reverse_cuthill_mckee(A)
A_rcm = A[perm, :][:, perm]
x_rcm = x[perm]
t2, g2 = benchmark(A_rcm, x_rcm)
times.append(t2)
flops.append(g2)

# O3 BSR (1x1)
A_bsr = A.tobsr(blocksize=(1, 1))
t3, g3 = benchmark(A_bsr, x)
times.append(t3)
flops.append(g3)

# O4 SpMM
k = 8
X = np.random.rand(n, k)
t0 = time.perf_counter()
Y = A @ X
t4 = time.perf_counter() - t0
g4 = (2 * A.nnz * k) / t4 / 1e9
times.append(t4)
flops.append(g4)

# ---------------------------------------------
# GRAFICO DE GFLOPS
# ---------------------------------------------

plt.figure(figsize=(8,5))
plt.bar(labels, flops, color=["skyblue","orange","green","red","purple"])
plt.ylabel("GFLOP/s")
plt.title("Comparación de rendimiento SpMV/SpMM")
plt.grid(axis='y', linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("../plot_gflops.png", dpi=300)
plt.close()

# ---------------------------------------------
# GRAFICO DE TIEMPO
# ---------------------------------------------

plt.figure(figsize=(8,5))
plt.bar(labels, np.array(times)*1000, color=["skyblue","orange","green","red","purple"])
plt.ylabel("Tiempo (ms)")
plt.title("Comparación de tiempos de ejecución")
plt.grid(axis='y', linestyle="--", alpha=0.6)
plt.tight_layout()
plt.savefig("../plot_times.png", dpi=300)
plt.close()

print("Gráficos generados como:")
print(" - plot_gflops.png")
print(" - plot_times.png")
