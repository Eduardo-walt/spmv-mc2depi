import tarfile
from scipy.io import mmread
from scipy import sparse

# --- 1. EXTRAER TAR.GZ ---
print("Extrayendo archivo .mtx...")
with tarfile.open("mc2depi.tar.gz", "r:gz") as tar:
    tar.extractall()   # crea carpeta mc2depi/ con mc2depi.mtx

# --- 2. CARGAR MATRIZ DESDE EL .MTX ---
mtx_path = "mc2depi/mc2depi.mtx"

print("Leyendo matriz .mtx...")
A = mmread(mtx_path).tocsr()

print("Forma:", A.shape)
print("No ceros:", A.nnz)
print("Formato interno:", type(A))
