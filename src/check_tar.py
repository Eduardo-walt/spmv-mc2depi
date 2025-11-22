import tarfile

with tarfile.open("mc2depi.tar.gz", "r:gz") as tar:
    print("Contenido del .tar.gz:")
    tar.list()       # muestra la estructura interna
