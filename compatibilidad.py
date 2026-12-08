import cv2
import numpy as np

from interleave import estimar_interleave
from parches import extraer_parches


def calcular_compatibilidades(parches):
    N = len(parches)
    H = np.empty((N, N), dtype=float)
    V = np.empty((N, N), dtype=float)

    # convertir parche a parche (cada uno tiene shape (p_h, p_w, 3))
    parches_lab = np.array(
        [cv2.cvtColor(p, cv2.COLOR_RGB2Lab) for p in parches],
        dtype=float,
    ) / 255.0

    izquierda = parches_lab[:, :, 0, :]
    derecha = parches_lab[:, :, -1, :]
    arriba = parches_lab[:, 0, :, :]
    abajo = parches_lab[:, -1, :, :]

    for i in range(N):
        H[i] = np.mean(np.abs(derecha[i] - izquierda), axis=(1, 2))
        V[i] = np.mean(np.abs(abajo[i] - arriba), axis=(1, 2))

    np.fill_diagonal(H, np.inf)
    np.fill_diagonal(V, np.inf)
    return H, V


def calcular_matrices(imagen, R, C):
    d = estimar_interleave(imagen, R, C)
    parches = extraer_parches(imagen, R, C, d)
    H, V = calcular_compatibilidades(parches)
    return H, V, d
