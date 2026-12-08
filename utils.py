from compatibilidad import calcular_matrices
from parches import extraer_parches
import numpy as np
import cv2
import matplotlib.pyplot as plt
from randomizacion import randomizar_parches
import scipy 

def best_dupla(H, V):
    N = H.shape[0]

    mejor = {"razon": np.inf, # razon para comparar y elegir
             "parche_1": None, # parche "original"
             "parche_2": None, # parche a la derecha o abajo del "original"
             "dir": None} # direccion del parche anterior (parche_2)
    
    for parche in range(N):
        # comparar derecha
        fila_h = H[parche].copy()
        fila_h[parche] = np.inf #marcar ocupada
        ord_fila_h = np.sort(fila_h) #ordenar
        razon_h = (ord_fila_h[0] + 1e-9) / (ord_fila_h[1] + 1e-9) # razon para comparar

        # comparar izq
        fila_v = V[parche].copy()
        fila_v[parche] = np.inf
        ord_fila_v = np.sort(fila_v)
        razon_v = (ord_fila_v[0] + 1e-9) / (ord_fila_v[1] + 1e-9) # razon para comparar

        # comparar
        if razon_h < mejor["razon"]:
            mejor["razon"] = razon_h
            mejor["parche_1"] = parche
            mejor["parche_2"] = int(np.argmin(fila_h))
            mejor["dir"] = "der"

        if razon_v < mejor["razon"]:
            mejor["razon"] = razon_v
            mejor["parche_1"] = parche
            mejor["parche_2"] = int(np.argmin(fila_v))
            mejor["dir"] = "ab"

    return mejor


def es_mutuo(k, j, dir, H, V, usadas): # elegir si el par es mejor par mutuo
    if dir == "der":
        fila = H[k, :].copy()
    elif dir == "izq":
        fila = H[:, k].copy()
    elif dir == "arr":
        fila = V[:, k].copy()
    else:
        fila = V[k, :].copy()

    valor_j = fila[j]
    fila[usadas] = np.inf
    fila[j] = valor_j                           
    return np.argmin(fila) == j

def costos_vecinos(canvas, r, c, k, R, C, H, V):
    costo = 0.0
    n = 0
    if c + 1 < C and canvas[r, c + 1] != -1:
        costo += H[k, canvas[r, c + 1]]
        n += 1
    if c - 1 >= 0 and canvas[r, c - 1] != -1:
        costo += H[canvas[r, c - 1], k]
        n += 1
    if r - 1 >= 0 and canvas[r - 1, c] != -1:
        costo += V[canvas[r - 1, c], k]
        n += 1
    if r + 1 < R and canvas[r + 1, c] != -1:
        costo += V[k, canvas[r + 1, c]]
        n += 1

    if n > 0:
        return (costo / n) 
    else:
        return 1.0
    


def cerrar_canvas(canvas, R, C, H, V):

    usadas = np.zeros(R*C, dtype=bool)
    salida = canvas.copy()
    ocupadas = salida[salida != -1]
    if np.any((ocupadas < 0) | (ocupadas >= R * C)):
        return None
    if len(np.unique(ocupadas)) != len(ocupadas):
        return None

    usadas[ocupadas] = True

    huecos = np.argwhere( salida == -1)
    libres = np.where(~usadas)[0]

    if len(huecos) != len(libres):
        return None # si la cantidad de parches a poner no es igual a los huecos libres
    if len(huecos) == 0:
        return salida


    cost_mat = np.zeros((len(huecos), len(libres)), dtype=float)

    for idx_h, (r, c) in enumerate(huecos):
        for idx_p, k in enumerate(libres):
            cost_mat[idx_h, idx_p] = costos_vecinos(salida, r, c, int(k), R, C, H, V) # crea una matriz de costos

    

    fila_ind, col_ind = scipy.optimize.linear_sum_assignment(cost_mat) #entrega los indices a colocar
    for r, c in zip(fila_ind, col_ind):
        hr, hc = huecos[r]
        salida[hr, hc] = int(libres[c]) # se coloca la imagen   

    return salida


def e_total(canvas, R, C, H, V):
    if canvas is None or canvas.shape != (R, C):
        return np.inf
    if (canvas == -1).any():
        return np.inf
    vals = canvas.reshape(-1) # se hace un array 1d
    if len(np.unique(vals)) != R * C:
        return np.inf

    energia = 0.0
    # la energia horizontal
    for r in range(R):
        for c in range(C - 1):
            energia += float(H[canvas[r, c], canvas[r, c + 1]])
    # energia vertical
    for r in range(R - 1):
        for c in range(C):
            energia += float(V[canvas[r, c], canvas[r + 1, c]])
    return energia

def normalizar_matrices(H,V):
    matrices = []
    for M in (H,V):
        M_norm = np.full_like(M, np.inf, dtype=float)
        N = M.shape[0]
        for i in range(N):
            fila = M[i]
            finitos = fila[np.isfinite(fila)]
            if finitos.size == 0:
                continue
            escala = float(np.percentile(finitos, 25))
            if escala <= 1e-12:
                escala = float(np.median(finitos))
            if escala <= 1e-12:
                escala = 1.0
            M_norm[i, np.isfinite(fila)] = finitos / escala
        matrices.append(M_norm)
    return matrices[0], matrices[1]



def cambio_piezas(tablero, R, C, H, V, rt, ct, max_pasadas=2):
    if tablero is None or tablero.shape != (R, C) or (tablero == -1).any():
        return tablero
    if len(np.unique(tablero)) != R * C:
        return tablero

    actual = tablero.copy()
    mejor_e = e_total(actual, R, C, H, V) # energia actual

    celdas = [
        (r, c)
        for r in range(R)
        for c in range(C)
        if not (r == rt and c == ct)
    ]

    for i in range(max_pasadas):
        mejora = False
        for idx1 in range(len(celdas)):
            r1, c1 = celdas[idx1]
            for idx2 in range(idx1 + 1, len(celdas)):
                r2, c2 = celdas[idx2]

                actual[r1, c1], actual[r2, c2] = actual[r2, c2], actual[r1, c1]
                e_cand = e_total(actual, R, C, H, V)

                if e_cand + 1e-12 < mejor_e:
                    mejor_e = e_cand
                    mejora = True
                else:
                    # Revertir si no mejora estrictamente
                    actual[r1, c1], actual[r2, c2] = actual[r2, c2], actual[r1, c1]

        if not mejora:
            break

    return actual

def probar_des(canvas, R, C, H, V, rs, cs, rt, ct, max_shift=1):
    if (canvas == -1).any() is None:
        return canvas
    klaje = rs * C + cs
    mejor_tab = canvas.copy()
    mejor_e = e_total(mejor_tab, R, C, H, V)
    shifts = range(-max_shift, max_shift + 1)

    for dr_s in shifts:
        for dc_s in shifts:
            if dr_s == 0 and dc_s == 0:
                continue

            base = np.full((R, C), -1, dtype=int)
            for r in range(R):
                nr = r + dr_s
                if not (0 <= nr < R):
                    continue
                for c in range(C):
                    nc = c + dc_s
                    if 0 <= nc < C:
                        base[nr, nc] = int(canvas[r, c])

            # Quitar klaje si quedó en otra celda para no duplicarlo
            base[base == klaje] = -1
            # Forzar el ancla obligatoria en su posición destino (rt, ct)
            base[rt, ct] = klaje

            cand = cerrar_canvas(base, R, C, H, V)
            e_cand = e_total(cand, R, C, H, V)

            if e_cand + 1e-12 < mejor_e: # verificar si el desplazamiento es realmente mejor
                mejor_e = e_cand
                mejor_tab = cand

    return mejor_tab


def visualizar_avance(new_image, imagen_mosaico, R, C, graficar):
    H, V, d = calcular_matrices(imagen_mosaico, R, C)
    parches = extraer_parches(imagen_mosaico, R, C, d)
    
    R, C = new_image.shape
    p_h, p_w = parches.shape[1], parches.shape[2]
    
    # reconstuir el tama;o a partir de d 
    s_h = p_h + d
    s_w = p_w + d
    q = d // 2
    
    H = R * s_h
    W = C * s_w
    
    # matriz en blanco 
    canvas = np.zeros((H, W, 3), dtype=parches.dtype)
    
    for r in range(R):
        for c in range(C):
            k = new_image[r, c]
            if k != -1:  # Si la celda tiene una pieza asignada
                y_dest = r * s_h + q
                x_dest = c * s_w + q
                canvas[y_dest : y_dest + p_h, x_dest : x_dest + p_w] = parches[k]

    if graficar:

        plt.figure(figsize=(15,8))
        plt.imshow(canvas)
        plt.show()

    return canvas, p_h, p_w
