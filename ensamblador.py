from compatibilidad import calcular_matrices
from parches import extraer_parches
import numpy as np
import cv2
import matplotlib.pyplot as plt
import scipy
from utils import best_dupla, es_mutuo, cerrar_canvas, normalizar_matrices, cambio_piezas,  e_total, probar_des





def ensamblador_A(H, V, R, C, rs, cs, rt, ct):
    new_image = np.full((R, C), -1) # la imagen parte vacia
    
    klaje = rs * C + cs

    # se rellena la primera imagen
    new_image[rt,ct] = klaje

    
        
    usadas = np.zeros(R*C, dtype=bool) # mariz de booleanos

    usadas[klaje] = True

    while (new_image == -1).any():
        celdas_vacias = np.argwhere(new_image == -1)
        mejor = (np.inf, None, None, None) #mejor por iteracion

        for r, c in celdas_vacias:
            n = 0 # contador por iteracion
            costos = np.zeros(R*C)

            if (c + 1 < C) and (new_image[r, c + 1] != -1):
                j = new_image[r, c+1]
                costos  += H[:, j]
                n += 1
            # checkear izq
            if (c - 1 >= 0) and (new_image[r, c - 1] != -1):
                
                j = new_image[r, c-1]
                costos  += H[j, :]
                n += 1 
            # checkear arriba
            if (r - 1 >= 0) and (new_image[r - 1, c] != -1):
                
                j = new_image[r-1, c]
                costos  += V[j, :]
                n += 1  
            # checkear abajo
            if (r + 1 < R) and (new_image[r + 1, c] != -1):
                
                j = new_image[r + 1, c]
                costos  += V[:, j]
                n += 1

            if n == 0:
                continue

            costos = costos / n 
            costos[usadas] = np.inf
            candidato = np.argmin(costos)
            ordenadas = np.sort(costos)
            c1 = ordenadas[0]
            c2 = ordenadas[1]
            razon = (c1 + 1e-9) / (c2 + 1e-9) # razon para comparar la mejor



            if razon < mejor[0]:
                mejor = (razon, r, c, candidato)


        if mejor[3] is not None:
            _, r_b, c_b, k_b = mejor
            new_image[r_b, c_b] = k_b # se coloca el parche
            usadas[k_b] = True # se marca el parche en usada

    return new_image




def ensamblador_B(H, V, R, C, rs, cs, rt, ct):
    filas_c, cols_c = 2 * R + 1, 2 * C + 1
    canvas = np.full((filas_c, cols_c), -1) #un canvas lo suficientemente grande para abarcar todos los desplazamientos
    
    klaje = rs * C + cs
        
    usadas = np.zeros(R*C, dtype=bool)

    mejor_dupla = best_dupla(H, V)
    r0, c0 = R, C #elegir un punto arbitrario
    p1, p2 = mejor_dupla["parche_1"], mejor_dupla["parche_2"]

    canvas[r0, c0] = p1
    usadas[p1] = True

    if mejor_dupla["dir"] == "der":
     r1, c1_pos = (r0, c0 + 1)
    else:
     r1, c1_pos = (r0 + 1, c0)
     
        

    canvas[r1, c1_pos] = p2
    usadas[p2] = True

    puesto_k = False
    ra, ca = None, None
    # verificar si p1 o p1 estan son el anclaje
    if p1 == klaje:
        puesto_k, ra, ca = True, r0, c0
    elif p2 == klaje:
        puesto_k, ra, ca = True, r1, c1_pos

    while not usadas.all(): 
        celdas_vacias = np.argwhere(canvas == -1)
    
        # mejor por iteracion
        mejor_multiple = (np.inf, None, None, None) #mejor cuando hay mas de un vecino
        mejor_uno = (np.inf, None, None, None)  # mejor cuando solo hay uno para comparar
        mejor = None

        ocupadas = np.argwhere(canvas != -1)
        r_min, c_min = ocupadas.min(axis=0)
        r_max, c_max = ocupadas.max(axis=0)
        # crear bounding box
        if puesto_k:
            r_min, c_min = ra - rt, ca - ct
            r_max, c_max = ra + (R - 1 - rt), ca + (C - 1 - ct)

        for r, c in celdas_vacias:
            n = 0 # contador por iteracion
            costos = np.zeros(R*C)
            vecino = []
            nuevo_alto = max(r_max, r) - min(r_min, r) + 1
            nuevo_ancho = max(c_max, c) - min(c_min, c) + 1
            if nuevo_alto > R or nuevo_ancho > C:
                continue # saltarse las que estan fuera del bounding box
            

            if (c + 1 < cols_c) and (canvas[r, c + 1] != -1):
                j = canvas[r, c+1]
                costos  += H[:, j]
                n += 1
                vecino.append((j, "der"))

            # checkear izq
            if (c - 1 >= 0) and (canvas[r, c - 1] != -1):
                
                j = canvas[r, c-1]
                costos  += H[j, :]
                n += 1
                vecino.append((j, "izq"))    
        
            # checkear arriba
            if (r - 1 >= 0) and (canvas[r - 1, c] != -1):
                
                j = canvas[r-1, c]
                costos  += V[j, :]
                n += 1
                vecino.append((j, "arr"))
            
            # checkear abajo
            if (r + 1 < filas_c) and (canvas[r + 1, c] != -1):
                
                j = canvas[r + 1, c]
                costos  += V[:, j]
                n += 1
                vecino.append((j, "ab"))

            if n == 0:
                continue

            costos = costos / n

            costos[usadas] = np.inf
            if not puesto_k:
                ok_r = (r - rt <= r_min) and (r - rt + R - 1 >= r_max)
                ok_c = (c - ct <= c_min) and (c - ct + C - 1 >= c_max)
                if not (ok_r and ok_c):
                    costos[klaje] = np.inf

            candidato = np.argmin(costos)
            ordenadas = np.sort(costos)
            c1 = ordenadas[0]
            c2 = ordenadas[1]
            if not np.isfinite(costos).any():  #evitar inf/inf
                continue
            razon = (c1 + 1e-9) / (c2 + 1e-9) # razon para comparar la mejor
        
            
            if n >= 2:
                mutuo = all(es_mutuo(candidato, j, tipo, H, V, usadas) for j, tipo in vecino)
                if razon < mejor_multiple[0] and mutuo:
                    mejor_multiple = (razon, r, c, candidato) # se elije con respecto a la razon
            elif n == 1:
                
                mutuo = all(es_mutuo(candidato, j, tipo, H, V, usadas) for j, tipo in vecino)
                if razon < mejor_uno[0] and mutuo:
                    mejor_uno = (razon, r, c, candidato)
            else:
                continue

                
            
        # se elige el mejor dependiendo del caso, se prioriza vecinos    
        if mejor_multiple[1] is not None:
            mejor = mejor_multiple
        elif mejor_uno[1] is not None:
            mejor = mejor_uno 
        

        if mejor != None and mejor[1] != None:

            _, r_b, c_b, k_b = mejor
            if k_b == klaje:
                puesto_k = True

                ra, ca = r_b , c_b

            canvas[r_b, c_b] = k_b # se coloca la imagen
            usadas[k_b] = True # se quita la imagen de las usadas
        else:
            break

    mejor_e, mejor_cand = np.inf, None #menor energia, mejor candidato
    if puesto_k: # si se llega al anclaje, re-hacer el bounding box
        r_top = ra - rt
        c_left = ca - ct
        sub = canvas[r_top : r_top + R, c_left : c_left + C].copy()
        return cerrar_canvas(sub, R, C, H, V) # se termina el canvas
    else:
        # si nunca se llega al anclaje
        ocupadas = np.argwhere(canvas != -1)
        r_min, c_min = ocupadas.min(axis=0)
        r_max, c_max = ocupadas.max(axis=0)

        if (r_max - r_min + 1) > R or (c_max - c_min + 1) > C:
            return None


        for r_top in range(0, filas_c - R + 1):
            if not (r_top <= r_min and r_max <= r_top + R - 1):
                continue
            for c_left in range(0, cols_c - C + 1):
                if not (c_left <= c_min and c_max <= c_left + C - 1):
                    continue

                sub = canvas[r_top : r_top + R, c_left : c_left + C].copy()
                
                sub[rt, ct] = klaje
                candidato = cerrar_canvas(sub, R, C, H, V)
                energia = e_total(candidato, R, C, H, V)
                if energia < mejor_e:
                    mejor_e, mejor_cand = energia, candidato # se elige el que tiene menor energia


    return mejor_cand





def ensamblador(H, V, R, C, rs, cs, rt, ct, max_pasadas = 2):
    H_n, V_n = normalizar_matrices(H, V)

    parte_A = ensamblador_A(H_n, V_n, R, C, rs, cs, rt, ct)
    parte_B = ensamblador_B(H_n, V_n, R, C, rs, cs, rt, ct)

    parte_A = cambio_piezas(parte_A, R, C, H_n, V_n, rt, ct, max_pasadas=max_pasadas)
    parte_B = cambio_piezas(parte_B, R, C, H_n, V_n, rt, ct, max_pasadas=max_pasadas)

    parte_B = probar_des(parte_B, R, C ,H, V, rs, cs, rt, ct)
    parte_A = probar_des(parte_A, R, C ,H, V, rs, cs, rt, ct)

    energia_A = e_total(parte_A, R, C, H, V)
    energia_B = e_total(parte_B, R, C, H, V)

    # se retorna la de menor energia si es que es valida
    if energia_A != np.inf and energia_B != np.inf: 
        if energia_A > energia_B:
            return parte_B
        else:
            return parte_A
    elif energia_A != np.inf and energia_B != np.inf:
        
        if parte_A is not None:
            return parte_A
        else:
            return parte_B
            
    elif energia_A == np.inf:
        return parte_B
    elif energia_B == np.inf:
        return parte_A

    if parte_A is not None:
        return parte_A
    else:
        return parte_B
    



