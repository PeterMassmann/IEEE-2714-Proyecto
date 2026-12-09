from ensamblador import ensamblador
from rellenar_img import interpolar_sep
from randomizacion import randomizar_parches
import cv2
from compatibilidad import calcular_matrices
import numpy as np
from parches import extraer_parches
from interleave import estimar_interleave
from compatibilidad import calcular_compatibilidades
from ensamblador import normalizar_matrices, ensamblador_A, ensamblador_B
from utils import cambio_piezas, probar_des, e_total
from pruebas import evaluar_todos_los_anclajes, diagnosticar_calidad_hv, A_pos, A_adj
import time

def calcular_compatibilidades_previa(parches):
    N = len(parches)
    H = np.empty((N, N), dtype=float)
    V = np.empty((N, N), dtype=float)

    izquierda = parches[:, :, 0, :].astype(float)
    derecha = parches[:, :, -1, :].astype(float)
    arriba = parches[:, 0, :, :].astype(float)
    abajo = parches[:, -1, :, :].astype(float)

    for i in range(N):
        H[i] = np.mean(np.abs(derecha[i] - izquierda), axis=(1, 2)) / 255
        V[i] = np.mean(np.abs(abajo[i] - arriba), axis=(1, 2)) / 255

    np.fill_diagonal(H, np.inf)
    np.fill_diagonal(V, np.inf)
    return H, V


def calcular_matrices_previa(imagen, R, C):
    d = estimar_interleave(imagen, R, C)
    parches = extraer_parches(imagen, R, C, d)
    H, V = calcular_compatibilidades_previa(parches)
    return H, V, d


def ensamblador(H, V, R, C, rs, cs, rt, ct, max_pasadas = 2):
    

    parte_A = ensamblador_A(H, V, R, C, rs, cs, rt, ct)
    parte_B = ensamblador_B(H, V, R, C, rs, cs, rt, ct)

    parte_A = cambio_piezas(parte_A, R, C, H, V, rt, ct, max_pasadas=max_pasadas)
    parte_B = cambio_piezas(parte_B, R, C, H, V, rt, ct, max_pasadas=max_pasadas)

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



def desplazamiento_dominante(p_est, P_GT, R, C):

    pos_gt = {int(P_GT[r, c]): (r, c) for r in range(R) for c in range(C)}
    deltas = []
    for r in range(R):
        for c in range(C):

            val = int(p_est[r, c])
            if val in pos_gt:
                r_true, c_true = pos_gt[val]
                deltas.append((r - r_true, c - c_true))
    if not deltas:
        return (0, 0), 0
    valores_d, cuentas = np.unique(deltas, axis=0, return_counts=True)
    idx_max = int(np.argmax(cuentas))
    return tuple(int(x) for x in valores_d[idx_max]), int(cuentas[idx_max])


# Prueba calidad entre rgb y cielab
def probar_rgb_vs_cielab(ruta_imagen, R=9, C=9, d=3, semilla=42, fn_rgb=None, fn_lab=None):
    img_bgr = cv2.imread(ruta_imagen)
    imagen = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mosaico, P_GT = randomizar_parches(imagen, R=R, C=C, d=d, semilla=semilla)

    H_rgb, V_rgb, _ = fn_rgb(mosaico, R, C)
    H_lab, V_lab, _ = fn_lab(mosaico, R, C)
    print(f" RGB vs CIELAB ({ruta_imagen}, {R}x{C}, d={d}) ")
    print("RGB")
    diagnosticar_calidad_hv(H_rgb, V_rgb, P_GT)
    print('CIELAB')
    diagnosticar_calidad_hv(H_lab, V_lab,P_GT)



# Prueba normalizacion
def probar_normalizacion(ruta_imagen, R=9, C=9, d=3, semilla=42, usar_norm=True, ensamblador_fn=None):
    img_bgr = cv2.imread(ruta_imagen)
    imagen = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mosaico, P_GT = randomizar_parches(imagen, R=R, C=C, d=d, semilla=semilla)
    H, V, d_est = calcular_matrices(mosaico, R, C)

    def wrapper(H_in, V_in, r_in, c_in, rs, cs, rt, ct):
        if usar_norm:
            H_use, V_use = normalizar_matrices(H_in, V_in)
        else:
            H_use, V_use = H_in, V_in
        return ensamblador_fn(H_use, V_use, r_in, c_in, rs, cs, rt, ct)


    t0 = time.perf_counter()
    res = evaluar_todos_los_anclajes(ruta_imagen, R, C, d, semilla,  wrapper)
    dt = time.perf_counter() - t0
    etiqueta = "CON normalizacion" if usar_norm else "SIN normalizacion"
    print(f"{etiqueta} ({ruta_imagen}, {R}x{C}, d={d}) en {dt:.2f}s")
    return res


#Prueba swaps y desplazamiento
def probar_refinamientos(
    ruta_imagen,
    R=9,
    C=9,
    d=3,
    semilla=42,
    anclajes=None,
    max_pasadas=2,
    A_pos_fn=None,
    A_adj_fn=None,
):
    if anclajes is None:
        anclajes = [(3, 6), (3, 1), (3, 5), (1, 8), (3, 0)] # anclajes de prueba

    img_bgr = cv2.imread(ruta_imagen)
    imagen = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    mosaico, P_GT = randomizar_parches(imagen, R=R, C=C, d=d, semilla=semilla)
    H, V, _ = calcular_matrices(mosaico, R, C)
    H_n, V_n = normalizar_matrices(H, V)

    print(f"Swaps y Desplazamiento ({ruta_imagen}, {R}x{C}, d={d}) ")
    for rt, ct in anclajes:

        k = int(P_GT[rt, ct])
        rs, cs = divmod(k, C)

        # Base
        pA = ensamblador_A(H_n, V_n, R, C, rs, cs, rt, ct)
        pB = ensamblador_B(H_n, V_n, R, C, rs, cs, rt, ct)

        if e_total(pA, R, C, H, V) <= e_total(pB, R, C, H, V):
            base = pA
        else:
            base = pB
       

        # con el swaps
        t0 = time.perf_counter()
        tras_swap = cambio_piezas(base.copy(), R, C, H_n, V_n, rt, ct, max_pasadas=max_pasadas)
        t_swap = time.perf_counter() - t0

        # con el desplazamientos
        t1 = time.perf_counter()
        tras_des = probar_des(tras_swap.copy(), R, C, H, V, rs, cs, rt, ct)
        t_des = time.perf_counter() - t1

        for nombre, tab, dt_op in [ ("Inicial", base, 0.0), ("+Swap", tras_swap, t_swap), ("+Desplaz", tras_des, t_des)]:

            apos = A_pos_fn(tab, P_GT)
            aadj = A_adj_fn(tab, P_GT)
            ener = e_total(tab, R, C, H, V)
            dom_d, n_d = desplazamiento_dominante(tab, P_GT, R, C)
            
            if np.any(tab == k):
                ancla_ok = tuple(np.argwhere(tab == k)[0]) == (rt, ct)
            else:
              ancla_ok = False


            print(
                f"  ({rt},{ct}) k={k:2d} [{nombre:8s}] | A_pos={apos:.4f} A_adj={aadj:.4f} "
                f"E={ener:.3f} | ancla_ok={ancla_ok} dom={dom_d}({n_d}/{R*C}) | t={dt_op:.3f}s"
            )
    


if __name__ == "__main__":

    # Probar decisiones de dise;o, se pueden cambiar los parametros
    
    probar_rgb_vs_cielab(
        "imagen_3_8bits.png", R=9, C=9, d=3,
        fn_rgb=calcular_matrices_previa, fn_lab=calcular_matrices
    )

    probar_normalizacion("imagen_3_8bits.png", R=9, C=9, d=3, usar_norm=False, ensamblador_fn=ensamblador)
    probar_normalizacion("imagen_3_8bits.png", R=9, C=9, d=3, usar_norm=True, ensamblador_fn=ensamblador)

    probar_refinamientos(
        "imagen_3_8bits.png", R=9, C=9, d=3,
        A_pos_fn=A_pos, A_adj_fn=A_adj
    )

