import time
import cv2
import numpy as np
from compatibilidad import calcular_matrices
from parches import extraer_parches
from randomizacion import randomizar_parches
from ensamblador import ensamblador_B, ensamblador_A, e_total, ensamblador

def A_pos(p_est, p_gt):
    if p_est is None or p_est.shape != p_gt.shape:
        return 0.0
    R, C = p_gt.shape
    return float(np.sum(p_est == p_gt)) / float(R * C)


def extraer_adyacencias(tablero):
    R, C = tablero.shape
    horizontales = set()
    verticales = set()

    for r in range(R):
        for c in range(C - 1):
            a, b = int(tablero[r, c]), int(tablero[r, c + 1])
            if a != -1 and b != -1:
                horizontales.add((a, b))

    for r in range(R - 1):
        for c in range(C):
            a, b = int(tablero[r, c]), int(tablero[r + 1, c])
            if a != -1 and b != -1:
                verticales.add((a, b))

    return horizontales, verticales


def A_adj(p_est, p_gt):
    if p_est is None or p_est.shape != p_gt.shape:
        return 0.0
    R, C = p_gt.shape
    n_adj = R * (C - 1) + (R - 1) * C
    if n_adj <= 0:
        return 1.0

    h_gt, v_gt = extraer_adyacencias(p_gt)
    h_est, v_est = extraer_adyacencias(p_est)

    aciertos = len(h_gt.intersection(h_est)) + len(v_gt.intersection(v_est))
    return float(aciertos) / float(n_adj)


def evaluar_todos_los_anclajes(
    ruta_imagen, R=9, C=9, d=3, semilla=42, ensamblador_fn=None
):


    img_bgr = cv2.imread(ruta_imagen)
    if img_bgr is None:
        raise FileNotFoundError(f"No se pudo cargar la imagen: {ruta_imagen}")
    imagen = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    mosaico, P_GT = randomizar_parches(imagen, R=R, C=C, d=d, semilla=semilla)

    t0 = time.perf_counter()
    H, V, d_est = calcular_matrices(mosaico, R, C)
    t_pre = time.perf_counter() - t0

    resultados = []
    t_ensamble_total = 0.0
    

    for rt in range(R):
        for ct in range(C):
            k = int(P_GT[rt, ct])
            rs, cs = divmod(k, C)

            t1 = time.perf_counter()
            p_est = ensamblador_fn(H, V, R, C, rs, cs, rt, ct)
            dt = time.perf_counter() - t1
            t_ensamble_total += dt

            a_pos = A_pos(p_est, P_GT)
            a_adj = A_adj(p_est, P_GT)
            exito_estricto = np.isclose(a_pos, 1.0)
            

            resultados.append(
                {
                    "rt": rt,
                    "ct": ct,
                    "k": k,
                    "rs": rs,
                    "cs": cs,
                    "a_pos": a_pos,
                    "a_adj": a_adj,
                    "exito": exito_estricto,
                    "tiempo_s": dt,
                }
            )

    a_pos_vals = [r["a_pos"] for r in resultados]
    a_adj_vals = [r["a_adj"] for r in resultados]
    exitos = [r["exito"] for r in resultados]

    resumen = {
        "n_anclajes": len(resultados),
        "a_pos_media": float(np.mean(a_pos_vals)),
        "a_pos_min": float(np.min(a_pos_vals)),
        "a_pos_max": float(np.max(a_pos_vals)),
        "a_adj_media": float(np.mean(a_adj_vals)),
        "a_adj_min": float(np.min(a_adj_vals)),
        "a_adj_max": float(np.max(a_adj_vals)),
        "pct_exito": 100.0 * float(np.mean(exitos)),
        "n_exitos": int(np.sum(exitos)),
        "d_real": d,
        "d_est": d_est,
        "tiempo_pre_s": t_pre,
        "tiempo_ensamble_total_s": t_ensamble_total,
        "tiempo_promedio_anclaje_s": t_ensamble_total / max(1, len(resultados)),
    }

    print(f" Resumen ({R}x{C}, d_real={d}, d_est={d_est}, N={len(resultados)} anclajes) ")
    print(f"Porcentaje de exito (A_pos == 1.0): {resumen['pct_exito']:.4f}% ({resumen['n_exitos']}/{len(resultados)})")
    print(f"A_pos: media: {resumen['a_pos_media']:.4f} | min: {resumen['a_pos_min']:.4f} | max: {resumen['a_pos_max']:.4f}")
    print(f"A_adj: media: {resumen['a_adj_media']:.4f} | min: {resumen['a_adj_min']:.4f} | max: {resumen['a_adj_max']:.4f}")
    print(f"Tiempo:  pre: {t_pre:.4f}s | total {len(resultados)} anclajes: {t_ensamble_total:.4f}s | prom: {resumen['tiempo_promedio_anclaje_s']:.4f}s")

    # Peores casos
    peores = sorted(resultados, key=lambda x: (x["a_pos"], x["a_adj"]))[:5]
    print("\nPeores 5 anclajes:")
    for p in peores:
        print(
            f"  (rt={p['rt']}, ct={p['ct']}) k={p['k']:2d} -> "
            f"A_pos={p['a_pos']:.4f}, A_adj={p['a_adj']:.4f}, exito={p['exito']}, t={p['tiempo_s']:.4f}s"
        )

    return P_GT, H, V


def diagnosticar_calidad_hv(H, V, P_GT):
    R, C = P_GT.shape
    ranks_h = []
    ranks_v = []

    for r in range(R):
        for c in range(C - 1):
            a, b = int(P_GT[r, c]), int(P_GT[r, c + 1]) 
            orden = np.argsort(H[a]) # se ordena los indices de menor a mayor costo del parche a
            rank = int(np.where(orden == b)[0][0]) # indice donde aparece el vecino real b
            ranks_h.append(rank)

    for r in range(R - 1):
        for c in range(C):
            a, b = int(P_GT[r, c]), int(P_GT[r + 1, c])
            orden = np.argsort(V[a])
            rank = int(np.where(orden == b)[0][0])
            ranks_v.append(rank)
    # calculos estadisticos
    ranks = np.array(ranks_h + ranks_v)
    top1 = np.mean(ranks == 0) * 100
    top3 = np.mean(ranks < 3) * 100
    top5 = np.mean(ranks < 5) * 100
    print(f"Calidad pura H/V: s Top-1: {top1:.2f}% | Top-3: {top3:.2f}% | Top-5: {top5:.2f}% | Peor rank: {ranks.max()}")


if __name__ == "__main__":
    
    # Pruebas generales, es posible cambiar las imagenes, d,  R, C y la semilla
    print("Imagen: 2")

    P_GT, H, V = evaluar_todos_los_anclajes(
        ruta_imagen="imagen_2_8bits.png",
        R=8,
        C=8,
        d=5,
        semilla=42,
        ensamblador_fn=ensamblador,
    )
    diagnosticar_calidad_hv(H,V,P_GT)
    print("Imagen: 3")
    P_GT, H, V = evaluar_todos_los_anclajes(
        ruta_imagen="imagen_3_8bits.png",
        R=9,
        C=9,
        d=5,
        semilla=42,
        ensamblador_fn=ensamblador,
    )
    diagnosticar_calidad_hv(H,V,P_GT)
    print("Imagen: 4")
    P_GT, H, V = evaluar_todos_los_anclajes(
        ruta_imagen="imagen_4_8bits.png",
        R=9,
        C=9,
        d=5,
        semilla=42,
        ensamblador_fn=ensamblador,
    )
    diagnosticar_calidad_hv(H,V,P_GT)
    print("Imagen: 5")
    P_GT, H, V = evaluar_todos_los_anclajes(
        ruta_imagen="imagen_5_8bits.png",
        R=9,
        C=9,
        d=5,
        semilla=42,
        ensamblador_fn=ensamblador,
    )
    diagnosticar_calidad_hv(H,V,P_GT)
    