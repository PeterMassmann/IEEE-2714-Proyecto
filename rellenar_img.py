import numpy as np


def bilinear_cruce(q00, q01, q10, q11, h_c, w_c):

    q00 = np.asarray(q00, dtype=np.float64).reshape(1, 1, -1)
    q01 = np.asarray(q01, dtype=np.float64).reshape(1, 1, -1)
    q10 = np.asarray(q10, dtype=np.float64).reshape(1, 1, -1)
    q11 = np.asarray(q11, dtype=np.float64).reshape(1, 1, -1)

    u = np.linspace(0.0, 1.0, w_c)[None, :, None]
    v = np.linspace(0.0, 1.0, h_c)[:, None, None]

    top = (1.0 - u) * q00 + u * q01
    bot = (1.0 - u) * q10 + u * q11


    return (1.0 - v) * top + v * bot


def interpolar_sep(canvas, d, R, C, p_h, p_w):
    if d == 0:      
        return canvas

    img = canvas.astype(np.float64, copy=True)
    alto, ancho = img.shape[:2]

    

    s_h = p_h + d
    s_w = p_w + d
    q = d // 2

    # partes verticales
    for r in range(R):
        y0 = r * s_h + q
        y1 = min(y0 + p_h, alto)
        if y0 >= y1:
            continue

        for c in range(C - 1):
            x0 = c * s_w + q
            x_cruce0 = x0 + p_w
            x_next0 = (c + 1) * s_w + q

            x_izq = min(max(x_cruce0 - 1, 0), ancho - 1)
            x_der = min(max(x_next0, 0), ancho - 1)

            for k in range(d):
                x_hueco = x_cruce0 + k
                if x_hueco >= ancho:
                    break
                t = (k + 1) / (d + 1)
                img[y0:y1, x_hueco] = (1.0 - t) * img[y0:y1, x_izq] + t * img[y0:y1, x_der] # interpolacion lineal

    #partes horizontales
    for r in range(R - 1):
        y0 = r * s_h + q
        y_cruce0 = y0 + p_h
        y_next0 = (r + 1) * s_h + q

        y_sup = min(max(y_cruce0 - 1, 0), alto - 1)
        y_inf = min(max(y_next0, 0), alto - 1)

        for c in range(C):
            x0 = c * s_w + q
            x1 = min(x0 + p_w, ancho)
            if x0 >= x1:
                continue

            for m in range(d):
                y_hueco = y_cruce0 + m
                if y_hueco >= alto:
                    break
                s = (m + 1) / (d + 1)
                img[y_hueco, x0:x1] = (1.0 - s) * img[y_sup, x0:x1] + s * img[y_inf, x0:x1] # interpolacion lineal

    # cruce (interpolacion bilineal)
    for r in range(R - 1):
        y_cruce0 = r * s_h + q + p_h
        y_cruce1 = min(y_cruce0 + d, alto)
        if y_cruce0 >= y_cruce1: 
            continue
        y_arr_ref = min(max(y_cruce0 - 1, 0), alto - 1)
        y_abj_ref = min(max(y_cruce1, 0), alto - 1)

        for c in range(C - 1):
            x_cruce0 = c * s_w + q + p_w
            x_cruce1 = min(x_cruce0 + d, ancho)


            if x_cruce0 >= x_cruce1:
                continue


            x_izq_ref = min(max(x_cruce0 - 1, 0), ancho - 1)
            x_der_ref = min(max(x_cruce1, 0), ancho - 1)

            h_c = y_cruce1 - y_cruce0
            w_c = x_cruce1 - x_cruce0

            q00 = img[y_arr_ref, x_izq_ref]
            q01 = img[y_arr_ref, x_der_ref]
            q10 = img[y_abj_ref, x_izq_ref]
            q11 = img[y_abj_ref, x_der_ref]

            img[y_cruce0:y_cruce1, x_cruce0:x_cruce1] = bilinear_cruce(q00, q01, q10, q11, h_c, w_c)

    return np.clip(img, 0, 255).astype(canvas.dtype)