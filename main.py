from ensamblador import ensamblador
from rellenar_img import interpolar_sep
from randomizacion import randomizar_parches
import cv2
from compatibilidad import calcular_matrices
from utils import visualizar_avance
import time


def mostrar_imagen(img1, img2, titulos = ("img_original", "imagen_reconstruida")):
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(12, 6))
    for a, im, t in zip(ax, (img1, img2), titulos):
        a.imshow(im)
        a.set_title(t)
        a.axis("off")
    plt.tight_layout()
    plt.show()



if __name__ == "__main__":

    img_bgr = cv2.imread("imagen_5_8bits.png")
    imagen = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)

    # ejemplo
    R, C = 9,9
    d = 5
    semilla = 42
    mosaico, P_GT = randomizar_parches(imagen, R, C, d, semilla)
    H, V, d = calcular_matrices(mosaico, R, C)

    rt, ct = 3,7 # esto es input
    k = P_GT[rt, ct]
    rs, cs = divmod(k, C) # se puede cambiar, es solo de ejemplo

    imagen_ensamblada = ensamblador(H, V, R, C, rs, cs, rt, ct)
    
    canvas, p_h, p_w = visualizar_avance(imagen_ensamblada, mosaico, R, C, False)

    img_final = interpolar_sep(canvas, d, R, C, p_h, p_w)

    print(f"Size matriz P: {imagen_ensamblada.shape}")

    print(f'dim mosaico original:   {mosaico.shape}')
    print(f'dim img ensamblada:     {img_final.shape}')

    print("interlieve estimado:", d)
    t1 = time.perf_counter()
    dt = time.perf_counter() - t1
    print(f"Tiempo del algorimto: {dt:2f}")

    mostrar_imagen(imagen, img_final)



