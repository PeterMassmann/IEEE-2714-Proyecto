# Proyecto IEE2714: Reconstrucción automática de mosaicos de parches


Este repositorio contiene todos los codigos y archivos para el proyecto

## Estructura de Archivos
* **`interlieve.py`:** Contiene la implementacion de la estimacion del interlieve.
* **`parches.py`:** Contiene extraccion de parches de una imagen
* **`randomizacion.py`:** Aca se randomizan los parches creando el mosaico y el ground thruth, se puede correr en la terminal para obtener un mosaico y un archivo ground thruth
* **`compatibilidad.py`:** Contiene la implementacion de las matrices de compatibilidad.
* **`ensamblador.py`:** Contiene la implementacion del ensamblador utilizado
* **`utils.py`:** Contiene funciones que utiliza el ensamblador para su correcto funcionamiento
* **`rellenar_img.py`:** Contiene las interpolaciones lineas y bilineal para rellenar el interlieve de la imagen.
* **`pruebas.py`:** Este archivo se encarga de ejecutar un barrido de anclajes y calcular las metricas de evaluacion
* **`main.py`:** Aca se puede obtener la imagen ensamblada para un cierto rt, ct, y la salida minima solicitada
* **`diagnosticos.py`:** En este archivo tiene los experimentos de RGB vs CIELAB, normalizacion, cambio de piezas y desplazamiento

## Librerias requeridas:

Se necesita las librerias: Numpy, cv2, matplotlib y scipy, para instalaras:

```bash
pip install numpy
pip install opencv-python
pip install matplotlib
pip install scipy
```

## Instrucciones de Ejecución y Reproducción de Resultados


Para generar los experimentos de RGB vs CILAB entre otros, ejecute en la terminal:
```bash
python diagnosticos.py
```
Los resultados se mostraran en la consola.

Para generar un barrido de anclajes y las metricas de evaluacion, ejecute en la terminal:

```bash
python pruebas.py
```
Los resultados se mostraran en la consola.

Por ultimo, si quiere una imagen ensamblada dado una coordenada rt, ct y rs, cs, ejecute en la terminal:

```bash
python main.py
```
Los resultados se mostraran en la consola y en pantalla.