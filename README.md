# Sistema Automatizado de Foto-Finish para Atletismo

Sistema de visión por computador para la detección, seguimiento e identificación de atletas en pruebas de velocidad, con generación automática de imágenes de foto-finish y clasificación según el orden de llegada.

## 1. Descripción del proyecto

Este proyecto desarrolla un sistema automatizado de foto-finish basado en técnicas de visión por computador, estimación de pose humana y seguimiento multiobjeto (*Multi-Object Tracking*).

El objetivo principal es identificar a los corredores durante una prueba de atletismo, realizar un seguimiento individual de sus movimientos y determinar el instante en el que cada uno cruza la línea de meta.

Para ello, el sistema procesa un vídeo fotograma a fotograma, detecta a los atletas mediante un modelo de inteligencia artificial basado en YOLO y estima sus posiciones corporales a partir de puntos anatómicos. Posteriormente, asigna una identificación única a cada corredor y mantiene su seguimiento a lo largo del vídeo.

La detección de llegada se realiza tomando como referencia la posición del torso, lo que permite estimar el instante de cruce de la línea de meta y establecer la clasificación final.

Además, el proyecto incorpora un sistema de seguridad basado en el reconocimiento de colores y figuras geométricas, que requiere la introducción de una secuencia específica de tarjetas para autorizar el inicio del procesamiento.

## 2. Funcionalidades principales

- **Sistema de seguridad:** reconocimiento de tarjetas mediante segmentación por color y análisis geométrico de contornos.
- **Detección de personas y estimación de pose:** utilización de YOLO para detectar corredores y extraer sus puntos anatómicos.
- **Seguimiento multiobjeto:** asignación y mantenimiento de identificadores únicos para cada corredor.
- **Predicción de movimiento:** utilización de filtros de Kalman para estimar la posición de los corredores entre fotogramas.
- **Asociación de detecciones:** combinación de distancia euclídea e IoU mediante el algoritmo húngaro.
- **Detección del cruce de meta:** identificación del instante en el que el torso de cada corredor atraviesa la línea de llegada.
- **Estimación temporal:** interpolación entre fotogramas consecutivos para obtener una estimación más precisa del instante de cruce.
- **Generación de foto-finish:** construcción de una imagen temporal mediante la concatenación de franjas verticales extraídas de la zona de meta.
- **Clasificación automática:** ordenación de los corredores según sus tiempos estimados de llegada.

## 3. Arquitectura del sistema

El proyecto se organiza en diferentes módulos independientes, cada uno responsable de una etapa específica del procesamiento.

| Archivo | Funcionalidad |
|---|---|
| `main.py` | Integración y ejecución del sistema completo. |
| `procesamiento_video.py` | Captura, lectura y procesamiento de los fotogramas del vídeo. |
| `deteccion_estimacion.py` | Detección de personas y estimación de pose mediante YOLO. |
| `tracking_multiobjeto.py` | Seguimiento de corredores y asignación de identificadores. |
| `deteccion_llegada.py` | Detección del cruce de la línea de meta y estimación de tiempos. |
| `seguridad.py` | Reconocimiento de colores y figuras geométricas para la autorización de acceso. |
| `Kalman-tracker.py` | Implementación del filtro de Kalman para la predicción del movimiento. |

## 4. Funcionamiento del sistema

### 4.1. Sistema de seguridad

Antes de iniciar el procesamiento del vídeo, el sistema requiere superar una secuencia de autorización basada en el reconocimiento de cuatro tarjetas:

1. Cruz roja.
2. Círculo amarillo.
3. Triángulo verde.
4. Cruz azul.

El reconocimiento se realiza mediante segmentación del espacio de color HSV, operaciones morfológicas y análisis geométrico de contornos.

Para reducir los errores de detección, se utiliza una validación temporal que comprueba la estabilidad de las detecciones a lo largo de varios fotogramas consecutivos.

El sistema permite utilizar una cámara independiente para esta etapa o realizar la autorización utilizando el propio vídeo de entrada.

### 4.2. Detección de corredores y estimación de pose

Para detectar a los atletas se utiliza un modelo YOLO de estimación de pose.

A diferencia de una detección convencional basada únicamente en cajas delimitadoras (*bounding boxes*), la estimación de pose permite obtener diferentes puntos anatómicos del cuerpo humano.

A partir de estos puntos se calcula una posición representativa del torso, utilizando las referencias anatómicas de hombros y caderas.

Esta posición será la referencia utilizada posteriormente para determinar el cruce de la línea de meta.

### 4.3. Seguimiento multiobjeto

Una vez detectados los corredores, el sistema debe mantener su identidad a lo largo de los distintos fotogramas del vídeo.

Para ello, se implementa un sistema de seguimiento multiobjeto que combina diferentes técnicas:

- **Filtro de Kalman:** predice la posición de cada corredor a partir de su movimiento anterior y actualiza dicha predicción con las nuevas detecciones.
- **Distancia euclídea:** mide la proximidad entre las posiciones predichas y las observadas.
- **Intersection over Union (IoU):** evalúa el solapamiento entre las cajas delimitadoras.
- **Algoritmo húngaro:** resuelve el problema de asignación entre las detecciones actuales y los corredores previamente identificados.

La combinación de estos métodos permite mantener identificadores persistentes y gestionar detecciones temporalmente perdidas.

### 4.4. Detección del cruce de la línea de meta

El sistema utiliza la posición horizontal del torso de cada corredor como referencia para determinar su llegada.

Cuando el torso atraviesa la coordenada correspondiente a la línea de meta, se registra el cruce.

Para mejorar la estimación temporal, se aplica interpolación lineal entre las posiciones del torso en dos fotogramas consecutivos. De esta manera, se estima el instante en el que se produce el cruce sin limitarse exclusivamente al tiempo de uno de los fotogramas.

Finalmente, el instante estimado se convierte en tiempo utilizando la frecuencia de fotogramas del vídeo (FPS).

La clasificación se obtiene ordenando los corredores según sus tiempos estimados de llegada.

### 4.5. Generación de la imagen de foto-finish

La imagen de foto-finish se construye mediante un procedimiento de composición temporal.

En cada fotograma se extrae una franja vertical de anchura reducida correspondiente a la zona de meta. Estas franjas se concatenan horizontalmente siguiendo el orden temporal de los fotogramas procesados.

El resultado es una imagen en la que se representa la evolución de los corredores a su paso por la línea de llegada.

La imagen generada se guarda automáticamente en:

`data/results/photo_finish.png`

Además, el sistema muestra la clasificación final junto con los tiempos estimados de llegada.

## 5. Tecnologías y herramientas utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal de desarrollo. |
| OpenCV | Procesamiento de vídeo e imágenes y operaciones de visión por computador. |
| NumPy | Operaciones numéricas y manipulación de matrices. |
| SciPy | Implementación del algoritmo húngaro para la asociación de detecciones. |
| Ultralytics YOLO | Detección de personas y estimación de pose. |
| Filtros de Kalman | Predicción y seguimiento del movimiento de los corredores. |

## 6. Estructura del repositorio

```text
automated-photo-finish-system/
│
├── main.py
│
├── modulos/
│   ├── procesamiento_video.py
│   ├── deteccion_estimacion.py
│   ├── tracking_multiobjeto.py
│   ├── Kalman-tracker.py
│   ├── deteccion_llegada.py
│   └── seguridad.py
│
├── data/
│   ├── videos/
│   └── results/
│
├── test/
│
├── yolo26n-pose.pt
│
└── README.md
```

## 7. Instalación y ejecución

### 7.1. Clonar el repositorio

```bash
git clone https://github.com/CeciliaDiazAlvaro/automated-photo-finish-system.git
cd automated-photo-finish-system
```

### 7.2. Crear un entorno virtual

Se recomienda utilizar un entorno virtual para gestionar las dependencias del proyecto.

```bash
python -m venv venv
```

En Windows, activar el entorno mediante:

```bash
venv\Scripts\activate
```

### 7.3. Instalar las dependencias

```bash
pip install numpy opencv-python scipy ultralytics
```

La instalación de Ultralytics incluye las dependencias necesarias de PyTorch. Para configuraciones específicas de GPU o CUDA, puede ser necesario adaptar su instalación.

### 7.4. Preparar los datos de entrada

Colocar el vídeo de entrada en la siguiente ubicación:

```text
data/videos/prueba.mp4
```

El sistema utiliza actualmente esta ruta por defecto. Si se desea procesar otro vídeo, será necesario modificar la variable `VIDEO_PATH` en `main.py`.

El modelo de estimación de pose `yolo26n-pose.pt` se encuentra incluido en el repositorio.

Si se activa la calibración de cámara, también deberá estar disponible el archivo:

```text
data/calibration_parameters.npz
```

### 7.5. Configurar y ejecutar el sistema

Antes de ejecutar el programa, se pueden modificar los principales parámetros de configuración en `main.py`:

- `SECURITY_MODE`: permite seleccionar entre una cámara independiente (`camera`) o el propio vídeo de entrada (`video`) para el sistema de seguridad.
- `SECURITY_CAMERA_INDEX`: índice de la cámara utilizada para la autorización.
- `USE_CALIBRATION`: activa o desactiva la calibración de cámara.
- `FINISH_X_RATIO`: determina la posición relativa de la línea de meta dentro del fotograma.
- `MAX_DISTANCE` y `MAX_MISSED`: parámetros relacionados con el seguimiento de corredores.

Para iniciar la aplicación:

```bash
python main.py
```

Durante el procesamiento se puede pulsar `q` o `ESC` para salir.

## 8. Resultados

Al finalizar el procesamiento, el sistema proporciona:

- Identificación de los corredores detectados.
- Seguimiento individual de sus trayectorias.
- Estimación de los tiempos de cruce de la línea de meta.
- Clasificación automática según el orden de llegada.
- Imagen de foto-finish generada y guardada en `data/results/photo_finish.png`.

## 9. Limitaciones y posibles mejoras

El sistema constituye un prototipo experimental de automatización del proceso de foto-finish y no sustituye a los sistemas profesionales homologados de cronometraje deportivo.

Entre las principales líneas de desarrollo futuro se encuentran:

- Mejorar la robustez del seguimiento ante oclusiones y situaciones de elevada proximidad entre corredores.
- Incrementar la precisión de la detección del cruce de meta y de su estimación temporal.
- Incorporar cámaras de mayor resolución y una configuración específica para la captura de la línea de llegada.
- Integrar múltiples cámaras para ampliar la cobertura de la pista y mejorar la continuidad del seguimiento.
- Desarrollar un sistema de cámaras PTZ (*Pan-Tilt-Zoom*) que permita seguir automáticamente a los corredores, manteniendo una cámara fija e independiente dedicada a la captura de foto-finish.

## 10. Autoría

Proyecto desarrollado en el ámbito de la Ingeniería Matemática e Inteligencia Artificial, centrado en la aplicación de técnicas de visión por computador al seguimiento automatizado de atletas y la generación de imágenes de foto-finish.

**Autores:**
- [CeciliaDiazAlvaro](https://github.com/CeciliaDiazAlvaro)
- [MarcoDeLaFuenteMontero](https://github.com/MarcoDeLaFuenteMontero)
