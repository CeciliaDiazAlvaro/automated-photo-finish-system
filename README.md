# Sistema Automatizado de Foto-Finish para Atletismo

Sistema de visión por computador para la detección, identificación y seguimiento de atletas en pruebas de velocidad, con generación automática de imágenes de foto-finish y clasificación según el orden estimado de llegada.

## 1. Descripción del proyecto

Este proyecto desarrolla un sistema automatizado de foto-finish basado en técnicas de visión por computador, estimación de pose humana y seguimiento multiobjeto (*Multi-Object Tracking*).

El objetivo principal es detectar a los corredores durante una prueba de atletismo, realizar un seguimiento individual de sus movimientos y estimar el instante en el que cada uno cruza la línea de meta.

Para ello, el sistema procesa un vídeo fotograma a fotograma mediante un modelo de inteligencia artificial basado en YOLO, capaz de detectar personas y estimar sus puntos anatómicos. A partir de estas detecciones, se identifican los corredores y se mantiene su seguimiento a lo largo del vídeo mediante un sistema de asociación multiobjeto.

La detección de llegada utiliza como referencia la posición del torso de cada corredor, estimada a partir de los puntos anatómicos detectados. Cuando el torso atraviesa la línea de meta, se calcula una estimación del instante de cruce mediante interpolación entre fotogramas consecutivos.

Además, el proyecto incorpora un sistema de identificación experimental basado en el análisis del color de las camisetas y un módulo de seguridad independiente que permite autorizar el inicio del procesamiento mediante el reconocimiento de una secuencia de tarjetas.

Finalmente, el sistema genera una imagen de foto-finish mediante la extracción y concatenación de franjas verticales de los fotogramas del vídeo.

## 2. Funcionalidades principales

- **Sistema de seguridad:** reconocimiento de tarjetas mediante segmentación por color y análisis geométrico de contornos.
- **Detección de personas y estimación de pose:** utilización de YOLO Pose para detectar corredores y extraer sus puntos anatómicos.
- **Extracción de regiones de interés:** estimación de la región del torso mediante los puntos anatómicos de hombros y caderas, con utilización del bounding box como alternativa.
- **Identificación de corredores:** clasificación experimental basada en la proporción de píxeles que coinciden con determinados rangos de color HSV.
- **Seguimiento multiobjeto:** asignación y mantenimiento de identificadores únicos para cada corredor.
- **Predicción de movimiento:** utilización de filtros de Kalman para estimar la posición de los corredores entre fotogramas.
- **Asociación de detecciones:** combinación de distancia euclídea e Intersection over Union (IoU) mediante el algoritmo húngaro.
- **Gestión de oclusiones y detecciones perdidas:** mantenimiento temporal de los tracks cuando un corredor deja de ser detectado.
- **Detección del cruce de meta:** identificación del instante en el que el torso de cada corredor atraviesa la línea de llegada.
- **Estimación temporal:** interpolación lineal entre posiciones consecutivas para estimar el instante de cruce.
- **Generación de foto-finish:** construcción de una imagen temporal mediante la concatenación de franjas verticales extraídas de los fotogramas.
- **Generación por intervalos:** posibilidad de construir imágenes de foto-finish limitadas a un intervalo determinado de fotogramas.
- **Clasificación automática:** ordenación de los corredores según sus tiempos estimados de llegada.

## 3. Arquitectura del sistema

El proyecto se organiza en módulos independientes, cada uno responsable de una etapa específica del procesamiento.

| Archivo | Funcionalidad |
|---|---|
| `main.py` / `main_sin_seguridad.py` | Integración y ejecución del sistema. |
| `procesamiento_video.py` | Captura, lectura y gestión de los fotogramas del vídeo. |
| `deteccion_estimacion.py` | Detección de personas y estimación de pose mediante YOLO. |
| `identificacion_corredores.py` | Identificación experimental de corredores mediante perfiles de color HSV. |
| `tracking_multiobjeto.py` | Seguimiento simultáneo de corredores y asociación de detecciones. |
| `kalman_tracker.py` | Implementación del filtro de Kalman para la predicción y actualización del movimiento. |
| `deteccion_llegada.py` | Detección del cruce de la línea de meta, estimación temporal y gestión de la clasificación. |
| `seguridad.py` | Reconocimiento de colores y figuras geométricas para la autorización de acceso. |

La generación de foto-finish se implementa mediante la clase `PhotoFinish`, integrada en el flujo principal del sistema.

### 3.1. Organización del seguimiento multiobjeto

El seguimiento se estructura en dos niveles:

- **Track:** representa a un corredor individual y almacena su información, incluyendo identificador, bounding box, centroide, puntos anatómicos, posición del torso, estado de detección e identidad asignada.
- **MultiObjectTracker:** coordina el seguimiento de todos los corredores, realiza las predicciones, calcula las correspondencias entre detecciones y tracks, y gestiona la creación y eliminación de objetos `Track`.

El sistema utiliza un filtro de Kalman asociado a cada corredor para predecir su posición y corregirla cuando se obtiene una nueva detección.

Para establecer las correspondencias se combinan la distancia entre posiciones y el solapamiento entre bounding boxes (IoU). La asignación final se obtiene mediante el algoritmo húngaro.

## 4. Funcionamiento del sistema

### 4.1. Sistema de seguridad

El sistema incorpora un mecanismo de autorización basado en el reconocimiento de una secuencia de cuatro tarjetas:

1. Cruz roja.
2. Círculo amarillo.
3. Triángulo verde.
4. Cruz azul.

El reconocimiento se realiza mediante segmentación del espacio de color HSV, operaciones morfológicas y análisis geométrico de contornos.

Para reducir los errores de detección, se utiliza una validación temporal que comprueba la estabilidad de las detecciones a lo largo de varios fotogramas consecutivos.

El sistema contempla la posibilidad de utilizar una cámara independiente para esta etapa o realizar la autorización utilizando el propio vídeo de entrada, según la configuración seleccionada.

También existe una variante de ejecución sin el módulo de seguridad.

### 4.2. Detección de corredores y estimación de pose

Para detectar a los atletas se utiliza un modelo YOLO de estimación de pose.

A diferencia de una detección convencional basada únicamente en cajas delimitadoras (*bounding boxes*), la estimación de pose permite obtener puntos anatómicos del cuerpo humano, como hombros, caderas, rodillas y tobillos.

A partir de los puntos anatómicos de los hombros y las caderas se calcula una región representativa del torso. Esta región se utiliza posteriormente para la identificación por color y para estimar la posición del corredor.

Cuando los puntos anatómicos necesarios no están disponibles o no presentan suficiente confianza, se utiliza una región aproximada obtenida a partir del bounding box.

### 4.3. Identificación de corredores

El proyecto incorpora un módulo experimental de identificación basado en el color de la camiseta.

La clase `RunnerIdentifier` analiza la región del torso de cada detección y calcula la proporción de píxeles que pertenecen a los rangos de color definidos para cada corredor.

Para ello:

1. Extrae la región del torso mediante los puntos anatómicos o, alternativamente, mediante el bounding box.
2. Convierte la región de interés del espacio BGR al espacio HSV.
3. Aplica máscaras de color mediante `cv2.inRange()`.
4. Calcula la proporción de píxeles que coinciden con los rangos de color establecidos.
5. Compara los resultados de los distintos perfiles y selecciona la identificación más probable si se superan los umbrales mínimos de aceptación.

Los perfiles de identificación se definen mediante diccionarios configurables, que permiten especificar diferentes rangos HSV para cada corredor.

La función `add_runner()` permite incorporar nuevos perfiles de identificación sin modificar el funcionamiento interno del cálculo de color.

La identificación obtenida se transmite al sistema de seguimiento, donde se acumula evidencia a lo largo de distintas detecciones antes de asignar una identidad definitiva.

Este módulo está configurado actualmente para los corredores y colores utilizados en la demostración, por lo que constituye una identificación experimental y no un sistema general de reconocimiento de personas.

### 4.4. Seguimiento multiobjeto

Una vez detectados e identificados los corredores, el sistema debe mantener su correspondencia a lo largo de los distintos fotogramas del vídeo.

Para ello, se implementa un sistema de seguimiento multiobjeto que combina diferentes técnicas:

- **Filtro de Kalman:** predice la posición de cada corredor a partir de su movimiento anterior y corrige la predicción utilizando las nuevas detecciones.
- **Distancia euclídea:** mide la proximidad entre las posiciones predichas y las observadas.
- **Intersection over Union (IoU):** evalúa el grado de solapamiento entre las cajas delimitadoras.
- **Algoritmo húngaro:** resuelve el problema de asignación entre las detecciones actuales y los tracks existentes.

La distancia y el IoU se combinan mediante una función de coste ponderada. Esta matriz de costes se utiliza posteriormente para determinar las asociaciones entre corredores y detecciones.

El sistema también contempla situaciones en las que un corredor deja de detectarse temporalmente. En estos casos, mantiene su track durante un número máximo de fotogramas mediante las predicciones del filtro de Kalman.

Cuando una detección no puede asociarse a ningún track existente, se crea un nuevo objeto `Track`. Por el contrario, cuando un track supera el límite de fotogramas sin detección, se elimina.

### 4.5. Detección del cruce de la línea de meta

El sistema utiliza la posición horizontal del torso de cada corredor como referencia para determinar su llegada.

Para cada corredor se almacena su posición anterior y se comprueba si ha pasado de encontrarse antes de la línea de meta a encontrarse después de ella.

Cuando se detecta el cruce, se aplica interpolación lineal entre las posiciones del torso en dos fotogramas consecutivos.

De esta manera, se estima la posición temporal intermedia en la que el torso habría atravesado la coordenada correspondiente a la línea de meta.

El instante estimado se convierte en tiempo utilizando la frecuencia de fotogramas del vídeo (FPS).

Finalmente, los corredores se ordenan según sus tiempos estimados de llegada para obtener la clasificación.

### 4.6. Generación de la imagen de foto-finish

La clase `PhotoFinish` permite reconstruir una imagen de foto-finish mediante un procedimiento de composición temporal.

En cada fotograma se extrae una columna vertical de píxeles correspondiente a la coordenada horizontal de la línea de meta.

Cada columna se almacena junto con el número del fotograma del que procede, manteniendo así la correspondencia entre la información visual y su posición temporal.

Posteriormente, las columnas se concatenan horizontalmente siguiendo el orden de los fotogramas procesados.

La clase incorpora dos métodos de generación:

- **`generate()`:** concatena todas las franjas almacenadas para obtener la imagen completa de foto-finish.
- **`generate_interval()`:** permite seleccionar y concatenar únicamente las franjas correspondientes a un intervalo de fotogramas determinado.

La imagen generada se guarda automáticamente en:

`data/results/photo_finish.png`

Este procedimiento permite visualizar la evolución de los corredores a su paso por la línea de meta.

### 4.7. Calibración de cámara

El proyecto contempla la posibilidad de utilizar parámetros de calibración de cámara para corregir distorsiones geométricas de la imagen.

La calibración se realiza mediante un patrón de tablero de ajedrez y permite obtener los parámetros intrínsecos de la cámara y sus coeficientes de distorsión.

Los parámetros obtenidos se almacenan en:

`data/calibration_parameters.npz`

La aplicación de la calibración depende de la configuración establecida en el programa principal.

## 5. Tecnologías y herramientas utilizadas

| Tecnología | Aplicación |
|---|---|
| Python | Lenguaje principal de desarrollo. |
| OpenCV | Procesamiento de vídeo e imágenes, transformaciones de color y operaciones de visión por computador. |
| NumPy | Operaciones numéricas y manipulación de matrices. |
| SciPy | Implementación del algoritmo húngaro mediante `linear_sum_assignment`. |
| Ultralytics YOLO | Detección de personas y estimación de pose. |
| Filtros de Kalman | Predicción y actualización del movimiento de los corredores. |

## 6. Estructura del repositorio

La estructura de referencia del proyecto es la siguiente:

```text
automated-photo-finish-system/
│
├── main.py
├── main_sin_seguridad.py
│
├── modulos/
│   ├── procesamiento_video.py
│   ├── deteccion_estimacion.py
│   ├── identificacion_corredores.py
│   ├── tracking_multiobjeto.py
│   ├── kalman_tracker.py
│   ├── deteccion_llegada.py
│   └── seguridad.py
│
├── data/
│   ├── videos/
│   ├── results/
│   └── calibration_parameters.npz
│
├── test/
│
├── yolo26n-pose.pt
│
└── README.md
```

La estructura puede variar ligeramente según la versión del programa principal y los módulos incluidos en el repositorio.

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

La ruta del vídeo debe coincidir con la variable `VIDEO_PATH` definida en el programa principal.

El modelo de estimación de pose utilizado es:

```text
yolo26n-pose.pt
```

El archivo debe estar disponible en la ruta indicada por `MODEL_PATH`.

Si se activa la calibración de cámara, también deberá estar disponible:

```text
data/calibration_parameters.npz
```

### 7.5. Configurar y ejecutar el sistema

Antes de ejecutar el programa, se pueden modificar los principales parámetros de configuración:

- `VIDEO_PATH`: ruta del vídeo que se desea procesar.
- `MODEL_PATH`: ruta del modelo YOLO Pose.
- `USE_CALIBRATION`: activa o desactiva la calibración de cámara.
- `FINISH_X_RATIO`: determina la posición relativa de la línea de meta dentro del fotograma.
- `MAX_DISTANCE`: distancia máxima considerada para la asociación de detecciones.
- `MAX_MISSED`: número máximo de fotogramas que un track puede permanecer sin detección.
- `DISTANCE_WEIGHT` e `IOU_WEIGHT`: ponderaciones utilizadas en la función de coste del seguimiento.
- `STRIP_WIDTH`: anchura configurada para la generación de la foto-finish, si se utiliza en la versión correspondiente.
- `SECURITY_MODE`: selecciona el modo de entrada del sistema de seguridad, cuando está habilitado.
- `SECURITY_CAMERA_INDEX`: índice de la cámara utilizada para la autorización.

Para ejecutar la versión principal:

```bash
python main.py
```

Para ejecutar la variante sin el sistema de seguridad:

```bash
python main_sin_seguridad.py
```

Durante el procesamiento se puede pulsar `q` o `ESC` para salir.

## 8. Resultados

Al finalizar el procesamiento, el sistema proporciona:

- Detecciones de los corredores y estimación de sus poses.
- Identificación experimental de los corredores según sus perfiles de color.
- Seguimiento individual de sus trayectorias.
- Estimación de los tiempos de cruce de la línea de meta.
- Clasificación automática según el orden estimado de llegada.
- Imagen de foto-finish generada a partir de las columnas extraídas del vídeo.

La imagen resultante se almacena en:

```text
data/results/photo_finish.png
```

## 9. Limitaciones y posibles mejoras

El sistema constituye un prototipo experimental de automatización del proceso de foto-finish y no sustituye a los sistemas profesionales homologados de cronometraje deportivo.

Entre sus principales limitaciones se encuentran:

- La identificación por color depende de las condiciones de iluminación, la visibilidad de las camisetas y la correcta extracción de la región del torso.
- El seguimiento puede presentar dificultades ante oclusiones prolongadas, cruces entre corredores y detecciones incorrectas.
- La interpolación lineal estima el instante de cruce entre dos fotogramas, pero no garantiza por sí sola precisión temporal de nivel profesional.
- La generación de foto-finish depende de la estabilidad de la cámara y de la correcta selección de la coordenada de la línea de meta.
- La reconstrucción mediante columnas de fotogramas convencionales no equivale a la captura de un sistema profesional de foto-finish mediante cámaras line-scan.

Entre las principales líneas de desarrollo futuro se encuentran:

- Mejorar la robustez del seguimiento ante oclusiones y situaciones de elevada proximidad entre corredores.
- Incorporar técnicas de reidentificación (*Re-Identification*) basadas en características visuales más allá del color de la camiseta.
- Mejorar la precisión de la detección del cruce de meta y de su estimación temporal.
- Incorporar cámaras de mayor resolución y una configuración específica para la captura de la línea de llegada.
- Integrar múltiples cámaras para ampliar la cobertura de la pista y mejorar la continuidad del seguimiento.
- Desarrollar un sistema de cámaras PTZ (*Pan-Tilt-Zoom*) que permita seguir automáticamente a los corredores, manteniendo una cámara fija e independiente dedicada a la captura de foto-finish.

## 10. Autoría

Proyecto desarrollado en el ámbito de la Ingeniería Matemática e Inteligencia Artificial, centrado en la aplicación de técnicas de visión por computador al seguimiento automatizado de atletas y la generación de imágenes de foto-finish.

**Autores: Cecilia Díaz Álvaro, Marco De la Fuente Montero**

- [CeciliaDiazAlvaro](https://github.com/CeciliaDiazAlvaro)
- [MarcoDeLaFuenteMontero](https://github.com/MarcoDeLaFuenteMontero)
