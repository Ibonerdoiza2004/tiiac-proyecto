# TIIAC: GAIL y Behavioral Cloning

Replicación educativa de **Generative Adversarial Imitation Learning** (Ho y
Ermon, 2016): se compara GAIL con Behavioral Cloning (BC), tomando como
referencia un experto TRPO y una política aleatoria. CartPole es el entorno
principal y el que cumple la regla 5/20. MountainCar, Acrobot, Reacher y
HalfCheetah tienen también su perfil (ver [Datos](#datos)).

- Paper: [Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476)
- Seguimiento de experimentos: [proyecto W&B `tiiac-proyecto`](https://wandb.ai/a-corral-universidad-de-deusto/tiiac-proyecto)
- Autores: Asier Corral e Ibon Erdoiza.
- Probado en Linux con Python 3.12.

## Inicio rápido

Hace falta git, Python 3.12 con `venv`, Docker con compose (solo para el dashboard) y
[go-task](https://taskfile.dev/installation/) 3.45.5, que reúne los comandos en
`Taskfile.yml` (`task --list` los enseña todos). No hace falta acceso a W&B:

```bash
git clone https://github.com/Ibonerdoiza2004/tiiac-proyecto.git
cd tiiac-proyecto
task setup       # .venv con requirements.txt
task e1-local    # experimento de la E1 en CartPole, con datos propios y sin W&B
task up          # dashboard en http://127.0.0.1:8000, en Docker
```

`task e1-local` entrena en local un experto y graba sus demostraciones (la primera vez;
después los reutiliza), entrena los 20 BC y 20 GAIL y evalúa los 42 agentes, como el
experimento de la entrega pero con datos propios en lugar de los congelados (ver
[Sin acceso a W&B](#sin-acceso-a-wb)). Otro entorno: `task e1-local ENTORNO=acrobot`.
Cada paso del flujo tiene también su tarea (ver [Tareas de la E1](#tareas-de-la-e1)).
El dashboard arranca con la biblioteca vacía: desde la propia web se entrenan expertos,
se graban demostraciones y se entrenan BC y GAIL.

Con acceso al proyecto de W&B, el experimento usa los datos congelados de la entrega
(`wandb login` y `task e1-download GRUPO=<nombre>`), y el dashboard los precarga si hay un `.env`
con la clave (ver [Con Docker](#con-docker)).

## Resultados

### Introducción
En este apartado explicaremos los resultados que hemos obtenido. Nuestro objetivo es comprobar si podemos llegar a las mismas conclusiones a las que se llegaron en el paper original, partiendo de nuestros resultados.

Se comparan cuatro agentes: Una política aleatoria, un experto, un agente entrenado mediante BC y un agente entrenado mediante GAIL. Para la evaluación, cada agente juega 50 episodios deterministas con las mismas semillas. Los resultados que comparamos en este apartado por cada entorno son la media de las recompensas obtenidas en la evaluación y la recompensa normalizada, donde 0 es la recompensa obtenida por la política aleatoria y 1 la obtenida por el experto.

### Experto y política aleatoria
Nuestros expertos igualan o superan a los del paper en todos los entornos, por lo que la exigencia para BC y GAIL es igual o mayor que en el paper de referencia. La política aleatoria también da valores parecidos, excepto en CartPole y Acrobot, los cuales han cambiado la duración máxima de los episodios. CartPole-v1 permite 500 pasos, mientras que la v0 solo permitía 200. Este incremento de los pasos hace que la política aleatoria consiga un porcentaje más pequeño de la recompensa alcanzable, modificando la normalización de la recompensa. En Acrobot-v1 la política aleatoria obtiene −500 en lugar de −200, lo que infla la recompensa normalizada. Por eso, estos entornos no son del todo comparables con los del paper.

### Resultados por entorno
#### CartPole

| Partidas | Aleatoria | Aleatoria (paper) | BC | BC (paper) | GAIL | GAIL (paper) | Experto | Experto (paper) |
|---|---|---|---|---|---|---|---|---|
| 1 | 21,3 | 18,6 | 406,1 (0,80) | 72,0 (0,29) | 500,0 (1,00) | 200,0 (1,00) | 500,0 | 200,0 |
| 4 | 21,3 | 18,6 | 500,0 (1,00) | 169,2 (0,83) | 499,3 (1,00) | 200,0 (1,00) | 500,0 | 200,0 |
| 7 | 21,3 | 18,6 | 500,0 (1,00) | 188,6 (0,94) | 500,0 (1,00) | 200,0 (1,00) | 500,0 | 200,0 |
| 10 | 21,3 | 18,6 | 500,0 (1,00) | 177,2 (0,87) | 500,0 (1,00) | 200,0 (1,00) | 500,0 | 200,0 |

El agente entrenado con GAIL, al igual que en el paper, alcanza la recompensa máxima o se queda muy cerca independientemente de la cantidad de partidas con las que se entrene. La diferencia está en BC, que en nuestra replicación consigue resultados mucho mejores.

La mejoría de BC ocurre probablemente a dos razones, y las dos tienen que ver con la forma de validar. La primera es que en el paper los pares de validación se sacan de las mismas partidas que los de entrenamiento, por lo que se parecen mucho a ellos y no permiten saber si el modelo generaliza a partidas nuevas. Nosotros, en cambio, validamos con 5 partidas distintas (las mismas en todos los entrenamientos) y nos quedamos con la época que mejor funciona en ellas. La segunda es que, al usar para validación el 30% de los pares del subconjunto, el paper entrena solo con el 70% restante, algo que pesa más cuantas menos partidas hay.

GAIL consigue la recompensa máxima entrenando solo durante 20 iteraciones, mientras que en el paper entrena durante 300. En la validación del entrenamiento, la media ya está entre 381 y 478 en la iteración 10, y entre 499 y 500 en la 20, por lo que la reducción de iteraciones no ha afectado al resultado. Por eso es bastante probable que el GAIL del paper también alcanzara la recompensa máxima mucho antes de las 300 iteraciones, pero que, como GAIL no tiene early stopping, siguiera entrenando.

#### MountainCar

| Partidas | Aleatoria | Aleatoria (paper) | BC | BC (paper) | GAIL | GAIL (paper) | Experto | Experto (paper) |
|---|---|---|---|---|---|---|---|---|
| 1 | −200,0 | −200,0 | −143,5 (0,55) | −136,8 (0,62) | −101,1 (0,97) | −101,6 (0,97) | −97,8 | −98,8 |
| 4 | −200,0 | −200,0 | −118,7 (0,80) | −133,3 (0,66) | −99,2 (0,99) | −101,4 (0,97) | −97,8 | −98,8 |
| 7 | −200,0 | −200,0 | −113,4 (0,85) | −127,3 (0,72) | −98,6 (0,99) | −99,9 (0,99) | −97,8 | −98,8 |
| 10 | −200,0 | −200,0 | −108,6 (0,89) | −123,1 (0,76) | −99,7 (0,98) | −100,8 (0,98) | −97,8 | −98,8 |

Los resultados de GAIL son parecidos a los del paper. Con una única partida ya consigue una puntuación muy similar a la del experto y GAIL supera a BC en 19 de las 20 comparaciones con la misma cantidad y repetición. Cuando se han usado 4 o más partidas, al final del entrenamiento el discriminador solamente acierta alrededor de la mitad de sus predicciones, lo que sugiere que el agente toma acciones muy parecidas a las del experto.

BC también muestra una tendencia parecida a la del paper. BC mejora a medida que tiene más partidas, pero no llega al experto. Con una partida obtiene un resultado algo peor que el del paper, y a partir de 4 partidas lo supera. Sus resultados son menos regulares que los de GAIL (todos los episodios llegan a la meta, pero algunos tardan mucho más que el experto).

#### Acrobot

| Partidas | Aleatoria | Aleatoria (paper) | BC | BC (paper) | GAIL | GAIL (paper) | Experto | Experto (paper) |
|---|---|---|---|---|---|---|---|---|
| 1 | −500,0 | −200,0 | −93,8 (0,95) | −130,6 (0,56) | −71,0 (1,00) | −77,3 (0,98) | −72,1 | −75,3 |
| 4 | −500,0 | −200,0 | −84,2 (0,97) | −93,2 (0,86) | −68,5 (1,01) | −83,1 (0,94) | −72,1 | −75,3 |
| 7 | −500,0 | −200,0 | −77,9 (0,99) | −96,9 (0,83) | −68,0 (1,01) | −82,6 (0,94) | −72,1 | −75,3 |
| 10 | −500,0 | −200,0 | −79,1 (0,98) | −95,1 (0,84) | −67,4 (1,01) | −78,9 (0,97) | −72,1 | −75,3 |

GAIL obtiene unos resultados muy buenos en este entorno. Consigue una recompensa mayor que la del paper y que la de BC con todas las cantidades de partidas e incluso queda algo por encima del experto. Al final del entrenamiento el discriminador sigue distinguiendo bien al agente del experto, acertando entre el 84% y el 100%.

BC también consigue mayor recompensa que en el paper con todas las cantidades de partidas. Al igual que en MountainCar, sus resultados son menos regulares que los de GAIL.

#### HalfCheetah

| Partidas | Aleatoria | Aleatoria (paper) | BC | BC (paper) | GAIL | GAIL (paper) | Experto | Experto (paper) |
|---|---|---|---|---|---|---|---|---|
| 4 | −320,7 | −282,4 | −342,4 (0,00) | −493,6 (−0,04) | 4775,3 (0,95) | 4515,7 (1,01) | 5040,9 | 4463,5 |
| 11 | −320,7 | −282,4 | 1061,5 (0,26) | 637,6 (0,19) | 4970,2 (0,99) | 4280,7 (0,96) | 5040,9 | 4463,5 |
| 18 | −320,7 | −282,4 | 2293,3 (0,49) | 2705,0 (0,63) | 4931,8 (0,98) | 4749,4 (1,06) | 5040,9 | 4463,5 |
| 25 | −320,7 | −282,4 | 4782,3 (0,95) | 3718,6 (0,84) | 4728,1 (0,94) | 4840,1 (1,08) | 5040,9 | 4463,5 |

GAIL consigue entre el 94 % y el 99 % de la recompensa del experto con todas las cantidades de partidas. En retorno, supera al paper en 3 de las 4 cantidades, pero en recompensa normalizada queda por debajo en 3 de ellas.

BC muestra la misma tendencia que en el paper. Con 4 partidas no mejora a la política aleatoria, mejora mucho a medida que tiene más partidas, y con 25 llega a un resultado muy parecido al de GAIL. Con 11 y 18 partidas sus resultados son muy irregulares, igual que en el paper. Con 18 partidas los episodios se reparten casi a partes iguales entre los dos extremos de puntuación.

#### Reacher

Para este entorno, el paper tiene una tabla con ejecuciones con distintos parámetros, nosotros tomamos el GAIL sin regularización de entropía (λ = 0), que es el equivalente al nuestro. El paper no prueba con 25 partidas.

| Partidas | Aleatoria | Aleatoria (paper) | BC | BC (paper) | GAIL | GAIL (paper) | Experto | Experto (paper) |
|---|---|---|---|---|---|---|---|---|
| 4 | −43,8 | −43,2 | −8,3 (0,88) | −11,0 (0,82) | −27,3 (0,41) | −67,2 (−0,61) | −3,4 | −4,1 |
| 11 | −43,8 | −43,2 | −9,3 (0,85) | −6,2 (0,95) | −20,7 (0,57) | −6,1 (0,95) | −3,4 | −4,1 |
| 18 | −43,8 | −43,2 | −10,4 (0,83) | −4,8 (0,98) | −94,6 (−1,26) | −8,3 (0,89) | −3,4 | −4,1 |
| 25 | −43,8 | −43,2 | −10,9 (0,81) | — | −12,1 (0,78) | — | −3,4 | — |

Es el único entorno en el que GAIL obtiene peores resultados que BC con todas las cantidades de partidas. En el paper, GAIL con 4 partidas queda por debajo de la política aleatoria, pero con 11 y 18 partidas se recupera y el nuestro no. La recompensa de Reacher tiene en cuenta la distancia a la diana y el coste de control. En la distancia, GAIL consigue valores parecidos a los de BC (aunque están lejos del experto), pero la diferencia está en el coste de control, donde el de GAIL va de −4,0 a −86,7 y el de BC de −0,5 a −1,4. Con 18 partidas, donde actúa peor que la política aleatoria, el 92 % de su recompensa negativa es coste de control. Al final del entrenamiento, el discriminador acierta prácticamente el 100% de sus predicciones, tanto con el experto como con el agente.

BC obtiene mejores resultados que GAIL, aunque su rendimiento real es más limitado de lo que indica la recompensa normalizada. Una política que deja el brazo quieto obtiene un 0,79 normalizado porque no paga ningún coste de control. BC solo mejora a esa política entre 0,8 y 3,4 puntos. Si se mira únicamente la distancia a la diana, BC acerca el brazo a la diana mucho menos que el experto. Además, a diferencia del paper, donde BC se queda cada vez más cerca de su experto, nuestro BC empeora a medida que tiene más partidas.

### Comparación entre BC y GAIL

La principal conclusión del paper es que GAIL necesita muchas menos demostraciones que BC para acercarse al experto y nuestros resultados la confirman en todos los entornos menos en Reacher. Con la menor cantidad de partidas, GAIL ya se acerca a la recompensa del experto, mientras que BC necesita más datos para acercarse.

GAIL también es más regular que BC en MountainCar y Acrobot, con todas las cantidades de partidas. La diferencia es especialmente grande en HalfCheetah con 11 y 18 partidas, donde BC alterna episodios en los que corre casi como el experto con otros en los que apenas avanza.

Aun así, GAIL tiene una desventaja respecto a BC. BC se entrena en pocos segundos y no necesita jugar en el entorno, mientras que GAIL necesita jugar cientos de miles o millones de pasos y tarda desde medio minuto en CartPole hasta casi tres horas en HalfCheetah y Reacher.

### Limitaciones

- **Pocas repeticiones en los entornos MuJoCo.** En Reacher y HalfCheetah solo hay un agente por cantidad de partidas, así que no se puede medir la variación entre semillas. Por ejemplo, no se puede saber si el −94,6 de GAIL con 18 partidas en Reacher es algo puntual.
- **Versiones distintas de los entornos.** Salvo en MountainCar, usamos versiones más recientes que las del paper (CartPole-v1, Acrobot-v1, Reacher-v5 y HalfCheetah-v5), en parte porque algunas de las originales ya no existen en Gymnasium. Por eso, los retornos no se pueden comparar directamente con los del paper, y en Acrobot la recompensa normalizada sale inflada.
- **Expertos distintos.** Nuestros expertos son iguales o mejores que los del paper, así que la recompensa normalizada no mide exactamente lo mismo en los dos casos.
- **Solo se mide el retorno.** La evaluación compara la recompensa obtenida, no si el agente se comporta igual que el experto.

### Trabajo futuro

- **Más repeticiones en Reacher y HalfCheetah.** Al menos 3 por cantidad de partidas, para poder medir la variación entre semillas. Cada entrenamiento de GAIL tarda unas 2 h 45 min, así que tendría un coste importante.
- **Comprobar el efecto de la recompensa del discriminador.** Entrenar GAIL en CartPole, MountainCar y Acrobot con una recompensa constante, sin discriminador, y comparar con nuestros resultados. Así se sabría cuánto del éxito de GAIL en esos entornos se debe a imitar al experto y cuánto al signo de la recompensa.
- **Más épocas para BC en MountainCar.** Con 4 partidas, las 5 repeticiones llegaron al máximo de 500 épocas sin que la parada temprana se activara, así que podría mejorar entrenando más.

## Ejecutar desde cero

### 1. Descargar el proyecto y crear el entorno

```bash
git clone https://github.com/Ibonerdoiza2004/tiiac-proyecto.git
cd tiiac-proyecto
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Si `python3.12 -m venv` falla por `ensurepip`, falta el paquete del sistema:
`sudo apt install python3.12-venv`, y se repite el comando.

### 2. Comprobar que todo funciona

No necesita W&B ni datos:

```bash
python -m pytest tests/ -q
python tools/tiiac_check.py .
python run.py --smoke
```

El checker ya ejecuta el smoke; el último comando sirve para verlo por separado
(ver [El smoke](#el-smoke)).

Algunos tests dibujan Reacher y HalfCheetah. Sin pantalla (como en el CI o por SSH),
`tests/conftest.py` hace que MuJoCo dibuje con EGL de Mesa, que necesita estos paquetes
del sistema; `fonts-dejavu-core` es la letra de los nombres del mosaico de Comparar (sin
ella, salen sin tildes):

```bash
sudo apt install libegl1 libegl-mesa0 libgl1-mesa-dri fonts-dejavu-core
```

### 3. Iniciar sesión en W&B

```bash
wandb login --relogin --host https://api.wandb.ai
```

La clave se obtiene en [wandb.ai/authorize](https://wandb.ai/authorize) y tiene
que ser de una cuenta con acceso a la organización
`a-corral-universidad-de-deusto` (ver [Seguimiento W&B](#seguimiento-wb)).

### 4. Ejecutar el experimento

```bash
python run.py --entorno cartpole --descargar --grupo <nombre>
```

Descarga de W&B el experto y las demostraciones congelados (si no están ya en
local) y comprueba sus huellas. Después entrena 20 BC y 20 GAIL (subconjuntos de
1, 4, 7 y 10 partidas, 5 repeticiones), evalúa los 42 agentes (experto,
aleatorio, BC y GAIL) con 50 episodios cada uno e imprime una línea de métricas
por agente.

Los otros entornos se ejecutan igual, cambiando `--entorno`. Usan los tamaños del
código original, así que tardan más: 37 y 50 min MountainCar y Acrobot, y unas
2 h 45 min Reacher y HalfCheetah (ver [Tiempos medidos](#tiempos-medidos)):

| Entorno | BC + GAIL | Agentes evaluados | Iteraciones de GAIL |
|---|---|---|---|
| `cartpole` | 20 + 20 (4 cantidades × 5 repeticiones) | 42 | 20 de 5000 pasos |
| `mountaincar`, `acrobot` | 20 + 20 (4 × 5) | 42 | 300 de 5000 pasos |
| `reacher`, `halfcheetah` | 4 + 4 (4 × 1) | 10 | 500 de 50 000 pasos |

Conviene lanzarlos de uno en uno: cada experimento ya reparte sus
entrenamientos en `experimento.procesos` procesos.

### Sin acceso a W&B

Los datos congelados solo están en W&B. Sin acceso al proyecto, el mismo experimento se
ejecuta con datos propios, generados en local:

```bash
python run.py --entorno cartpole --datos-propios --sin-wandb
```

- La primera vez entrena el experto y graba sus demostraciones con las mismas funciones,
  configuración y semillas que generaron los congelados. Van a
  `checkpoints/expertos/<entorno>/propio/` y `data/demostraciones/<entorno>/propio/`, o a
  las carpetas de `--experto` y `--datos`. Las siguientes veces los reutiliza; para
  regenerarlos, se borra su carpeta.
- El experto y las demostraciones se generan con los hilos de PyTorch por defecto, como
  los scripts que generaron los congelados; BC, GAIL y la evaluación, con un hilo, como
  siempre. En una máquina como la de los congelados salen las mismas partidas (comprobado
  en el portátil de la entrega, con 8 hilos).
- Antes de entrenar comprueba que los splits son de ese NPZ y que las demostraciones se
  grabaron con ese experto. No las compara con las huellas congeladas: un experto
  entrenado en otra máquina, o con otro número de hilos, tiene pesos algo distintos por
  redondeo (unos 1e-6). Avisa de si las partidas coinciden con las congeladas.
- Antes de generar nada comprueba también la configuración de BC, GAIL y la evaluación y
  que la salida esté libre, para no esperar al experto y fallar después.
- `evaluacion.json` guarda `origen_datos: propios` (`congelados` en el experimento con
  los congelados y `smoke` en el smoke), así que los resultados no se confunden con los
  de la entrega.
- Con datos propios, el experto se entrena antes del experimento: en CartPole, unos
  15 s; en los demás, lo que tardaron sus congelados (ver [Tiempos medidos](#tiempos-medidos)):
  de 7 a 8 min MountainCar y Acrobot, casi 1 h HalfCheetah y unas 6,5 h Reacher.

## Argumentos de `run.py`

| Argumento | Para qué sirve | Por defecto |
|---|---|---|
| `--entorno <nombre>` | Perfil de entorno (`configs/entornos/<nombre>.yaml`): `cartpole`, `mountaincar`, `acrobot`, `reacher` o `halfcheetah`. | `cartpole` |
| `--config <yaml>` | Configuración base sobre la que se aplica el perfil. | `configs/default.yaml` |
| `--smoke` | Ejecuta el flujo completo en miniatura (ver [El smoke](#el-smoke)). | — |
| `--descargar` | Baja de W&B el experto y las demostraciones congelados que falten. Solo descarga en carpetas ausentes o vacías y nunca sobrescribe. | — |
| `--datos-propios` | Genera (o reutiliza) en local el experto y las demostraciones en lugar de usar los congelados (ver [Sin acceso a W&B](#sin-acceso-a-wb)). No se puede combinar con `--descargar`. | — |
| `--datos <carpeta>` | Usa otra carpeta de demostraciones en lugar de `datos.demostraciones`. Se comprueba que su huella sea la de las congeladas. Con `--datos-propios`, la carpeta donde se graban o se reutilizan. | la del perfil (`…/propio` con `--datos-propios`) |
| `--experto <carpeta>` | Usa otra carpeta del experto en lugar de `datos.experto`, con la misma comprobación. Con `--datos-propios`, la carpeta donde se entrena o se reutiliza. | la del perfil (`…/propio` con `--datos-propios`) |
| `--salida <carpeta>` | Carpeta nueva del experimento. Con `--solo-evaluar`, la carpeta de la ejecución que se vuelve a evaluar. | `checkpoints/run/<entorno>/<fecha>` |
| `--solo-evaluar` | No entrena: vuelve a evaluar los BC y GAIL de `--salida` y guarda un `evaluacion-<fecha>.json` nuevo. Necesita `--salida`. | — |
| `--sin-wandb` | No registra nada en W&B. `--descargar` sigue necesitando la sesión. | — |
| `--grupo <nombre>` | Grupo de W&B que reúne los runs de la ejecución. | uno aleatorio |

`--smoke` ignora `--datos`, `--experto`, `--descargar`, `--datos-propios` y `--salida`, porque
crea todo en una carpeta temporal.

**`--grupo`** acepta cualquier texto. En W&B un grupo no se crea de antemano:
si nadie lo ha usado, aparece uno nuevo; si ya existe, los runs se suman a él
sin sobrescribir nada. Sin `--grupo`, `run.py` crea un identificador aleatorio
de 12 caracteres hexadecimales y lo imprime al empezar (`grupo W&B: …`).
Conviene un nombre distinto para cada ejecución que no se quiera mezclar con
otras.

Códigos de salida:

| Código | Significado |
|---|---|
| 0 | Todo correcto. |
| 1 | Falló algún entrenamiento; los demás terminan, pero no se evalúa. |
| 2 | La configuración, los datos, la salida o la sesión de W&B no son válidos (se comprueban antes de entrenar), o falló la evaluación. |
| 130 | Interrumpido con Ctrl+C. |

## El smoke

```bash
python run.py --smoke
```

Ejecuta el flujo real en miniatura para comprobar que el pipeline llega al final.
Aplica la capa `configs/smoke.yaml`, desactiva W&B (no pide sesión) y no usa los
datos congelados. Todo se crea en una carpeta temporal que se borra al terminar:

1. Entrena un experto de 1000 pasos.
2. Graba 3 partidas: 2 de train y 1 de validación.
3. Entrena 2 BC y 2 GAIL (subconjuntos de 1 y 2 partidas, 1 repetición,
   2 iteraciones de GAIL).
4. Evalúa los 6 agentes con 3 episodios cada uno.

Ha ido bien si termina con `=== métricas ===`, una línea por agente y código 0
(`echo $?`). Los números no significan nada. En CartPole tarda unos 5 s (ver
[Tiempos medidos](#tiempos-medidos)); para medirlo, `time python run.py --smoke`.
Con `--entorno` se prueba el perfil de otro entorno.

## Qué produce un experimento

En disco, en `checkpoints/run/<entorno>/<fecha>/` (o en `--salida`), que no se
versiona:

```text
bc/cantidad_<c>/repeticion_<r>.pt          política de BC con sus metadatos
gail/cantidad_<c>/repeticion_<r>/
    modelo.zip                             agente TRPO de GAIL
    discriminador.pt                       pesos y normalización del discriminador
    gail.json                              configuración, resumen, procedencia y hardware
evaluacion.json                            protocolo y retornos de todos los agentes
```

En W&B, cada ejecución forma un grupo con un run por entrenamiento,
`tiiac-bc-<entorno>-c<c>-r<r>` y `tiiac-gail-<entorno>-c<c>-r<r>` (41 runs en
total en CartPole), y `tiiac-comparacion-<entorno>`, que aparece al terminar la
evaluación con las tablas `comparacion` y `episodios`. Las métricas se agrupan en
secciones por prefijo: `bc/`, `trpo/`, `discriminador/`, `reajuste/` y
`validacion/`.

En *Runs*, filtra por `Group` para ver una ejecución y agrupa por `barrido.metodo` o
`barrido.cantidad` para comparar curvas.

## Datos

El experto y las demostraciones de cada entorno no se versionan: están congelados en
W&B (grupo `congelado`) y `run.py --descargar` los baja a
`checkpoints/expertos/<entorno>/congelado/` y `data/demostraciones/<entorno>/congelado/`.
Antes de entrenar, `run.py` comprueba sus huellas SHA-256, que fija la sección `datos`
de cada perfil (`configs/entornos/<entorno>.yaml`), y rechaza los que no coincidan.

| Entorno | Experto | Demostraciones | Partidas (train + validación) |
|---|---|---|---|
| CartPole-v1 | `experto-CartPole-v1-92c44313863e` | `demostraciones-5c5168e7f5f8` | 15 (10 + 5) |
| MountainCar-v0 | `experto-MountainCar-v0-d492bda5bd8f` | `demostraciones-86c31ceb8ace` | 15 (10 + 5) |
| Acrobot-v1 | `experto-Acrobot-v1-fad2206a39f6` | `demostraciones-45531794f3b9` | 15 (10 + 5) |
| Reacher-v5 | `experto-Reacher-v5-a69d425ddb0f` | `demostraciones-1b16407e4fd8` | 30 (25 + 5) |
| HalfCheetah-v5 | `experto-HalfCheetah-v5-331994138466` | `demostraciones-9a81e93f08fa` | 30 (25 + 5) |

Se generan con `scripts/entrenar_experto.py` y `scripts/get_data.py` (ver
[Etapas por separado](#etapas-por-separado)). Son datos propios, generados en los
entornos de Gymnasium (licencia MIT); Reacher y HalfCheetah usan además MuJoCo
(licencia Apache 2.0).

## Etapas por separado

`run.py` encadena todo, pero cada etapa tiene su script. El primero imprime un
grupo de W&B que se pasa a los siguientes para reunir los runs:

```bash
python scripts/entrenar_experto.py --entorno cartpole
python scripts/get_data.py --entorno cartpole --experto checkpoints/expertos/cartpole/<fecha> --grupo <grupo>
python scripts/entrenar_bc.py --entorno cartpole --datos data/demostraciones/cartpole/<fecha> --grupo <grupo>
python scripts/entrenar_gail.py --entorno cartpole --datos data/demostraciones/cartpole/<fecha> --grupo <grupo>
python scripts/evaluar.py --entorno cartpole --experto checkpoints/expertos/cartpole/<fecha> --bc checkpoints/bc/cartpole/<fecha> --gail checkpoints/gail/cartpole/<fecha> --grupo <grupo>
```

Los barridos (`entrenar_bc.py`, `entrenar_gail.py` y `evaluar.py`) aceptan
`--cantidades` y `--repeticiones` para repartirlos entre sesiones. Todos
aceptan `--sin-wandb` y `--salida`.

## Tareas de la E1

`Taskfile.yml` reúne los comandos de la E1 (con [go-task](https://taskfile.dev/installation/)
3.45.5). Usan el Python de `.venv`, que crea `task setup`:

| Tarea | Qué ejecuta | W&B por defecto |
|---|---|---|
| `task setup` | Crea `.venv` e instala `requirements.txt` | — |
| `task e1` | El experimento entero con el experto y los datos congelados que ya estén en local | sí |
| `task e1-download` | Igual, pero antes baja de W&B lo que falte (`--descargar`; necesita `wandb login`) | sí |
| `task e1-local` | El experimento entero con datos propios: los genera si no existen y si no, los reutiliza (`--datos-propios`) | no |
| `task e1-expert` | Paso 1: entrena el experto en `EXPERTO` | no |
| `task e1-data` | Paso 2: graba las demostraciones de `EXPERTO` en `DATOS` | no |
| `task e1-bc` | Paso 3: entrena los BC con `DATOS` en `RUN/bc` | no |
| `task e1-gail` | Paso 4: entrena los GAIL con `DATOS` en `RUN/gail` | no |
| `task e1-eval` | Paso 5: evalúa `EXPERTO`, el aleatorio y los BC y GAIL de `RUN` en `RUN/evaluacion-<fecha>.json` | no |

Se ajustan con variables, por ejemplo `task e1-bc ENTORNO=acrobot CANTIDADES="1 4"`:

| Variable | Para qué | Por defecto |
|---|---|---|
| `ENTORNO` | Perfil de `configs/entornos/` | `cartpole` |
| `WANDB` | `0` no registra en W&B y `1` sí | según la tarea (tabla de arriba) |
| `GRUPO` | Grupo de W&B que reúne los runs | uno aleatorio |
| `EXPERTO`, `DATOS` | Carpetas del experto y de las demostraciones en los pasos sueltos | las propias: `checkpoints/expertos/<entorno>/propio` y `data/demostraciones/<entorno>/propio` |
| `RUN` | Carpeta del experimento en los pasos sueltos | `checkpoints/run/<entorno>/pasos` |
| `CANTIDADES`, `REPETICIONES` | Subconjuntos y repeticiones de los pasos 3 a 5 | todos |

Los pasos sueltos no sobrescriben nada: para repetir uno, se borra su carpeta o se elige
otra (`RUN=checkpoints/run/cartpole/otra`). Con los datos congelados, por ejemplo:
`task e1-bc DATOS=data/demostraciones/cartpole/congelado`.

## Añadir otro entorno

1. Añadir su nombre a `TipoEntorno` en `src/utils/configuracion.py`; de ahí salen
   las opciones de `--entorno`.
2. Crear `configs/entornos/<nombre>.yaml` con todos los valores que
   `configs/default.yaml` deja a `null`. Las seis claves de `datos` van con el
   valor provisional `pendiente`, porque los datos todavía no existen.
3. Comprobar el pipeline con `python run.py --smoke --entorno <nombre>`.
4. Generar y congelar el experto y las demostraciones con `scripts/entrenar_experto.py`
   y `scripts/get_data.py` (ver [Etapas por separado](#etapas-por-separado)) y
   sustituir `pendiente` por sus rutas, huellas y artefactos.

Mientras quede algún `pendiente`, se pueden ejecutar el smoke y los scripts, pero
`run.py --entorno <nombre>` sale con código 2 y dice qué valor falta.

## Seguimiento W&B

El proyecto es privado y pertenece a la organización
`a-corral-universidad-de-deusto`. Para ver los runs o descargar los artefactos
hace falta una cuenta con acceso: pedidlo a los autores. Con una clave de otra
organización, W&B responde con un error 403.

La credencial se guarda fuera del repositorio (`wandb login`). Para no registrar un
experimento, usa `--sin-wandb`; los tests y el smoke no registran nada.

| Grupo | Qué contiene |
|---|---|
| `congelado` | Los expertos y las demostraciones congelados |
| `entrega-e1` | El experimento completo de CartPole medido para la entrega |
| `entrega-e1-cartpole` | El experimento completo de CartPole repetido el 2026-11-12 (run de comparación `ft49odps`), con los mismos retornos que `entrega-e1`; es el que usa [Resultados](#resultados) |
| `entrega-e1-mountaincar`, `entrega-e1-acrobot` | El experimento completo de MountainCar y de Acrobot |
| `entrega-e1-reacher`, `entrega-e1-halfcheetah` | El experimento completo de Reacher y de HalfCheetah (runs de comparación `u0imo43m` y `k7v7i4fo`). El de Reacher contiene también runs de intentos interrumpidos |
| `ajuste-experto-halfcheetah`, `ajuste-experto-reacher` | La comparación de hiperparámetros del experto (ver [Ajuste del experto](#ajuste-del-experto)) |

## Tiempos medidos

`experimento.procesos` (en `configs/default.yaml`) fija cuántos entrenamientos
se ejecutan a la vez. Está en 5, elegido para un PC de 6 núcleos físicos. En
otra máquina conviene ponerlo como mucho en su número de núcleos físicos,
contando unos 830 MB de RAM por proceso. No cambia los resultados, solo el
tiempo.

Con los datos congelados y la configuración actual:

| Medición | Tiempo | Hardware | Fecha |
|---|---|---|---|
| Smoke de CartPole (`run.py --smoke`, dentro del checker) | 5 s | Linux (WSL2), Intel Core i7-11800H, 16 procesadores lógicos, sin GPU | 2026-10-30 |
| Experimento completo de CartPole (`time python run.py --entorno cartpole --grupo entrega-e1 --descargar`, online): 20 BC, 20 GAIL de 20 iteraciones y evaluación | 7 min 13 s, de ellos 67 s de evaluación (resumen de W&B) | Linux (WSL2), Intel Core i7-11800H, 16 procesadores lógicos, 5 procesos, sin GPU | 2026-10-30 |
| Experto congelado de CartPole (60 000 pasos, parada al llegar a 500) | 14 s | Linux (WSL2), misma máquina | 2026-10-30 |
| Demostraciones congeladas de CartPole (15 partidas, 7500 pasos) | 1,7 s | Linux (WSL2), misma máquina | 2026-10-30 |
| Ajuste del experto de HalfCheetah (cinco variantes a la vez, un hilo cada una, hasta unos 5 M pasos o el objetivo) | 1803–3390 s por variante | Linux (WSL2), Intel Core i7-11800H | 2026-10-31 |
| Ajuste del experto de Reacher (ídem) | 1641–6028 s por variante | Linux (WSL2), Intel Core i7-11800H | 2026-10-31 |
| Expertos congelados de MountainCar (1 000 000 pasos), Acrobot (980 000), Reacher (25 001 984) y HalfCheetah (7 168 000) | 428 s, 506 s, 23 532 s (6 h 32 min) y 3390 s (57 min) | Linux (WSL2), Intel Core i7-11800H, los cuatro a la vez, un hilo cada uno | 2026-11-01 |
| Demostraciones congeladas de MountainCar, Acrobot, Reacher y HalfCheetah | 0,7 s, 0,6 s, 0,6 s y 9,0 s | Linux (WSL2), misma máquina | 2026-11-01 |
| Experimento completo de MountainCar (`time python run.py --entorno mountaincar --descargar --grupo entrega-e1-mountaincar`, online, commit `83323cb`): 20 BC, 20 GAIL de 300 iteraciones y evaluación de 42 agentes | 37 min 6 s, de ellos 41 s de evaluación (`evaluacion.json`) | Linux (WSL2), Intel Core i7-11800H, 5 procesos, sin GPU | 2026-11-02 |
| Experimento completo de Acrobot (ídem, grupo `entrega-e1-acrobot`) | 49 min 34 s, de ellos 38 s de evaluación | Linux (WSL2), misma máquina | 2026-11-02 |
| Experimento completo de Reacher (`python run.py --entorno reacher --descargar --grupo entrega-e1-reacher`, online, commit `a1fa25d`): 4 BC, 4 GAIL de 500 iteraciones a la vez y evaluación de 10 agentes | Unas 2 h 44 min, de ellos 12 s de evaluación (sin `time`: desde la creación de la carpeta de salida hasta `evaluacion.json`) | Linux (WSL2), misma máquina | 2026-11-14 |
| Experimento completo de HalfCheetah (ídem, grupo `entrega-e1-halfcheetah`) | Unas 2 h 46 min, de ellos 42 s de evaluación (medido igual) | Linux (WSL2), misma máquina | 2026-11-14 |

La ejecución de 7 min 13 s es el grupo `entrega-e1` de W&B (run de comparación
`r6oajx1r`). El *Runtime* que muestra W&B en una fila agrupada resume los runs
del grupo y no equivale al tiempo de la ejecución.

**Por qué no hay medición en una T4 de Colab.** La regla 5/20 pide el entrenamiento
completo en menos de 20 minutos en una T4, pero este modelo no usa la GPU: TRPO se crea y
se carga con `device="cpu"` (`src/training/trpo.py` y `gail.py`), y BC y el discriminador
son perceptrones pequeños (2 × 100 por defecto) que no se mueven a CUDA. El tiempo se va en simular
los entornos de Gymnasium y en llamadas pequeñas a la red, que van en CPU. Por eso la
medición de referencia es la de CPU de la tabla: el experimento completo de CartPole
tarda 7 min 13 s, por debajo de los 20 minutos. No se ha medido en Colab. Como cada
entrenamiento usa un proceso de un hilo y `experimento.procesos` reparte los
entrenamientos, en una máquina con menos núcleos el tiempo crecería y habría que bajar
`experimento.procesos` a sus núcleos físicos.

## Decisiones donde el paper no especifica

| Ambigüedad o diferencia | Qué decidimos | Por qué |
|---|---|---|
| Iteraciones de GAIL (paper: 300 en los entornos clásicos) | 20 en CartPole | Presupuesto de la regla 5/20 |
| Repeticiones (código original: 7 en los clásicos, 1 en MuJoCo) | 5 en CartPole, MountainCar y Acrobot; 1 en Reacher y HalfCheetah, como el original | Repartir el barrido en 5 procesos sin compartir núcleo |
| Entornos por iteración de TRPO | 10 entornos en paralelo con los mismos pasos por iteración (5000 en CartPole), en GAIL y en el experto; el experto de Reacher y HalfCheetah usa 2, como RL Zoo | Unas 2,7 veces más rápido en CartPole, medido |
| Normalización de observaciones de TRPO | Desactivada en CartPole; activada en los demás, como el original | En CartPole no hace falta (elección propia); en MuJoCo sí |
| Objetivos de la red de valor tras actualizar D | Retornos GAE, no Monte Carlo | Coherente con el resto de TRPO en sb3 |
| Ajuste del crítico | Adam por minibatches, no región de confianza | Implementación de sb3-contrib |
| Elección del experto | El mejor por evaluación, parando al alcanzar el retorno objetivo | El original usa un snapshot fijo |
| Retorno objetivo del experto | 500 en CartPole (el máximo; el umbral de Gymnasium es 475), −90 en MountainCar, −70 en Acrobot, −3,5 en Reacher y 5000 en HalfCheetah, por encima del experto del paper (tabla 1) y del umbral de Gymnasium. MountainCar y Acrobot se evalúan con 50 partidas | El código original no lo fija. Con el umbral de Gymnasium, MountainCar y Acrobot paraban justo al cruzarlo, por debajo del experto del paper |
| Pasos máximos del experto | 100 000 en CartPole, 1 000 000 en MountainCar y Acrobot y 25 000 000 en Reacher y HalfCheetah; si no es múltiplo de los pasos por iteración, para en la primera que lo supera (Reacher y HalfCheetah: 25 001 984) | En MuJoCo, el presupuesto del snapshot `iter0000500` del original (500 × 50 000); en el resto, tope propio |
| Hiperparámetros del experto | Los de `trpo` (paper y código original), salvo en Reacher y HalfCheetah, que usan los de RL Zoo sin normalizar la recompensa (`experto.trpo`; ver [Ajuste del experto](#ajuste-del-experto)) | El paper no dice cómo se entrenaron sus expertos más allá de TRPO; GAIL conserva los suyos |
| Normalización de la entrada del discriminador | Fija con los pares expertos de train | El original la actualiza también con pares del agente |
| Validación de partidas (paper: 70/30 de pares) | 5 partidas de validación, separadas por trayectoria, además de las de train (10, o 25 en Reacher y HalfCheetah) | Evitar fugas entre episodios |
| Parada de BC | Paciencia de 20 épocas sobre la pérdida de validación | El paper solo dice «hasta que deja de bajar» |
| Versiones de Acrobot y HalfCheetah (original: v0 y v1) | `Acrobot-v1` y `HalfCheetah-v5` | Las del original ya no existen en Gymnasium |
| Tamaños de Reacher (paper: 200 iteraciones, subconjuntos de 4, 11 y 18 partidas y 7 políticas) | Los de los entornos MuJoCo del código original: 500 iteraciones, subconjuntos de 4, 11, 18 y 25 y 1 repetición | Reacher no aparece en los pipelines del código original |

### Ajuste del experto

`experto.trpo` cambia claves de la sección `trpo` solo al entrenar el experto; GAIL
sigue con los valores del paper. En Reacher y HalfCheetah se compararon variantes de
los hiperparámetros de TRPO de RL Zoo, de unos 5 M pasos cada una, en los grupos de
W&B `ajuste-experto-reacher` y `ajuste-experto-halfcheetah`. El equipo eligió en los
dos la de RL Zoo sin normalizar la recompensa, con su red (256 × 256 ReLU en Reacher y
64 × 64 tanh en HalfCheetah); sus valores están en `experto.trpo` de cada perfil.

## Dashboard (en desarrollo)

### Con Docker

Es la forma de arrancarlo sin instalar Python ni Node. Hace falta Docker con compose
(probado con Docker 29.5.1 y Compose 5.1.3, en WSL2) y [go-task](https://taskfile.dev)
3.45.5. Desde la raíz:

```bash
task up
```

Construye la imagen y arranca el dashboard en segundo plano en `http://127.0.0.1:8000`,
solo accesible desde el propio equipo. Si ese puerto ya está ocupado (por ejemplo, por
`python -m src.app`), usa otro con `TIIAC_PUERTO=8010 task up`. La primera construcción
tarda unos 8 minutos; las siguientes reutilizan casi todo.

Para que la biblioteca se llene sola desde W&B, crea un archivo `.env` en la raíz con la
clave de una cuenta con acceso al proyecto. No se versiona ni entra en la imagen:

```text
WANDB_API_KEY=...
```

Al arrancar, el contenedor descarga los expertos y las demostraciones congelados y los BC y
GAIL de las entregas de la E1, comprobando sus huellas (`scripts/preparar_biblioteca.py`).
La primera vez tardó 4 min 36 s; las siguientes solo comprueban, unos 25 s. Sin `.env`, o
si la descarga falla, lo avisa en los logs y arranca con lo que haya. La biblioteca vive en
el volumen `tiiac_biblioteca`: sobrevive a `task down` y a reconstruir la imagen
(`docker volume rm tiiac_biblioteca` la borra). Con la clave, los entrenamientos pueden
registrarse en W&B.

| Tarea | Para qué |
|---|---|
| `task build` | Construir la imagen con el commit actual (procedencia, abajo) |
| `task up` | Construir y arrancar en segundo plano |
| `task down` | Parar (los trabajos en marcha quedan como cortados y se pueden reanudar) |
| `task logs` | Ver los logs |
| `task shell` | Abrir una terminal en el contenedor en marcha |
| `task preload` | Repetir la precarga de la biblioteca |
| `task smoke` | El smoke, dentro de la imagen |
| `task test-backend` | pytest dentro de la imagen, sin la biblioteca ni W&B |
| `task test-frontend`, `task test-e2e` | Vitest y Playwright en local, desde `web/` (abajo) |
| `task test` | Los tres |

Qué hay en la imagen (`Dockerfile`, `compose.yaml` y `.dockerignore`):
- **Construcción en dos etapas.** El frontend se compila con Node 26.13.0 y lo sirve la
  API, con Python 3.12.16.
- **PyTorch para CPU.** Es la versión de `requirements.txt` (`2.14.0+cpu`), porque el
  modelo no usa la GPU y el paquete de PyPI trae CUDA. Puede redondear distinto que el de
  PyPI, como ya pasa entre máquinas.
- **Sin pantalla.** MuJoCo dibuja con EGL y pygame con el controlador vacío de SDL.
- **Un hilo por proceso** (`OMP_NUM_THREADS` y demás a 1).
- **Usuario sin privilegios.**
- **Hora de Madrid** para los nombres por defecto de los modelos; otra zona con `TZ`.
- **Procedencia.** La imagen no lleva `.git`, así que `task build` le pasa el commit y si
  había cambios sin commit (`TIIAC_COMMIT` y `TIIAC_CAMBIOS_SIN_COMMIT`), y los modelos
  entrenados en el contenedor los guardan como en local. Con `docker compose build` a
  secas se guardan como desconocidos.
- **Fuera de la imagen:** datos, pesos, la biblioteca, `wandb/`, `.env` y los entornos
  virtuales.

Comprobado en el contenedor el 2026-12-04 (WSL2, i7-11800H):
- se dibujan los cinco entornos, MuJoCo incluido;
- el smoke tarda 4 s;
- un experto de Reacher por la API, con la vista, pausa y reanuda;
- `task down` tarda 1 s, también con un entrenamiento en marcha, que se reanuda al volver
  a arrancar;
- la biblioteca sigue ahí tras reiniciar.

### Sin Docker

El frontend del aplicativo de la E2 está en `web/`: React con JavaScript y Vite, con
Vitest y Testing Library para los componentes y Playwright para las pruebas de punta a
punta. Hace falta Node.js 24 o posterior (probado con 26.13.0, la LTS); las versiones
exactas de las dependencias están en `web/package-lock.json`. Desde `web/`:

| Para qué | Comando |
|---|---|
| Instalar las dependencias | `npm ci` |
| Servidor de desarrollo (http://127.0.0.1:5173) | `npm run dev` |
| Tests de componentes | `npm test` |
| Navegador para Playwright, una vez | `npx playwright install chromium` |
| Tests de punta a punta | `npm run e2e` |
| Compilar para producción (`web/dist/`) | `npm run build` |

El backend es una API FastAPI (`src/app/`). Desde la raíz, con el entorno de Python:

```bash
python -m src.app
```

Escucha en la dirección y el puerto de la sección `aplicativo` de `configs/default.yaml`
(por defecto `http://127.0.0.1:8000`) y, si existe `web/dist/` (`npm run build`), sirve
también el frontend en la raíz. En desarrollo, Vite reenvía `/api` (HTTP y WebSocket) a
`http://127.0.0.1:8000`, o a la dirección de `TIIAC_API_URL`. El contrato de la API está en
el código: con la API en marcha, la documentación de las rutas sale en `/docs`.

Todo lo pesado (jugar, entrenar, comparar) corre como un *trabajo*, en su propio proceso,
con como mucho `experimento.procesos` a la vez; los demás esperan en cola, salvo las
sesiones de jugar, que sin hueco se rechazan (503). La API sigue una convención única
(`src/app/contrato.py`): cada funcionalidad tiene su ruta para crear y todo lo demás es
común a cualquier trabajo.

| Ruta | Para qué |
|---|---|
| `GET /api/estado` | Entornos, trabajos a la vez, huecos libres y si se puede usar W&B |
| `POST /api/wandb/comprobar` | Vuelve a comprobar la sesión de W&B (tras `wandb login`, sin reiniciar) |
| `GET /api/laboratorio/{entorno}` | Velocidad del entorno, si se juega a mano y partidas por defecto |
| `GET /api/laboratorio/{entorno}/ajustes/{metodo}` | Hiperparámetros del formulario (experto, bc o gail) con los valores del perfil; textos, nivel y rangos en `configs/dashboard.yaml` (un límite que no existe no aparece) |
| `POST /api/sesiones` | Jugar a mano o ver al experto; sin hueco libre, 503 (una sesión no espera en la cola). Al terminar, sus partidas esperan en el servidor a que se guarden |
| `POST /api/sesiones/{id}/guardar` | Guardar partidas enteras de una sesión terminada y cerrarla (409 si sigue en marcha, si se canceló o falló, o si ya no tiene partidas esperando) |
| `DELETE /api/sesiones/{id}` | Descartar una sesión: si sigue en marcha, se cancela; si ya terminó, se borran sus partidas. Lo no guardado también se borra al reiniciar la API |
| `POST /api/entrenamientos` | Entrenar un experto, BC o GAIL, con nombre opcional para la biblioteca, W&B opcional y, en BC y GAIL, cuántas partidas de train usar (`cantidad`; por defecto, todas) |
| `GET /api/entrenamientos/cortados` | Entrenamientos cortados (servidor apagado, proceso caído o fallo) que se pueden reanudar: argumentos, si tienen checkpoint y cuándo se guardó; con `?entorno=` |
| `POST /api/entrenamientos/cortados/{id}/reanudar`, `DELETE /api/entrenamientos/cortados/{id}` | Reanudar uno (con los mismos argumentos; solo cambian la vista y W&B si se piden) o descartarlo |
| `POST /api/comparaciones` | Comparar modelos de la biblioteca (y el aleatorio) con las mismas partidas; sin partidas, las de `evaluacion` (50), y como mucho `laboratorio.partidas_maximas` (1000) |
| `GET /api/trabajos`, `GET /api/trabajos/{id}` | Listar y consultar trabajos |
| `POST /api/trabajos/{id}/pausar`, `/reanudar`, `/cancelar` | Controlar cualquier trabajo |
| WebSocket `/api/trabajos/{id}` | Seguir cualquier trabajo en directo |
| `GET /api/biblioteca/modelos`, `/demostraciones`, `/{id}` | Modelos y demostraciones de la biblioteca (`?entorno=`, `?tipo=`) |
| `GET /api/biblioteca/{id}/partidas` | Partidas de unas demostraciones, en orden de `id_episodio`: pasos, retorno y, en un conjunto con splits, si son de train o de validación y su posición en train (BC y GAIL con N partidas usan las N primeras) |
| `POST /api/biblioteca/subconjuntos` | Crear un subconjunto con partidas enteras de un conjunto válido (no de otro subconjunto); con las mismas partidas que otro, se crea uno nuevo |

| WebSocket | Mensaje |
|---|---|
| Al conectar | `{"tipo": "estado", "trabajo"}`, `{"tipo": "historial", "progreso": [...], "eventos": [...]}` con todo lo anterior (en una sesión de jugar, que manda un progreso por paso, solo el último progreso; sus partidas van en los eventos) y la última imagen |
| En directo | `{"tipo": "progreso", "medidas"}`, imágenes JPEG en binario (si el navegador va lento, solo la última), `{"tipo": "estado", "trabajo"}` y los eventos propios de cada funcionalidad, como `{"tipo": "partida_terminada", "partida"}` |
| Al terminar | El último estado, con el resultado, y cierre normal (1000); 4404 si el trabajo no existe |
| Del navegador | Texto JSON: `pausar`, `reanudar` y `cancelar` en cualquier trabajo; `accion`, `empezar` y `finalizar` en una sesión; `vista` y `finalizar` en un entrenamiento o una comparación, y además `velocidad` (`{"tipo": "velocidad", "factor": 0.5 \| 1 \| 2}`, por defecto 1) en una comparación (`finalizar` en pausa reanuda para poder terminar). Lo que no vale, también un mensaje binario, recibe `{"tipo": "error", "mensaje"}` |

Cerrar la conexión no para un entrenamiento, que admite reconectarse sin perder ni repetir
progreso; una sesión de jugar, en cambio, se descarta al cerrarse la última pestaña que
la seguía.

Los `argumentos` de un trabajo son los públicos que fija la ruta que lo crea (la petición
con los valores por defecto ya puestos), no los del trabajador, que llevan rutas internas
del servidor y no salen de él. Tampoco el `error` de un trabajo fallido: las rutas de la
biblioteca, de `configs/` y del proyecto salen como `<biblioteca>`, `<configs>` y
`<proyecto>`, y el texto completo queda en el registro del servidor (la salida de errores
de `python -m src.app`, o `task logs` en Docker).

Al pedir un entrenamiento, la API comprueba los ajustes con las mismas reglas que los
entrenadores (`src/utils/reglas_config.py`), también las que combinan campos, y que el
experto o las demostraciones elegidos existan en la biblioteca, sean de su tipo y
entorno y estén completos; si algo no vale, responde 422 antes de encolarlo.

W&B es opcional en cada entrenamiento y está apagado por defecto. La API comprueba la
sesión al arrancar y lo dice en `/api/estado`; pedir un entrenamiento con W&B sin sesión
da 503. Sus runs van al grupo `dashboard-<entorno>` (`configs/dashboard.yaml`) o al que
se indique en la petición.

La vista en directo de un entrenamiento dibuja una de sus partidas mientras entrena
(`src/training/vista.py`), como mucho a las imágenes por segundo del entorno
(`render_fps`); si el entrenamiento va más rápido, se salta imágenes. Cada imagen va en
JPEG con la calidad de `vista.calidad_jpeg` en `configs/dashboard.yaml`. En HalfCheetah y
Reacher, `vista.imagen` fija también el tamaño (720 × 480, la proporción del panel) y la
cámara: la de HalfCheetah sigue al torso con el cuerpo entero a la vista y la de Reacher
mira desde arriba; los demás entornos dibujan con los de Gymnasium. Lo mismo vale para
las sesiones y las comparaciones. Dibujar no cambia el entrenamiento: con la vista
encendida, apagada o cambiando en marcha, o con otro tamaño o cámara, salen los mismos
pesos.

Los entrenamientos del dashboard los hacen los trabajadores de
`src/training/trabajadores.py`, que el gestor ejecuta en un proceso propio con las
mismas funciones que los scripts de la E1: experto, GAIL y BC. Los crea
`POST /api/entrenamientos` (`src/app/rutas_laboratorio.py`), que antes de encolar
comprueba los ajustes, los datos, la sesión de W&B si se pide y que la `cantidad` no
pase de las partidas de train que tendrán los datos elegidos (las cuenta sin
prepararlos, con `partidas_train` de `src/data/seleccion.py`). Sus `argumentos` llevan
el nombre, la semilla, la cantidad y el grupo de W&B que se usan, y `en_curso`, el id de
su carpeta de checkpoints; si no hay hueco, esperan en la cola.
Mandan un progreso por iteración (en BC, por época), `{"paso", ...}`, con `paso` en la
unidad de la duración y las mismas medidas que van a W&B con su sección (`trpo/…`,
`bc/val/…`; en BC, la pérdida de train es la media de la época), más las de la
evaluación (`evaluacion/…`, `validacion/…`) si toca evaluar. Obedecen `vista` (BC no
tiene) y `finalizar`: este termina tras la iteración o época en curso y guarda lo que
daría el entrenamiento al acabar (el experto, el mejor evaluado; GAIL, la última
iteración; BC, la mejor época), marcado como incompleto. BC y GAIL entrenan la
repetición 0 de la semilla pedida, como en la E1, con los datos elegidos de la
biblioteca (preparados en el propio trabajador) y las N primeras partidas de train que
pida el usuario (por defecto, todas). El modelo se guarda en la
biblioteca con origen «dashboard» y, con W&B, se registran las medidas, el resumen y el
modelo como artefacto.

Comprobado a mano el 2026-11-27 en este portátil (Linux WSL2, i7-11800H), en una copia de
la biblioteca con los datos congelados de CartPole: los trabajadores de BC (1, 4, 7 y 10
partidas, repetición 0) y de GAIL (1 partida, repetición 0, 20 s) dan exactamente los
modelos de la entrega de la E1 (los del run de comparación `ft49odps`). El del experto,
con la semilla y la configuración del perfil, no da byte a byte el experto congelado:
el gestor entrena cada trabajo con un hilo de PyTorch (un núcleo por trabajo) y el
congelado se entrenó con los hilos por defecto, que cambian el redondeo; con los 8
hilos de este portátil, `entrenar_experto` sí da el congelado. No hay test de esta
comprobación porque los datos congelados no están en el repositorio (decisión del
usuario).

Las comparaciones las hace `tarea_comparar`, en el mismo módulo; las crea
`POST /api/comparaciones` (`src/app/rutas_comparar.py`), que comprueba antes de encolar
que cada modelo sea un experto, BC o GAIL válido del entorno, y cuyos `argumentos`
llevan las partidas y la semilla que se usan. Juega como la evaluación de la E1: cada partida con su
semilla, derivada de `evaluacion.semilla`, la misma para todos los modelos, y en modo
`evaluacion.determinista`, así que sus retornos son los que daría `evaluar_final` con
esas partidas. Por defecto juega `evaluacion.episodios` partidas por modelo. Todos los
modelos juegan la partida i antes de la i + 1, y cada partida manda un progreso
`{"modelo", "partida", "retorno", "pasos"}` (el agente aleatorio es `aleatorio`). Con
la vista encendida, todos los modelos se ven a la vez en un mosaico (una casilla de
`vista.mosaico`, 360 × 240, por modelo, con su nombre y «Terminada» cuando acaba su
partida): cada ronda se juega a toda velocidad guardando sus imágenes y se enseña a las
imágenes por segundo del entorno por la velocidad elegida (orden `velocidad`: ×0,5, ×1 o
×2), mientras se juega la siguiente; los progresos de una ronda salen al acabar de
enseñarla. Apagada, se juega a toda velocidad y cada progreso sale al momento; los
retornos son los mismos con la vista o sin ella. `finalizar` corta la partida en curso
(las rondas ya jugadas que faltaban por enseñar cuentan), y el resultado, `{"partidas", "semilla", "incompleta", "modelos": [{"id", "retornos"}]}`, se
queda solo con las rondas que jugaron todos. No se guarda nada fuera del trabajo.

Las sesiones de «Jugar tú» y «Ver agente» las juega `tarea_jugar`, en el mismo módulo;
las crea `POST /api/sesiones`, que rechaza la sesión con 503 si no hay hueco y cuyos
`argumentos` llevan el modo, las partidas, el experto (por defecto, el congelado del
entorno), la semilla (por defecto, `demostraciones.semilla`), la vista y las imágenes
por segundo. Las partidas salen de la semilla como en la grabación de la E1, así que el
experto congelado con la semilla por defecto juega exactamente sus demostraciones. Solo
CartPole y MountainCar se juegan a mano (`laboratorio.jugar_a_mano`), siempre con la
vista, a la velocidad del entorno: cada partida espera a que se pulse una tecla
cualquiera (orden `empezar`, o una tecla de control, que es ya la primera acción) y
después se juega la tecla pulsada (orden `accion`); sin tecla, CartPole se para y
MountainCar no acelera (`laboratorio.accion_sin_tecla`). Con la vista llega cada paso su
imagen y un progreso `{"partida", "paso", "retorno", "esperando"}`; sin ella (solo con el
experto), un progreso por partida. Cada partida terminada manda el evento
`partida_terminada` (`{"indice", "pasos", "retorno", "semilla"}`). `finalizar` descarta
la partida en curso; al acabar, las partidas completas esperan en
`<biblioteca>/.sesiones/` y el proceso libera su núcleo. Guardar elige partidas enteras
por índice y crea un conjunto en la biblioteca (humano, o de experto con la semilla de
cada partida), sin splits: para entrenar se reparten al combinarlo.

Un entrenamiento cortado (se cae el proceso o se cierra la aplicación) se puede reanudar
desde su último checkpoint. Cada entrenamiento con checkpoints tiene su carpeta en
`<biblioteca>/.en_curso/`, con los argumentos con los que empezó y el último estado
(`src/data/en_curso.py`, sin PyTorch, y `src/training/checkpoints.py`). La ruta crea la
carpeta con los argumentos al encolarlo, así que también se puede retomar uno cortado
antes de su primer checkpoint o que esperaba en la cola (empieza de cero). Un
entrenamiento está cortado si su carpeta no es la de ningún trabajo en la cola o en
marcha (`en_curso` en sus `argumentos`) ni la tiene reservada ningún proceso:
`GET /api/entrenamientos/cortados` los lista (una carpeta que no se puede leer sale como
no válida, para poder descartarla) y cada uno se reanuda con
`POST .../cortados/{id}/reanudar`, que lo comprueba como al crearlo, o se descarta con
`DELETE`. Crear, listar, reanudar, descartar y borrar al cancelar van por turnos, así que
dos «Reanudar» a la vez encolan un solo trabajo. Reanudarlo sigue desde ahí:
vuelve a mandar el progreso guardado, entrena el resto y anota en el resumen desde
dónde se reanudó. Con W&B, abre un run nuevo con la etiqueta `reanudado`. No se puede
reanudar si cambian los argumentos que definen el entrenamiento o la configuración
resuelta. Mientras un entrenamiento usa su carpeta, la tiene reservada: otro con la
misma carpeta (por ejemplo, al pulsar dos veces «Reanudar») se rechaza al momento. Al terminar bien, la carpeta se borra, y también si el usuario
lo cancela (en la cola, en marcha o en pausa; se borra cuando el proceso ya ha muerto).
Si falla o se apaga el servidor, se queda para reanudarlo. Al apagar, el servidor espera
como mucho 10 s (`ESPERA_TERMINAR * 2`) a que se borren las carpetas de lo que se acaba
de cancelar; si no da tiempo, la carpeta sale como cortada y se descarta a mano. Si
`configs/` cambia mientras un entrenamiento espera en la cola, el trabajador no lo
entrena con la configuración nueva sin validar (compara su huella con la que validó la
ruta): falla, queda como cortado y al reanudarlo se comprueba con la nueva. BC guarda un checkpoint por época, el
experto tras cada evaluación (cada `experto.evaluar_cada` iteraciones) y GAIL tras cada
validación (cada `gail.evaluar_cada`). BC no juega partidas, así que, reanudado, acaba
exactamente igual que sin cortar. El experto y GAIL sí las juegan, y los entornos no se
pueden guardar a mitad de partida: al reanudar se crean otros nuevos, con una semilla
derivada de la iteración (`semilla_reanudacion`). Por eso, reanudados, no son los
mismos que sin cortar, pero reanudar dos veces desde el mismo checkpoint da lo mismo.

La biblioteca del dashboard es la carpeta `aplicativo.biblioteca` (por defecto
`biblioteca/`, no se versiona), con una carpeta por elemento
(`<entorno>/<experto|bc|gail|demostraciones>/<id>/`): sus archivos de siempre y una
`ficha.json` con el nombre, el origen (congelado, entrega o dashboard) y la fecha. Un
subconjunto de demostraciones no copia datos: su `subconjunto.json` dice de qué conjunto
sale (con la huella de su NPZ) y qué partidas toma, enteras; si el conjunto falta o
cambia, deja de ser válido. Para entrenar BC o GAIL, un solo conjunto con splits (como
los congelados) se usa tal cual, igual que en la E1; cualquier otra elección se combina
en un conjunto nuevo («combinado», sin partidas repetidas) con validación proporcional
a cada origen, que se guarda en la biblioteca y se reutiliza si se vuelven a pedir los
mismos datos (`src/data/seleccion.py`). Cada partida se reconoce por su NPZ y su partida
originales, también si llega a través de un combinado, así que nunca cuenta dos veces ni
acaba a la vez en train y en validación. Un conjunto cuyo `splits.json` no es de su NPZ
sale como no válido. Las partidas de unas demostraciones se leen sin cargarlas (solo el
manifiesto y las recompensas del NPZ, `partidas_de`), y ni sus errores ni el motivo de un
elemento no válido llevan la ruta de la biblioteca en el servidor (sale `<biblioteca>`).
Para
llenarla con los expertos y las demostraciones congelados y los BC y GAIL de la entrega,
con una sesión de W&B (`wandb login`):

```bash
python scripts/preparar_biblioteca.py
```

Descarga de los cinco entornos unos 42 MB en un minuto y medio (medido el 2026-11-24 en
este portátil) y comprueba las huellas de los congelados y, en cada BC y GAIL, la del
NPZ con el que se entrenó, tanto la del artefacto como la de sus propios metadatos. Se
puede repetir: lo que ya está no se descarga otra vez; los congelados se vuelven a
comprobar con sus huellas y, si alguno está estropeado (un `modelo.zip` vaciado, un
`splits.json` borrado), se sustituyen. Dos a la vez se turnan, y si falla la descarga
de un modelo o de un entorno, sigue con los demás y sale con 1. `--entorno` elige
entornos y `--sin-entrega` deja solo los congelados.

Hecho hasta ahora, todo con la API real y el protocolo único de `/api/trabajos`: las
pestañas y el selector de entorno; en el Laboratorio, «Jugar tú» (CartPole y MountainCar:
cada partida empieza con cualquier tecla o el botón «Empezar partida», y después se juega
con las flechas o A y D) y «Ver agente» (los cinco entornos, con o sin vista, eligiendo
el experto de la biblioteca; por defecto, el congelado), los dos con semilla opcional (por
defecto, la de las demostraciones), con contadores de partidas y pares y la revisión de
qué partidas guardar, enteras (salir de la página con partidas por revisar pide
confirmación y descarta la sesión en el servidor); «Entrenar experto» y «Entrenar e
imitar» (GAIL y BC): formulario con todos los hiperparámetros del perfil, con el nombre,
la ayuda y el título de sección de `dashboard.yaml`, un control para cada tipo
(interruptor en los sí/no, botones en las opciones, deslizador en los reales de 0 a 1,
×½ y ×2 en los números positivos, una ficha por capa de la red y una caja de texto en los
que pueden ser negativos) y los avanzados ocultos hasta pedirlos (salvo los cambiados o
con error), nombre del modelo, semilla y grupo de W&B opcionales,
elección de demostraciones y de cuántas partidas de train usar (con el retorno y el orden
de train de cada una), curvas en directo, vista de las partidas (experto y GAIL), pausar,
reanudar, finalizar (guarda lo entrenado) y cancelar (con confirmación), reconexión si se
pierde la conexión, una lista de los entrenamientos que siguen en el servidor para
volver a verlos (tras perder la conexión, cambiar de entorno o recargar la página) y otra
de entrenamientos cortados para reanudarlos o descartarlos. En Comparar: elegir modelos de la biblioteca (y el agente aleatorio como
referencia) y cuántas partidas (por defecto, las de la evaluación de la E1, con su
semilla), verlas jugar si se quiere (todos los modelos a la vez en un mosaico, a ×0,5, ×1
o ×2), pausar, reanudar, finalizar con lo jugado o cancelar,
y resultados en directo (media ± desviación, última partida, puntuación de cada partida e
historial de entrenamiento de cada modelo); las comparaciones anteriores se vuelven a abrir
desde la lista. En la Biblioteca: modelos y demostraciones del entorno (con filtro por
tipo), el detalle de cada uno, las partidas de unas demostraciones (pasos, retorno y si
son de train o de validación) y crear un subconjunto eligiendo partidas enteras de un
conjunto. Los clientes de cada pestaña están en `web/src/api/`.

El frontend usa la API real por defecto (`npm run dev` con `python -m src.app` en marcha).
Con `VITE_API=simulado npm run dev` usa un backend simulado en el navegador
(`web/src/simulado/`), que no entra en la build normal, con el mismo protocolo de
trabajos y los mismos errores: CartPole y
MountainCar con las ecuaciones de Gymnasium, animaciones de ejemplo en los demás y curvas
de entrenamiento y retornos inventados; no entrena ni guarda nada de verdad. Lo usan Vitest
y Playwright, para no necesitar Python. Sus valores salen de `configs/` con
`npm run perfiles` (hiperparámetros con los textos de `dashboard.yaml`, evaluación de la
E1, reparto de las demostraciones y la sección `laboratorio` de `dashboard.yaml`); un test
de Vitest avisa si no están al día y uno de Python (`tests/test_ajustes.py`) comprueba que
el formulario simulado es el mismo que da la API real.

## Estructura del repositorio

```text
run.py                  punto de entrada: smoke, experimento y reevaluación
configs/                toda la configuración: default.yaml, perfil de cada entorno y smoke.yaml
src/data/               entornos, demostraciones, splits por trayectoria y loaders
src/models/factory.py   política de BC y discriminador
src/training/           TRPO y experto, BC, GAIL, barridos, evaluación y flujo de run.py
src/utils/              configuración, semillas, seguimiento W&B, archivos y validación
src/app/                API FastAPI del aplicativo (E2): python -m src.app
biblioteca/             modelos y demostraciones del dashboard (no se versiona)
Dockerfile, compose.yaml imagen y arranque del dashboard en Docker (.dockerignore)
Taskfile.yml            tareas de la E1, de Docker y de tests (go-task)
web/                    frontend del aplicativo (React con Vite) y sus tests
scripts/                cada etapa por separado
tests/                  tests (pytest)
tools/tiiac_check.py    comprobador de la asignatura
docs/                   propuesta y presentación
```

## Uso de IA

Las conversaciones del proyecto se registran en [`AI_USAGE.md`](AI_USAGE.md).
