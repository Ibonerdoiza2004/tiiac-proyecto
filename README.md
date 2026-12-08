# TIIAC: GAIL y Behavioral Cloning

Replicación educativa de **Generative Adversarial Imitation Learning** (Ho y
Ermon, 2016): se compara GAIL con Behavioral Cloning (BC), tomando como
referencia un experto TRPO y una política aleatoria. CartPole es el entorno
principal y el que cumple la regla 5/20, pero MountainCar, Acrobot, Reacher y
HalfCheetah tienen también su perfil. Para facilitar el uso de los modelos, se ha
desarrollado un dashboard para jugar, grabar demostraciones, entrenar y comparar
políticas.

- Paper: [Generative Adversarial Imitation Learning](https://arxiv.org/abs/1606.03476)
- Seguimiento de experimentos: [proyecto W&B `tiiac-proyecto`](https://wandb.ai/a-corral-universidad-de-deusto/tiiac-proyecto)
- Autores: Asier Corral e Ibon Erdoiza.

## Requisitos

El proyecto ha sido desarrollado en Ubuntu 24.04 con Python 3.12. Para instalar todo lo
necesario:

```bash
# Paquetes del sistema
sudo apt update
sudo apt install git curl python3.12 python3.12-venv \
  libegl1 libegl-mesa0 libgl1-mesa-dri fonts-dejavu-core

# go-task 3.45.5, en ~/.local/bin (tiene que estar en el PATH)
sh -c "$(curl --location https://taskfile.dev/install.sh)" -- -d -b ~/.local/bin v3.45.5

# Docker con compose (script oficial); después, cerrar sesión y volver a entrar
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER

# Node.js con nvm (el método de nodejs.org); abrir otra terminal antes de nvm install
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
nvm install 26.13.0
```

- `libegl1`, `libegl-mesa0`, `libgl1-mesa-dri` y `fonts-dejavu-core` son bibliotecas del
  sistema, no de Python, así que `requirements.txt` no las instala: con las tres primeras
  MuJoCo (Reacher y HalfCheetah) dibuja sin pantalla, y la última es la letra del mosaico
  de Comparar. Las necesitan los tests; la imagen de Docker ya las trae.
- [go-task](https://taskfile.dev/installation/) reúne los comandos en `Taskfile.yml`
  (`task --list` los enseña todos), [Docker](https://docs.docker.com/engine/install/ubuntu/)
  arranca el dashboard (probado con Docker 29.5.1 y Compose 5.1.3) y
  [Node.js](https://nodejs.org/en/download) 24 o posterior (probado con 26.13.0) hace
  falta para los tests del frontend.

## Instalación

```bash
git clone https://github.com/Ibonerdoiza2004/tiiac-proyecto.git
cd tiiac-proyecto
task setup                  # crea .venv y hace pip install -r requirements.txt
source .venv/bin/activate   # los comandos python de este README usan este entorno
(cd web && npm ci && npx playwright install chromium)   # solo para los tests del frontend
```

Para comprobar que todo funciona, sin W&B ni datos:

```bash
python -m pytest tests/ -q
python tools/tiiac_check.py .       # el comprobador; incluye el smoke
task test-frontend test-e2e         # Vitest y Playwright
```

El smoke (`python run.py --smoke`, `configs/smoke.yaml`) ejecuta el flujo completo en
miniatura, sin W&B y en una carpeta temporal, en unos 5 s; ha ido bien si termina con
código 0 (sus números no significan nada).

## Ejecutar el experimento

En CartPole entrena 20 BC y 20 GAIL (subconjuntos de 1, 4, 7 y 10 partidas, 5
repeticiones) y evalúa los 42 agentes (experto, aleatorio, BC y GAIL) con 50 episodios.
Hay dos formas, según se tenga o no acceso a W&B:

```bash
# Con los datos congelados de la entrega, bajados de W&B
wandb login --relogin --host https://api.wandb.ai
python run.py --entorno cartpole --descargar --grupo <nombre>   # o task e1-download GRUPO=<nombre>

# Sin acceso a W&B, con un experto y unas demostraciones propios
python run.py --entorno cartpole --datos-propios --sin-wandb    # o task e1-local
```

- **Datos congelados.** Hace falta una cuenta con acceso a la organización (ver
  [Seguimiento W&B](#seguimiento-wb)); la clave se obtiene en
  [wandb.ai/authorize](https://wandb.ai/authorize). `--descargar` baja lo que falte y,
  antes de entrenar, se comprueban sus huellas (ver [Datos](#datos)).
- **Datos propios.** La primera vez entrena el experto y graba sus demostraciones con la
  misma configuración y semillas que los congelados, en
  `checkpoints/expertos/<entorno>/propio/` y `data/demostraciones/<entorno>/propio/`;
  después los reutiliza (para regenerarlos, se borra su carpeta). Un experto entrenado en
  otra máquina tiene pesos algo distintos por redondeo, así que no se exigen las huellas
  congeladas, pero se avisa de si las partidas coinciden. `evaluacion.json` lo marca con
  `origen_datos: propios`.

Los otros entornos se ejecutan igual con `--entorno` (o `ENTORNO=` en las tareas), de
uno en uno, porque cada experimento ya reparte sus entrenamientos en
`experimento.procesos` procesos. Usan los tamaños del código original.
El resultado queda en `checkpoints/run/<entorno>/<fecha>/`:

```text
bc/cantidad_<c>/repeticion_<r>.pt          política de BC con sus metadatos
gail/cantidad_<c>/repeticion_<r>/          agente (modelo.zip), discriminador.pt y gail.json
evaluacion.json                            protocolo y retornos de todos los agentes
```

### Argumentos de `run.py`

| Argumento | Para qué sirve | Por defecto |
|---|---|---|
| `--entorno <nombre>` | Perfil de `configs/entornos/`: `cartpole`, `mountaincar`, `acrobot`, `reacher` o `halfcheetah` | `cartpole` |
| `--config <yaml>` | Configuración base sobre la que se aplica el perfil | `configs/default.yaml` |
| `--smoke` | Flujo completo en miniatura, en una carpeta temporal | — |
| `--descargar` | Baja de W&B el experto y las demostraciones congelados que falten, sin sobrescribir nada | — |
| `--datos-propios` | Genera (o reutiliza) en local el experto y las demostraciones; no se combina con `--descargar` | — |
| `--datos <carpeta>` | Otra carpeta de demostraciones | la del perfil (`…/propio` con `--datos-propios`) |
| `--experto <carpeta>` | Otra carpeta del experto | la del perfil (`…/propio` con `--datos-propios`) |
| `--salida <carpeta>` | Carpeta nueva del experimento, o la que se vuelve a evaluar con `--solo-evaluar` | `checkpoints/run/<entorno>/<fecha>` |
| `--solo-evaluar` | No entrena: vuelve a evaluar los BC y GAIL de `--salida` en un `evaluacion-<fecha>.json` nuevo | — |
| `--sin-wandb` | No registra nada en W&B (`--descargar` sigue necesitando la sesión) | — |
| `--grupo <nombre>` | Grupo de W&B que reúne los runs; si ya existe, se suman a él | uno aleatorio, que se imprime al empezar |

Sale con 0 si todo va bien; 1 si falla algún entrenamiento (los demás terminan, pero no
se evalúa); 2 si la configuración, los datos, la salida o la sesión de W&B no valen (se
comprueba antes de entrenar) o falla la evaluación; 130 con Ctrl+C.

### Paso a paso

`run.py` hace todo de una vez. Para ejecutar cada paso por separado, por ejemplo para
repetir solo uno, hay una tarea por paso:

```bash
task e1-expert   # 1. Entrena el experto        → checkpoints/expertos/<entorno>/propio/
task e1-data     # 2. Graba sus demostraciones  → data/demostraciones/<entorno>/propio/
task e1-bc       # 3. Entrena los BC            → checkpoints/run/<entorno>/pasos/bc/
task e1-gail     # 4. Entrena los GAIL          → checkpoints/run/<entorno>/pasos/gail/
task e1-eval     # 5. Evalúa todos los agentes  → checkpoints/run/<entorno>/pasos/evaluacion-<fecha>.json
```

Cada tarea llama a su script de `scripts/` (`entrenar_experto.py`, `get_data.py`,
`entrenar_bc.py`, `entrenar_gail.py` y `evaluar.py`). Por defecto usan CartPole, no
registran en W&B y entrenan todas las cantidades y repeticiones; se cambia con variables:

| Variable | Para qué | Ejemplo |
|---|---|---|
| `ENTORNO` | Otro entorno | `task e1-expert ENTORNO=acrobot` |
| `CANTIDADES` | Solo algunos subconjuntos (pasos 3 a 5) | `task e1-bc CANTIDADES="1 4"` |
| `REPETICIONES` | Solo algunas repeticiones (pasos 3 a 5) | `task e1-gail REPETICIONES="0 1"` |
| `EXPERTO` | Otro experto (pasos 1, 2 y 5) | `task e1-eval EXPERTO=checkpoints/expertos/cartpole/congelado` |
| `DATOS` | Otras demostraciones (pasos 2 a 4), como las congeladas | `task e1-bc DATOS=data/demostraciones/cartpole/congelado` |
| `RUN` | Otra carpeta para los pasos 3 a 5 | `task e1-bc RUN=checkpoints/run/cartpole/prueba` |
| `WANDB` | `1` registra en W&B | `task e1-bc WANDB=1` |
| `GRUPO` | Grupo de W&B (con `WANDB=1`) | `task e1-bc WANDB=1 GRUPO=prueba` |

Ningún paso sobrescribe nada: para repetir uno, se borra su carpeta o se elige otra con
estas variables.

### Seguimiento W&B

El proyecto es privado y pertenece a la organización `a-corral-universidad-de-deusto`:
para ver los runs o descargar los artefactos hace falta una cuenta con acceso (pedidla a
los autores; con una clave de otra organización, W&B responde 403). Cada experimento es
un grupo con un run por entrenamiento (`tiiac-bc-<entorno>-c<c>-r<r>`,
`tiiac-gail-…`) y `tiiac-comparacion-<entorno>`, con las tablas `comparacion` y
`episodios`; en *Runs*, se filtra por `Group` y se agrupa por `barrido.metodo` o
`barrido.cantidad` para comparar curvas.

| Grupo | Qué contiene |
|---|---|
| `congelado` | Los expertos y las demostraciones congelados |
| `entrega-e1` | El experimento completo de CartPole medido para la entrega |
| `entrega-e1-cartpole` | El mismo experimento repetido el 2026-11-12 (run de comparación `ft49odps`), con los mismos retornos; es el que usa [Resultados](#resultados) |
| `entrega-e1-mountaincar`, `entrega-e1-acrobot` | El experimento completo de MountainCar y de Acrobot |
| `entrega-e1-reacher`, `entrega-e1-halfcheetah` | El de Reacher y HalfCheetah (runs de comparación `u0imo43m` y `k7v7i4fo`); el de Reacher contiene también intentos interrumpidos |
| `ajuste-experto-halfcheetah`, `ajuste-experto-reacher` | La comparación de hiperparámetros del experto (ver [Decisiones](#decisiones-donde-el-paper-no-especifica)) |

## Dashboard

```bash
task up      # construye la imagen y arranca en http://127.0.0.1:8000
```

Solo es accesible desde el propio equipo (si el puerto está ocupado,
`TIIAC_PUERTO=8010 task up`). Arranca con
la biblioteca vacía: desde la web se entrenan expertos, se graban demostraciones y se
entrenan BC y GAIL. Para llenarla con los datos congelados y los BC y GAIL de la entrega,
crea en la raíz un `.env` (no se versiona) con la clave de una cuenta con acceso al
proyecto, `WANDB_API_KEY=...`. La biblioteca vive en el volumen `tiiac_biblioteca`, que sobrevive a
`task down` (`docker volume rm tiiac_biblioteca` para borrarla).

| Tarea | Para qué |
|---|---|
| `task up`, `task down` | Arrancar en segundo plano y parar (lo que se esté entrenando queda como cortado y se puede reanudar) |
| `task build` | Construir la imagen con el commit actual |
| `task logs`, `task shell` | Ver los logs y abrir una terminal en el contenedor |
| `task preload` | Repetir la precarga de la biblioteca |
| `task smoke`, `task test-backend`, `task test` | El smoke y pytest dentro de la imagen, y todos los tests |

Qué se puede hacer en él y cómo funciona, en [Cómo funciona el
dashboard](#cómo-funciona-el-dashboard).

## Añadir otro entorno

1. Añadir su nombre a `TipoEntorno` en `src/utils/configuracion.py`.
2. Crear `configs/entornos/<nombre>.yaml` con los valores que `configs/default.yaml`
   deja a `null`, y `pendiente` en las seis claves de `datos`.
3. Comprobarlo con `python run.py --smoke --entorno <nombre>`.
4. Generar el experto y las demostraciones (pasos 1 y 2 de [Paso a paso](#paso-a-paso))
   y sustituir `pendiente` por sus rutas, huellas y artefactos.

Mientras quede algún `pendiente`, el smoke y los scripts funcionan, pero el experimento
sale con código 2 y dice qué valor falta.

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

## Decisiones donde el paper no especifica

| Tema | Qué decidimos | Por qué |
|---|---|---|
| Iteraciones de GAIL | 20 en CartPole (paper: 300) | Presupuesto de la regla 5/20 |
| Repeticiones | 5 en CartPole, MountainCar y Acrobot (original: 7); 1 en Reacher y HalfCheetah, como el original | Repartir el barrido en 5 procesos |
| Entornos por iteración de TRPO | 10 en paralelo con los mismos pasos por iteración; 2 en el experto de Reacher y HalfCheetah, como RL Zoo | Unas 2,7 veces más rápido en CartPole |
| Normalizar observaciones en TRPO | Solo fuera de CartPole, como el original | En CartPole no hace falta |
| Red de valor | Retornos GAE tras actualizar D y Adam por minibatches | Lo que implementa sb3-contrib |
| Elección del experto | El mejor evaluado, parando al llegar al retorno objetivo: 500 en CartPole, −90 en MountainCar, −70 en Acrobot, −3,5 en Reacher y 5000 en HalfCheetah | El original usa un snapshot fijo; los objetivos igualan o superan al experto del paper (tabla 1) |
| Pasos máximos del experto | 100 000 en CartPole, 1 M en MountainCar y Acrobot y 25 M en Reacher y HalfCheetah | En MuJoCo, el presupuesto del snapshot del original; en el resto, propio |
| Hiperparámetros del experto | Los del paper, salvo en Reacher y HalfCheetah: los de RL Zoo sin normalizar la recompensa (`experto.trpo`), elegidos entre varias variantes (grupos `ajuste-experto-*` de W&B) | El paper no dice cómo entrenó sus expertos; GAIL conserva los del paper |
| Normalizar la entrada del discriminador | Fija, con los pares expertos de train | El original la actualiza también con los del agente |
| Validación | 5 partidas separadas por trayectoria, además de las de train (paper: 70/30 de pares) | Evitar fugas entre episodios |
| Parada de BC | Paciencia de 20 épocas sobre la pérdida de validación | El paper solo dice «hasta que deja de bajar» |
| Versiones de los entornos | `Acrobot-v1` y `HalfCheetah-v5` (original: v0 y v1) | Las del original ya no existen en Gymnasium |
| Tamaños de Reacher | Los de MuJoCo del original: 500 iteraciones, subconjuntos de 4, 11, 18 y 25 y 1 repetición | No aparece en los pipelines del original |

## Datos

El experto y las demostraciones de cada entorno son datos propios, generados con
Gymnasium (licencia MIT) y, en Reacher y HalfCheetah, MuJoCo (Apache 2.0). No se
versionan: están congelados en W&B (grupo `congelado`), `run.py --descargar` los baja y
antes de entrenar se comprueban sus huellas SHA-256 (sección `datos` de cada perfil).

| Entorno | Experto | Demostraciones | Partidas (train + validación) |
|---|---|---|---|
| CartPole-v1 | `experto-CartPole-v1-92c44313863e` | `demostraciones-5c5168e7f5f8` | 15 (10 + 5) |
| MountainCar-v0 | `experto-MountainCar-v0-d492bda5bd8f` | `demostraciones-86c31ceb8ace` | 15 (10 + 5) |
| Acrobot-v1 | `experto-Acrobot-v1-fad2206a39f6` | `demostraciones-45531794f3b9` | 15 (10 + 5) |
| Reacher-v5 | `experto-Reacher-v5-a69d425ddb0f` | `demostraciones-1b16407e4fd8` | 30 (25 + 5) |
| HalfCheetah-v5 | `experto-HalfCheetah-v5-331994138466` | `demostraciones-9a81e93f08fa` | 30 (25 + 5) |

## Tiempos medidos

En Linux (WSL2) con un Intel Core i7-11800H (16 procesadores lógicos, sin GPU), con los
datos congelados y `experimento.procesos` en 5:

| Medición | Tiempo |
|---|---|
| Smoke de CartPole | 5 s |
| Experimento completo de CartPole (grupo `entrega-e1`) | 7 min 13 s |
| Experimento completo de MountainCar y Acrobot | 37 min y 50 min |
| Experimento completo de Reacher y HalfCheetah | unas 2 h 45 min cada uno |
| Experto de CartPole, MountainCar, Acrobot, Reacher y HalfCheetah | 14 s, 7 min, 8 min, 6 h 32 min y 57 min |

`experimento.procesos` fija cuántos entrenamientos van a la vez: en otra máquina, como
mucho sus núcleos físicos, con unos 830 MB de RAM por proceso (no cambia los
resultados). No hay medición en una T4 de Colab porque el modelo no usa la GPU: TRPO va
en CPU, BC y el discriminador son perceptrones pequeños y el tiempo se va en simular los
entornos.

## Estructura del repositorio

```text
run.py          punto de entrada: smoke, experimento y reevaluación
configs/        configuración: base, perfiles de entorno, smoke y dashboard
src/data/       entornos, demostraciones, splits por trayectoria y biblioteca
src/models/     política de BC y discriminador
src/training/   TRPO, experto, BC, GAIL, evaluación y trabajadores del dashboard
src/utils/      configuración, semillas, W&B y validación
src/app/        API del dashboard (FastAPI)
scripts/        cada paso del experimento por separado y la precarga de la biblioteca
web/            frontend del dashboard (React con Vite)
tests/          tests de Python
tools/          comprobador de la asignatura
docs/           propuesta, plan de la E2 y presentación
```

## Cómo funciona el dashboard

- **Laboratorio.** Jugar a mano (CartPole y MountainCar) o ver a un experto y guardar
  las partidas como demostraciones; entrenar expertos, BC y GAIL con los
  hiperparámetros del perfil, viendo las curvas y el entorno en directo, con pausa,
  finalizar (guarda lo entrenado) y reanudar los entrenamientos cortados.
- **Comparar.** Modelos de la biblioteca y el agente aleatorio jugan las mismas partidas
  que en la evaluación del experimento, todos a la vez en un mosaico.
- **Biblioteca.** Modelos y demostraciones de cada entorno, con sus partidas, y crear
  subconjuntos de partidas.

Cada tarea pesada (jugar, entrenar, comparar) es un *trabajo* en su propio proceso, con
como mucho `experimento.procesos` a la vez; los demás esperan en cola. Se sigue y
controla por un WebSocket común (`/api/trabajos/{id}`), y cerrar la página no para un
entrenamiento. Las rutas de la API están en `/docs` con el dashboard en marcha; los
mensajes del WebSocket, en `src/app/rutas_trabajos.py`.

Los entrenamientos usan las mismas funciones que el experimento: con los datos
congelados, BC y GAIL dan exactamente los modelos de la entrega; el experto no, porque
el dashboard entrena con un hilo y el congelado se entrenó con varios, que cambian el
redondeo.

## Uso de IA

Las conversaciones del proyecto se registran en [`AI_USAGE.md`](AI_USAGE.md).
