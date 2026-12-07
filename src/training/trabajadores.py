"""Trabajadores del dashboard: las tareas que el gestor de trabajos ejecuta en un proceso.

El gestor (src/app/trabajos.py) llama a cada tarea con ``(argumentos, canal)`` en un
proceso propio. La tarea entrena con las mismas funciones que los scripts de la E1
(entrenar_experto…), manda el progreso y las imágenes por el canal, obedece las
órdenes del navegador y, al terminar, guarda el modelo en la biblioteca y devuelve el
resultado (ResultadoEntrenamiento en src/app/contrato.py).

Hay una tarea por método, tarea_entrenar_experto, tarea_entrenar_gail y
tarea_entrenar_bc, y otra para comparar modelos, tarea_comparar (abajo). Argumentos de
un entrenamiento (los prepara la ruta POST /api/entrenamientos):

- ``ruta_config``: YAML base (configs/default.yaml).
- ``biblioteca``: carpeta de la biblioteca (aplicativo.biblioteca).
- ``calidad_jpeg``: calidad de la vista (vista.calidad_jpeg en configs/dashboard.yaml).
- ``imagen``: tamaño y cámara de la vista de ese entorno (vista.imagen en
  configs/dashboard.yaml; comprobar_imagen), o None para los de Gymnasium.
- ``entorno``: clave del entorno (cartpole…).
- ``nombre``: nombre del modelo en la biblioteca.
- ``ajustes``: lo que cambia el usuario, anidado como en configs/.
- ``semilla``: semilla efectiva (la del esquema si el usuario no puso otra).
- ``vista``: si la vista empieza encendida.
- ``wandb``: ``{"activo": bool, "grupo": str | None}``.
- ``huella_config``: huella_configuracion de la configuración que validó la ruta al
  encolarlo (None, sin comprobar). Si al arrancar configs/ da otra (cambió mientras
  esperaba en la cola), el trabajo falla antes de entrenar.
- Solo BC y GAIL: ``datos`` (ids de conjuntos y subconjuntos de la biblioteca, que se
  preparan con preparar_datos: un conjunto con splits tal cual, si no, un combinado) y
  ``cantidad`` (partidas de train que se usan, las N primeras; None, todas). La semilla
  es la base de las repeticiones (experimento.semilla_repeticiones) y se entrena la
  repetición 0, como en la E1. BC no tiene vista.
- ``checkpoint``: carpeta de sus checkpoints (src/training/checkpoints.py; None, sin
  checkpoints). BC guarda uno al acabar cada época, el experto tras cada evaluación
  (``experto.evaluar_cada``) y GAIL tras cada validación (``gail.evaluar_cada``). Si la
  carpeta ya tiene uno (de una ejecución cortada con los mismos argumentos), se sigue
  desde él (EnCurso): primero se vuelve a mandar el progreso guardado y después se
  entrena el resto. BC sigue exactamente igual que sin corte; el experto y GAIL, con
  entornos nuevos (semilla_reanudacion), así que no salen idénticos. El resumen dice desde qué
  épocas o iteraciones se reanudó (``reanudado_desde``) y, con W&B, se abre un run
  nuevo con la etiqueta ``reanudado`` y el id del anterior en su config. Al terminar
  bien, la carpeta se borra.

Mensajes de progreso: uno por iteración, ``{"paso", "iteracion", ...}`` (en BC, uno por
época, ``{"paso", "epoca", ...}``) con ``paso`` en la unidad de la duración (pasos del
entorno en el experto, iteraciones en GAIL, épocas en BC) y las mismas medidas que van a
W&B, con su sección (``trpo/…``, ``bc/val/…``); si en esa iteración toca evaluar,
también las de la evaluación (``evaluacion/…``, ``validacion/…``) en el mismo mensaje.
En BC, ``bc/train/perdida`` es la media de los batches de la época (a W&B llega la de
cada batch). Solo números: las listas (como los retornos de cada partida evaluada) van
solo en el resumen.

Órdenes: ``{"tipo": "vista", "activa": bool}`` y ``{"tipo": "finalizar"}``, que termina
tras la iteración o época en curso y guarda lo que daría el bucle al acabar (el
experto, el mejor evaluado; GAIL, la última iteración; BC, la mejor época), marcado como
incompleto.

Comparación (tarea_comparar; la prepara la ruta de crear comparaciones): argumentos
``ruta_config``, ``biblioteca``, ``calidad_jpeg``, ``imagen``, ``entorno``, ``modelos`` (ids de
expertos, BC y GAIL válidos de la biblioteca, sin repetir), ``aleatorio`` (si se añade el
agente aleatorio), ``partidas`` (por modelo; None, evaluacion.episodios), ``semilla``
(None, evaluacion.semilla), ``vista`` y ``mosaico`` (``{"ancho", "alto"}`` de cada casilla,
vista.mosaico de configs/dashboard.yaml). La ruta pasa las partidas y la semilla ya
resueltas, las mismas que enseña al navegador: así no cambian aunque configs/ cambie
mientras la comparación espera en la cola. Se juega como la evaluación de la E1
(evaluar_politica): semillas derivadas de esa semilla, una por partida, la misma para
todos, y evaluacion.determinista. Todos los modelos juegan
la partida i antes de la i + 1. Un progreso por partida de cada modelo,
``{"modelo", "partida", "retorno", "pasos"}``, con ``modelo`` el id o ``aleatorio`` y
``partida`` desde 0. Con la vista encendida, los modelos se ven a la vez en un mosaico:
cada ronda se juega a toda velocidad guardando las imágenes de cada modelo, reducidas a
su casilla, y después se enseña en un hilo aparte (PaseMosaico) a los fps del entorno por
la velocidad, mientras se juega la ronda siguiente; sus progresos salen al acabar de
enseñarla. Una ronda empezada sin vista, o en la que se apagó, no se enseña: sin vista,
cada progreso sale al momento. Órdenes: ``vista``, ``{"tipo": "velocidad", "factor"}``
(×0,5, ×1 o ×2; empieza a ×1) y ``finalizar``, que corta la partida en curso: el
resultado se queda con las rondas que jugaron todos los modelos, y las que faltaban por
enseñar mandan sus progresos sin enseñarse. No se guarda nada fuera del trabajo.

Sesión de jugar o de ver al experto (tarea_jugar; la prepara la ruta POST /api/sesiones):
argumentos ``ruta_config``, ``biblioteca``, ``calidad_jpeg``, ``imagen``, ``entorno``, ``modo``
(``manual`` o ``experto``), ``partidas`` (con el experto; None a mano, que se juega hasta
finalizar), ``experto`` (id de un experto de la biblioteca; None a mano), ``semilla``
(demostraciones.semilla o la pedida), ``vista`` (a mano, siempre), ``sesion`` (id de su
carpeta en ``.sesiones``, carpeta_sesion) y ``accion_sin_tecla`` (a mano, la de
``laboratorio.accion_sin_tecla`` de configs/dashboard.yaml, o None para esperar una
tecla; con el experto, None). Las partidas salen de la semilla como la grabación de la
E1 (semillas_grabacion y semilla_partida): con la misma semilla y el experto congelado
se juegan las mismas partidas que sus demostraciones. Con la vista, cada paso (y el
estado inicial) manda su imagen, a los fps del entorno, y después un progreso
``{"partida", "paso", "retorno", "esperando"}`` (ProgresoSesionApi, ``partida`` desde
1); sin ella, el experto juega a toda velocidad y manda un progreso al acabar cada
partida. A mano, cada partida empieza esperando (lo avisa con ``esperando``) hasta la
orden ``{"tipo": "empezar"}`` (cualquier tecla) o una tecla de control; después, la orden
``{"tipo": "accion", "accion": n | None}`` es la tecla que se mantiene pulsada, y sin
tecla se juega ``accion_sin_tecla`` o la partida se para y lo vuelve a avisar. Cada
partida terminada manda el evento ``partida_terminada`` con ``{"indice", "pasos",
"retorno", "semilla"}`` (``indice`` desde 0). ``finalizar``
descarta la partida en curso; con el experto, la sesión acaba también al jugar todas.
Al acabar, las partidas completas se escriben en la carpeta de la sesión
(escribir_sesion: humanas, o con los metadatos del experto y un apartado ``sesion``)
y esperan a que el usuario las guarde; el proceso termina y deja libre su núcleo.
"""

from __future__ import annotations

import dataclasses
import math
import re
import time
from collections.abc import Callable
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import torch
from stable_baselines3.common.callbacks import BaseCallback

from src.data.biblioteca import Biblioteca, agregar_nuevo
from src.data.demostraciones import jugar_partida, retorno_partida, semillas_grabacion
from src.data.en_curso import borrar_en_curso, en_uso
from src.data.entornos import crear_entorno
from src.data.seleccion import preparar_datos
from src.data.sesiones import carpeta_sesion, escribir_sesion, metadatos_humanos
from src.data.splits import SplitsDemostraciones, huella_archivo, validar_splits
from src.data.tipos import Trayectoria
from src.training.barrido import cargar_datos
from src.training.bc import cargar_politica_bc, entrenar_bc_repeticion, guardar_bc_repeticion
from src.training.checkpoints import (comprobar_misma_config, escribir_checkpoint,
                                      preparar_en_curso)
from src.training.evaluacion import config_evaluacion, predecir_accion
from src.training.gail import cargar_gail, entrenar_gail, guardar_gail
from src.training.trpo import (cargar_experto, cargar_politica_experto, entrenar_experto,
                               guardar_experto)
from src.training.vista import (CallbackVista, EntornoCaptura, EntornoVista, PaseMosaico,
                                RondaMosaico)
from src.utils.configuracion import TipoEntorno, huella_configuracion, resolver_configuracion
from src.utils.procedencia import a_json
from src.utils.reglas_config import (VELOCIDAD_INICIAL, comprobar_calidad, comprobar_casilla,
                                     comprobar_imagen)
from src.utils.tracking import (abrir_run, nombre_artefacto, registrar, registrar_resumen,
                                subir_artefacto, terminar_run)
from src.utils.seed import semilla_partida, semillas_independientes
from src.utils.validacion import es_entero, es_entero_positivo, es_real_finito, es_semilla

# Claves que tiene que traer argumentos en un entrenamiento de cada método.
ARGUMENTOS_ENTRENAMIENTO = frozenset({"ruta_config", "biblioteca", "calidad_jpeg", "imagen",
                                      "entorno",
                                      "nombre", "ajustes", "semilla", "vista", "wandb",
                                      "huella_config", "checkpoint"})
ARGUMENTOS_IMITACION = ARGUMENTOS_ENTRENAMIENTO | {"datos", "cantidad"}
ARGUMENTOS_POR_METODO = {"experto": ARGUMENTOS_ENTRENAMIENTO, "gail": ARGUMENTOS_IMITACION,
                         "bc": ARGUMENTOS_IMITACION}
# Repetición que entrena un BC o GAIL suelto: la 0 de la semilla pedida, como en la E1.
REPETICION_DASHBOARD = 0
# Secciones de las medidas que se mandan juntas con las de la iteración en la que ocurren.
SECCIONES_EVALUACION = ("evaluacion/", "validacion/")
# Claves de los argumentos de una comparación y nombre del agente aleatorio en ella.
ARGUMENTOS_COMPARACION = frozenset({"ruta_config", "biblioteca", "calidad_jpeg", "imagen",
                                    "entorno",
                                    "modelos", "aleatorio", "partidas", "semilla", "vista",
                                    "mosaico"})
ALEATORIO = "aleatorio"
# Tipos de la biblioteca que se pueden comparar.
TIPOS_COMPARABLES = ("experto", "bc", "gail")
# Claves de los argumentos de una sesión y segundos entre lecturas de las órdenes mientras
# una partida a mano espera una tecla.
ARGUMENTOS_SESION = frozenset({"ruta_config", "biblioteca", "calidad_jpeg", "imagen", "entorno",
                               "modo",
                               "partidas", "experto", "semilla", "vista", "sesion",
                               "accion_sin_tecla"})
ESPERA_TECLA = 0.01


def _comprobar_imagen(argumentos: dict[str, Any]) -> None:
    """Comprueba el argumento imagen (comprobar_imagen), con su nombre en el error."""
    try:
        comprobar_imagen(argumentos["imagen"])
    except ValueError as error:
        raise ValueError(f"imagen: {error}") from None


def comprobar_argumentos_entrenamiento(argumentos: object,
                                       metodo: str = "experto") -> dict[str, Any]:
    """Comprueba los argumentos de un entrenamiento antes de crear nada.

    Args:
        argumentos: Lo que recibe la tarea.
        metodo: experto, gail o bc (BC y GAIL llevan además datos y cantidad).

    Returns:
        Una copia de los argumentos.

    Raises:
        ValueError: Si falta o sobra alguna clave o algún valor no tiene su tipo.
    """
    esperadas = ARGUMENTOS_POR_METODO[metodo]
    if not isinstance(argumentos, dict) or set(argumentos) != esperadas:
        claves = sorted(argumentos) if isinstance(argumentos, dict) else argumentos
        raise ValueError("Los argumentos deben tener exactamente "
                         f"{sorted(esperadas)}, no {claves}")
    for clave in ("ruta_config", "biblioteca", "entorno", "nombre"):
        if not isinstance(argumentos[clave], str) or not argumentos[clave].strip():
            raise ValueError(f"{clave} debe ser un texto no vacío")
    if not isinstance(argumentos["ajustes"], dict):
        raise ValueError("ajustes debe ser un diccionario anidado como en configs/")
    if not es_semilla(argumentos["semilla"]):
        raise ValueError(f"semilla no válida: {argumentos['semilla']!r}")
    if not isinstance(argumentos["vista"], bool):
        raise ValueError("vista debe ser true o false")
    wandb = argumentos["wandb"]
    if (not isinstance(wandb, dict) or set(wandb) != {"activo", "grupo"}
            or not isinstance(wandb["activo"], bool)
            or (wandb["grupo"] is not None and not isinstance(wandb["grupo"], str))
            or (wandb["activo"] and not wandb["grupo"])):
        raise ValueError("wandb debe ser {\"activo\": bool, \"grupo\": texto o None}, con "
                         "grupo si está activo")
    huella = argumentos["huella_config"]
    if huella is not None and not (isinstance(huella, str) and re.fullmatch(r"[0-9a-f]{64}",
                                                                             huella)):
        raise ValueError("huella_config debe ser un SHA-256 (64 hexadecimales) o None")
    if metodo != "experto":
        datos = argumentos["datos"]
        if (not isinstance(datos, list) or not datos
                or not all(isinstance(d, str) and d for d in datos)):
            raise ValueError("datos debe ser una lista no vacía de ids de la biblioteca")
        if argumentos["cantidad"] is not None and not es_entero_positivo(argumentos["cantidad"]):
            raise ValueError(f"cantidad debe ser un entero positivo o None, no "
                             f"{argumentos['cantidad']!r}")
    if metodo == "bc" and argumentos["vista"]:
        raise ValueError("BC no tiene vista: no juega partidas al entrenar")
    checkpoint = argumentos["checkpoint"]
    if checkpoint is not None and (not isinstance(checkpoint, str) or not checkpoint.strip()):
        raise ValueError("checkpoint debe ser la carpeta de los checkpoints (texto) o None")
    _comprobar_imagen(argumentos)
    return dict(argumentos)


class ProgresoTrabajo:
    """Hace de run para los bucles de entrenamiento: reenvía a W&B y manda el progreso.

    Los bucles llaman a ``log(medidas, step)`` una vez por iteración y, si toca evaluar,
    otra con las de la evaluación en el mismo paso. Aquí se juntan en un solo mensaje:
    el de la iteración espera a ver si llega su evaluación y sale con ella, al empezar
    la iteración siguiente (``vaciar``) o al terminar.
    """

    def __init__(self, canal: Any, run: Any | None = None, unidad: str = "pasos",
                 historial: list[dict[str, Any]] | None = None) -> None:
        """Prepara el progreso.

        Args:
            canal: CanalTrabajo de la tarea.
            run: Run de W&B o None.
            unidad: Qué es ``paso`` en los mensajes: "pasos" (el step de W&B, pasos del
                entorno) o "iteraciones" (el número de iteración).
            historial: Mensajes ya mandados antes de un corte (del checkpoint): se
                vuelven a mandar y se sigue contando desde ellos.

        Raises:
            ValueError: Si la unidad no es una de las dos.
        """
        if unidad not in ("pasos", "iteraciones"):
            raise ValueError(f"unidad debe ser pasos o iteraciones, no {unidad!r}")
        self.canal, self.run, self.unidad = canal, run, unidad
        self.historial: list[dict[str, Any]] = []
        self.iteracion = 0
        self._pendiente: dict[str, Any] | None = None
        for mensaje in historial or []:
            self._mandar(dict(mensaje))

    def log(self, medidas: dict[str, Any], step: int | None = None) -> None:
        """Recibe las medidas de los bucles, como un run de W&B."""
        registrar(self.run, medidas, step)
        numeros = {clave: float(valor) for clave, valor in medidas.items()
                   if _es_numero(valor)}
        if any(clave.startswith(SECCIONES_EVALUACION) for clave in medidas):
            if self._pendiente is None:  # una evaluación sin iteración antes: va sola
                self._pendiente = self._cabecera(step)
            self._pendiente.update(numeros)
            self.vaciar()
            return
        self.vaciar()
        self.iteracion += 1
        self._pendiente = {**self._cabecera(step), **numeros}

    def _cabecera(self, step: int | None) -> dict[str, Any]:
        """paso e iteración del mensaje."""
        paso = self.iteracion if self.unidad == "iteraciones" else step
        return {"paso": int(paso) if paso is not None else self.iteracion,
                "iteracion": self.iteracion}

    def vaciar(self) -> None:
        """Manda el mensaje pendiente, si hay uno."""
        if self._pendiente is not None:
            pendiente, self._pendiente = self._pendiente, None
            self._mandar(pendiente)

    def _mandar(self, mensaje: dict[str, Any]) -> None:
        """Manda un mensaje y lo apunta en el historial."""
        self.iteracion = int(mensaje["iteracion"])
        self.historial.append(mensaje)
        self.canal.progreso(mensaje)


class ProgresoEpocas:
    """Hace de run para entrenar_bc: reenvía a W&B y manda un progreso por época.

    entrenar_bc registra la pérdida de cada batch (``bc/train/perdida``) y, al validar
    cada época, sus medidas (``bc/val/…``). A W&B llega todo, como en la E1; al canal,
    un mensaje por época con la media de las pérdidas de sus batches y la validación.
    """

    def __init__(self, canal: Any, run: Any | None = None,
                 historial: list[dict[str, Any]] | None = None) -> None:
        """Prepara el progreso.

        Args:
            canal: CanalTrabajo de la tarea.
            run: Run de W&B o None.
            historial: Mensajes ya mandados antes de un corte (del checkpoint): se
                vuelven a mandar y se sigue contando desde ellos.
        """
        self.canal, self.run = canal, run
        self.historial: list[dict[str, Any]] = []
        self.epoca = 0
        self._perdidas: list[float] = []
        for mensaje in historial or []:
            self._mandar(dict(mensaje))

    def log(self, medidas: dict[str, Any], step: int | None = None) -> None:
        """Recibe las medidas de entrenar_bc, como un run de W&B."""
        registrar(self.run, medidas, step)
        if "bc/train/perdida" in medidas:
            self._perdidas.append(float(medidas["bc/train/perdida"]))
            return
        self.epoca += 1
        mensaje: dict[str, Any] = {"paso": self.epoca, "epoca": self.epoca}
        if self._perdidas:
            mensaje["bc/train/perdida"] = math.fsum(self._perdidas) / len(self._perdidas)
        mensaje.update({clave: float(valor) for clave, valor in medidas.items()
                        if _es_numero(valor)})
        self._perdidas = []
        self._mandar(mensaje)

    def _mandar(self, mensaje: dict[str, Any]) -> None:
        """Manda un mensaje y lo apunta en el historial."""
        self.epoca = int(mensaje["epoca"])
        self.historial.append(mensaje)
        self.canal.progreso(mensaje)


def _es_numero(valor: object) -> bool:
    """Si es un número finito que se puede mandar como medida (no booleanos ni listas)."""
    try:
        return not isinstance(valor, bool) and math.isfinite(float(valor))
    except (TypeError, ValueError):
        return False


class ControlEntrenamiento(BaseCallback):
    """Órdenes del navegador y vista durante un entrenamiento de sb3.

    Se pasa como ``callback`` al bucle y su método ``parar`` como ``parar``. Lee las
    órdenes en cada paso: ``vista`` enciende o apaga la vista al momento y
    ``finalizar`` hace que ``parar`` devuelva True al acabar la iteración en curso.
    """

    def __init__(self, canal: Any, vista: CallbackVista | None = None,
                 progreso: ProgresoTrabajo | None = None) -> None:
        """Prepara el control.

        Args:
            canal: CanalTrabajo de la tarea.
            vista: Vista del entrenamiento (empieza encendida o apagada); None en BC,
                que solo usa ``parar`` y no juega partidas (las órdenes de vista se
                ignoran).
            progreso: Progreso de la tarea; su mensaje pendiente sale al empezar cada
                iteración.
        """
        super().__init__()
        self.canal, self.vista, self.progreso = canal, vista, progreso
        self.finalizar_pedido = False

    def atender_ordenes(self) -> None:
        """Aplica las órdenes recibidas desde la última vez."""
        for orden in self.canal.ordenes():
            if orden.get("tipo") == "vista" and self.vista is not None:
                self.vista.activa = bool(orden.get("activa"))
            elif orden.get("tipo") == "finalizar":
                self.finalizar_pedido = True

    def parar(self) -> bool:
        """Para ``parar`` del bucle: True si se pidió finalizar."""
        self.atender_ordenes()
        return self.finalizar_pedido

    def _init_callback(self) -> None:
        self.vista.init_callback(self.model)

    def _on_rollout_start(self) -> None:
        # Empieza otra iteración: la anterior ya no tendrá evaluación.
        self.progreso.vaciar()

    def _on_step(self) -> bool:
        self.atender_ordenes()
        return self.vista.on_step()


def fps_entorno(cfg: dict[str, Any]) -> int:
    """Imágenes por segundo del entorno (render_fps), las que usa la vista como máximo.

    Raises:
        ValueError: Si el entorno no declara render_fps.
    """
    entorno = crear_entorno(cfg, None)
    try:
        return _fps(entorno, cfg)
    finally:
        entorno.close()


def _fps(entorno: gym.Env, cfg: dict[str, Any]) -> int:
    """render_fps de un entorno ya creado; ValueError si no lo declara."""
    fps = entorno.metadata.get("render_fps")
    if isinstance(fps, bool) or not isinstance(fps, int) or fps < 1:
        raise ValueError(f"{cfg['entorno']['id']} no declara render_fps")
    return fps


def _config(argumentos: dict[str, Any]) -> dict[str, Any]:
    """Perfil del entorno con los ajustes del usuario; sin W&B si no se pidió.

    Raises:
        ValueError: Si no es la configuración que validó la ruta (huella_config).
    """
    cfg = resolver_configuracion(Path(argumentos["ruta_config"]), argumentos["entorno"],
                                 argumentos["ajustes"])
    if (argumentos["huella_config"] is not None
            and huella_configuracion(cfg) != argumentos["huella_config"]):
        raise ValueError("configs/ cambió desde que se encoló el entrenamiento: no se entrena "
                         "con una configuración sin validar. Reanúdalo (se comprueba con la "
                         "nueva) o descártalo")
    if not argumentos["wandb"]["activo"]:
        cfg["wandb"]["modo"] = "disabled"
    return cfg


def _abrir_run(cfg: dict[str, Any], argumentos: dict[str, Any], metodo: str,
               reanudado: dict[str, Any] | None = None) -> Any | None:
    """Run de W&B del entrenamiento (None sin W&B), en el grupo pedido.

    Un entrenamiento reanudado abre un run nuevo con la etiqueta ``reanudado`` y
    ``reanudado`` en su config (el run anterior y desde dónde sigue).
    """
    etiquetas = [f"entorno:{cfg['entorno']['id']}", f"metodo:{metodo}", "origen:dashboard"]
    if reanudado is not None:
        cfg = {**cfg, "reanudado": reanudado}
        etiquetas.append("reanudado")
    return abrir_run(cfg, grupo=argumentos["wandb"]["grupo"], job_type=metodo,
                     nombre=argumentos["nombre"], etiquetas=etiquetas)


def _subir_modelo(run: Any | None, metodo: str, carpeta: Path, archivos: list[str],
                  cfg: dict[str, Any], resumen: dict[str, Any],
                  extra: dict[str, Any] | None = None) -> None:
    """Con W&B: el resumen y el modelo guardado en la biblioteca como artefacto."""
    if run is None:
        return
    gym = cfg["entorno"]["id"]
    registrar_resumen(run, resumen)
    huella = huella_archivo(carpeta / archivos[0])
    subir_artefacto(run, nombre_artefacto(metodo, huella, gym), metodo,
                    [carpeta / a for a in archivos],
                    {"entorno": gym, "huella_modelo": huella, "origen": "dashboard",
                     **(extra or {})})


def _resultado(ficha: dict[str, Any], incompleto: bool, semilla: int,
               resumen: dict[str, Any]) -> dict[str, Any]:
    """ResultadoEntrenamiento (src/app/contrato.py)."""
    return {"modelo": {"id": ficha["id"], "nombre": ficha["nombre"], "incompleto": incompleto},
            "semilla": int(semilla), "resumen": a_json_profundo(resumen)}


def entornos_gym(ruta_config: Path) -> dict[str, str]:
    """Id de Gymnasium de cada entorno de TipoEntorno (lo que pide Biblioteca)."""
    return {t.value: resolver_configuracion(Path(ruta_config), t.value)["entorno"]["id"]
            for t in TipoEntorno}


def datos_de_entrenamiento(argumentos: dict[str, Any], cfg: dict[str, Any],
                           ) -> tuple[list[Trayectoria], SplitsDemostraciones, dict[str, str],
                                      int, str]:
    """Partidas, splits y procedencia con los que entrena un BC o GAIL suelto.

    Prepara los datos elegidos con preparar_datos (un conjunto con splits tal cual; si
    no, un combinado de la biblioteca) y los carga con cargar_datos, como la E1. Con
    ``cantidad`` se usan las N primeras partidas de train (por defecto, todas): si los
    splits no tienen ese subconjunto (un congelado solo trae los de la config), se
    añade, porque los subconjuntos son siempre las N primeras de train.

    Returns:
        Partidas, splits (con el subconjunto de la cantidad), procedencia de los datos,
        la cantidad y el id del conjunto usado.

    Raises:
        ValueError: Si los datos no valen o se piden más partidas de las que hay en train.
    """
    biblioteca = Biblioteca(Path(argumentos["biblioteca"]),
                            entornos_gym(argumentos["ruta_config"]))
    id_conjunto = preparar_datos(biblioteca, argumentos["datos"], cfg)
    trayectorias, splits, procedencia = cargar_datos(cfg, biblioteca.ruta(id_conjunto))
    cantidad = argumentos["cantidad"] or len(splits.train)
    if cantidad > len(splits.train):
        raise ValueError(f"Se pidieron {cantidad} partidas de train y los datos tienen "
                         f"{len(splits.train)}")
    if cantidad not in splits.subconjuntos:
        splits = dataclasses.replace(
            splits, subconjuntos={**splits.subconjuntos, cantidad: splits.train[:cantidad]})
        validar_splits(splits, [t.id_episodio for t in trayectorias])
    return trayectorias, splits, procedencia, int(cantidad), id_conjunto


# Lo que guarda EnCurso en cada checkpoint, además del formato, la versión y el método.
CLAVES_CHECKPOINT = frozenset({"estado", "config", "progreso", "reanudado_desde", "run",
                               "segundos"})


class EnCurso:
    """Checkpoints de un entrenamiento del dashboard (src/training/checkpoints.py).

    Se usa como ``with EnCurso(...) as en_curso:`` alrededor de todo el entrenamiento.
    Con ``checkpoint`` en los argumentos, reserva su carpeta mientras dura el bloque
    (en_uso: otro entrenamiento con la misma carpeta se rechaza), la prepara y, si ya
    había un checkpoint de una ejecución cortada, lo lee (con sus claves y la
    configuración comprobadas). Da lo que necesita la tarea para seguir desde él
    (``estado_inicial``, ``historial``, ``reanudado`` para W&B) y la función
    ``guardar_estado`` del bucle, que escribe el estado con el progreso mandado, las
    reanudaciones, el run y los segundos. Sin ``checkpoint``, todo es None y no se
    guarda nada.
    """

    def __init__(self, argumentos: dict[str, Any], metodo: str, cfg: dict[str, Any],
                 unidad: str) -> None:
        """Reserva y prepara la carpeta y lee el checkpoint, si hay.

        Args:
            argumentos: Los de la tarea, ya comprobados.
            metodo: experto, gail o bc.
            cfg: Configuración resuelta con la que se entrena.
            unidad: Clave del estado con la iteración o época del checkpoint
                (``iteracion`` o ``epoca``).

        Raises:
            CarpetaOcupada: Si otro entrenamiento está usando la carpeta.
            ValueError: Si la carpeta es de otro entrenamiento, el checkpoint no está
                completo o la configuración cambió.
        """
        self.metodo, self.cfg = metodo, cfg
        self.carpeta = Path(argumentos["checkpoint"]) if argumentos["checkpoint"] else None
        self._reserva = ExitStack()
        self.previo = None
        if self.carpeta is not None:
            self._reserva.enter_context(en_uso(self.carpeta))
            try:
                self.previo = preparar_en_curso(self.carpeta, metodo, argumentos)
                if self.previo is not None:
                    _comprobar_checkpoint(self.previo, unidad, self.carpeta)
                    comprobar_misma_config(self.previo["config"], cfg)
            except BaseException:
                self._reserva.close()
                raise
        self.reanudado_desde: list[int] = (
            [*self.previo["reanudado_desde"], int(self.previo["estado"][unidad])]
            if self.previo else [])
        self.reanudado = (None if self.previo is None else
                          {"run_anterior": self.previo["run"],
                           f"desde_{unidad}": self.reanudado_desde[-1]})
        self.segundos_previos = float(self.previo["segundos"]) if self.previo else 0.0
        self._inicio = time.perf_counter()

    @property
    def estado_inicial(self) -> dict[str, Any] | None:
        """El estado del bucle desde el que se sigue, o None."""
        return self.previo and self.previo["estado"]

    @property
    def historial(self) -> list[dict[str, Any]] | None:
        """El progreso mandado antes del corte, o None."""
        return self.previo and self.previo["progreso"]

    def guardador(self, progreso: Any, run: Any | None,
                  ) -> Callable[[dict[str, Any]], None] | None:
        """La función guardar_estado del bucle (None sin checkpoint).

        Args:
            progreso: ProgresoTrabajo o ProgresoEpocas, con su historial.
            run: Run de W&B o None.
        """
        if self.carpeta is None:
            return None

        def guardar_estado(estado: dict[str, Any]) -> None:
            escribir_checkpoint(self.carpeta, self.metodo, {
                "estado": estado, "config": self.cfg, "progreso": progreso.historial,
                "reanudado_desde": self.reanudado_desde,
                "run": run.id if run is not None else None,
                "segundos": self.segundos_previos + time.perf_counter() - self._inicio})

        return guardar_estado

    def completar(self, resumen: dict[str, Any]) -> dict[str, Any]:
        """El resumen con los segundos de antes del corte y ``reanudado_desde``."""
        return {**resumen, "segundos": self.segundos_previos + resumen["segundos"],
                "reanudado_desde": self.reanudado_desde}

    def terminar(self) -> None:
        """Borra la carpeta al terminar bien."""
        if self.carpeta is not None:
            borrar_en_curso(self.carpeta)

    def __enter__(self) -> EnCurso:
        """La carpeta ya está reservada desde que se creó."""
        return self

    def __exit__(self, *excepcion: object) -> None:
        """Suelta la reserva de la carpeta, haya ido bien o mal."""
        self._reserva.close()


def _comprobar_checkpoint(previo: dict[str, Any], unidad: str, carpeta: Path) -> None:
    """Comprueba que un checkpoint leído tiene lo que guarda EnCurso.

    Raises:
        ValueError: Si le falta o sobra alguna clave o no tienen su tipo.
    """
    claves = set(previo) - {"formato", "version", "metodo"}
    if claves != CLAVES_CHECKPOINT:
        raise ValueError(f"El checkpoint de {carpeta} no está completo: tiene {sorted(claves)}"
                         f" y debe tener {sorted(CLAVES_CHECKPOINT)}")
    estado, segundos = previo["estado"], previo["segundos"]
    if (not isinstance(estado, dict) or not es_entero_positivo(estado.get(unidad))
            or not isinstance(previo["progreso"], list)
            or not all(isinstance(m, dict) for m in previo["progreso"])
            or not isinstance(previo["reanudado_desde"], list)
            or not all(es_entero_positivo(i) for i in previo["reanudado_desde"])
            or not (previo["run"] is None or isinstance(previo["run"], str))
            or not es_real_finito(segundos) or segundos < 0):
        raise ValueError(f"El checkpoint de {carpeta} no tiene el estado, el progreso, las "
                         "reanudaciones, el run o los segundos de uno de EnCurso")


def tarea_entrenar_experto(argumentos: dict[str, Any], canal: Any) -> dict[str, Any]:
    """Entrena un experto desde el dashboard y lo guarda en la biblioteca.

    Usa entrenar_experto con la configuración del perfil y los ajustes del usuario y la
    semilla pedida en experto.semilla. El modelo se guarda como en la E1 (modelo.zip y
    experto.json) con origen «dashboard». Con W&B, registra las medidas, el resumen y el
    modelo como artefacto en el grupo pedido.

    Args:
        argumentos: Ver el docstring del módulo.
        canal: CanalTrabajo.

    Returns:
        ``{"modelo": {"id", "nombre", "incompleto"}, "semilla", "resumen"}``; incompleto
        si se finalizó antes de llegar al presupuesto o al objetivo.

    Raises:
        ValueError: Si los argumentos o la configuración no son válidos.
    """
    argumentos = comprobar_argumentos_entrenamiento(argumentos)
    cfg = _config(argumentos)
    cfg["experto"]["semilla"] = int(argumentos["semilla"])
    vista = CallbackVista(canal.imagen, fps_entorno(cfg), argumentos["calidad_jpeg"],
                          activa=argumentos["vista"])
    with EnCurso(argumentos, "experto", cfg, "iteracion") as en_curso:
        run = _abrir_run(cfg, argumentos, "experto", en_curso.reanudado)
        try:
            progreso = ProgresoTrabajo(canal, run, "pasos", en_curso.historial)
            control = ControlEntrenamiento(canal, vista, progreso)
            modelo, resumen = entrenar_experto(
                cfg, progreso, parar=control.parar, callback=control, dibujable=True,
                imagen=argumentos["imagen"], estado_inicial=en_curso.estado_inicial,
                guardar_estado=en_curso.guardador(progreso, run))
            # La última iteración siempre se evalúa: su mensaje ya salió con la evaluación.
            incompleto = (control.finalizar_pedido and not resumen["objetivo_alcanzado"]
                          and resumen["pasos"] < cfg["experto"]["pasos_totales"])
            resumen = {**en_curso.completar(resumen), "incompleto": incompleto}
            ficha = agregar_nuevo(Path(argumentos["biblioteca"]), argumentos["entorno"], "experto",
                                  argumentos["nombre"].strip(), "dashboard",
                                  lambda carpeta: guardar_experto(carpeta, modelo, cfg, resumen))
            _subir_modelo(run, "experto", _carpeta(argumentos, "experto", ficha),
                          ["modelo.zip", "experto.json"], cfg, resumen)
        except BaseException as error:
            terminar_run(run, error)
            raise
        terminar_run(run)
        en_curso.terminar()
    return _resultado(ficha, incompleto, argumentos["semilla"], resumen)


def _carpeta(argumentos: dict[str, Any], tipo: str, ficha: dict[str, Any]) -> Path:
    """Carpeta en la biblioteca del elemento recién guardado."""
    return Path(argumentos["biblioteca"]) / argumentos["entorno"] / tipo / ficha["id"]


def _config_imitacion(argumentos: dict[str, Any]) -> dict[str, Any]:
    """Config de un BC o GAIL: la semilla pedida es la base de las repeticiones."""
    cfg = _config(argumentos)
    cfg["experimento"]["semilla_repeticiones"] = int(argumentos["semilla"])
    return cfg


def tarea_entrenar_gail(argumentos: dict[str, Any], canal: Any) -> dict[str, Any]:
    """Entrena un GAIL desde el dashboard y lo guarda en la biblioteca.

    Usa entrenar_gail con la repetición 0 de la semilla pedida y los datos elegidos
    (datos_de_entrenamiento), con la vista y las órdenes del navegador. Se guarda como
    en la E1 (guardar_gail) con origen «dashboard».

    Args:
        argumentos: Ver el docstring del módulo.
        canal: CanalTrabajo.

    Returns:
        ResultadoEntrenamiento; incompleto si se finalizó antes de dar todas las
        iteraciones.

    Raises:
        ValueError: Si los argumentos, la configuración o los datos no son válidos.
    """
    argumentos = comprobar_argumentos_entrenamiento(argumentos, "gail")
    cfg = _config_imitacion(argumentos)
    vista = CallbackVista(canal.imagen, fps_entorno(cfg), argumentos["calidad_jpeg"],
                          activa=argumentos["vista"])
    with EnCurso(argumentos, "gail", cfg, "iteracion") as en_curso:
        run = _abrir_run(cfg, argumentos, "gail", en_curso.reanudado)
        try:
            trayectorias, splits, procedencia, cantidad, id_datos = datos_de_entrenamiento(
                argumentos, cfg)
            progreso = ProgresoTrabajo(canal, run, "iteraciones", en_curso.historial)
            control = ControlEntrenamiento(canal, vista, progreso)
            agente, discriminador, resumen = entrenar_gail(
                cfg, trayectorias, splits, cantidad, REPETICION_DASHBOARD, progreso,
                parar=control.parar, callback=control, dibujable=True,
                imagen=argumentos["imagen"], estado_inicial=en_curso.estado_inicial,
                guardar_estado=en_curso.guardador(progreso, run))
            # La última iteración siempre se valida: su mensaje ya salió con la validación.
            incompleto = (control.finalizar_pedido
                          and resumen["iteraciones"] < cfg["gail"]["iteraciones"])
            resumen = {**en_curso.completar(resumen), "incompleto": incompleto,
                       "datos_biblioteca": id_datos}
            ficha = agregar_nuevo(Path(argumentos["biblioteca"]), argumentos["entorno"], "gail",
                                  argumentos["nombre"].strip(), "dashboard",
                                  lambda carpeta: guardar_gail(carpeta, agente, discriminador, cfg,
                                                               resumen, procedencia))
            _subir_modelo(run, "gail", _carpeta(argumentos, "gail", ficha),
                          ["modelo.zip", "discriminador.pt", "gail.json"], cfg,
                          {**resumen, **procedencia}, {"cantidad": cantidad, **procedencia})
        except BaseException as error:
            terminar_run(run, error)
            raise
        terminar_run(run)
        en_curso.terminar()
    return _resultado(ficha, incompleto, argumentos["semilla"], resumen)


def tarea_entrenar_bc(argumentos: dict[str, Any], canal: Any) -> dict[str, Any]:
    """Entrena un BC desde el dashboard y lo guarda en la biblioteca.

    Usa entrenar_bc_repeticion con la repetición 0 de la semilla pedida y los datos
    elegidos (datos_de_entrenamiento), con un progreso por época y la orden de
    finalizar. Se guarda como en la E1 (guardar_bc_repeticion, politica.pt) con origen
    «dashboard».

    Con ``checkpoint``, guarda uno al acabar cada época y, si ya había uno, sigue
    desde él (ver el docstring del módulo).

    Args:
        argumentos: Ver el docstring del módulo.
        canal: CanalTrabajo.

    Returns:
        ResultadoEntrenamiento; incompleto si se finalizó antes de llegar a las épocas
        máximas (la parada por paciencia no lo es).

    Raises:
        ValueError: Si los argumentos, la configuración o los datos no son válidos.
    """
    argumentos = comprobar_argumentos_entrenamiento(argumentos, "bc")
    cfg = _config_imitacion(argumentos)
    with EnCurso(argumentos, "bc", cfg, "epoca") as en_curso:
        run = _abrir_run(cfg, argumentos, "bc", en_curso.reanudado)
        try:
            trayectorias, splits, procedencia, cantidad, id_datos = datos_de_entrenamiento(
                argumentos, cfg)
            control = ControlEntrenamiento(canal)
            progreso = ProgresoEpocas(canal, run, en_curso.historial)
            politica, resumen = entrenar_bc_repeticion(
                cfg, trayectorias, splits, cantidad, REPETICION_DASHBOARD, progreso,
                parar=control.parar, estado_inicial=en_curso.estado_inicial,
                guardar_estado=en_curso.guardador(progreso, run))
            # Al agotar la paciencia, entrenar_bc para antes de consultar parar: si se pidió
            # finalizar, paró por la orden, salvo que fuera ya la última época.
            incompleto = (control.finalizar_pedido
                          and resumen["epocas"] < cfg["bc"]["epocas_maximas"])
            resumen = {**en_curso.completar(resumen), "incompleto": incompleto,
                       "datos_biblioteca": id_datos}
            ficha = agregar_nuevo(Path(argumentos["biblioteca"]), argumentos["entorno"], "bc",
                                  argumentos["nombre"].strip(), "dashboard",
                                  lambda carpeta: guardar_bc_repeticion(
                                      carpeta / "politica.pt", politica, cfg, resumen,
                                      procedencia))
            _subir_modelo(run, "bc", _carpeta(argumentos, "bc", ficha), ["politica.pt"], cfg,
                          {**resumen, **procedencia}, {"cantidad": cantidad, **procedencia})
        except BaseException as error:
            terminar_run(run, error)
            raise
        terminar_run(run)
        en_curso.terminar()
    return _resultado(ficha, incompleto, argumentos["semilla"], resumen)


def comprobar_argumentos_comparacion(argumentos: object) -> dict[str, Any]:
    """Comprueba los argumentos de una comparación antes de cargar nada.

    Returns:
        Una copia de los argumentos.

    Raises:
        ValueError: Si falta o sobra alguna clave, algún valor no tiene su tipo, hay
            modelos repetidos o no queda ningún agente que comparar.
    """
    if not isinstance(argumentos, dict) or set(argumentos) != ARGUMENTOS_COMPARACION:
        claves = sorted(argumentos) if isinstance(argumentos, dict) else argumentos
        raise ValueError("Los argumentos deben tener exactamente "
                         f"{sorted(ARGUMENTOS_COMPARACION)}, no {claves}")
    for clave in ("ruta_config", "biblioteca", "entorno"):
        if not isinstance(argumentos[clave], str) or not argumentos[clave].strip():
            raise ValueError(f"{clave} debe ser un texto no vacío")
    modelos = argumentos["modelos"]
    if not isinstance(modelos, list) or not all(isinstance(m, str) and m for m in modelos):
        raise ValueError("modelos debe ser una lista de ids de la biblioteca")
    if len(set(modelos)) != len(modelos):
        raise ValueError("modelos no puede tener ids repetidos")
    for clave in ("aleatorio", "vista"):
        if not isinstance(argumentos[clave], bool):
            raise ValueError(f"{clave} debe ser true o false")
    if not modelos and not argumentos["aleatorio"]:
        raise ValueError("No hay nada que comparar: elige algún modelo o el aleatorio")
    if argumentos["partidas"] is not None and not es_entero_positivo(argumentos["partidas"]):
        raise ValueError(f"partidas debe ser un entero positivo o None, no "
                         f"{argumentos['partidas']!r}")
    if argumentos["semilla"] is not None and not es_semilla(argumentos["semilla"]):
        raise ValueError(f"semilla debe ser una semilla válida o None, no "
                         f"{argumentos['semilla']!r}")
    _comprobar_imagen(argumentos)
    try:
        comprobar_casilla(argumentos["mosaico"])
    except ValueError as error:
        raise ValueError(f"mosaico: {error}") from None
    return dict(argumentos)


def cargar_agente(biblioteca: Biblioteca, id_modelo: str,
                  entorno: str) -> tuple[Any, dict[str, Any] | None]:
    """Carga un modelo de la biblioteca para jugar con predecir_accion.

    Como la evaluación de la E1: el experto y GAIL con sus estadísticas de
    normalización (None si no normalizan) y BC sin ellas.

    Returns:
        El agente (TRPO o PoliticaBC) y sus estadísticas.

    Raises:
        ValueError: Si el id no existe, no es válido, es de otro entorno o no es un
            experto, BC o GAIL.
    """
    elemento = _modelo(biblioteca, id_modelo, entorno, TIPOS_COMPARABLES, "un modelo")
    carpeta = biblioteca.ruta(id_modelo)
    if elemento["tipo"] == "bc":
        politica, _ = cargar_politica_bc(carpeta / "politica.pt")
        politica.eval()
        return politica, None
    if elemento["tipo"] == "experto":
        modelo, metadatos = cargar_experto(carpeta)
    else:
        modelo, _, metadatos = cargar_gail(carpeta)
    return modelo, metadatos["resumen"]["normalizacion"]


def _modelo(biblioteca: Biblioteca, id_modelo: str, entorno: str, tipos: tuple[str, ...],
            que: str) -> dict[str, Any]:
    """Elemento válido de la biblioteca, de uno de esos tipos y de ese entorno.

    Raises:
        ValueError: Si no existe, no es de esos tipos o de ese entorno, o no es válido.
    """
    try:
        elemento = biblioteca.obtener(id_modelo)
    except KeyError:
        raise ValueError(f"El modelo {id_modelo} no está en la biblioteca") from None
    if elemento["tipo"] not in tipos:
        raise ValueError(f"{id_modelo} es {elemento['tipo']}, no {que}")
    if elemento["entorno"] != entorno:
        raise ValueError(f"{id_modelo} es de {elemento['entorno']}, no de {entorno}")
    if not elemento["valido"]:
        raise ValueError(f"{id_modelo} no es válido: {elemento['motivo']}")
    return elemento


class _Finalizada(Exception):
    """Se pidió finalizar la comparación en mitad de una partida."""


# Cada cuánto se miran las órdenes mientras se espera a que el pase acabe una ronda.
ESPERA_PASE = 0.02
NOMBRE_ALEATORIO = "Aleatorio"


def tarea_comparar(argumentos: dict[str, Any], canal: Any) -> dict[str, Any]:
    """Compara modelos de la biblioteca (y el aleatorio) jugando las mismas partidas.

    Cada modelo juega como en evaluar_politica de la E1, así que sus retornos son los
    mismos que daría evaluar_final con esas partidas, con la vista o sin ella. Ver el
    docstring del módulo.

    Args:
        argumentos: Ver el docstring del módulo.
        canal: CanalTrabajo.

    Returns:
        ``{"partidas", "semilla", "incompleta", "modelos": [{"id", "retornos"}]}``, con
        ``partidas`` las rondas completas y los modelos en el orden pedido (el aleatorio,
        el último); incompleta si se finalizó antes de jugarlas todas.

    Raises:
        ValueError: Si los argumentos, la configuración o algún modelo no son válidos.
    """
    argumentos = comprobar_argumentos_comparacion(argumentos)
    cfg = resolver_configuracion(Path(argumentos["ruta_config"]), argumentos["entorno"])
    evaluacion = config_evaluacion(cfg)
    partidas = argumentos["partidas"] or evaluacion["episodios"]
    semilla_base = (int(argumentos["semilla"]) if argumentos["semilla"] is not None
                    else evaluacion["semilla"])
    biblioteca = Biblioteca(Path(argumentos["biblioteca"]),
                            entornos_gym(argumentos["ruta_config"]))
    agentes = [(id_modelo, *cargar_agente(biblioteca, id_modelo, argumentos["entorno"]))
               for id_modelo in argumentos["modelos"]]
    nombres = [biblioteca.obtener(id_modelo)["nombre"] for id_modelo in argumentos["modelos"]]
    if argumentos["aleatorio"]:
        agentes.append((ALEATORIO, ALEATORIO, None))
        nombres.append(NOMBRE_ALEATORIO)
    casilla = argumentos["mosaico"]
    entorno = crear_entorno(cfg, None, render_mode="rgb_array", imagen=argumentos["imagen"])
    try:
        fps = _fps(entorno, cfg)
        entorno = EntornoCaptura(entorno, casilla["ancho"], casilla["alto"],
                                 argumentos["calidad_jpeg"])
    except BaseException:
        entorno.close()
        raise
    pase = PaseMosaico(canal.imagen, fps, casilla["ancho"], casilla["alto"],
                       argumentos["calidad_jpeg"], activa=argumentos["vista"],
                       velocidad=VELOCIDAD_INICIAL)
    retornos: dict[str, list[float]] = {id_modelo: [] for id_modelo, _, _ in agentes}
    # Si la vista se apagó durante la ronda en juego (aunque se vuelva a encender), sus
    # casillas no están enteras y no se enseña.
    apagada = {"en_la_ronda": False}

    def atender_ordenes() -> None:
        pase.comprobar()
        for orden in canal.ordenes():
            if orden.get("tipo") == "vista":
                pase.activa = bool(orden.get("activa"))
                if not pase.activa:
                    entorno.capturando = False
                    apagada["en_la_ronda"] = True
            elif orden.get("tipo") == "velocidad":
                pase.velocidad = float(orden.get("factor"))
            elif orden.get("tipo") == "finalizar":
                raise _Finalizada

    def esperar(listo: Callable[[], bool]) -> None:
        """Atiende las órdenes hasta que el pase cumpla la condición."""
        while not listo():
            atender_ordenes()
            time.sleep(ESPERA_PASE)
        atender_ordenes()

    def anotar(ronda: list[dict[str, Any]], mandar: bool) -> None:
        """Una ronda completa: manda sus progresos si no se mandaron ya y la apunta."""
        for progreso in ronda:
            if mandar:
                canal.progreso(progreso)
            retornos[progreso["modelo"]].append(progreso["retorno"])

    try:
        with torch.no_grad():
            for indice, semilla in enumerate(semillas_independientes(semilla_base, partidas)):
                # Con la vista encendida al empezarla, la ronda se juega mientras se enseña
                # la anterior (como mucho una esperando) y sus progresos salen al acabar de
                # enseñarla. Sin vista, se juega cuando el pase ha mandado los progresos de
                # las anteriores y cada progreso sale al momento, como sin mosaico. Se decide
                # tras esperar hueco, por si la vista se apagó mientras tanto.
                esperar(lambda: pase.en_espera == 0)
                capturar = pase.activa
                if not capturar:
                    esperar(lambda: pase.ocioso)
                apagada["en_la_ronda"] = False
                ronda, casillas = [], []
                for id_modelo, agente, estadisticas in agentes:

                    def politica(observacion: np.ndarray, agente: Any = agente,
                                 estadisticas: dict[str, Any] | None = estadisticas,
                                 ) -> int | np.ndarray:
                        atender_ordenes()
                        return predecir_accion(agente, observacion, entorno.action_space,
                                               evaluacion["determinista"], None, estadisticas)

                    # Apagada a mitad de ronda, no se captura a nadie más: no se enseñará.
                    if capturar and not apagada["en_la_ronda"]:
                        entorno.empezar()
                    partida = jugar_partida(entorno, politica, semilla, indice)
                    casillas.append(entorno.tomar())
                    progreso = {"modelo": id_modelo, "partida": indice,
                                "retorno": retorno_partida(partida),
                                "pasos": partida.numero_pasos}
                    ronda.append(progreso)
                    if not capturar:
                        canal.progreso(progreso)
                if capturar:
                    # Si se apagó la vista a mitad, la ronda se salta (casillas None), pero
                    # sus progresos salen igual, en orden.
                    pase.encolar(RondaMosaico(None if apagada["en_la_ronda"] else casillas,
                                              nombres,
                                              lambda ronda=ronda: anotar(ronda, mandar=True)))
                else:
                    anotar(ronda, mandar=False)
            esperar(lambda: pase.ocioso)
    except _Finalizada:
        pase.cortar()
    except BaseException:
        pase.cerrar(descartar=True)
        entorno.close()
        raise
    try:
        pase.cerrar()
    finally:
        entorno.close()
    # Incompleta si se finalizó antes de jugar todas las rondas (finalizar mientras se
    # enseña la última no la deja incompleta).
    completas = len(next(iter(retornos.values())))
    return {"partidas": completas, "semilla": semilla_base, "incompleta": completas < partidas,
            "modelos": [{"id": id_modelo, "retornos": valores}
                        for id_modelo, valores in retornos.items()]}


def comprobar_argumentos_sesion(argumentos: object) -> dict[str, Any]:
    """Comprueba los argumentos de una sesión de jugar o de ver al experto.

    Returns:
        Una copia de los argumentos.

    Raises:
        ValueError: Si falta o sobra alguna clave, algún valor no tiene su tipo o no
            encaja con el modo (a mano: sin partidas ni experto y con vista; con el
            experto: partidas, experto y sin acción sin tecla).
    """
    if not isinstance(argumentos, dict) or set(argumentos) != ARGUMENTOS_SESION:
        claves = sorted(argumentos) if isinstance(argumentos, dict) else argumentos
        raise ValueError("Los argumentos deben tener exactamente "
                         f"{sorted(ARGUMENTOS_SESION)}, no {claves}")
    for clave in ("ruta_config", "biblioteca", "entorno"):
        if not isinstance(argumentos[clave], str) or not argumentos[clave].strip():
            raise ValueError(f"{clave} debe ser un texto no vacío")
    carpeta_sesion(Path(argumentos["biblioteca"]), argumentos["sesion"])
    comprobar_calidad(argumentos["calidad_jpeg"])
    if not es_semilla(argumentos["semilla"]):
        raise ValueError(f"semilla debe ser una semilla válida, no {argumentos['semilla']!r}")
    if not isinstance(argumentos["vista"], bool):
        raise ValueError("vista debe ser true o false")
    sin_tecla = argumentos["accion_sin_tecla"]
    if argumentos["modo"] == "manual":
        if argumentos["partidas"] is not None or argumentos["experto"] is not None:
            raise ValueError("A mano no hay partidas ni experto: se juega hasta finalizar")
        if not argumentos["vista"]:
            raise ValueError("Para jugar a mano hay que ver el entorno")
        if sin_tecla is not None and not (es_entero(sin_tecla) and sin_tecla >= 0):
            raise ValueError(f"accion_sin_tecla debe ser una acción o None, no {sin_tecla!r}")
    elif argumentos["modo"] == "experto":
        if not es_entero_positivo(argumentos["partidas"]):
            raise ValueError(f"partidas debe ser un entero positivo, no "
                             f"{argumentos['partidas']!r}")
        if not isinstance(argumentos["experto"], str) or not argumentos["experto"]:
            raise ValueError("experto debe ser el id de un experto de la biblioteca")
        if sin_tecla is not None:
            raise ValueError("accion_sin_tecla solo vale para jugar a mano")
    else:
        raise ValueError(f"modo debe ser manual o experto, no {argumentos['modo']!r}")
    _comprobar_imagen(argumentos)
    return dict(argumentos)


class _Marcador(gym.Wrapper):
    """Lleva la cuenta de la partida en curso y manda un progreso por paso (y otro al
    empezar) si ``cada_paso``. Va por fuera de la vista: el progreso sale después de la
    imagen del mismo paso."""

    def __init__(self, entorno: gym.Env, canal: Any, cada_paso: bool) -> None:
        super().__init__(entorno)
        self.canal, self.cada_paso = canal, cada_paso
        self.partida, self.paso, self.retorno = 0, 0, 0.0

    def mandar(self, esperando: bool = False) -> None:
        """Manda el progreso de la partida en curso (ProgresoSesionApi)."""
        self.canal.progreso({"partida": self.partida, "paso": self.paso,
                             "retorno": self.retorno, "esperando": esperando})

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        resultado = self.env.reset(**kwargs)
        self.partida += 1
        self.paso, self.retorno = 0, 0.0
        if self.cada_paso:
            self.mandar()
        return resultado

    def step(self, accion: Any) -> tuple[Any, Any, bool, bool, dict[str, Any]]:
        resultado = self.env.step(accion)
        self.paso += 1
        self.retorno += float(resultado[1])
        if self.cada_paso:
            self.mandar()
        return resultado


class _Teclado:
    """Política de una partida a mano: la acción de la tecla que el jugador mantiene.

    Cada partida empieza esperando (y lo avisa una vez con ``esperando``) hasta que llega
    ``empezar`` (cualquier tecla) o una ``accion`` con una tecla de control, que además es
    su primera acción; una tecla que sigue pulsada desde la partida anterior no la
    empieza. Después, la orden ``accion`` es la tecla pulsada (None al soltarla); una
    acción que no es del entorno se ignora. Sin tecla, juega ``sin_tecla`` o, si es None,
    se para hasta que pulse una (y lo avisa otra vez). ``finalizar`` corta la partida.
    """

    def __init__(self, canal: Any, marcador: _Marcador, espacio: gym.Space,
                 sin_tecla: int | None) -> None:
        self.canal, self.marcador, self.espacio = canal, marcador, espacio
        self.sin_tecla, self.tecla = sin_tecla, None
        self.empezada = 0  # número de la última partida que empezó (desde 1)

    def atender_ordenes(self) -> bool:
        """Aplica las órdenes recibidas; _Finalizada si se pidió finalizar.

        Returns:
            Si llegó algo que empieza una partida: ``empezar`` o una tecla de control.
        """
        empezar = False
        for orden in self.canal.ordenes():
            if orden.get("tipo") == "finalizar":
                raise _Finalizada
            if orden.get("tipo") == "empezar":
                empezar = True
            elif orden.get("tipo") == "accion":
                accion = orden.get("accion")
                if accion is None:
                    self.tecla = None
                elif es_entero(accion) and self.espacio.contains(int(accion)):
                    self.tecla, empezar = int(accion), True
        return empezar

    def _esperar(self, avisado: bool) -> bool:
        """Una vuelta de espera: avisa con ``esperando`` si aún no se avisó y duerme."""
        if not avisado:
            self.marcador.mandar(esperando=True)
        time.sleep(ESPERA_TECLA)
        return True

    def __call__(self, observacion: np.ndarray) -> int:
        avisado = False
        if self.empezada != self.marcador.partida:
            while not self.atender_ordenes():
                avisado = self._esperar(avisado)
            self.empezada = self.marcador.partida
        while True:
            self.atender_ordenes()
            accion = self.tecla if self.tecla is not None else self.sin_tecla
            if accion is not None:
                return accion
            avisado = self._esperar(avisado)


def tarea_jugar(argumentos: dict[str, Any], canal: Any) -> dict[str, Any]:
    """Sesión de «Jugar tú» o de «Ver agente»: juega partidas y las deja esperando.

    Ver el docstring del módulo.

    Args:
        argumentos: Ver el docstring del módulo.
        canal: CanalTrabajo.

    Returns:
        ResultadoSesion: ``{"partidas": [{"indice", "pasos", "retorno", "semilla"}]}``,
        solo las partidas completas.

    Raises:
        ValueError: Si los argumentos, la configuración o el experto no son válidos.
    """
    argumentos = comprobar_argumentos_sesion(argumentos)
    cfg = resolver_configuracion(Path(argumentos["ruta_config"]), argumentos["entorno"])
    raiz = Path(argumentos["biblioteca"])
    a_mano = argumentos["modo"] == "manual"
    fecha = datetime.now(timezone.utc).isoformat(timespec="seconds")
    serie = semillas_grabacion(int(argumentos["semilla"]))[0]
    if not a_mano:
        biblioteca = Biblioteca(raiz, entornos_gym(argumentos["ruta_config"]))
        _modelo(biblioteca, argumentos["experto"], argumentos["entorno"], ("experto",),
                "un experto")
        politica_experto, metadatos = cargar_politica_experto(
            biblioteca.ruta(argumentos["experto"]), cfg)
    entorno = crear_entorno(cfg, None, render_mode="rgb_array", imagen=argumentos["imagen"])
    try:
        vista = EntornoVista(entorno, canal.imagen, _fps(entorno, cfg),
                             argumentos["calidad_jpeg"], activa=argumentos["vista"])
        marcador = _Marcador(vista, canal, cada_paso=argumentos["vista"])
        if a_mano:
            sin_tecla = argumentos["accion_sin_tecla"]
            if sin_tecla is not None and not entorno.action_space.contains(sin_tecla):
                raise ValueError(f"accion_sin_tecla {sin_tecla} no es una acción de "
                                 f"{cfg['entorno']['id']}")
            politica = _Teclado(canal, marcador, entorno.action_space, sin_tecla)
        else:
            def politica(observacion: np.ndarray) -> Any:
                for orden in canal.ordenes():  # las acciones de teclado no cuentan aquí
                    if orden.get("tipo") == "finalizar":
                        raise _Finalizada
                return politica_experto(observacion)
    except BaseException:
        entorno.close()
        raise

    partidas: list[Trayectoria] = []
    semillas: dict[int, int] = {}
    resumen: list[dict[str, Any]] = []
    try:
        with torch.no_grad():
            while a_mano or len(partidas) < argumentos["partidas"]:
                indice = len(partidas)
                semilla = semilla_partida(serie, indice)
                partida = jugar_partida(marcador, politica, semilla, indice)
                partidas.append(partida)
                semillas[indice] = semilla
                resumen.append({"indice": indice, "pasos": partida.numero_pasos,
                                "retorno": retorno_partida(partida), "semilla": semilla})
                if not argumentos["vista"]:
                    marcador.mandar()
                canal.evento("partida_terminada", {"partida": dict(resumen[-1])})
    except _Finalizada:
        pass
    finally:
        entorno.close()
    if partidas:
        if a_mano:
            metadatos = metadatos_humanos(cfg["entorno"]["id"], fecha, semillas)
        else:
            metadatos = {**metadatos, "sesion": {
                "fecha": fecha, "experto": argumentos["experto"],
                "partidas": [{"id_episodio": i, "semilla": s} for i, s in semillas.items()]}}
        escribir_sesion(raiz, argumentos["sesion"], partidas, metadatos,
                        entorno.observation_space, entorno.action_space)
    return {"partidas": resumen}


def a_json_profundo(valor: Any) -> Any:
    """Copia un valor con escalares de NumPy convertidos a tipos de Python (a_json)."""
    if isinstance(valor, dict):
        return {str(clave): a_json_profundo(v) for clave, v in valor.items()}
    if isinstance(valor, (list, tuple)):
        return [a_json_profundo(v) for v in valor]
    if valor is None or isinstance(valor, (bool, int, float, str)):
        return valor
    return a_json(valor)
