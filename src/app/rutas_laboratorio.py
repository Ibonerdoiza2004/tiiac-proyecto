"""Rutas del Laboratorio: configuración del juego, esquema de hiperparámetros y crear
sesiones y entrenamientos.

Las que solo leen la configuración y la de crear entrenamientos funcionan ya. Las de
las sesiones validan la petición entera (con los mismos errores que tendrán) y
responden 501 hasta que llegue su trabajador (rama laboratorio-jugar-api). Seguir y
controlar lo creado es común a todos los trabajos (rutas_trabajos.py).

Un entrenamiento lo hace su trabajador (src/training/trabajadores.py) en su propio
proceso. Al encolarlo, la ruta le crea su carpeta en ``<biblioteca>/.en_curso/``
(src/data/en_curso.py) con los argumentos, donde el trabajador guarda sus checkpoints:
así, si se corta (también antes del primer checkpoint o mientras espera en la cola),
se puede retomar con los mismos argumentos.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from src.app.ajustes import comprobar_ajustes, esquema_ajustes, semilla_por_defecto
from src.app.contrato import (ArgumentosEntrenamientoApi, ConfiguracionJuegoApi,
                              EntrenamientoCrear, EsquemaAjustesApi, MetodoEntrenamiento,
                              ResultadoGuardadoApi, SesionCrear, SesionGuardar, TrabajoApi)
from src.app.estado_wandb import EstadoWandb
from src.app.trabajos import GestorTrabajos, OperacionNoValida
from src.data.biblioteca import CARPETA_EN_CURSO, Biblioteca, nombre_por_defecto, nuevo_id
from src.data.en_curso import borrar_en_curso, escribir_argumentos
from src.utils.configuracion import TipoEntorno, resolver_configuracion

PENDIENTE_JUGAR = ("Todavía no implementado: las sesiones llegan con la rama "
                   "laboratorio-jugar-api.")
# Las tareas del gestor, como texto: la API no importa src/training.
TAREAS_ENTRENAMIENTO = {"experto": "src.training.trabajadores:tarea_entrenar_experto",
                        "bc": "src.training.trabajadores:tarea_entrenar_bc",
                        "gail": "src.training.trabajadores:tarea_entrenar_gail"}


@lru_cache(maxsize=None)
def fps_entorno(gym_id: str) -> int:
    """Imágenes por segundo del entorno a velocidad ×1 (``render_fps`` de Gymnasium).

    En los de MuJoCo solo se conoce al crear el entorno (depende de su paso de
    tiempo), así que se crea una vez sin dibujar y se guarda el resultado.

    Args:
        gym_id: Id de Gymnasium, como CartPole-v1.

    Returns:
        Las imágenes por segundo.

    Raises:
        ValueError: Si el entorno no declara render_fps.
    """
    import gymnasium  # noqa: PLC0415 - solo al pedirlo por primera vez

    entorno = gymnasium.make(gym_id)
    try:
        fps = entorno.metadata.get("render_fps")
    finally:
        entorno.close()
    if not isinstance(fps, int) or fps < 1:
        raise ValueError(f"{gym_id} no declara render_fps")
    return fps


def nombre_modelo(peticion: EntrenamientoCrear, gym: str) -> str:
    """Nombre con el que se guardará el modelo: el del usuario, sin espacios a los lados,
    o uno generado (nombre_por_defecto) si no puso ninguno.

    Args:
        peticion: Petición de entrenamiento ya validada.
        gym: Id de Gymnasium del entorno.
    """
    return peticion.nombre.strip() if peticion.nombre else nombre_por_defecto(peticion.metodo,
                                                                               gym)


def config_wandb(peticion: EntrenamientoCrear, dashboard: dict[str, Any]) -> dict[str, Any]:
    """Cómo registra en W&B un entrenamiento: si lo hace y en qué grupo.

    Args:
        peticion: Petición de entrenamiento ya validada.
        dashboard: Contenido de configs/dashboard.yaml.

    Returns:
        ``{"activo": bool, "grupo": str | None}``: el grupo pedido o el de
        dashboard.yaml para el entorno (``dashboard-<entorno>``); None sin W&B.
    """
    if not peticion.wandb:
        return {"activo": False, "grupo": None}
    grupo = peticion.grupo or dashboard["wandb"]["grupo"].format(entorno=peticion.entorno.value)
    return {"activo": True, "grupo": grupo}


def cantidad_efectiva(peticion: EntrenamientoCrear, biblioteca: Biblioteca,
                      cfg: dict[str, Any]) -> int:
    """Partidas de train que usará un BC o GAIL: las pedidas o, sin ellas, todas.

    Cuenta las de los datos elegidos sin prepararlos (partidas_train), así que una
    cantidad mayor se rechaza antes de encolar.

    Args:
        peticion: Petición de BC o GAIL, con los datos ya comprobados.
        biblioteca: Índice de la biblioteca.
        cfg: Configuración resuelta del entorno con los ajustes.

    Raises:
        HTTPException: 422 si los datos no dan para entrenar o la cantidad pasa de las
            partidas de train.
    """
    # Al pedirlo: carga NumPy y Gymnasium, que la API no necesita para arrancar.
    from src.data.seleccion import partidas_train  # noqa: PLC0415

    try:
        train = partidas_train(biblioteca, peticion.datos, cfg)
    except ValueError as error:
        raise HTTPException(status_code=422, detail=f"datos: {error}") from error
    if peticion.cantidad is not None and peticion.cantidad > train:
        raise HTTPException(status_code=422, detail=(
            f"cantidad: los datos elegidos tienen {train} partidas de train, no se pueden "
            f"usar {peticion.cantidad}"))
    return peticion.cantidad or train


def comprobar_referencia(biblioteca: Biblioteca, id_elemento: str,
                         tipo: str | tuple[str, ...], entorno: TipoEntorno) -> None:
    """Comprueba que un id de la petición sea un elemento válido, de su tipo y entorno.

    Args:
        biblioteca: Índice de la biblioteca.
        id_elemento: Id que manda el navegador.
        tipo: Tipo que tiene que tener (experto o demostraciones), o los tipos que valen
            (experto, bc o gail en una comparación).
        entorno: Entorno de la petición.

    Raises:
        ValueError: Con el motivo si no existe, es de otro tipo o entorno o no es válido.
    """
    tipos = (tipo,) if isinstance(tipo, str) else tuple(tipo)
    try:
        elemento = biblioteca.obtener(id_elemento)
    except KeyError:
        raise ValueError(f"No hay ningún elemento {id_elemento!r} en la biblioteca") from None
    if elemento["tipo"] not in tipos:
        validos = " o ".join([", ".join(tipos[:-1]), tipos[-1]] if len(tipos) > 1 else tipos)
        raise ValueError(f"{id_elemento} es de tipo {elemento['tipo']}, no {validos}")
    if elemento["entorno"] != entorno.value:
        raise ValueError(f"{id_elemento} es de {elemento['entorno']}, no de {entorno.value}")
    if not elemento["valido"]:
        raise ValueError(f"{id_elemento} no es válido: {elemento['motivo']}")


def crear_router_laboratorio(ruta_config: Path, dashboard: dict[str, Any],
                             gestor: GestorTrabajos, estado_wandb: EstadoWandb,
                             biblioteca: Biblioteca) -> APIRouter:
    """Rutas del Laboratorio.

    Args:
        ruta_config: Ruta al YAML base.
        dashboard: Contenido de configs/dashboard.yaml (cargar_dashboard).
        gestor: Gestor de trabajos (para comprobar las sesiones al guardar).
        estado_wandb: Si se puede registrar en W&B (para los entrenamientos con W&B).
        biblioteca: Índice de la biblioteca (para comprobar el experto y los datos).

    Returns:
        Un router con las rutas de /laboratorio, /sesiones y /entrenamientos.
    """
    router = APIRouter()
    laboratorio = dashboard["laboratorio"]

    def no_valida(motivo: str) -> HTTPException:
        """Error 422 con el formato de FastAPI."""
        return HTTPException(status_code=422, detail=motivo)

    @router.get("/laboratorio/{entorno}", response_model=ConfiguracionJuegoApi,
                tags=["laboratorio"])
    def configuracion_juego(entorno: TipoEntorno) -> dict[str, Any]:
        """Velocidad del entorno, si se juega a mano y las partidas por defecto."""
        cfg = resolver_configuracion(ruta_config, entorno)
        demostraciones = cfg["demostraciones"]
        return {"entorno": entorno, "fps": fps_entorno(cfg["entorno"]["id"]),
                "jugar_a_mano": entorno.value in laboratorio["jugar_a_mano"],
                "partidas_experto": demostraciones["partidas_train"]
                + demostraciones["partidas_validacion"],
                "partidas_maximas": laboratorio["partidas_maximas"],
                "semilla": demostraciones["semilla"]}

    # Sin las claves que no tienen valor (min, max, paso, opciones): el formulario no
    # tiene que distinguir entre «sin mínimo» y un mínimo null.
    @router.get("/laboratorio/{entorno}/ajustes/{metodo}", response_model=EsquemaAjustesApi,
                response_model_exclude_none=True, tags=["laboratorio"])
    def ajustes(entorno: TipoEntorno, metodo: MetodoEntrenamiento) -> dict[str, Any]:
        """Hiperparámetros del método con los valores del perfil, para el formulario.

        Los límites y las opciones solo aparecen si el campo los tiene.
        """
        return esquema_ajustes(ruta_config, entorno, metodo, dashboard)

    @router.post("/sesiones", response_model=TrabajoApi, status_code=201, tags=["sesiones"])
    def crear_sesion(peticion: SesionCrear) -> dict[str, Any]:
        """Jugar a mano o ver al experto. Se sigue por el WebSocket /api/trabajos/{id}."""
        if peticion.modo == "manual" and peticion.entorno.value not in laboratorio["jugar_a_mano"]:
            raise no_valida(f"{peticion.entorno.value} no se puede jugar a mano: solo "
                            f"{', '.join(laboratorio['jugar_a_mano'])}")
        if peticion.partidas is not None and peticion.partidas > laboratorio["partidas_maximas"]:
            raise no_valida(f"Como mucho {laboratorio['partidas_maximas']} partidas")
        if peticion.experto is not None:
            try:
                comprobar_referencia(biblioteca, peticion.experto, "experto", peticion.entorno)
            except ValueError as error:
                raise no_valida(f"experto: {error}") from error
        raise HTTPException(status_code=501, detail=PENDIENTE_JUGAR)

    @router.post("/sesiones/{id_trabajo}/guardar", response_model=ResultadoGuardadoApi,
                 tags=["sesiones"])
    def guardar_sesion(id_trabajo: str, peticion: SesionGuardar) -> dict[str, Any]:
        """Guarda en la biblioteca las partidas elegidas, enteras, y cierra la sesión."""
        if gestor.obtener(id_trabajo)["tipo"] != "sesion":  # 404 si no existe
            raise OperacionNoValida(f"El trabajo {id_trabajo} no es una sesión")
        raise HTTPException(status_code=501, detail=PENDIENTE_JUGAR)

    @router.post("/entrenamientos", response_model=TrabajoApi, status_code=201,
                 tags=["entrenamientos"])
    def crear_entrenamiento(peticion: EntrenamientoCrear) -> dict[str, Any]:
        """Entrena un experto, un BC o un GAIL y lo guarda en la biblioteca.

        Espera en la cola si no hay hueco. Se sigue por el WebSocket /api/trabajos/{id}:
        un progreso por iteración o época y, al final, el resultado
        (ResultadoEntrenamiento). Sus ``argumentos`` llevan el nombre, la semilla, la
        cantidad y el grupo de W&B que se usan (ArgumentosEntrenamientoApi).
        """
        try:
            cfg = comprobar_ajustes(ruta_config, peticion.entorno, peticion.metodo,
                                    peticion.ajustes, dashboard)
        except ValueError as error:
            raise no_valida(str(error)) from error
        for id_datos in peticion.datos:
            try:
                comprobar_referencia(biblioteca, id_datos, "demostraciones", peticion.entorno)
            except ValueError as error:
                raise no_valida(f"datos: {error}") from error
        cantidad = None
        if peticion.metodo != "experto":
            cantidad = cantidad_efectiva(peticion, biblioteca, cfg)
        if peticion.wandb:
            try:
                estado_wandb.exigir()
            except RuntimeError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        wandb = config_wandb(peticion, dashboard)
        semilla = (peticion.semilla if peticion.semilla is not None
                   else semilla_por_defecto(cfg, peticion.metodo))
        publicos = ArgumentosEntrenamientoApi(
            entorno=peticion.entorno, metodo=peticion.metodo,
            nombre=nombre_modelo(peticion, cfg["entorno"]["id"]), ajustes=peticion.ajustes,
            datos=peticion.datos, cantidad=cantidad, semilla=semilla, vista=peticion.vista,
            wandb=wandb["activo"], grupo=wandb["grupo"]).model_dump(mode="json")
        # Lo que recibe el trabajador, con las rutas del servidor: no sale de él. Lleva el
        # nombre, la semilla y la cantidad ya resueltos, los que ve el navegador.
        carpeta = biblioteca.raiz / CARPETA_EN_CURSO / nuevo_id()
        argumentos = {"ruta_config": str(ruta_config), "biblioteca": str(biblioteca.raiz),
                      "calidad_jpeg": dashboard["vista"]["calidad_jpeg"],
                      "entorno": peticion.entorno.value, "nombre": publicos["nombre"],
                      "ajustes": publicos["ajustes"], "semilla": semilla,
                      "vista": peticion.vista, "wandb": wandb, "checkpoint": str(carpeta)}
        if peticion.metodo != "experto":
            argumentos |= {"datos": list(peticion.datos), "cantidad": cantidad}
        escribir_argumentos(carpeta, peticion.metodo, argumentos)
        try:
            return gestor.crear("entrenamiento", TAREAS_ENTRENAMIENTO[peticion.metodo],
                                argumentos, publicos=publicos)
        except Exception:
            borrar_en_curso(carpeta)
            raise

    return router
