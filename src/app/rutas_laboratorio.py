"""Rutas del Laboratorio: configuración del juego, esquema de hiperparámetros y crear
sesiones y entrenamientos. Seguir y controlar lo creado es común a todos los trabajos
(rutas_trabajos.py).

Una sesión (jugar a mano o ver al experto) la juega su trabajador (tarea_jugar en
src/training/trabajadores.py) en su propio proceso; es interactiva, así que sin hueco
libre se rechaza (503). Al terminar (finalizar o, con el experto, al jugarlas todas), sus
partidas esperan en ``<biblioteca>/.sesiones/<id>/`` (src/data/sesiones.py) y el proceso
deja libre su núcleo: POST /sesiones/{id}/guardar guarda las elegidas en la biblioteca y
DELETE /sesiones/{id} las descarta (y cancela la sesión si sigue en marcha). El id de esa
carpeta lo elige la ruta al crearla, porque el trabajador no conoce el de su trabajo;
la ruta recuerda de qué trabajo es cada una mientras la API está en marcha (al
arrancar, las carpetas que quedasen se borran).

Un entrenamiento lo hace su trabajador (src/training/trabajadores.py) en su propio
proceso. Al encolarlo, la ruta le crea su carpeta en ``<biblioteca>/.en_curso/``
(src/data/en_curso.py) con los argumentos, donde el trabajador guarda sus checkpoints:
así, si se corta (también antes del primer checkpoint o mientras espera en la cola),
se puede retomar con los mismos argumentos (si el usuario lo cancela, se borra):
GET /entrenamientos/cortados los lista, y
cada uno se reanuda (POST .../reanudar, con la vista y W&B que se quieran) o se
descarta (DELETE). Un entrenamiento está cortado si su carpeta no es la de ningún
entrenamiento en la cola o en marcha (``en_curso`` en sus argumentos públicos) ni la
tiene reservada ningún proceso.
"""

from __future__ import annotations

import threading
import uuid
from functools import lru_cache
from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException

from src.app.ajustes import comprobar_ajustes, esquema_ajustes, semilla_por_defecto
from src.app.contrato import (ArgumentosEntrenamientoApi, ArgumentosSesionApi,
                              ConfiguracionJuegoApi,
                              EntrenamientoCortadoApi, EntrenamientoCrear, EsquemaAjustesApi,
                              MetodoEntrenamiento, ReanudarEntrenamiento, ResultadoGuardadoApi,
                              SesionCrear, SesionGuardar, TrabajoApi)
from src.app.estado_wandb import EstadoWandb
from src.app.rutas_biblioteca import sin_ruta_biblioteca
from src.app.trabajos import ESTADOS_FINALES, GestorTrabajos, OperacionNoValida
from src.data.biblioteca import (CARPETA_EN_CURSO, INTENTOS_ID, Biblioteca, es_id,
                                 nombre_por_defecto, nuevo_id)
from src.data.en_curso import (ARCHIVO_ARGUMENTOS, ARCHIVO_CHECKPOINT, CarpetaOcupada,
                               borrar_en_curso, crear_carpeta_nueva, en_uso,
                               escribir_argumentos, leer_argumentos, ocupada)
from src.data.sesiones import SesionNoDisponible, borrar_sesion, guardar_sesion
from src.utils.configuracion import TipoEntorno, huella_configuracion, resolver_configuracion

# Las tareas del gestor, como texto: la API no importa src/training.
TAREA_JUGAR = "src.training.trabajadores:tarea_jugar"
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


def nuevo_id_sesion() -> str:
    """Id nuevo de la carpeta de una sesión (como los de los trabajos, carpeta_sesion)."""
    return uuid.uuid4().hex


def nombre_modelo(peticion: EntrenamientoCrear, gym: str) -> str:
    """Nombre con el que se guardará el modelo: el del usuario, sin espacios a los lados,
    o uno generado (nombre_por_defecto) si no puso ninguno.

    Args:
        peticion: Petición de entrenamiento ya validada.
        gym: Id de Gymnasium del entorno.
    """
    return peticion.nombre.strip() if peticion.nombre else nombre_por_defecto(peticion.metodo,
                                                                               gym)


def argumentos_vista(dashboard: dict[str, Any], entorno: str) -> dict[str, Any]:
    """Argumentos de la vista de un trabajador (calidad_jpeg e imagen).

    Args:
        dashboard: Contenido de configs/dashboard.yaml (cargar_dashboard).
        entorno: Clave del entorno.

    Returns:
        ``{"calidad_jpeg", "imagen"}``: la calidad de vista.calidad_jpeg y el tamaño y la
        cámara de vista.imagen de ese entorno, o None si no tiene (los de Gymnasium).
    """
    return {"calidad_jpeg": dashboard["vista"]["calidad_jpeg"],
            "imagen": dashboard["vista"]["imagen"].get(entorno)}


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


def cantidad_efectiva(datos: list[str], cantidad: int | None, biblioteca: Biblioteca,
                      cfg: dict[str, Any]) -> int:
    """Partidas de train que usará un BC o GAIL: las pedidas o, sin ellas, todas.

    Cuenta las de los datos elegidos sin prepararlos (partidas_train), así que una
    cantidad mayor se rechaza antes de encolar.

    Args:
        datos: Ids de los datos elegidos, ya comprobados.
        cantidad: Partidas de train pedidas (None: todas).
        biblioteca: Índice de la biblioteca.
        cfg: Configuración resuelta del entorno con los ajustes.

    Raises:
        HTTPException: 422 si los datos no dan para entrenar o la cantidad pasa de las
            partidas de train.
    """
    # Al pedirlo: carga NumPy y Gymnasium, que la API no necesita para arrancar.
    from src.data.seleccion import partidas_train  # noqa: PLC0415

    try:
        train = partidas_train(biblioteca, datos, cfg)
    except ValueError as error:
        raise HTTPException(status_code=422, detail="datos: " + sin_ruta_biblioteca(
            str(error), biblioteca)) from error
    if cantidad is not None and cantidad > train:
        raise HTTPException(status_code=422, detail=(
            f"cantidad: los datos elegidos tienen {train} partidas de train, no se pueden "
            f"usar {cantidad}"))
    return cantidad or train


def publicos_entrenamiento(metodo: str, argumentos: dict[str, Any],
                           id_en_curso: str) -> dict[str, Any]:
    """Los ``argumentos`` públicos de un entrenamiento (ArgumentosEntrenamientoApi), sacados
    de los del trabajador: lo mismo sin las rutas del servidor y con el id de su carpeta.

    Raises:
        KeyError, TypeError, ValueError: Si los argumentos no son los de un trabajador
            (por ejemplo, un argumentos.json dañado o de otra versión).
    """
    if metodo not in TAREAS_ENTRENAMIENTO:
        raise ValueError(f"método desconocido {metodo!r}")
    return ArgumentosEntrenamientoApi(
        entorno=argumentos["entorno"], metodo=metodo, nombre=argumentos["nombre"],
        ajustes=argumentos["ajustes"], datos=argumentos.get("datos", []),
        cantidad=argumentos.get("cantidad"), semilla=argumentos["semilla"],
        vista=argumentos["vista"], wandb=argumentos["wandb"]["activo"],
        grupo=argumentos["wandb"]["grupo"], en_curso=id_en_curso).model_dump(mode="json")


def sin_ruta(error: Exception, carpeta: Path) -> str:
    """El mensaje de un error sobre una carpeta de .en_curso, con su id en lugar de su ruta:
    las rutas del servidor no salen de él."""
    return str(error).replace(str(carpeta), carpeta.name)


def describir_cortado(carpeta: Path) -> dict[str, Any]:
    """EntrenamientoCortadoApi de una carpeta de ``.en_curso``, sin cargar PyTorch.

    Una carpeta que no se puede leer sale como no válida, con el motivo.
    """
    checkpoint = carpeta / ARCHIVO_CHECKPOINT
    archivos = [a for a in (carpeta / ARCHIVO_ARGUMENTOS, checkpoint) if a.is_file()]
    actualizado = max((a.stat().st_mtime for a in archivos), default=carpeta.stat().st_mtime)
    cortado = {"id": carpeta.name, "valido": True, "motivo": None, "metodo": None,
               "argumentos": None, "checkpoint": checkpoint.is_file(),
               "actualizado": actualizado}
    try:
        metodo, argumentos = leer_argumentos(carpeta)
        cortado |= {"argumentos": publicos_entrenamiento(metodo, argumentos, carpeta.name),
                    "metodo": metodo}
    except FileNotFoundError:
        cortado |= {"valido": False, "motivo": f"no tiene {ARCHIVO_ARGUMENTOS}"}
    except (OSError, KeyError, TypeError, ValueError) as error:
        cortado |= {"valido": False,
                    "motivo": f"{type(error).__name__}: {sin_ruta(error, carpeta)}"}
    return cortado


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
        # Sin la ruta de la biblioteca: el motivo puede llevarla (un splits.json dañado).
        raise ValueError(f"{id_elemento} no es válido: "
                         f"{sin_ruta_biblioteca(elemento['motivo'], biblioteca)}")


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
    # Turno de las carpetas de .en_curso: crear, listar, reanudar, descartar y borrar al
    # cancelar van de uno en uno, para que lo que se mira (qué carpetas son de un trabajo
    # activo) no cambie entre mirarlo y actuar. Así, dos «Reanudar» a la vez no encolan
    # dos trabajos con la misma carpeta, mirar si una está reservada no coincide con el
    # arranque de un trabajo recién encolado y no se borra una que se acaba de reanudar.
    turno_en_curso = threading.Lock()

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

    # Carpeta en .sesiones de cada sesión creada, por id de trabajo. Se recuerda también
    # tras guardar o descartar, para responder que ya no tiene partidas esperando.
    carpetas_sesion: dict[str, str] = {}
    turno_sesiones = threading.Lock()

    def sesion_de(id_trabajo: str) -> tuple[dict[str, Any], str]:
        """El trabajo de una sesión y el id de su carpeta.

        Raises:
            TrabajoDesconocido: Si no existe (404).
            OperacionNoValida: Si no es una sesión creada por esta API (409).
        """
        trabajo = gestor.obtener(id_trabajo)
        with turno_sesiones:
            carpeta = carpetas_sesion.get(id_trabajo)  # solo las sesiones de esta ruta
        if carpeta is None:
            raise OperacionNoValida(f"El trabajo {id_trabajo} no es una sesión")
        return trabajo, carpeta

    @router.post("/sesiones", response_model=TrabajoApi, status_code=201, tags=["sesiones"])
    def crear_sesion(peticion: SesionCrear) -> dict[str, Any]:
        """Jugar a mano o ver al experto. Se sigue por el WebSocket /api/trabajos/{id}.

        Sin hueco libre, 503: una sesión no espera en la cola. Los ``argumentos`` del
        trabajo (ArgumentosSesionApi) llevan los valores efectivos: con el experto, sus
        partidas (las del perfil si no se piden) y su id (el congelado si no se pide).
        """
        entorno = peticion.entorno
        a_mano = peticion.modo == "manual"
        if a_mano and entorno.value not in laboratorio["jugar_a_mano"]:
            raise no_valida(f"{entorno.value} no se puede jugar a mano: solo "
                            f"{', '.join(laboratorio['jugar_a_mano'])}")
        cfg = resolver_configuracion(ruta_config, entorno)
        demostraciones = cfg["demostraciones"]
        partidas = experto = None
        if not a_mano:
            partidas = peticion.partidas or (demostraciones["partidas_train"]
                                             + demostraciones["partidas_validacion"])
            if partidas > laboratorio["partidas_maximas"]:
                origen = "" if peticion.partidas else " (las del perfil)"
                raise no_valida(f"Como mucho {laboratorio['partidas_maximas']} partidas, "
                                f"no {partidas}{origen}")
            if peticion.experto is not None:
                try:
                    comprobar_referencia(biblioteca, peticion.experto, "experto", entorno)
                except ValueError as error:
                    raise no_valida(f"experto: {error}") from error
                experto = peticion.experto
            else:
                congelado = biblioteca.experto_por_defecto(entorno.value)
                if congelado is None:
                    raise no_valida(f"No hay un experto congelado válido de {entorno.value} "
                                    "en la biblioteca: elige uno")
                experto = congelado["id"]
        semilla = (peticion.semilla if peticion.semilla is not None
                   else demostraciones["semilla"])
        publicos = ArgumentosSesionApi(
            entorno=entorno, modo=peticion.modo, partidas=partidas, experto=experto,
            semilla=semilla, vista=peticion.vista,
            fps=fps_entorno(cfg["entorno"]["id"])).model_dump(mode="json")
        carpeta = nuevo_id_sesion()
        argumentos = {"ruta_config": str(ruta_config), "biblioteca": str(biblioteca.raiz),
                      **argumentos_vista(dashboard, entorno.value),
                      "entorno": entorno.value, "modo": peticion.modo, "partidas": partidas,
                      "experto": experto, "semilla": semilla, "vista": peticion.vista,
                      "sesion": carpeta,
                      "accion_sin_tecla": (laboratorio["accion_sin_tecla"].get(entorno.value)
                                           if a_mano else None)}
        # Cancelarla (también al cerrar su WebSocket sin finalizar) la descarta. Manda un
        # progreso por paso: se guarda solo el último (las partidas, en sus eventos).
        trabajo = gestor.crear("sesion", TAREA_JUGAR, argumentos, interactivo=True,
                               publicos=publicos,
                               al_cancelar=lambda: borrar_sesion(biblioteca.raiz, carpeta),
                               solo_ultimo_progreso=True)
        with turno_sesiones:
            carpetas_sesion[trabajo["id"]] = carpeta
        return trabajo

    @router.post("/sesiones/{id_trabajo}/guardar", response_model=ResultadoGuardadoApi,
                 tags=["sesiones"])
    def guardar_partidas(id_trabajo: str, peticion: SesionGuardar) -> dict[str, Any]:
        """Guarda en la biblioteca las partidas elegidas, enteras, y cierra la sesión.

        La sesión tiene que haber terminado (409 si sigue en marcha, o si se canceló o
        falló: cancelarla la descarta, aunque sus partidas aún no se hayan borrado). 409
        también si no tiene partidas esperando (ya se guardaron o se descartaron, o no
        terminó ninguna) o se está guardando a la vez; 422 si algún índice no es de sus
        partidas.
        """
        trabajo, carpeta = sesion_de(id_trabajo)
        if trabajo["estado"] not in ESTADOS_FINALES:
            raise OperacionNoValida("La sesión sigue en marcha: finalízala antes de guardar")
        if trabajo["estado"] != "terminado":
            como = "se canceló" if trabajo["estado"] == "cancelado" else "falló"
            raise OperacionNoValida(f"La sesión {como}: sus partidas se descartaron")
        from src.data.entornos import espacios_entorno  # noqa: PLC0415 - carga PyTorch

        entorno = trabajo["argumentos"]["entorno"]
        espacios = espacios_entorno(resolver_configuracion(ruta_config, entorno))
        try:
            guardado = guardar_sesion(biblioteca.raiz, carpeta, entorno, peticion.partidas,
                                      peticion.nombre.strip(), *espacios)
        except SesionNoDisponible as error:
            raise OperacionNoValida(str(error)) from error
        except ValueError as error:
            raise no_valida(sin_ruta_biblioteca(str(error), biblioteca)) from error
        return guardado

    @router.delete("/sesiones/{id_trabajo}", status_code=204, tags=["sesiones"])
    def descartar_sesion(id_trabajo: str) -> None:
        """Descarta una sesión: si sigue en marcha, la cancela; si ya terminó, borra las
        partidas que esperaban a guardarse. Descartar una ya descartada no hace nada."""
        trabajo, carpeta = sesion_de(id_trabajo)
        if trabajo["estado"] not in ESTADOS_FINALES:
            try:
                # La borra al_cancelar, cuando el proceso ha muerto: si la borrase
                # también aquí, se pisarían.
                gestor.cancelar(id_trabajo)
                return
            except OperacionNoValida:
                pass  # terminó justo ahora: se borra aquí
        borrar_sesion(biblioteca.raiz, carpeta)

    def comprobar_entrenamiento(entorno: TipoEntorno, metodo: str, ajustes: dict[str, Any],
                                datos: list[str], cantidad: int | None,
                                wandb: bool) -> tuple[dict[str, Any], int | None]:
        """Lo que se comprueba antes de encolar un entrenamiento, nuevo o reanudado.

        Returns:
            La configuración resuelta y la cantidad efectiva (None en el experto).

        Raises:
            HTTPException: 422 si los ajustes, los datos o la cantidad no valen; 503 si
                se pide W&B y no hay sesión.
        """
        try:
            cfg = comprobar_ajustes(ruta_config, entorno, metodo, ajustes, dashboard)
        except ValueError as error:
            raise no_valida(str(error)) from error
        for id_datos in datos:
            try:
                comprobar_referencia(biblioteca, id_datos, "demostraciones", entorno)
            except ValueError as error:
                raise no_valida(f"datos: {error}") from error
        efectiva = None if metodo == "experto" else cantidad_efectiva(datos, cantidad,
                                                                     biblioteca, cfg)
        if wandb:
            try:
                estado_wandb.exigir()
            except RuntimeError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error
        return cfg, efectiva

    def encolar(metodo: str, argumentos: dict[str, Any], id_en_curso: str) -> dict[str, Any]:
        """Encola el trabajador del método con sus argumentos y los públicos.

        Si el usuario lo cancela, su carpeta se borra cuando el proceso ya ha muerto; si
        se corta (falla o se apaga el servidor), se queda para reanudarlo.
        """
        carpeta = Path(argumentos["checkpoint"])

        def borrar_si_no_se_usa() -> None:
            """Borra la carpeta, salvo que otro trabajo la esté usando ya."""
            with turno_en_curso:
                if carpeta.name not in carpetas_activas():
                    borrar_en_curso(carpeta)

        return gestor.crear("entrenamiento", TAREAS_ENTRENAMIENTO[metodo], argumentos,
                            publicos=publicos_entrenamiento(metodo, argumentos, id_en_curso),
                            al_cancelar=borrar_si_no_se_usa)

    def rutas_servidor(entorno: str) -> dict[str, Any]:
        """Los argumentos del trabajador que dependen del servidor, no del entrenamiento:
        rutas y vista (calidad, tamaño y cámara de ese entorno en configs/dashboard.yaml)."""
        return {"ruta_config": str(ruta_config), "biblioteca": str(biblioteca.raiz),
                **argumentos_vista(dashboard, entorno)}

    def carpetas_activas() -> set[str]:
        """Carpetas de los entrenamientos que están en la cola, en marcha o pausados."""
        return {trabajo["argumentos"].get("en_curso") for trabajo in gestor.listar()
                if trabajo["tipo"] == "entrenamiento"
                and trabajo["estado"] not in ESTADOS_FINALES}

    def carpeta_cortado(id_cortado: str) -> Path:
        """La carpeta de un entrenamiento cortado.

        Raises:
            HTTPException: 404 si no existe.
            OperacionNoValida: Si no está cortado: en la cola, en marcha o reservado.
        """
        carpeta = biblioteca.raiz / CARPETA_EN_CURSO / str(id_cortado)
        if not es_id(id_cortado) or not carpeta.is_dir():
            raise HTTPException(status_code=404,
                                detail=f"No hay ningún entrenamiento cortado {id_cortado!r}")
        if id_cortado in carpetas_activas() or ocupada(carpeta):
            raise OperacionNoValida(f"El entrenamiento {id_cortado} está en la cola o en "
                                    "marcha: no está cortado")
        return carpeta

    @router.post("/entrenamientos", response_model=TrabajoApi, status_code=201,
                 tags=["entrenamientos"])
    def crear_entrenamiento(peticion: EntrenamientoCrear) -> dict[str, Any]:
        """Entrena un experto, un BC o un GAIL y lo guarda en la biblioteca.

        Espera en la cola si no hay hueco. Se sigue por el WebSocket /api/trabajos/{id}:
        un progreso por iteración o época y, al final, el resultado
        (ResultadoEntrenamiento). Sus ``argumentos`` llevan el nombre, la semilla, la
        cantidad y el grupo de W&B que se usan y el id de su carpeta de checkpoints
        (ArgumentosEntrenamientoApi).
        """
        cfg, cantidad = comprobar_entrenamiento(peticion.entorno, peticion.metodo,
                                                peticion.ajustes, peticion.datos,
                                                peticion.cantidad, peticion.wandb)
        semilla = (peticion.semilla if peticion.semilla is not None
                   else semilla_por_defecto(cfg, peticion.metodo))
        # Lo que recibe el trabajador, con las rutas del servidor: no sale de él. Lleva el
        # nombre, la semilla y la cantidad ya resueltos, los que ve el navegador, y la
        # huella de la configuración validada: si configs/ cambia mientras espera en la
        # cola, el trabajador no entrena con la nueva sin validar.
        argumentos = {**rutas_servidor(peticion.entorno.value), "entorno": peticion.entorno.value,
                      "nombre": nombre_modelo(peticion, cfg["entorno"]["id"]),
                      "ajustes": peticion.ajustes, "semilla": semilla, "vista": peticion.vista,
                      "wandb": config_wandb(peticion, dashboard),
                      "huella_config": huella_configuracion(cfg)}
        if peticion.metodo != "experto":
            argumentos |= {"datos": list(peticion.datos), "cantidad": cantidad}
        with turno_en_curso:
            # Un id que no sea el de otra carpeta (un cortado no se pisa nunca).
            carpeta = crear_carpeta_nueva(biblioteca.raiz / CARPETA_EN_CURSO, nuevo_id,
                                          INTENTOS_ID)
            try:
                argumentos["checkpoint"] = str(carpeta)
                escribir_argumentos(carpeta, peticion.metodo, argumentos)
                return encolar(peticion.metodo, argumentos, carpeta.name)
            except Exception:
                borrar_en_curso(carpeta)
                raise

    @router.get("/entrenamientos/cortados", response_model=list[EntrenamientoCortadoApi],
                tags=["entrenamientos"])
    def listar_cortados(entorno: TipoEntorno | None = None) -> list[dict[str, Any]]:
        """Entrenamientos cortados que se pueden reanudar o descartar, el último primero.

        Son las carpetas de ``.en_curso`` que no son de un entrenamiento en la cola o en
        marcha: los que se cortaron (servidor apagado o proceso caído) y los que fallaron.
        Con ``entorno``, solo los de ese entorno y los que no se pueden leer, que no dicen
        de qué entorno son (así se pueden descartar desde la lista de cualquier entorno).
        """
        raiz = biblioteca.raiz / CARPETA_EN_CURSO
        with turno_en_curso:
            activas = carpetas_activas()
            candidatas = (sorted(p for p in raiz.iterdir() if es_id(p.name))
                          if raiz.is_dir() else [])
            cortados = [describir_cortado(carpeta) for carpeta in candidatas
                        if carpeta.name not in activas and carpeta.is_dir()
                        and not ocupada(carpeta)]
        if entorno is not None:
            cortados = [c for c in cortados if c["argumentos"] is None
                        or c["argumentos"]["entorno"] == entorno.value]
        return sorted(cortados, key=lambda c: c["actualizado"], reverse=True)

    @router.post("/entrenamientos/cortados/{id_cortado}/reanudar", response_model=TrabajoApi,
                 status_code=201, tags=["entrenamientos"])
    def reanudar_cortado(id_cortado: str, peticion: ReanudarEntrenamiento) -> dict[str, Any]:
        """Reanuda un entrenamiento cortado desde su último checkpoint (o desde cero).

        Con los mismos argumentos; solo cambian la vista y W&B si se piden. Se comprueba
        como al crearlo. Sus ``argumentos`` llevan el mismo ``en_curso``. Si no se puede
        encolar, el cortado se queda como estaba.
        """
        with turno_en_curso:
            return reanudar_en_turno(id_cortado, peticion)

    def reanudar_en_turno(id_cortado: str, peticion: ReanudarEntrenamiento) -> dict[str, Any]:
        """reanudar_cortado, con el turno de .en_curso tomado."""
        carpeta = carpeta_cortado(id_cortado)
        try:
            metodo, argumentos = leer_argumentos(carpeta)
            publicos = publicos_entrenamiento(metodo, argumentos, id_cortado)
        except (OSError, KeyError, TypeError, ValueError) as error:
            raise no_valida(f"No se puede reanudar {id_cortado}: "
                            f"{sin_ruta(error, carpeta)}") from error
        vista = publicos["vista"] if peticion.vista is None else peticion.vista
        if metodo == "bc" and vista:
            raise no_valida("BC no juega partidas mientras entrena: no admite vista")
        activo = publicos["wandb"] if peticion.wandb is None else peticion.wandb
        if peticion.grupo is not None and not activo:
            raise no_valida("El grupo de W&B solo tiene sentido con wandb: true")
        grupo = ((peticion.grupo or publicos["grupo"]
                  or dashboard["wandb"]["grupo"].format(entorno=publicos["entorno"]))
                 if activo else None)
        # La cantidad guardada es la efectiva: si configs/ cambió el reparto y ya no
        # caben, da 422 como al crearlo.
        cfg, _ = comprobar_entrenamiento(TipoEntorno(publicos["entorno"]), metodo,
                                         publicos["ajustes"], publicos["datos"],
                                         publicos["cantidad"], activo)
        # La huella, la de la configuración de ahora, que es la que se ha comprobado.
        nuevos = {**argumentos, **rutas_servidor(publicos["entorno"]), "vista": vista,
                  "wandb": {"activo": activo, "grupo": grupo},
                  "huella_config": huella_configuracion(cfg), "checkpoint": str(carpeta)}
        escribir_argumentos(carpeta, metodo, nuevos)
        try:
            return encolar(metodo, nuevos, id_cortado)
        except Exception:
            # No se ha encolado: el cortado se queda con los argumentos de antes.
            escribir_argumentos(carpeta, metodo, argumentos)
            raise

    @router.delete("/entrenamientos/cortados/{id_cortado}", status_code=204,
                   tags=["entrenamientos"])
    def descartar_cortado(id_cortado: str) -> None:
        """Borra un entrenamiento cortado con su checkpoint."""
        with turno_en_curso:
            carpeta = carpeta_cortado(id_cortado)
            try:
                with en_uso(carpeta):
                    borrar_en_curso(carpeta)
            except CarpetaOcupada as error:  # lo ha reservado otro proceso justo ahora
                raise OperacionNoValida(sin_ruta(error, carpeta)) from error

    return router
