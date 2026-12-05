"""Gestor de trabajos del dashboard: cola, límite de procesos, estados y canales.

Cada trabajo (una sesión de juego, un entrenamiento, una comparación) corre en un
proceso nuevo (``spawn``), como el barrido de la E1, con un hilo de PyTorch y de
BLAS: el resultado no depende de cuántos trabajos haya a la vez y cada uno usa un
núcleo. Como mucho corren ``procesos`` trabajos a la vez (``experimento.procesos``);
los que están en pausa siguen ocupando su hueco, porque conservan su memoria y
continúan al reanudar.

- Los trabajos interactivos (sesiones de jugar y ver al experto) no esperan: si no
  hay hueco, ``crear`` lanza ``SinHueco`` (la API responde 503).
- Los demás esperan en una cola por orden de llegada.

La tarea se indica como texto, ``"modulo:funcion"``, y se importa dentro del proceso
hijo: así la API no importa ``src/training``. La función recibe
``(argumentos, canal)`` y devuelve un diccionario con el resultado. Por ``canal``
(``CanalTrabajo``) manda el progreso y las imágenes y lee las órdenes. Los argumentos de
la tarea pueden llevar rutas internas y no salen del servidor: el navegador ve, como
``argumentos`` del trabajo, los públicos que pasa la ruta que lo crea (``publicos``).

Comunicación con cada proceso, por tres tuberías de un solo sentido:

- *Mensajes* (hijo → API): el progreso y, al final, el resultado o el error. Si el
  proceso muere sin enviar el resultado (por ejemplo, por falta de memoria), la
  tubería se cierra y el trabajo cuenta como fallido; los demás siguen.
- *Imágenes* (hijo → API): JPEG en bytes, en una tubería propia para que no retrasen
  el progreso. La API guarda solo la última.

La API guarda todo el progreso de cada trabajo, para reconectarse, salvo en los creados
con ``solo_ultimo_progreso`` (las sesiones de jugar, con uno por paso), que guardan solo
el último.
- *Órdenes* (API → hijo): diccionarios que la tarea lee entre pasos. Las escribe un
  hilo propio de cada trabajo desde una cola en memoria: si la tarea no las lee (por
  ejemplo, en pausa) y la tubería se llena, solo espera ese hilo, nunca la API.

Pausar y reanudar envían ``SIGSTOP`` y ``SIGCONT`` al proceso: es exacto, el
proceso sigue después donde estaba. Cancelar lo termina sin guardar nada (``SIGTERM``
y, si en ``ESPERA_TERMINAR`` segundos sigue vivo, ``SIGKILL``); si quien lo creó pasó
``al_cancelar``, se llama cuando ya ha terminado, pero solo si lo canceló el usuario
(``cancelar``), no al cerrar el gestor (así un entrenamiento cortado por apagar el
servidor conserva su checkpoint y uno cancelado lo borra). Las señales se mandan
por un *pidfd* del proceso (Linux): aunque el sistema reutilice su número de proceso
cuando termina, nunca llegan a otro.

Quien quiera seguir los trabajos (el WebSocket de la API) se registra con
``observar``: recibe cada evento (estado, progreso, imagen) desde un único hilo
repartidor y en el orden en que ocurrieron.
"""

from __future__ import annotations

import importlib
import json
import multiprocessing
import os
import queue
import signal
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from enum import Enum
from multiprocessing.connection import Connection
from pathlib import Path
from typing import Any

from src.utils.archivos import ocultar_rutas

# Este módulo no importa NumPy ni PyTorch arriba: el proceso hijo lo importa antes de
# fijar VARIABLES_UN_HILO, y NumPy lee esas variables al importarse.

# Variables que limitan a un hilo las bibliotecas numéricas del proceso hijo. Se fijan
# antes de importar la tarea, que es cuando esas bibliotecas leen su valor.
VARIABLES_UN_HILO = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS")
# Segundos que se espera a que un proceso termine tras pedírselo antes de matarlo.
ESPERA_TERMINAR = 5.0
# Tipos de mensaje que usa el propio protocolo: una tarea no puede emitir eventos con
# ellos (CanalTrabajo.evento).
TIPOS_RESERVADOS = frozenset({"estado", "historial", "progreso", "imagen", "error"})


class EstadoTrabajo(str, Enum):
    """Estados de un trabajo."""

    EN_COLA = "en_cola"
    EN_MARCHA = "en_marcha"
    PAUSADO = "pausado"
    TERMINADO = "terminado"
    FALLIDO = "fallido"
    CANCELADO = "cancelado"


# Los que ocupan un hueco del límite y los que ya no cambian.
ESTADOS_VIVOS = frozenset({EstadoTrabajo.EN_MARCHA, EstadoTrabajo.PAUSADO})
ESTADOS_FINALES = frozenset({EstadoTrabajo.TERMINADO, EstadoTrabajo.FALLIDO,
                             EstadoTrabajo.CANCELADO})


class SinHueco(RuntimeError):
    """Un trabajo interactivo no puede empezar porque el límite de procesos está lleno."""


class TrabajoDesconocido(KeyError):
    """No hay ningún trabajo con ese identificador."""


class OperacionNoValida(RuntimeError):
    """La operación no se puede hacer en el estado actual del trabajo."""


Evento = dict[str, Any]
Observador = Callable[[str, Evento], None]


class CanalTrabajo:
    """Lo que recibe la tarea en el proceso hijo para hablar con la API."""

    def __init__(self, mensajes: Connection, imagenes: Connection, ordenes: Connection):
        """Guarda los extremos del hijo de las tres tuberías.

        Args:
            mensajes: Envío de progreso, resultado y error.
            imagenes: Envío de imágenes.
            ordenes: Recepción de órdenes.
        """
        self._mensajes = mensajes
        self._imagenes = imagenes
        self._ordenes = ordenes

    def progreso(self, medidas: Mapping[str, Any]) -> None:
        """Envía una medida de progreso (por ejemplo, tras cada iteración o época).

        Args:
            medidas: Diccionario que se pueda pasar por una tubería (pickle).
        """
        self._mensajes.send(("progreso", dict(medidas)))

    def evento(self, tipo: str, datos: Mapping[str, Any] | None = None) -> None:
        """Envía un evento propio de la funcionalidad, como ``partida_terminada``.

        Llega al navegador tal cual, ``{"tipo": tipo, **datos}``, y se guarda para
        quien se reconecte.

        Args:
            tipo: Nombre del evento; no puede ser uno de TIPOS_RESERVADOS.
            datos: Contenido; no puede usar las claves «tipo» ni «n».

        Raises:
            ValueError: Si el tipo o los datos no son válidos.
        """
        if not isinstance(tipo, str) or not tipo or tipo in TIPOS_RESERVADOS:
            raise ValueError(f"Tipo de evento no válido: {tipo!r} (reservados: "
                             f"{', '.join(sorted(TIPOS_RESERVADOS))})")
        datos = dict(datos or {})
        if {"tipo", "n"} & datos.keys():
            raise ValueError("Los datos de un evento no pueden usar las claves «tipo» ni «n»")
        self._mensajes.send(("evento", {"tipo": tipo, **datos}))

    def imagen(self, datos: bytes) -> None:
        """Envía una imagen del entorno (JPEG). La API se queda solo con la última.

        Args:
            datos: Bytes de la imagen.
        """
        self._imagenes.send_bytes(bytes(datos))

    def ordenes(self) -> list[dict[str, Any]]:
        """Devuelve las órdenes recibidas desde la última llamada, sin esperar.

        Returns:
            Las órdenes en el orden en que llegaron (lista vacía si no hay).
        """
        recibidas = []
        while self._ordenes.poll():
            recibidas.append(self._ordenes.recv())
        return recibidas


def resolver_tarea(ruta: str) -> Callable[[dict[str, Any], CanalTrabajo], dict[str, Any]]:
    """Importa y devuelve la función de una ruta ``"modulo:funcion"``.

    Args:
        ruta: Módulo importable y nombre de la función, separados por dos puntos.

    Returns:
        La función.

    Raises:
        ValueError: Si la ruta no tiene el formato, el módulo no existe o lo que
            nombra no es una función.
    """
    comprobar_ruta_tarea(ruta)
    modulo, nombre = ruta.split(":")
    try:
        funcion = getattr(importlib.import_module(modulo), nombre)
    except (ImportError, AttributeError) as error:
        raise ValueError(f"No se encuentra la tarea {ruta!r}: {error!r}") from error
    if not callable(funcion):
        raise ValueError(f"La tarea {ruta!r} no es una función")
    return funcion


def comprobar_ruta_tarea(ruta: object) -> None:
    """Comprueba que la ruta tenga el formato ``"modulo:funcion"``, sin importarla.

    Raises:
        ValueError: Si no es un texto con un módulo y un nombre separados por «:».
    """
    partes = ruta.split(":") if isinstance(ruta, str) else []
    if len(partes) != 2 or not all(parte.strip() == parte and parte for parte in partes):
        raise ValueError(f"La tarea debe ser 'modulo:funcion', no {ruta!r}")


def ejecutar_en_proceso(ruta: str, argumentos: dict[str, Any], mensajes: Connection,
                        imagenes: Connection, ordenes: Connection) -> None:
    """Cuerpo del proceso hijo: prepara el proceso, ejecuta la tarea y envía el final.

    Limita las bibliotecas numéricas a un hilo antes de importar la tarea, ignora
    Ctrl+C (lo gestiona la API) y envía ``("resultado", dict)`` o
    ``("error", texto)`` por la tubería de mensajes.

    Args:
        ruta: Tarea ``"modulo:funcion"``.
        argumentos: Lo que recibe la tarea.
        mensajes: Extremo de envío de los mensajes.
        imagenes: Extremo de envío de las imágenes.
        ordenes: Extremo de recepción de las órdenes.
    """
    for variable in VARIABLES_UN_HILO:
        os.environ[variable] = "1"
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        # PyTorch, NumPy y BLAS se importan aquí, ya con VARIABLES_UN_HILO: arrancan con
        # un hilo, y así el resultado no depende de cuántos trabajos haya a la vez.
        tarea = resolver_tarea(ruta)
        resultado = tarea(argumentos, CanalTrabajo(mensajes, imagenes, ordenes))
        if not isinstance(resultado, dict):
            raise TypeError("La tarea debe devolver un diccionario, no "
                            f"{type(resultado).__name__}")
        mensajes.send(("resultado", resultado))
    except Exception as error:  # noqa: BLE001 - se informa a la API, que sigue
        mensajes.send(("error", repr(error)))
    finally:
        for conexion in (mensajes, imagenes, ordenes):
            conexion.close()


@dataclass
class _Trabajo:
    """Un trabajo y sus recursos. Solo lo toca el gestor, con su cerrojo."""

    id: str
    tipo: str
    tarea: str
    argumentos: dict[str, Any]  # los de la tarea; pueden llevar rutas internas
    publicos: dict[str, Any]  # los que ve el navegador, como "argumentos"
    interactivo: bool
    creado: float
    estado: EstadoTrabajo = EstadoTrabajo.EN_COLA
    iniciado: float | None = None
    terminado: float | None = None
    progreso: list[dict[str, Any]] = field(default_factory=list)
    solo_ultimo_progreso: bool = False  # en ``progreso``, solo el último
    progresos: int = 0  # cuántos ha mandado, también los que ya no se guardan
    propios: list[dict[str, Any]] = field(default_factory=list)  # eventos de la tarea
    resultado: dict[str, Any] | None = None
    error: str | None = None
    imagen: bytes | None = None
    cancelado: bool = False
    cancelado_por_usuario: bool = False  # con cancelar, no al cerrar el gestor
    al_cancelar: Callable[[], None] | None = None
    ultimo_evento: int = 0  # cuántos eventos lleva; cada uno lleva su número en "n"
    proceso: Any = None  # None cuando ya se recogió y se liberaron sus recursos
    codigo_salida: int | None = None
    ordenes: queue.SimpleQueue[dict[str, Any] | None] | None = None  # None: no hay más
    pidfd: int | None = None  # para mandarle señales sin riesgo; None si ya no se puede
    hilo_imagenes: threading.Thread | None = None

    def describir(self) -> dict[str, Any]:
        """Datos públicos del trabajo (sin el historial de progreso ni la imagen).

        En ``argumentos`` van los públicos, nunca los de la tarea.
        """
        return {"id": self.id, "tipo": self.tipo, "estado": self.estado.value,
                "argumentos": self.publicos, "interactivo": self.interactivo,
                "creado": self.creado, "iniciado": self.iniciado,
                "terminado": self.terminado, "progresos": self.progresos,
                "resultado": self.resultado, "error": self.error}


class GestorTrabajos:
    """Cola y procesos de los trabajos, con como mucho ``procesos`` a la vez."""

    def __init__(self, procesos: int, contexto: Any = None):
        """Crea el gestor vacío.

        Args:
            procesos: Trabajos que pueden correr a la vez (experimento.procesos).
            contexto: Contexto de multiprocessing (por defecto, spawn).

        Raises:
            ValueError: Si procesos no es un entero positivo.
        """
        # Aquí y no arriba: importa NumPy, y el proceso hijo no debe cargarlo antes de
        # fijar los hilos (solo el proceso de la API crea gestores).
        from src.utils.validacion import es_entero_positivo

        if not es_entero_positivo(procesos):
            raise ValueError(f"procesos debe ser un entero positivo, no {procesos!r}")
        self.procesos = int(procesos)
        self._contexto = contexto or multiprocessing.get_context("spawn")
        self._cerrojo = threading.Condition()
        self._trabajos: dict[str, _Trabajo] = {}
        self._cola: deque[str] = deque()
        self._observadores: list[Observador] = []
        self._cerrado = False
        # Rutas del servidor que no salen en los errores (ocultar_en_errores).
        self._rutas_ocultas: dict[str | Path, str] = {}
        # al_cancelar que ya tocan (el trabajo ha terminado) y aún no han acabado: cerrar
        # los espera, porque los hilos que los llaman mueren con el proceso de la API.
        self._al_cancelar_pendientes = 0
        # Los eventos se encolan con el cerrojo tomado (así quedan en el orden en que
        # ocurren) y los reparte un solo hilo, sin el cerrojo.
        self._eventos: queue.SimpleQueue[tuple[str, Evento] | None] = queue.SimpleQueue()
        threading.Thread(target=self._repartir, name="repartidor-trabajos",
                         daemon=True).start()

    def ocultar_en_errores(self, rutas: Mapping[str | Path, str]) -> None:
        """Rutas del servidor que no salen en el error de los trabajos que fallen.

        El error que ve el navegador (``error`` de TrabajoApi) las lleva cambiadas por
        su nombre, con ocultar_rutas; el texto completo se escribe en el registro del
        servidor (la salida de errores). crear_app le da la biblioteca, configs/ y la
        raíz del proyecto.

        Args:
            rutas: Cada ruta con el nombre que la sustituye, como ``<biblioteca>``.
        """
        with self._cerrojo:
            self._rutas_ocultas = dict(rutas)

    def _fijar_error(self, trabajo: _Trabajo, texto: str) -> None:
        """Guarda el error de un trabajo sin rutas del servidor y lo registra entero.

        Con el cerrojo tomado.
        """
        print(f"trabajo {trabajo.id} ({trabajo.tipo}) fallido: {texto}", file=sys.stderr)
        trabajo.error = ocultar_rutas(texto, self._rutas_ocultas)

    # --- Consultas ----------------------------------------------------------

    def _buscar(self, id_trabajo: str) -> _Trabajo:
        """Devuelve el trabajo o lanza TrabajoDesconocido. Con el cerrojo tomado."""
        try:
            return self._trabajos[id_trabajo]
        except KeyError:
            raise TrabajoDesconocido(id_trabajo) from None

    def _vivos(self) -> int:
        """Trabajos que ocupan hueco (en marcha o en pausa). Con el cerrojo tomado."""
        return sum(t.estado in ESTADOS_VIVOS for t in self._trabajos.values())

    def obtener(self, id_trabajo: str) -> dict[str, Any]:
        """Datos públicos de un trabajo.

        Raises:
            TrabajoDesconocido: Si no existe.
        """
        with self._cerrojo:
            return self._buscar(id_trabajo).describir()

    def listar(self) -> list[dict[str, Any]]:
        """Datos públicos de todos los trabajos, por orden de creación."""
        with self._cerrojo:
            return [t.describir() for t in self._trabajos.values()]

    def historial(self, id_trabajo: str) -> list[dict[str, Any]]:
        """Los mensajes de progreso guardados del trabajo, en orden (para reconectarse):
        todos o, con ``solo_ultimo_progreso``, el último.

        Raises:
            TrabajoDesconocido: Si no existe.
        """
        with self._cerrojo:
            return list(self._buscar(id_trabajo).progreso)

    def eventos_propios(self, id_trabajo: str) -> list[dict[str, Any]]:
        """Los eventos propios que ha emitido la tarea (CanalTrabajo.evento), en orden.

        Raises:
            TrabajoDesconocido: Si no existe.
        """
        with self._cerrojo:
            return list(self._buscar(id_trabajo).propios)

    def ultima_imagen(self, id_trabajo: str) -> bytes | None:
        """La última imagen que envió el trabajo, o None.

        Raises:
            TrabajoDesconocido: Si no existe.
        """
        with self._cerrojo:
            return self._buscar(id_trabajo).imagen

    def libres(self) -> int:
        """Huecos libres: procesos menos los trabajos en marcha o en pausa."""
        with self._cerrojo:
            return self.procesos - self._vivos()

    def esperar(self, id_trabajo: str, timeout: float | None = None) -> dict[str, Any]:
        """Espera a que el trabajo termine, falle o se cancele.

        Args:
            id_trabajo: Trabajo.
            timeout: Segundos como mucho (None, sin límite).

        Returns:
            Sus datos públicos.

        Raises:
            TrabajoDesconocido: Si no existe.
            TimeoutError: Si no acaba a tiempo.
        """
        with self._cerrojo:
            trabajo = self._buscar(id_trabajo)
            if not self._cerrojo.wait_for(lambda: trabajo.estado in ESTADOS_FINALES, timeout):
                raise TimeoutError(f"El trabajo {id_trabajo} sigue {trabajo.estado.value}")
            return trabajo.describir()

    # --- Observadores -------------------------------------------------------

    def observar(self, observador: Observador) -> Callable[[], None]:
        """Registra una función que recibe (id, evento) de todos los trabajos.

        Los eventos son ``{"tipo": "estado", "trabajo": datos públicos}``,
        ``{"tipo": "progreso", "medidas": ...}``, ``{"tipo": "imagen", "datos": bytes}``
        y los propios de la tarea (``{"tipo": "partida_terminada", ...}``), y cada uno
        lleva ``"n"``: su número dentro del trabajo (1, 2, 3...). Se llaman desde un
        único hilo repartidor, en el orden en que ocurrieron y sin el cerrojo tomado:
        tienen que ser rápidos (si lanzan una excepción, se ignora).

        Returns:
            Una función que deja de observar.
        """
        with self._cerrojo:
            self._observadores.append(observador)
        return self._dejar_de_observar(observador)

    def _dejar_de_observar(self, observador: Observador) -> Callable[[], None]:
        """Devuelve una función que quita el observador (no falla si ya no estaba)."""
        def dejar() -> None:
            """Quita el observador."""
            with self._cerrojo:
                if observador in self._observadores:
                    self._observadores.remove(observador)
        return dejar

    def suscribir(self, id_trabajo: str, observador: Callable[[Evento], None]
                  ) -> tuple[dict[str, Any], Callable[[], None]]:
        """Foto del trabajo y, desde ese momento, sus eventos: sin huecos ni repetidos.

        Para reconectarse a mitad: la foto trae el estado, el progreso guardado hasta
        ahora (todo o, con ``solo_ultimo_progreso``, el último) y la última imagen, y el observador recibe solo los eventos posteriores
        a la foto (los que ya estaban en la cola del repartidor se descartan por su
        número). Así, foto más eventos es exactamente lo que ha pasado, sin repetir
        ni perder ninguno.

        Args:
            id_trabajo: Trabajo.
            observador: Recibe cada evento posterior del trabajo, desde el repartidor.

        Returns:
            ``({"trabajo", "historial", "eventos", "imagen"}, dejar)``: la foto (con el
            progreso y los eventos propios de la tarea hasta ahora) y la función que
            deja de observar.

        Raises:
            TrabajoDesconocido: Si no existe.
        """
        with self._cerrojo:
            trabajo = self._buscar(id_trabajo)
            foto = {"trabajo": trabajo.describir(), "historial": list(trabajo.progreso),
                    "eventos": list(trabajo.propios), "imagen": trabajo.imagen}
            visto = trabajo.ultimo_evento

            def filtrar(id_evento: str, evento: Evento) -> None:
                """Pasa solo los eventos de este trabajo posteriores a la foto."""
                if id_evento == id_trabajo and evento["n"] > visto:
                    observador(evento)

            self._observadores.append(filtrar)
        return foto, self._dejar_de_observar(filtrar)

    def _encolar(self, trabajo: _Trabajo, evento: Evento) -> None:
        """Numera el evento y lo deja para el repartidor. Con el cerrojo tomado."""
        trabajo.ultimo_evento += 1
        self._eventos.put((trabajo.id, {**evento, "n": trabajo.ultimo_evento}))

    def _encolar_estado(self, trabajo: _Trabajo) -> None:
        """Deja un evento con el estado actual del trabajo. Con el cerrojo tomado."""
        self._encolar(trabajo, {"tipo": "estado", "trabajo": trabajo.describir()})

    def _repartir(self) -> None:
        """Hilo repartidor: pasa cada evento a los observadores, en orden, sin el cerrojo."""
        while (elemento := self._eventos.get()) is not None:
            id_trabajo, evento = elemento
            with self._cerrojo:
                observadores = list(self._observadores)
            for observador in observadores:
                try:
                    observador(id_trabajo, evento)
                except Exception:  # noqa: BLE001 - un observador roto no para el gestor
                    pass

    # --- Crear y lanzar -----------------------------------------------------

    def crear(self, tipo: str, tarea: str, argumentos: Mapping[str, Any] | None = None,
              interactivo: bool = False, publicos: Mapping[str, Any] | None = None,
              al_cancelar: Callable[[], None] | None = None,
              solo_ultimo_progreso: bool = False) -> dict[str, Any]:
        """Crea un trabajo: empieza si hay hueco y, si no, espera en la cola.

        Args:
            tipo: Qué es (por ejemplo "sesion", "entrenamiento" o "comparacion").
            tarea: Función ``"modulo:funcion"`` que se ejecuta en el proceso hijo.
            argumentos: Lo que recibe la tarea (tiene que poder pasarse por pickle). No
                sale del servidor: puede llevar rutas internas.
            interactivo: Si es una sesión que no puede esperar en la cola.
            publicos: Lo que ve el navegador del trabajo, como ``argumentos`` (por
                ejemplo, la petición con los valores por defecto ya puestos); tiene que
                poder pasarse a JSON. Por defecto, nada: así una ruta que se olvide no
                enseña los argumentos de la tarea.
            al_cancelar: Función sin argumentos que se llama una vez si el usuario lo
                cancela (cancelar), cuando ya ha terminado (sacado de la cola o con el
                proceso muerto); no al cerrar el gestor. Si falla, se ignora.
            solo_ultimo_progreso: Guardar solo el último progreso, en lugar de todos:
                para los que mandan muchos y solo importa el estado actual (una sesión
                de jugar, uno por paso). Al reconectarse, el historial trae solo ese;
                ``progresos`` sigue contando todos los que ha mandado.

        Returns:
            Los datos públicos del trabajo nuevo.

        Raises:
            ValueError: Si el tipo, la tarea o los argumentos no son válidos.
            SinHueco: Si es interactivo y no queda ningún hueco.
            RuntimeError: Si el gestor ya está cerrado.
        """
        if not isinstance(tipo, str) or not tipo:
            raise ValueError(f"tipo debe ser un texto no vacío, no {tipo!r}")
        comprobar_ruta_tarea(tarea)
        if argumentos is not None and not isinstance(argumentos, Mapping):
            raise ValueError("argumentos debe ser un diccionario o None")
        if publicos is not None and not isinstance(publicos, Mapping):
            raise ValueError("publicos debe ser un diccionario o None")
        if al_cancelar is not None and not callable(al_cancelar):
            raise ValueError("al_cancelar debe ser una función o None")
        if not isinstance(solo_ultimo_progreso, bool):
            raise ValueError("solo_ultimo_progreso debe ser true o false")
        try:
            # Una copia: si quien llama cambia su diccionario después, no cambia el trabajo.
            publicos = json.loads(json.dumps(dict(publicos or {}), allow_nan=False))
        except (TypeError, ValueError) as error:
            raise ValueError(f"publicos tiene que poder pasarse a JSON: {error}") from error
        trabajo = _Trabajo(id=uuid.uuid4().hex, tipo=tipo, tarea=tarea,
                           argumentos=dict(argumentos or {}), publicos=publicos,
                           interactivo=bool(interactivo), creado=time.time(),
                           al_cancelar=al_cancelar,
                           solo_ultimo_progreso=solo_ultimo_progreso)
        with self._cerrojo:
            if self._cerrado:
                raise RuntimeError("El gestor de trabajos está cerrado")
            if trabajo.interactivo and self._vivos() >= self.procesos:
                raise SinHueco(f"No hay núcleos libres: ya hay {self.procesos} trabajos en "
                               "marcha. Espera a que acabe alguno o finaliza otro.")
            self._trabajos[trabajo.id] = trabajo
            self._cola.append(trabajo.id)
            self._lanzar_pendientes()
            if trabajo.estado is EstadoTrabajo.EN_COLA:
                self._encolar_estado(trabajo)
            return trabajo.describir()

    def _lanzar_pendientes(self) -> None:
        """Arranca los de la cola mientras haya hueco y avisa. Con el cerrojo tomado.

        Si un proceso no llega a arrancar (por ejemplo, porque sus argumentos no se
        pueden pasar por pickle), ese trabajo queda fallido con el motivo y se sigue
        con los siguientes: nunca se queda en la cola sin ocupar hueco.
        """
        while self._cola and self._vivos() < self.procesos:
            trabajo = self._trabajos[self._cola.popleft()]
            try:
                self._arrancar(trabajo)
            except Exception as error:  # noqa: BLE001 - se informa y se sigue con la cola
                trabajo.estado = EstadoTrabajo.FALLIDO
                self._fijar_error(trabajo, f"No se pudo arrancar el proceso: {error!r}")
                trabajo.terminado = time.time()
                self._cerrojo.notify_all()
            self._encolar_estado(trabajo)

    def _arrancar(self, trabajo: _Trabajo) -> None:
        """Crea las tuberías y el proceso del trabajo y sus hilos.

        Raises:
            Exception: Lo que lance el arranque; entonces no queda nada abierto ni
                ningún proceso vivo (si el proceso llegó a arrancar, se mata).
        """
        lectura_mensajes, escritura_mensajes = self._contexto.Pipe(duplex=False)
        lectura_imagenes, escritura_imagenes = self._contexto.Pipe(duplex=False)
        lectura_ordenes, escritura_ordenes = self._contexto.Pipe(duplex=False)
        del_hijo = (escritura_mensajes, escritura_imagenes, lectura_ordenes)
        del_padre = (lectura_mensajes, lectura_imagenes, escritura_ordenes)
        proceso = None
        try:
            proceso = self._contexto.Process(
                target=ejecutar_en_proceso, name=f"trabajo-{trabajo.id}",
                args=(trabajo.tarea, trabajo.argumentos, *del_hijo))
            proceso.start()
            # Mientras no se recoja su final (join), el número del proceso es suyo: el
            # pidfd sigue apuntando a él aunque después el sistema reutilice ese número.
            pidfd = os.pidfd_open(proceso.pid) if hasattr(os, "pidfd_open") else None
        except BaseException:
            for extremo in (*del_hijo, *del_padre):
                extremo.close()
            if proceso is not None and proceso.pid is not None:
                # Arrancó pero no se puede vigilar: no se deja vivo sin control.
                proceso.kill()
                proceso.join()
                proceso.close()
            raise
        # Los extremos del hijo se cierran aquí: si el hijo muere, la lectura da EOFError.
        for extremo in del_hijo:
            extremo.close()
        trabajo.proceso = proceso
        trabajo.pidfd = pidfd
        trabajo.ordenes = queue.SimpleQueue()
        trabajo.estado = EstadoTrabajo.EN_MARCHA
        trabajo.iniciado = time.time()
        trabajo.hilo_imagenes = threading.Thread(
            target=self._leer_imagenes, args=(trabajo, lectura_imagenes),
            name=f"imagenes-{trabajo.id}", daemon=True)
        hilos = [trabajo.hilo_imagenes,
                 threading.Thread(target=self._escribir_ordenes,
                                  args=(trabajo.ordenes, escritura_ordenes),
                                  name=f"ordenes-{trabajo.id}", daemon=True),
                 threading.Thread(target=self._leer_mensajes, args=(trabajo, lectura_mensajes),
                                  name=f"mensajes-{trabajo.id}", daemon=True)]
        for hilo in hilos:
            hilo.start()

    @staticmethod
    def _escribir_ordenes(cola: queue.SimpleQueue[dict[str, Any] | None],
                          escritura: Connection) -> None:
        """Hilo de órdenes: pasa a la tubería las órdenes de la cola, en orden.

        Si la tubería está llena porque la tarea no lee, solo espera este hilo. Acaba
        con un None en la cola o cuando el proceso cierra su extremo.
        """
        try:
            while (orden := cola.get()) is not None:
                try:
                    escritura.send(orden)
                except OSError:
                    return  # el proceso ya no lee: las que quedan no llegarían
        finally:
            escritura.close()

    # --- Hilos de lectura ---------------------------------------------------

    def _leer_imagenes(self, trabajo: _Trabajo, lectura: Connection) -> None:
        """Guarda la última imagen del trabajo y avisa, hasta que el hijo cierra."""
        try:
            while True:
                try:
                    datos = lectura.recv_bytes()
                except (EOFError, OSError):
                    return
                with self._cerrojo:
                    trabajo.imagen = datos
                    self._encolar(trabajo, {"tipo": "imagen", "datos": datos})
        finally:
            lectura.close()

    def _leer_mensajes(self, trabajo: _Trabajo, lectura: Connection) -> None:
        """Recoge progreso y final del trabajo; al acabar, fija su estado y libera el hueco."""
        resultado: dict[str, Any] | None = None
        error: str | None = None
        try:
            while True:
                try:
                    clase, contenido = lectura.recv()
                except (EOFError, OSError):
                    break
                if clase == "progreso":
                    with self._cerrojo:
                        trabajo.progresos += 1
                        if trabajo.solo_ultimo_progreso:
                            trabajo.progreso[:] = [contenido]
                        else:
                            trabajo.progreso.append(contenido)
                        self._encolar(trabajo, {"tipo": "progreso", "medidas": contenido})
                elif clase == "evento":
                    with self._cerrojo:
                        trabajo.propios.append(contenido)
                        self._encolar(trabajo, contenido)
                elif clase == "resultado":
                    resultado = contenido
                elif clase == "error":
                    error = contenido
        finally:
            lectura.close()
        proceso = trabajo.proceso
        try:
            proceso.join(ESPERA_TERMINAR)
            if proceso.is_alive():
                with self._cerrojo:
                    try:
                        self._senal_segura(trabajo, signal.SIGKILL)
                    except ProcessLookupError:
                        pass  # acabó entre is_alive y la señal (p. ej., lo mató cerrar)
                proceso.join()
            # La última imagen antes que el estado final: quien sigue el trabajo la
            # recibe antes de que se cierre la conexión.
            # Sin límite de tiempo: muerto el proceso, su extremo está cerrado y el hilo
            # acaba en cuanto lee lo que quedaba.
            if trabajo.hilo_imagenes is not None:
                trabajo.hilo_imagenes.join()
        finally:
            with self._cerrojo:
                self._finalizar(trabajo, resultado, error)
            self._llamar_al_cancelar(trabajo)

    def _finalizar(self, trabajo: _Trabajo, resultado: dict[str, Any] | None,
                   error: str | None) -> None:
        """Fija el estado final, libera el hueco y avisa. Con el cerrojo tomado."""
        try:
            if trabajo.pidfd is not None:
                os.close(trabajo.pidfd)
                trabajo.pidfd = None
            # Ya recogido (join): se liberan sus descriptores, que si no quedan abiertos
            # mientras viva el servidor.
            trabajo.codigo_salida = trabajo.proceso.exitcode
            trabajo.proceso.close()
            trabajo.proceso = None
            if trabajo.cancelado:
                trabajo.estado = EstadoTrabajo.CANCELADO
            elif resultado is not None:
                trabajo.estado, trabajo.resultado = EstadoTrabajo.TERMINADO, resultado
            else:
                trabajo.estado = EstadoTrabajo.FALLIDO
                self._fijar_error(trabajo, error or (
                    "El proceso terminó sin resultado (código de salida "
                    f"{trabajo.codigo_salida}; negativo si lo mató una señal, por "
                    "ejemplo por falta de memoria)"))
            trabajo.terminado = time.time()
            trabajo.ordenes.put(None)  # el hilo de órdenes termina
            self._apuntar_al_cancelar(trabajo)
            self._encolar_estado(trabajo)
            if not self._cerrado:
                self._lanzar_pendientes()
        finally:
            self._cerrojo.notify_all()

    # --- Control ------------------------------------------------------------

    def pausar(self, id_trabajo: str) -> dict[str, Any]:
        """Detiene el proceso (SIGSTOP). Sigue ocupando su hueco.

        Raises:
            TrabajoDesconocido: Si no existe.
            OperacionNoValida: Si no está en marcha.
        """
        return self._senal(id_trabajo, EstadoTrabajo.EN_MARCHA, signal.SIGSTOP,
                           EstadoTrabajo.PAUSADO, "pausar")

    def reanudar(self, id_trabajo: str) -> dict[str, Any]:
        """Reanuda un proceso en pausa (SIGCONT), donde estaba.

        Raises:
            TrabajoDesconocido: Si no existe.
            OperacionNoValida: Si no está en pausa.
        """
        return self._senal(id_trabajo, EstadoTrabajo.PAUSADO, signal.SIGCONT,
                           EstadoTrabajo.EN_MARCHA, "reanudar")

    @staticmethod
    def _senal_segura(trabajo: _Trabajo, senal: int) -> None:
        """Manda la señal al proceso del trabajo por su pidfd. Con el cerrojo tomado.

        Raises:
            ProcessLookupError: Si el proceso ya ha terminado.
        """
        if trabajo.pidfd is not None:
            signal.pidfd_send_signal(trabajo.pidfd, senal)
        elif trabajo.estado in ESTADOS_FINALES or trabajo.proceso is None:
            raise ProcessLookupError("el proceso ya ha terminado")
        else:  # sin pidfd (fuera de Linux): por su número
            os.kill(trabajo.proceso.pid, senal)

    def _senal(self, id_trabajo: str, desde: EstadoTrabajo, senal: int,
               hacia: EstadoTrabajo, accion: str) -> dict[str, Any]:
        """Envía la señal si el trabajo está en el estado desde y pasa a hacia."""
        with self._cerrojo:
            trabajo = self._buscar(id_trabajo)
            if trabajo.estado is not desde or trabajo.cancelado:
                raise OperacionNoValida(f"No se puede {accion} un trabajo "
                                        f"{trabajo.estado.value}")
            try:
                self._senal_segura(trabajo, senal)
            except ProcessLookupError:
                raise OperacionNoValida(f"No se puede {accion}: el proceso ya ha "
                                        "terminado") from None
            trabajo.estado = hacia
            self._encolar_estado(trabajo)
            return trabajo.describir()

    def enviar_orden(self, id_trabajo: str, orden: Mapping[str, Any],
                     reanudar: bool = False) -> None:
        """Manda una orden al trabajo, que la lee entre pasos (CanalTrabajo.ordenes).

        No espera nunca: la orden queda en la cola del trabajo y la escribe su hilo de
        órdenes. Si está en pausa, la orden espera hasta que se reanude; con
        ``reanudar``, el trabajo se reanuda a la vez (lo usa ``finalizar``: un trabajo
        en pausa no puede terminar).

        Raises:
            TrabajoDesconocido: Si no existe.
            OperacionNoValida: Si no está en marcha ni en pausa.
            ValueError: Si la orden no es un diccionario.
        """
        if not isinstance(orden, Mapping):
            raise ValueError("La orden debe ser un diccionario")
        with self._cerrojo:
            trabajo = self._buscar(id_trabajo)
            if trabajo.estado not in ESTADOS_VIVOS or trabajo.cancelado:
                raise OperacionNoValida(f"No se puede mandar una orden a un trabajo "
                                        f"{trabajo.estado.value}")
            trabajo.ordenes.put(dict(orden))
            if reanudar and trabajo.estado is EstadoTrabajo.PAUSADO:
                try:
                    self._senal_segura(trabajo, signal.SIGCONT)
                except ProcessLookupError:
                    return  # ya estaba acabando: su hilo de mensajes fija el final
                trabajo.estado = EstadoTrabajo.EN_MARCHA
                self._encolar_estado(trabajo)

    def cancelar(self, id_trabajo: str) -> dict[str, Any]:
        """Cancela el trabajo sin guardar nada: lo quita de la cola o termina su proceso.

        Raises:
            TrabajoDesconocido: Si no existe.
            OperacionNoValida: Si ya había terminado, fallado o se había cancelado.
        """
        with self._cerrojo:
            trabajo = self._buscar(id_trabajo)
            if trabajo.estado in ESTADOS_FINALES or trabajo.cancelado:
                raise OperacionNoValida(f"No se puede cancelar un trabajo "
                                        f"{trabajo.estado.value}")
            trabajo.cancelado = trabajo.cancelado_por_usuario = True
            en_cola = trabajo.estado is EstadoTrabajo.EN_COLA
            if en_cola:
                self._cola.remove(trabajo.id)
                trabajo.estado = EstadoTrabajo.CANCELADO
                trabajo.terminado = time.time()
                self._apuntar_al_cancelar(trabajo)
                self._encolar_estado(trabajo)
                self._cerrojo.notify_all()
            else:
                # El hilo de mensajes fija CANCELADO (y avisa) al ver morir el proceso, y
                # llama a al_cancelar.
                self._terminar_proceso(trabajo)
            descripcion = trabajo.describir()
        if en_cola:
            self._llamar_al_cancelar(trabajo)
        return descripcion

    @staticmethod
    def _toca_al_cancelar(trabajo: _Trabajo) -> bool:
        """Si hay que llamar a al_cancelar: lo canceló el usuario y tiene una."""
        return trabajo.cancelado_por_usuario and trabajo.al_cancelar is not None

    def _apuntar_al_cancelar(self, trabajo: _Trabajo) -> None:
        """Al fijar el estado final, apunta su al_cancelar como pendiente (para cerrar).

        Con el cerrojo tomado, en el mismo momento en que el trabajo pasa a final: así
        cerrar, que espera a que todos lo sean, ve también lo que queda por llamar.
        """
        if self._toca_al_cancelar(trabajo):
            self._al_cancelar_pendientes += 1

    def _llamar_al_cancelar(self, trabajo: _Trabajo) -> None:
        """Llama a al_cancelar si el usuario canceló el trabajo, que ya ha terminado.

        Se llama sin el cerrojo tomado, porque puede tardar (por ejemplo, borrar una
        carpeta), y una sola vez: desde cancelar si estaba en la cola o desde el hilo de
        mensajes tras fijar su estado final (con cancelado_por_usuario, CANCELADO). Al
        acabar, deja de estar pendiente.
        """
        if not self._toca_al_cancelar(trabajo):
            return
        try:
            trabajo.al_cancelar()
        except Exception:  # noqa: BLE001 - no debe tumbar el gestor
            pass
        finally:
            with self._cerrojo:
                self._al_cancelar_pendientes -= 1
                self._cerrojo.notify_all()

    def _terminar_proceso(self, trabajo: _Trabajo) -> None:
        """Termina el proceso (SIGTERM) y lo mata si sigue vivo tras ESPERA_TERMINAR.

        Si está en pausa, primero lo reanuda para que reciba SIGTERM. Con el cerrojo
        tomado.
        """
        try:
            if trabajo.estado is EstadoTrabajo.PAUSADO:
                self._senal_segura(trabajo, signal.SIGCONT)
            self._senal_segura(trabajo, signal.SIGTERM)
        except ProcessLookupError:
            return
        temporizador = threading.Timer(ESPERA_TERMINAR, self._matar_si_sigue, (trabajo,))
        temporizador.daemon = True
        temporizador.start()

    def _matar_si_sigue(self, trabajo: _Trabajo) -> None:
        """SIGKILL al proceso si todavía no ha terminado (por ejemplo, si ignora SIGTERM)."""
        with self._cerrojo:
            if trabajo.estado in ESTADOS_FINALES:
                return
            try:
                self._senal_segura(trabajo, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def cerrar(self, timeout: float = ESPERA_TERMINAR * 2) -> None:
        """Cancela todo (cola y procesos) y espera a que terminen. Al parar la API.

        Los procesos que siguen vivos al acabar el plazo se matan (SIGKILL) y se
        espera a que el sistema los recoja: al volver no queda ningún hijo vivo.

        También espera a los al_cancelar de lo que el usuario canceló justo antes, pero
        como mucho ``ESPERA_TERMINAR * 2`` segundos: no promete completarlos, para que un
        al_cancelar colgado no impida apagar. Lo que quede a medias (por ejemplo, la
        carpeta de un entrenamiento cancelado) se trata como si no se hubiera cancelado
        (sale como cortado y se descarta a mano).

        Args:
            timeout: Segundos como mucho para esperar a que terminen por las buenas.
        """
        with self._cerrojo:
            self._cerrado = True
            pendientes = [t for t in self._trabajos.values() if t.estado not in ESTADOS_FINALES]
            for trabajo in pendientes:
                trabajo.cancelado = True
                if trabajo.estado is EstadoTrabajo.EN_COLA:
                    trabajo.estado = EstadoTrabajo.CANCELADO
                    trabajo.terminado = time.time()
                    self._encolar_estado(trabajo)
                else:
                    self._terminar_proceso(trabajo)
            self._cola.clear()
            self._cerrojo.notify_all()
            acabados = self._cerrojo.wait_for(
                lambda: all(t.estado in ESTADOS_FINALES for t in pendientes), timeout)
            if not acabados:
                for trabajo in pendientes:
                    if trabajo.estado not in ESTADOS_FINALES:
                        try:
                            self._senal_segura(trabajo, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                # El hilo de mensajes de cada uno lo recoge (join) y fija su final; un
                # trabajo final ya no tiene proceso.
                self._cerrojo.wait_for(
                    lambda: all(t.estado in ESTADOS_FINALES for t in pendientes),
                    ESPERA_TERMINAR * 2)
            # Los al_cancelar de lo que canceló el usuario (por ejemplo, borrar su carpeta
            # de checkpoints): si no, el proceso de la API podría salir a medias. Con
            # límite (ver el docstring): borrar un checkpoint tarda milisegundos.
            self._cerrojo.wait_for(lambda: self._al_cancelar_pendientes == 0,
                                   ESPERA_TERMINAR * 2)
            # El repartidor termina después de repartir lo que ya estaba en la cola.
            self._eventos.put(None)
