"""Partidas de una sesión de jugar o de ver al experto que esperan a guardarse.

Al finalizar una sesión, el trabajador escribe todas sus partidas en
``<biblioteca>/.sesiones/<id de la sesión>/partidas.npz`` (CARPETA_SESIONES en
src/data/biblioteca.py; el id lo elige la ruta que crea la sesión, con la forma de los
de los trabajos) y termina: así deja libre su núcleo mientras el usuario las
revisa. Guardar (guardar_sesion) coge las elegidas, enteras, y las añade a la
biblioteca como un conjunto de demostraciones; después, la carpeta se borra. Lo que no
se guarda se borra al descartar la sesión o al arrancar la API (limpiar_sesiones).

El archivo temporal ya lleva los metadatos con los que se guardará: los de una sesión
a mano son de fuente «humano» (metadatos_humanos, con la semilla de cada partida); los
de «Ver agente», los del experto de la E1 más un apartado ``sesion`` con la fecha y la
semilla de cada partida. Al guardar solo unas, se quedan solo sus entradas.

La API usa este módulo y no debe cargar PyTorch al arrancar: las demostraciones (que lo
cargan) se importan dentro de las funciones que leen o escriben partidas.
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from typing import TYPE_CHECKING

from gymnasium import spaces

from src.data.biblioteca import CARPETA_SESIONES, agregar_nuevo
from src.utils.archivos import escribir_carpeta_nueva, turno_exclusivo

if TYPE_CHECKING:
    from src.data.tipos import Trayectoria

ARCHIVO_PARTIDAS = "partidas.npz"
# Cerrojo dentro de la carpeta de la sesión: dos «Guardar» a la vez no guardan dos veces.
ARCHIVO_GUARDANDO = ".guardando"
# Ids de sesión: uuid4 en hexadecimal, como los de los trabajos del gestor; solo esos
# nombran carpetas.
_ID_SESION = re.compile(r"^[0-9a-f]{32}$")
SIN_PARTIDAS = ("Esta sesión no tiene partidas esperando a guardarse: ya se guardaron o se "
                "descartaron")


class SesionNoDisponible(ValueError):
    """La sesión no tiene partidas esperando (ya se guardaron, se descartaron o no
    llegó a terminar ninguna) o se está guardando a la vez."""


def carpeta_sesion(raiz: Path, id_sesion: str) -> Path:
    """Carpeta de las partidas de una sesión dentro de la biblioteca.

    Raises:
        ValueError: Si el id no tiene la forma de un id de sesión (así no se sale de la
            carpeta de sesiones).
    """
    if not isinstance(id_sesion, str) or not _ID_SESION.match(id_sesion):
        raise ValueError(f"No es el id de una sesión: {id_sesion!r}")
    return Path(raiz) / CARPETA_SESIONES / id_sesion


def metadatos_humanos(gym: str, fecha: str, semillas: Mapping[int, int]) -> dict[str, Any]:
    """Metadatos de unas partidas jugadas a mano (fuente «humano»).

    Args:
        gym: Id de Gymnasium del entorno.
        fecha: Fecha de la sesión (ISO 8601).
        semillas: Semilla con la que empezó cada partida, por su id_episodio.

    Returns:
        Los metadatos, con una entrada ``{id_episodio, semilla}`` por partida, en orden.
    """
    return {"fuente": "humano", "entorno": gym, "fecha": fecha,
            "partidas": [{"id_episodio": int(i), "semilla": int(semillas[i])}
                         for i in sorted(semillas)]}


def escribir_sesion(raiz: Path, id_sesion: str, partidas: Sequence[Trayectoria],
                    metadatos: Mapping[str, Any], espacio_observacion: spaces.Space,
                    espacio_accion: spaces.Space) -> Path:
    """Escribe las partidas de una sesión terminada, a la espera de guardarse.

    Se escriben enteras o nada (escribir_carpeta_nueva) y se validan como cualquier
    demostración (guardar_demostraciones), así que guardar después no puede fallar por
    el formato.

    Args:
        raiz: Carpeta de la biblioteca.
        id_sesion: Id de la carpeta de la sesión.
        partidas: Las partidas terminadas, con id_episodio su índice en la sesión.
        metadatos: Los de metadatos_humanos o los del experto con el apartado ``sesion``.
        espacio_observacion: Espacio de observación del entorno.
        espacio_accion: Espacio de acción del entorno.

    Returns:
        La ruta del archivo.

    Raises:
        ValueError: Si las partidas, los metadatos o el id no valen.
        FileExistsError: Si la sesión ya tenía partidas escritas.
    """
    from src.data.demostraciones import guardar_demostraciones

    carpeta = carpeta_sesion(raiz, id_sesion)
    escribir_carpeta_nueva(carpeta, lambda temporal: guardar_demostraciones(
        temporal / ARCHIVO_PARTIDAS, partidas, metadatos, espacio_observacion,
        espacio_accion))
    return carpeta / ARCHIVO_PARTIDAS


def _solo_estas(metadatos: Mapping[str, Any], ids: set[int]) -> dict[str, Any]:
    """Los metadatos con solo las entradas por partida de las elegidas."""
    copia = dict(metadatos)
    if "partidas" in copia:  # humano
        copia["partidas"] = [p for p in copia["partidas"] if p["id_episodio"] in ids]
    if "sesion" in copia:  # experto
        sesion = dict(copia["sesion"])
        sesion["partidas"] = [p for p in sesion["partidas"] if p["id_episodio"] in ids]
        copia["sesion"] = sesion
    return copia


def guardar_sesion(raiz: Path, id_sesion: str, entorno: str, indices: Sequence[int],
                   nombre: str, espacio_observacion: spaces.Space,
                   espacio_accion: spaces.Space) -> dict[str, Any]:
    """Guarda en la biblioteca las partidas elegidas de una sesión y borra las demás.

    Las partidas van enteras y conservan su índice en la sesión como id_episodio. El
    conjunto nuevo tiene origen «dashboard» y la fuente de sus metadatos (humano o
    experto). Dos llamadas a la vez con la misma sesión no guardan dos veces: la
    segunda falla.

    Args:
        raiz: Carpeta de la biblioteca.
        id_sesion: Id de la carpeta de la sesión.
        entorno: Clave del entorno (cartpole, mountaincar…).
        indices: Índices de las partidas elegidas, sin repetir.
        nombre: Nombre del conjunto para el usuario.
        espacio_observacion: Espacio de observación del entorno.
        espacio_accion: Espacio de acción del entorno.

    Returns:
        ``{"id", "nombre", "partidas", "pares"}`` del conjunto nuevo
        (ResultadoGuardadoApi).

    Raises:
        SesionNoDisponible: Si la sesión no tiene partidas esperando (ya se guardaron o
            se descartaron, también mientras se guardaba) o se está guardando a la vez.
        ValueError: Si algún índice no es de una de sus partidas.
    """
    from src.data.demostraciones import (ARCHIVO_DEMOSTRACIONES, cargar_demostraciones,
                                         fuente_demostraciones, guardar_demostraciones)

    carpeta = carpeta_sesion(raiz, id_sesion)
    archivo = carpeta / ARCHIVO_PARTIDAS
    if not archivo.is_file():
        raise SesionNoDisponible(SIN_PARTIDAS)
    try:
        with turno_exclusivo(carpeta / ARCHIVO_GUARDANDO, esperar=False):
            if not archivo.is_file():
                # Otro la guardó o la descartó justo antes, y el cerrojo ha vuelto a crear
                # la carpeta: se quita.
                borrar_sesion(raiz, id_sesion)
                raise SesionNoDisponible(SIN_PARTIDAS)
            try:
                partidas, metadatos = cargar_demostraciones(archivo, espacio_observacion,
                                                            espacio_accion)
            except FileNotFoundError:  # descartada mientras se leía
                raise SesionNoDisponible(SIN_PARTIDAS) from None
            por_id = {p.id_episodio: p for p in partidas}
            faltan = sorted(set(indices) - por_id.keys())
            if faltan:
                raise ValueError(f"Las partidas {faltan} no son de esta sesión: tiene "
                                 f"{sorted(por_id)}")
            ids = set(int(i) for i in indices)
            elegidas = [por_id[i] for i in sorted(ids)]
            elegidos = _solo_estas(metadatos, ids)
            ficha = agregar_nuevo(
                Path(raiz), entorno, "demostraciones", nombre, "dashboard",
                lambda destino: guardar_demostraciones(
                    destino / ARCHIVO_DEMOSTRACIONES, elegidas, elegidos, espacio_observacion,
                    espacio_accion),
                fuente=fuente_demostraciones(elegidos))
            borrar_sesion(raiz, id_sesion)
    except BlockingIOError:
        raise SesionNoDisponible("Esta sesión ya se está guardando") from None
    return {"id": ficha["id"], "nombre": ficha["nombre"], "partidas": len(elegidas),
            "pares": sum(p.numero_pasos for p in elegidas)}


def borrar_sesion(raiz: Path, id_sesion: str) -> None:
    """Borra las partidas de una sesión (nada si no tiene, también si otro las acaba de
    borrar)."""
    try:
        shutil.rmtree(carpeta_sesion(raiz, id_sesion))
    except FileNotFoundError:
        pass


def limpiar_sesiones(raiz: Path) -> None:
    """Borra las partidas de todas las sesiones sin guardar. Al arrancar la API: ninguna
    sesión sobrevive a un reinicio, porque el gestor de trabajos vive en memoria."""
    carpeta = Path(raiz) / CARPETA_SESIONES
    if carpeta.exists():
        shutil.rmtree(carpeta)
