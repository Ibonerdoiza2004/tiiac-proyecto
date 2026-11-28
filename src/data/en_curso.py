"""Carpetas de los entrenamientos del dashboard en curso, sin PyTorch.

Cada entrenamiento lanzado desde el dashboard tiene su carpeta dentro de
``<biblioteca>/.en_curso/`` (CARPETA_EN_CURSO en src/data/biblioteca.py), que crea la
ruta al encolarlo, con ``argumentos.json``: el método y los argumentos con los que
empezó, para listar los cortados y relanzarlos tal cual. El trabajador guarda ahí
también sus checkpoints (src/training/checkpoints.py, que sí usa PyTorch).

Aquí está lo que necesita también la API, que no carga PyTorch ni src/training:
escribir y leer ``argumentos.json``, reservar la carpeta mientras un entrenamiento la
usa (en_uso), saber si otro la tiene reservada (ocupada) y borrarla.
"""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

from src.utils.archivos import turno_exclusivo

ARCHIVO_ARGUMENTOS = "argumentos.json"
# Lo escribe y lo lee src/training/checkpoints.py; aquí solo se mira si existe.
ARCHIVO_CHECKPOINT = "checkpoint.pt"
ARCHIVO_EN_USO = ".en_uso"


class CarpetaOcupada(ValueError):
    """Otro entrenamiento está usando la carpeta de checkpoints."""


@contextmanager
def en_uso(carpeta: Path) -> Iterator[None]:
    """Reserva la carpeta de un entrenamiento mientras dura el bloque, sin esperar.

    La crea si no existe. El cerrojo se suelta al salir del bloque, también si algo
    falla, y si el proceso muere.

    Raises:
        CarpetaOcupada: Si otro entrenamiento (otro proceso u otro hilo) la está usando.
    """
    carpeta = Path(carpeta)
    with ExitStack() as pila:
        try:
            pila.enter_context(turno_exclusivo(carpeta / ARCHIVO_EN_USO, esperar=False))
        except BlockingIOError:
            raise CarpetaOcupada(f"Ya hay un entrenamiento usando {carpeta}: espera a que "
                                 "termine") from None
        yield


def ocupada(carpeta: Path) -> bool:
    """Indica si algún entrenamiento tiene reservada la carpeta (en_uso), sin esperar.

    Un proceso pausado (SIGSTOP) sigue teniéndola reservada.
    """
    try:
        with en_uso(carpeta):
            return False
    except CarpetaOcupada:
        return True


def escribir_argumentos(carpeta: Path, metodo: str, argumentos: dict[str, Any]) -> None:
    """Escribe argumentos.json, creando la carpeta si hace falta.

    Se escribe en un temporal que se renombra al final, así que un corte a mitad no
    deja un archivo a medias.

    Args:
        carpeta: Carpeta del entrenamiento.
        metodo: experto, gail o bc.
        argumentos: Argumentos del trabajador, ya en tipos de JSON.

    Raises:
        TypeError, ValueError: Si algún argumento no se puede pasar a JSON estricto
            (también NaN o infinito). Entonces no toca el archivo anterior.
    """
    carpeta = Path(carpeta)
    contenido = json.dumps({"metodo": metodo, "argumentos": argumentos}, ensure_ascii=False,
                           indent=2, allow_nan=False)
    carpeta.mkdir(parents=True, exist_ok=True)
    temporal = carpeta / f".{ARCHIVO_ARGUMENTOS}.tmp"
    temporal.write_text(contenido, encoding="utf-8")
    os.replace(temporal, carpeta / ARCHIVO_ARGUMENTOS)


def leer_argumentos(carpeta: Path) -> tuple[str, dict[str, Any]]:
    """Lee argumentos.json: el método y los argumentos.

    Raises:
        FileNotFoundError: Si la carpeta no tiene argumentos.json.
        ValueError: Si no es un argumentos.json válido.
    """
    carpeta = Path(carpeta)
    ruta = carpeta / ARCHIVO_ARGUMENTOS
    texto = ruta.read_text(encoding="utf-8")
    try:
        guardados = json.loads(texto)
    except ValueError as error:
        raise ValueError(f"{carpeta} no tiene un {ARCHIVO_ARGUMENTOS} válido: {error}") from error
    if (not isinstance(guardados, dict) or not isinstance(guardados.get("metodo"), str)
            or not isinstance(guardados.get("argumentos"), dict)):
        raise ValueError(f"{carpeta} no tiene un {ARCHIVO_ARGUMENTOS} válido: tiene que ser un "
                         "objeto con metodo (texto) y argumentos (objeto)")
    return guardados["metodo"], guardados["argumentos"]


def borrar_en_curso(carpeta: Path) -> None:
    """Borra la carpeta de un entrenamiento (nada si no existe)."""
    if Path(carpeta).exists():
        shutil.rmtree(carpeta)
