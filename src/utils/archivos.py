"""Escritura de resultados sin sobrescribir y sin dejar nada a medias.

Lo usan todos los guardados del proyecto (experto, demostraciones, BC, GAIL y
evaluación): comprueban antes de entrenar que la salida está libre y escriben
en un temporal que solo se renombra al final, así que un fallo o un Ctrl+C no
deja una carpeta ni un archivo incompletos.

También ocultar_rutas, que quita las rutas del servidor de los mensajes que llegan
al navegador.
"""

from __future__ import annotations

import fcntl
import os
import re
import shutil
import tempfile
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path


# Lo que sigue a una ruta dentro del nombre de otra: /app no está en /application, /app-2
# ni /app.bak. Un punto final sí cierra la ruta (fin de frase).
_SIGUE_EL_NOMBRE = r"(?![\w-]|\.\w)"


def ocultar_rutas(texto: str, rutas: Mapping[str | Path, str]) -> str:
    """Cambia en un texto las rutas del servidor por un nombre, como ``<biblioteca>``.

    Para los mensajes que llegan al navegador: las rutas del servidor no salen de él.
    Cada ruta se busca resuelta (sin enlaces ni partes relativas) y, si es absoluta,
    también tal como se dio; va primero la más larga, así que una carpeta dentro de
    otra se nombra por la más concreta. Solo cuenta la ruta entera: /app no se cambia
    dentro de /application. Una relativa no se busca tal cual, porque sería una palabra
    cualquiera del mensaje, y la raíz del sistema (/) se ignora.

    Args:
        texto: Mensaje.
        rutas: Cada ruta con el nombre que la sustituye.

    Returns:
        El mensaje con las rutas cambiadas.
    """
    cambios: dict[str, str] = {}
    for ruta, nombre in rutas.items():
        ruta = Path(ruta)
        formas = [ruta.resolve()] + ([ruta] if ruta.is_absolute() else [])
        for forma in formas:
            if len(forma.parts) > 1:
                cambios.setdefault(str(forma), nombre)
    for forma in sorted(cambios, key=len, reverse=True):
        texto = re.sub(re.escape(forma) + _SIGUE_EL_NOMBRE,
                       lambda _, nombre=cambios[forma]: nombre, texto)
    return texto


@contextmanager
def turno_exclusivo(cerrojo: Path, esperar: bool = True) -> Iterator[None]:
    """Espera a que ningún otro proceso tenga el cerrojo y lo retiene mientras dura.

    Usa ``fcntl.flock`` sobre el archivo cerrojo (lo crea si no existe, con su
    carpeta): dos procesos que piden el mismo cerrojo se turnan. Se suelta al cerrar el
    archivo, también si algo falla dentro o el proceso muere. Vale también entre hilos
    de un mismo proceso: cada llamada abre el archivo por su cuenta.

    Args:
        cerrojo: Archivo que hace de cerrojo.
        esperar: Con False no espera: si otro tiene el cerrojo, falla al momento.

    Raises:
        BlockingIOError: Sin esperar, si otro tiene el cerrojo.
    """
    cerrojo = Path(cerrojo)
    cerrojo.parent.mkdir(parents=True, exist_ok=True)
    with cerrojo.open("a", encoding="utf-8") as archivo:
        fcntl.flock(archivo, fcntl.LOCK_EX if esperar else fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def marca_de_tiempo() -> str:
    """Fecha y hora actuales como AAAAMMDD-HHMMSS: el nombre de las salidas por defecto."""
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def comprobar_directorio_libre(directorio: Path) -> Path:
    """Comprueba que se puede guardar en directorio sin sobrescribir nada.

    Vale si no existe o si es una carpeta vacía. Conviene llamarla antes de
    entrenar, para no perder un entrenamiento largo al guardar.

    Returns:
        El directorio como Path.

    Raises:
        FileExistsError: Si existe como archivo o es una carpeta con archivos.
    """
    directorio = Path(directorio)
    if directorio.exists() and (not directorio.is_dir() or any(directorio.iterdir())):
        raise FileExistsError(f"{directorio} ya existe con contenido; no se sobrescribe")
    return directorio


def escribir_carpeta_nueva(directorio: Path, escribir: Callable[[Path], None]) -> None:
    """Escribe una carpeta de resultados entera o nada: nunca la deja a medias.

    escribir(temporal) crea los archivos en una carpeta temporal junto a
    directorio, que después se renombra a directorio (en el mismo sistema de
    archivos, el cambio de nombre es inmediato). Si escribir falla, también por
    Ctrl+C, la temporal se borra y directorio queda como estaba, así que se puede
    volver a guardar ahí. Comprueba antes, como comprobar_directorio_libre, que
    directorio no existe o está vacía.

    Raises:
        FileExistsError: Si directorio existe con contenido, antes o al terminar.
        Lo que lance escribir.
    """
    directorio = comprobar_directorio_libre(directorio)
    directorio.parent.mkdir(parents=True, exist_ok=True)
    temporal = Path(tempfile.mkdtemp(prefix=f".{directorio.name}.", suffix=".tmp",
                                     dir=directorio.parent))
    try:
        escribir(temporal)
        # Una carpeta vacía ya creada se sustituye; con contenido, no.
        comprobar_directorio_libre(directorio)
        if directorio.exists():
            directorio.rmdir()
        temporal.rename(directorio)
    except BaseException:
        shutil.rmtree(temporal, ignore_errors=True)
        raise


def escribir_archivo_nuevo(ruta: Path, escribir: Callable[[Path], None]) -> None:
    """Escribe un archivo entero o nada, sin sobrescribir uno que ya exista.

    Como escribir_carpeta_nueva, pero para un solo archivo: escribir(temporal)
    lo crea en un temporal junto a ruta, que se renombra al final. Si escribir
    falla, también por Ctrl+C, el temporal se borra. Se crean las carpetas
    necesarias.

    Raises:
        FileExistsError: Si ruta ya existe, antes o al terminar.
        Lo que lance escribir.
    """
    ruta = Path(ruta)
    if ruta.exists():
        raise FileExistsError(f"{ruta} ya existe; no se sobrescribe")
    ruta.parent.mkdir(parents=True, exist_ok=True)
    descriptor, nombre = tempfile.mkstemp(prefix=f".{ruta.name}.", suffix=".tmp",
                                          dir=ruta.parent)
    os.close(descriptor)
    temporal = Path(nombre)
    try:
        escribir(temporal)
        if ruta.exists():
            raise FileExistsError(f"{ruta} ya existe; no se sobrescribe")
        temporal.rename(ruta)
    except BaseException:
        temporal.unlink(missing_ok=True)
        raise
