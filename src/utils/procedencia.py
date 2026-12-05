"""Metadatos reproducibles sobre el código, las versiones y el hardware."""

from __future__ import annotations

import os
import platform
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import sb3_contrib
import stable_baselines3
import torch

# Segundos que se espera a cada orden de git, para no bloquear el guardado si se cuelga.
ESPERA_GIT = 10

# Variables de entorno con el estado de git cuando no hay repositorio. La imagen de Docker
# no lleva .git: el commit y si había cambios se fijan al construirla (Dockerfile).
VARIABLE_COMMIT = "TIIAC_COMMIT"
VARIABLE_CAMBIOS = "TIIAC_CAMBIOS_SIN_COMMIT"
_COMMIT = re.compile(r"[0-9a-f]{40}")
_CAMBIOS = {"true": True, "false": False}


def estado_git() -> dict[str, Any]:
    """Devuelve el commit del repositorio y si había cambios sin commit.

    Primero pregunta a git. Si git no está disponible o esta carpeta no es un
    repositorio (como dentro de la imagen de Docker), usa las variables de entorno
    VARIABLE_COMMIT (40 caracteres hexadecimales en minúscula) y VARIABLE_CAMBIOS
    («true» o «false»). Si tampoco valen, ambos valores son None en vez de fallar;
    con un commit válido y unos cambios que no se entienden, los cambios son None.
    """
    raiz = Path(__file__).resolve().parents[2]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=raiz, capture_output=True,
                                text=True, check=True, timeout=ESPERA_GIT).stdout.strip()
        cambios = subprocess.run(["git", "status", "--porcelain"], cwd=raiz,
                                 capture_output=True, text=True, check=True,
                                 timeout=ESPERA_GIT).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return estado_git_de_entorno()
    return {"commit": commit, "cambios_sin_commit": bool(cambios)}


def estado_git_de_entorno() -> dict[str, Any]:
    """Estado de git según las variables de entorno que fija la imagen de Docker.

    Returns:
        ``{"commit", "cambios_sin_commit"}``, con None en lo que no está o no vale.
    """
    commit = os.environ.get(VARIABLE_COMMIT, "").strip()
    if not _COMMIT.fullmatch(commit):
        return {"commit": None, "cambios_sin_commit": None}
    cambios = os.environ.get(VARIABLE_CAMBIOS, "").strip()
    return {"commit": commit, "cambios_sin_commit": _CAMBIOS.get(cambios)}


def avisar_estado_git(codigo: dict[str, Any]) -> None:
    """Avisa por la salida de errores si el resultado no se puede reproducir desde git.

    Es el aviso con el que terminan los scripts que guardan resultados: si no se
    pudo leer el commit, si había cambios sin commit al generarlos o si no se sabe.

    Args:
        codigo: Lo que devuelve estado_git (o lo que se guardó de él).
    """
    if codigo["commit"] is None:
        print("aviso: no se pudo leer el commit de git; los metadatos guardados no dicen con "
              "qué código se generó el resultado", file=sys.stderr)
    elif codigo["cambios_sin_commit"]:
        print("aviso: había cambios sin commit; el resultado no se puede reproducir exactamente "
              "desde el repositorio", file=sys.stderr)
    elif codigo["cambios_sin_commit"] is None:
        print("aviso: no se sabe si había cambios sin commit; puede que el resultado no se "
              "pueda reproducir exactamente desde el repositorio", file=sys.stderr)


def versiones_y_hardware() -> dict[str, Any]:
    """Devuelve versiones de librerías y descripción del hardware."""
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "stable_baselines3": stable_baselines3.__version__,
        "sb3_contrib": sb3_contrib.__version__,
        "gymnasium": gym.__version__,
        "plataforma": platform.platform(),
        "procesador": platform.processor() or platform.machine(),
        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
    }


def ruta_registrada(ruta: Path) -> str:
    """Devuelve una ruta relativa al directorio actual o solo su nombre."""
    try:
        return ruta.resolve().relative_to(Path.cwd().resolve()).as_posix()
    except ValueError:
        return ruta.name


def a_json(valor: object) -> object:
    """Convierte escalares de NumPy a tipos de Python, para usarla como default de json.dumps.

    Raises:
        TypeError: Si el valor no se puede convertir, como hace json por defecto.
    """
    if isinstance(valor, (np.integer, np.floating, np.bool_)):
        return valor.item()
    raise TypeError(f"{type(valor).__name__} no se puede guardar en JSON")
