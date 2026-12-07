"""Configuración común de los tests."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

# Sin pantalla (el CI, una sesión SSH), MuJoCo intenta abrir una ventana con GLFW al
# dibujar y aborta el proceso entero: los tests dibujan con EGL de Mesa, que no necesita
# pantalla (en el CI se instalan sus librerías). Va antes de importar nada que cargue
# MuJoCo, y los procesos hijos del gestor lo heredan. Quien ya fije MUJOCO_GL manda.
if not os.environ.get("DISPLAY") and not os.environ.get("WAYLAND_DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")

from src.app import estado_wandb  # noqa: E402 - después de elegir cómo dibuja MuJoCo


RAIZ = Path(__file__).resolve().parents[1]
# La biblioteca local del dashboard (aplicativo.biblioteca de configs/default.yaml).
BIBLIOTECA_LOCAL = RAIZ / "biblioteca"


def foto_de_carpeta(carpeta: Path) -> dict[str, tuple[int, int]] | None:
    """Cada archivo y carpeta bajo `carpeta`, con su tamaño y su fecha; None si no existe."""
    if not carpeta.exists():
        return None
    foto = {}
    for ruta in sorted(carpeta.rglob("*")):
        estado = ruta.lstat()
        foto[str(ruta.relative_to(carpeta))] = (estado.st_size, estado.st_mtime_ns)
    return foto


@pytest.fixture(scope="session", autouse=True)
def biblioteca_local_intacta() -> Iterator[None]:
    """Falla si la suite crea, cambia o borra algo en la biblioteca local.

    Los tests trabajan con bibliotecas temporales. Antes, unos tests de W&B creaban la
    app con configs/ tal cual y cada pasada dejaba tres entrenamientos cortados en
    biblioteca/.en_curso; crear la app también borra las sesiones sin guardar. Si el
    dashboard está en marcha contra esa biblioteca mientras pasan los tests, esto puede
    fallar por lo que haga el dashboard.
    """
    antes = foto_de_carpeta(BIBLIOTECA_LOCAL)
    yield
    despues = foto_de_carpeta(BIBLIOTECA_LOCAL)
    if despues != antes:
        antes, despues = antes or {}, despues or {}
        cambios = sorted(set(antes) ^ set(despues)
                         | {r for r in set(antes) & set(despues) if antes[r] != despues[r]})
        pytest.fail(f"los tests han tocado la biblioteca local {BIBLIOTECA_LOCAL}: "
                    f"{cambios[:10]}")


@pytest.fixture(autouse=True)
def sin_red_de_wandb(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ningún test comprueba la sesión de W&B contra el servidor.

    La API la comprueba al arrancar; en los tests, la comprobación por defecto dice que
    no está disponible sin tocar la red. Los tests de W&B pasan su propia comprobación.
    """
    monkeypatch.setattr(estado_wandb, "comprobar_sesion_wandb",
                        lambda: "en los tests no se comprueba W&B")
