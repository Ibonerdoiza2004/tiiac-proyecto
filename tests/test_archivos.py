"""Tests de src/utils/archivos.py que no están en los de cada guardado: el cerrojo."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from src.utils.archivos import ocultar_rutas, turno_exclusivo

# Intenta coger el cerrojo sin esperar: sale con 0 si puede y con 1 si otro lo tiene.
INTENTAR = """
import fcntl, sys
with open(sys.argv[1], "a") as archivo:
    try:
        fcntl.flock(archivo, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        sys.exit(1)
"""


def _otro_proceso_puede(cerrojo: Path) -> bool:
    return subprocess.run([sys.executable, "-c", INTENTAR, str(cerrojo)],
                          timeout=30).returncode == 0


def test_mientras_dura_el_turno_otro_proceso_espera(tmp_path):
    cerrojo = tmp_path / "carpeta" / ".algo.lock"
    with turno_exclusivo(cerrojo):
        assert cerrojo.is_file()  # crea el archivo y su carpeta
        assert not _otro_proceso_puede(cerrojo)
    assert _otro_proceso_puede(cerrojo)


def test_si_falla_dentro_suelta_el_cerrojo(tmp_path):
    cerrojo = tmp_path / ".algo.lock"
    try:
        with turno_exclusivo(cerrojo):
            raise RuntimeError("falla")
    except RuntimeError:
        pass
    assert _otro_proceso_puede(cerrojo)


def test_sin_esperar_falla_si_otro_tiene_el_cerrojo(tmp_path):
    cerrojo = tmp_path / ".algo.lock"
    with turno_exclusivo(cerrojo, esperar=False):
        assert not _otro_proceso_puede(cerrojo)
        with pytest.raises(BlockingIOError):  # también desde el mismo proceso
            with turno_exclusivo(cerrojo, esperar=False):
                pass
    with turno_exclusivo(cerrojo, esperar=False):  # libre: entra
        pass
    assert _otro_proceso_puede(cerrojo)


def test_ocultar_rutas_cambia_las_rutas_enteras_y_la_mas_concreta_primero(tmp_path):
    proyecto = tmp_path / "proyecto"
    biblioteca = proyecto / "biblioteca"
    rutas = {proyecto: "<proyecto>", biblioteca: "<biblioteca>"}
    texto = (f"«{biblioteca}/.en_curso/a», {proyecto}/configs/x.yaml, {proyecto}, "
             f"{biblioteca}: y {biblioteca}.")
    assert ocultar_rutas(texto, rutas) == ("«<biblioteca>/.en_curso/a», <proyecto>/configs/"
                                           "x.yaml, <proyecto>, <biblioteca>: y <biblioteca>.")


@pytest.mark.parametrize("sufijo", ["x", "2", "_a", "-b", ".bak"])
def test_ocultar_rutas_no_cambia_otra_ruta_que_empieza_igual(tmp_path, sufijo):
    otra = f"{tmp_path / 'app'}{sufijo}/archivo"
    assert ocultar_rutas(f"en {otra}", {tmp_path / "app": "<app>"}) == f"en {otra}"


def test_ocultar_rutas_con_enlaces_y_rutas_relativas(tmp_path, monkeypatch):
    (tmp_path / "real").mkdir()
    (tmp_path / "enlace").symlink_to(tmp_path / "real")
    # La ruta dada y la resuelta; con el enlace «enlace» → «real», las dos.
    assert ocultar_rutas(f"{tmp_path / 'enlace'}/a y {tmp_path / 'real'}/b",
                         {tmp_path / "enlace": "<b>"}) == "<b>/a y <b>/b"
    # Una relativa solo se cambia resuelta: tal cual sería una palabra del mensaje.
    monkeypatch.chdir(tmp_path)
    assert ocultar_rutas(f"la biblioteca en {tmp_path / 'biblioteca'}/x",
                         {Path("biblioteca"): "<b>"}) == "la biblioteca en <b>/x"


def test_ocultar_rutas_sin_rutas_o_con_la_raiz_no_cambia_nada(tmp_path):
    texto = f"error en {tmp_path}/a, /b, 1/2 y la raíz / sola"
    assert ocultar_rutas(texto, {}) == texto
    assert ocultar_rutas(texto, {Path("/"): "<raiz>"}) == texto
