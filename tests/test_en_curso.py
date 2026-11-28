"""Tests de las carpetas de los entrenamientos en curso (src/data/en_curso.py)."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

from src.data.en_curso import (ARCHIVO_ARGUMENTOS, ARCHIVO_EN_USO, CarpetaOcupada,
                               borrar_en_curso, crear_carpeta_nueva, en_uso,
                               escribir_argumentos, leer_argumentos, ocupada)

RAIZ = Path(__file__).resolve().parent.parent
ARGUMENTOS = {"entorno": "cartpole", "nombre": "Mi BC · ñ", "semilla": 7, "datos": ["a"],
              "cantidad": None, "ajustes": {"bc": {"learning_rate": 0.5}}, "vista": False}


# --- argumentos.json -------------------------------------------------------------------------

def test_escribir_y_leer_argumentos(tmp_path):
    carpeta = tmp_path / "a" / "t"
    escribir_argumentos(carpeta, "bc", ARGUMENTOS)
    assert leer_argumentos(carpeta) == ("bc", ARGUMENTOS)
    assert sorted(p.name for p in carpeta.iterdir()) == [ARCHIVO_ARGUMENTOS]
    guardados = json.loads((carpeta / ARCHIVO_ARGUMENTOS).read_text(encoding="utf-8"))
    assert guardados == {"metodo": "bc", "argumentos": ARGUMENTOS}


def test_escribir_sustituye_los_anteriores(tmp_path):
    escribir_argumentos(tmp_path, "bc", ARGUMENTOS)
    escribir_argumentos(tmp_path, "gail", {**ARGUMENTOS, "semilla": 8})
    assert leer_argumentos(tmp_path) == ("gail", {**ARGUMENTOS, "semilla": 8})
    assert sorted(p.name for p in tmp_path.iterdir()) == [ARCHIVO_ARGUMENTOS]


@pytest.mark.parametrize("valor, error", [(float("nan"), ValueError), (float("inf"), ValueError),
                                          ({1, 2}, TypeError), (object(), TypeError)])
def test_escribir_argumentos_que_no_son_json(tmp_path, valor, error):
    escribir_argumentos(tmp_path, "bc", ARGUMENTOS)
    with pytest.raises(error):
        escribir_argumentos(tmp_path, "bc", {**ARGUMENTOS, "semilla": valor})
    assert leer_argumentos(tmp_path) == ("bc", ARGUMENTOS)  # el anterior sigue


def test_leer_sin_argumentos(tmp_path):
    with pytest.raises(FileNotFoundError):
        leer_argumentos(tmp_path)


@pytest.mark.parametrize("contenido", [
    "{", "[]", "3", '{"metodo": "bc"}', '{"argumentos": {}}', '{"metodo": 3, "argumentos": {}}',
    '{"metodo": "bc", "argumentos": []}', '{"metodo": null, "argumentos": {}}'])
def test_leer_unos_argumentos_que_no_valen(tmp_path, contenido):
    (tmp_path / ARCHIVO_ARGUMENTOS).write_text(contenido, encoding="utf-8")
    with pytest.raises(ValueError, match=ARCHIVO_ARGUMENTOS):
        leer_argumentos(tmp_path)


def test_borrar_en_curso(tmp_path):
    escribir_argumentos(tmp_path / "t", "bc", ARGUMENTOS)
    (tmp_path / "t" / "checkpoint.pt").write_bytes(b"x")
    borrar_en_curso(tmp_path / "t")
    assert not (tmp_path / "t").exists()
    borrar_en_curso(tmp_path / "t")  # ya no está: no pasa nada


def test_no_carga_pytorch():
    """La API lo usa y no debe cargar PyTorch."""
    codigo = "import sys, src.data.en_curso; print('torch' in sys.modules)"
    salida = subprocess.run([sys.executable, "-c", codigo], cwd=RAIZ, capture_output=True,
                            text=True, check=True).stdout.strip()
    assert salida == "False"


# --- reserva de la carpeta -----------------------------------------------------------------

def test_en_uso_crea_la_carpeta_y_la_reserva(tmp_path):
    carpeta = tmp_path / "a" / "t"
    with en_uso(carpeta):
        assert carpeta.is_dir() and (carpeta / ARCHIVO_EN_USO).is_file()
        with pytest.raises(CarpetaOcupada, match="Ya hay un entrenamiento"):
            with en_uso(carpeta):
                pass
    with en_uso(carpeta):  # al salir se suelta
        pass


def test_en_uso_se_suelta_aunque_falle_el_bloque(tmp_path):
    with pytest.raises(RuntimeError):
        with en_uso(tmp_path / "t"):
            raise RuntimeError("falla dentro")
    with en_uso(tmp_path / "t"):
        pass


def test_carpeta_ocupada_es_un_value_error():
    assert issubclass(CarpetaOcupada, ValueError)


def test_en_uso_entre_procesos(tmp_path):
    """Otro proceso con la carpeta reservada: aquí se rechaza hasta que la suelta."""
    carpeta = tmp_path / "t"
    codigo = ("import sys\n"
              "from src.data.en_curso import en_uso\n"
              "with en_uso(sys.argv[1]):\n"
              "    print('reservada', flush=True)\n"
              "    sys.stdin.readline()\n")
    otro = subprocess.Popen([sys.executable, "-c", codigo, str(carpeta)], stdin=subprocess.PIPE,
                            stdout=subprocess.PIPE, text=True,
                            cwd=RAIZ)
    try:
        assert otro.stdout.readline().strip() == "reservada"
        with pytest.raises(CarpetaOcupada):
            with en_uso(carpeta):
                pass
    finally:
        otro.communicate("\n", timeout=60)
    with en_uso(carpeta):
        pass


def test_ocupada(tmp_path):
    carpeta = tmp_path / "t"
    carpeta.mkdir()
    assert not ocupada(carpeta)
    with en_uso(carpeta):
        assert ocupada(carpeta)
    assert not ocupada(carpeta)  # mirar no la deja reservada
    with en_uso(carpeta):
        pass


def test_ocupada_no_crea_una_carpeta_que_no_existe(tmp_path):
    assert not ocupada(tmp_path / "no" / "existe")
    assert not (tmp_path / "no").exists()


def test_crear_carpeta_nueva_no_pisa_ninguna(tmp_path):
    raiz = tmp_path / "en_curso"
    ids = iter(["a", "a", "b", "b", "c"])
    primera = crear_carpeta_nueva(raiz, lambda: next(ids), 5)
    escribir_argumentos(primera, "bc", ARGUMENTOS)
    # La siguiente prueba "a" (ya existe) y se queda con "b".
    assert crear_carpeta_nueva(raiz, lambda: next(ids), 5) == raiz / "b"
    assert leer_argumentos(primera) == ("bc", ARGUMENTOS)  # la otra, intacta
    assert sorted(p.name for p in (raiz / "b").iterdir()) == []


def test_crear_carpeta_nueva_se_rinde_tras_los_intentos(tmp_path):
    (tmp_path / "x").mkdir()
    llamadas = []

    def repetido() -> str:
        llamadas.append(1)
        return "x"

    with pytest.raises(RuntimeError, match="tras 3 ids repetidos"):
        crear_carpeta_nueva(tmp_path, repetido, 3)
    assert len(llamadas) == 3
    assert sorted(p.name for p in tmp_path.iterdir()) == ["x"]
