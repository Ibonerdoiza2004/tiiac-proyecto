"""Tests de las partidas de las sesiones que esperan a guardarse (src/data/sesiones.py)."""

from __future__ import annotations

import contextlib
import json
import uuid
from pathlib import Path

import pytest
from gymnasium import spaces
from test_seleccion import CARTPOLE_OBS, _partida_cartpole

from src.data import demostraciones, sesiones
from src.data.biblioteca import CARPETA_SESIONES, Biblioteca
from src.data.demostraciones import ARCHIVO_DEMOSTRACIONES, cargar_demostraciones
from src.data.sesiones import (ARCHIVO_GUARDANDO, ARCHIVO_PARTIDAS, SesionNoDisponible,
                               borrar_sesion, carpeta_sesion, escribir_sesion, guardar_sesion,
                               limpiar_sesiones, metadatos_humanos)
from src.utils.archivos import turno_exclusivo

ACCIONES = spaces.Discrete(2)
ESPACIOS = (CARTPOLE_OBS, ACCIONES)
FECHA = "2026-12-01T10:00:00+00:00"
SEMILLAS = {0: 11, 1: 22, 2: 33, 3: 44}


def _id() -> str:
    return uuid.uuid4().hex


def _partidas(pasos=(3, 5, 4, 6)) -> list:
    return [_partida_cartpole(p, i) for i, p in enumerate(pasos)]


def _humana(raiz: Path) -> str:
    """Una sesión a mano de 4 partidas escrita; devuelve su id."""
    id_trabajo = _id()
    escribir_sesion(raiz, id_trabajo, _partidas(),
                    metadatos_humanos("CartPole-v1", FECHA, SEMILLAS), *ESPACIOS)
    return id_trabajo


def _de_experto(raiz: Path) -> str:
    """Una sesión de «Ver agente» de 4 partidas escrita; devuelve su id."""
    id_trabajo = _id()
    metadatos = {"entorno": "CartPole-v1", "experto": {"id": "e" * 12},
                 "procedencia": {"generador": "experto"}, "configuracion_experto": {},
                 "sesion": {"fecha": FECHA, "partidas": [
                     {"id_episodio": i, "semilla": s} for i, s in SEMILLAS.items()]}}
    escribir_sesion(raiz, id_trabajo, _partidas(), metadatos, *ESPACIOS)
    return id_trabajo


# --- carpeta y metadatos ----------------------------------------------------------------------

def test_carpeta_de_una_sesion(tmp_path):
    id_trabajo = _id()
    assert carpeta_sesion(tmp_path, id_trabajo) == tmp_path / CARPETA_SESIONES / id_trabajo


@pytest.mark.parametrize("id_trabajo", ["..", "../x", "a" * 31, "A" * 32, "g" * 32, "", 3, None,
                                        "a" * 32 + "/b"])
def test_solo_ids_de_trabajos_nombran_carpetas(tmp_path, id_trabajo):
    with pytest.raises(ValueError, match="No es el id de una sesión"):
        carpeta_sesion(tmp_path, id_trabajo)


def test_metadatos_humanos():
    assert metadatos_humanos("CartPole-v1", FECHA, {2: 5, 0: 7}) == {
        "fuente": "humano", "entorno": "CartPole-v1", "fecha": FECHA,
        "partidas": [{"id_episodio": 0, "semilla": 7}, {"id_episodio": 2, "semilla": 5}]}


# --- escribir ---------------------------------------------------------------------------------

def test_escribir_deja_las_partidas_esperando(tmp_path):
    id_trabajo = _humana(tmp_path)
    carpeta = carpeta_sesion(tmp_path, id_trabajo)
    assert sorted(p.name for p in carpeta.iterdir()) == [ARCHIVO_PARTIDAS]
    partidas, metadatos = cargar_demostraciones(carpeta / ARCHIVO_PARTIDAS, *ESPACIOS)
    assert [p.id_episodio for p in partidas] == [0, 1, 2, 3]
    assert metadatos == metadatos_humanos("CartPole-v1", FECHA, SEMILLAS)
    # La biblioteca no la ve: es una carpeta oculta.
    assert Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar() == []


def test_escribir_dos_veces_la_misma_sesion_falla(tmp_path):
    id_trabajo = _humana(tmp_path)
    with pytest.raises(FileExistsError):
        escribir_sesion(tmp_path, id_trabajo, _partidas(),
                        metadatos_humanos("CartPole-v1", FECHA, SEMILLAS), *ESPACIOS)


def test_escribir_con_metadatos_que_no_valen_no_deja_nada(tmp_path):
    id_trabajo = _id()
    with pytest.raises(ValueError, match="Faltan en partidas"):
        escribir_sesion(tmp_path, id_trabajo, _partidas(),
                        metadatos_humanos("CartPole-v1", FECHA, {0: 1}), *ESPACIOS)
    assert not carpeta_sesion(tmp_path, id_trabajo).exists()


# --- guardar ----------------------------------------------------------------------------------

def test_guardar_unas_partidas_de_una_sesion_a_mano(tmp_path):
    id_trabajo = _humana(tmp_path)
    resultado = guardar_sesion(tmp_path, id_trabajo, "cartpole", [3, 0], "Mis partidas",
                               *ESPACIOS)
    assert resultado == {"id": resultado["id"], "nombre": "Mis partidas", "partidas": 2,
                         "pares": 3 + 6}
    biblioteca = Biblioteca(tmp_path, {"cartpole": "CartPole-v1"})
    elemento = biblioteca.obtener(resultado["id"])
    assert elemento["valido"], elemento["motivo"]
    assert (elemento["tipo"], elemento["fuente"], elemento["origen"]) == (
        "demostraciones", "humano", "dashboard")
    partidas, metadatos = cargar_demostraciones(
        biblioteca.ruta(resultado["id"]) / ARCHIVO_DEMOSTRACIONES, *ESPACIOS)
    originales = _partidas()
    assert [p.id_episodio for p in partidas] == [0, 3]  # su índice en la sesión, enteras
    assert all(p.numero_pasos == originales[p.id_episodio].numero_pasos for p in partidas)
    assert metadatos == {**metadatos_humanos("CartPole-v1", FECHA, SEMILLAS),
                         "partidas": [{"id_episodio": 0, "semilla": 11},
                                      {"id_episodio": 3, "semilla": 44}]}
    # Guardar cierra la sesión: sus partidas ya no esperan.
    assert not carpeta_sesion(tmp_path, id_trabajo).exists()
    with pytest.raises(SesionNoDisponible, match="ya se guardaron o se descartaron"):
        guardar_sesion(tmp_path, id_trabajo, "cartpole", [1], "Otra vez", *ESPACIOS)


def test_guardar_las_de_ver_al_experto(tmp_path):
    id_trabajo = _de_experto(tmp_path)
    resultado = guardar_sesion(tmp_path, id_trabajo, "cartpole", [1, 2], "Del experto",
                               *ESPACIOS)
    biblioteca = Biblioteca(tmp_path, {"cartpole": "CartPole-v1"})
    elemento = biblioteca.obtener(resultado["id"])
    assert elemento["valido"] and elemento["fuente"] == "experto"
    _, metadatos = cargar_demostraciones(
        biblioteca.ruta(resultado["id"]) / ARCHIVO_DEMOSTRACIONES, *ESPACIOS)
    assert metadatos["experto"] == {"id": "e" * 12}
    assert metadatos["sesion"] == {"fecha": FECHA, "partidas": [
        {"id_episodio": 1, "semilla": 22}, {"id_episodio": 2, "semilla": 33}]}


@pytest.mark.parametrize("indices", [[4], [0, 9], [-1]])
def test_guardar_partidas_que_no_son_de_la_sesion(tmp_path, indices):
    id_trabajo = _humana(tmp_path)
    with pytest.raises(ValueError, match="no son de esta sesión"):
        guardar_sesion(tmp_path, id_trabajo, "cartpole", indices, "X", *ESPACIOS)
    # No se guarda nada y las partidas siguen esperando.
    assert Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar() == []
    assert (carpeta_sesion(tmp_path, id_trabajo) / ARCHIVO_PARTIDAS).is_file()


def test_dos_guardar_a_la_vez_no_guardan_dos_veces(tmp_path):
    id_trabajo = _humana(tmp_path)
    with turno_exclusivo(carpeta_sesion(tmp_path, id_trabajo) / ARCHIVO_GUARDANDO):
        with pytest.raises(SesionNoDisponible, match="ya se está guardando"):
            guardar_sesion(tmp_path, id_trabajo, "cartpole", [0], "X", *ESPACIOS)
    assert Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar() == []
    guardar_sesion(tmp_path, id_trabajo, "cartpole", [0], "X", *ESPACIOS)
    assert len(Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar()) == 1


def test_guardar_lo_que_otro_acaba_de_guardar_o_descartar(tmp_path, monkeypatch):
    """Regresión: si otro la borraba entre la comprobación y el cerrojo, el cerrojo volvía
    a crear la carpeta y leer las partidas daba FileNotFoundError (500 en la API)."""
    id_sesion = _humana(tmp_path)
    real = sesiones.turno_exclusivo

    @contextlib.contextmanager
    def el_otro_termina_antes(cerrojo, esperar=True):
        borrar_sesion(tmp_path, id_sesion)
        with real(cerrojo, esperar=esperar):
            yield

    monkeypatch.setattr(sesiones, "turno_exclusivo", el_otro_termina_antes)
    with pytest.raises(SesionNoDisponible, match="no tiene partidas esperando"):
        guardar_sesion(tmp_path, id_sesion, "cartpole", [0], "X", *ESPACIOS)
    assert not carpeta_sesion(tmp_path, id_sesion).exists()  # no deja la carpeta suelta
    assert Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar() == []


def test_guardar_mientras_otro_la_descarta(tmp_path, monkeypatch):
    """Regresión: descartarla mientras se leían sus partidas daba FileNotFoundError."""
    id_sesion = _humana(tmp_path)
    cargar = demostraciones.cargar_demostraciones

    def descartada_al_leer(ruta, *args, **kwargs):
        borrar_sesion(tmp_path, id_sesion)
        return cargar(ruta, *args, **kwargs)

    monkeypatch.setattr(demostraciones, "cargar_demostraciones", descartada_al_leer)
    with pytest.raises(SesionNoDisponible, match="no tiene partidas esperando"):
        guardar_sesion(tmp_path, id_sesion, "cartpole", [0], "X", *ESPACIOS)
    assert Biblioteca(tmp_path, {"cartpole": "CartPole-v1"}).listar() == []


def test_guardar_una_sesion_sin_partidas(tmp_path):
    with pytest.raises(SesionNoDisponible, match="no tiene partidas esperando"):
        guardar_sesion(tmp_path, _id(), "cartpole", [0], "X", *ESPACIOS)
    assert not (tmp_path / CARPETA_SESIONES).exists()  # no crea nada


# --- borrar -----------------------------------------------------------------------------------

def test_borrar_y_limpiar(tmp_path):
    a, b = _humana(tmp_path), _humana(tmp_path)
    borrar_sesion(tmp_path, a)
    assert not carpeta_sesion(tmp_path, a).exists() and carpeta_sesion(tmp_path, b).exists()
    borrar_sesion(tmp_path, a)  # ya no está: no pasa nada
    limpiar_sesiones(tmp_path)
    assert not (tmp_path / CARPETA_SESIONES).exists()
    limpiar_sesiones(tmp_path)  # tampoco


def test_borrar_lo_que_otro_acaba_de_borrar(tmp_path, monkeypatch):
    """Dos borrados a la vez (descartar y al_cancelar): el que llega tarde no falla."""
    id_trabajo = _humana(tmp_path)

    def otro_borra_antes(ruta, *args, **kwargs):
        raise FileNotFoundError(ruta)

    monkeypatch.setattr("src.data.sesiones.shutil.rmtree", otro_borra_antes)
    borrar_sesion(tmp_path, id_trabajo)


def test_limpiar_no_toca_la_biblioteca(tmp_path):
    id_trabajo = _humana(tmp_path)
    guardado = guardar_sesion(tmp_path, id_trabajo, "cartpole", [0], "Guardada", *ESPACIOS)
    _humana(tmp_path)
    limpiar_sesiones(tmp_path)
    biblioteca = Biblioteca(tmp_path, {"cartpole": "CartPole-v1"})
    assert [e["id"] for e in biblioteca.listar()] == [guardado["id"]]
    assert json.loads((biblioteca.ruta(guardado["id"]) / "ficha.json").read_text())["nombre"] \
        == "Guardada"
