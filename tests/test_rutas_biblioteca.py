"""Tests de las partidas y los subconjuntos de la biblioteca en la API: el contrato
(PartidaBibliotecaApi y SubconjuntoCrear).

Las rutas de listar y consultar, que son de antes, se prueban en test_biblioteca.py.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.app.contrato import PartidaBibliotecaApi, SubconjuntoCrear
from src.data.tipos import ID_EPISODIO_MAXIMO, ID_EPISODIO_MINIMO

ID = "a" * 12


# --- PartidaBibliotecaApi ---------------------------------------------------------------------

@pytest.mark.parametrize("partida", [
    {"id_episodio": 0, "pasos": 1, "retorno": 1.0, "split": "train", "orden_train": 0},
    {"id_episodio": 7, "pasos": 500, "retorno": 500.0, "split": "train", "orden_train": 9},
    {"id_episodio": 3, "pasos": 20, "retorno": -3.5, "split": "validacion",
     "orden_train": None},
    {"id_episodio": 3, "pasos": 20, "retorno": 0.0, "split": None, "orden_train": None},
    {"id_episodio": ID_EPISODIO_MINIMO, "pasos": 1, "retorno": 1e9, "split": None,
     "orden_train": None},
    {"id_episodio": ID_EPISODIO_MAXIMO, "pasos": 1, "retorno": 2, "split": None,
     "orden_train": None},
])
def test_partidas_que_valen(partida):
    assert PartidaBibliotecaApi.model_validate(partida).model_dump() == partida


@pytest.mark.parametrize("cambio, mensaje", [
    ({"split": "train", "orden_train": None}, "orden_train"),
    ({"split": "validacion", "orden_train": 0}, "orden_train"),
    ({"split": None, "orden_train": 2}, "orden_train"),
    ({"split": "test"}, "split"),
    ({"pasos": 0}, "greater than or equal to 1"),
    ({"orden_train": -1, "split": "train"}, "greater than or equal to 0"),
    ({"id_episodio": ID_EPISODIO_MAXIMO + 1}, "less than or equal"),
    ({"id_episodio": ID_EPISODIO_MINIMO - 1}, "greater than or equal"),
    ({"id_episodio": True}, "valid integer"),
    ({"id_episodio": "3"}, "valid integer"),
])
def test_partidas_que_no_valen(cambio, mensaje):
    partida = {"id_episodio": 1, "pasos": 3, "retorno": 6.0, "split": None,
               "orden_train": None, **cambio}
    with pytest.raises(ValidationError, match=mensaje):
        PartidaBibliotecaApi.model_validate(partida)


def test_el_rango_de_id_episodio_es_el_de_tipos():
    """IdEpisodio repite el rango de src/data/tipos.py para no cargar NumPy en la API."""
    for valor in (ID_EPISODIO_MINIMO, ID_EPISODIO_MAXIMO):
        PartidaBibliotecaApi(id_episodio=valor, pasos=1, retorno=0.0, split=None,
                             orden_train=None)
    for valor in (ID_EPISODIO_MINIMO - 1, ID_EPISODIO_MAXIMO + 1):
        with pytest.raises(ValidationError):
            PartidaBibliotecaApi(id_episodio=valor, pasos=1, retorno=0.0, split=None,
                                 orden_train=None)


# --- SubconjuntoCrear -------------------------------------------------------------------------

@pytest.mark.parametrize("cuerpo", [
    {"conjunto": ID, "partidas": [0], "nombre": "Uno"},
    {"conjunto": ID, "partidas": [9, 2, 5], "nombre": " Las buenas "},
    {"conjunto": ID, "partidas": [ID_EPISODIO_MINIMO, ID_EPISODIO_MAXIMO], "nombre": "x" * 100},
])
def test_subconjuntos_que_valen(cuerpo):
    peticion = SubconjuntoCrear.model_validate(cuerpo)
    assert peticion.model_dump() == cuerpo  # en el orden pedido; el archivo los ordena


@pytest.mark.parametrize("cambio, mensaje", [
    ({"partidas": []}, "at least 1 item"),
    ({"partidas": [1, 2, 1]}, "repetidas"),
    ({"partidas": [1.0]}, "valid integer"),
    ({"partidas": [True]}, "valid integer"),
    ({"partidas": ["1"]}, "valid integer"),
    ({"partidas": 3}, "valid list"),
    ({"partidas": [ID_EPISODIO_MAXIMO + 1]}, "less than or equal"),
    ({"conjunto": ""}, "at least 1 character"),
    ({"conjunto": 3}, "valid string"),
    ({"nombre": ""}, "nombre"),
    ({"nombre": "   "}, "nombre"),
    ({"nombre": "x" * 101}, "nombre"),
    ({"otra": 1}, "Extra inputs"),
])
def test_subconjuntos_que_no_valen(cambio, mensaje):
    cuerpo = {"conjunto": ID, "partidas": [0, 1], "nombre": "Mío", **cambio}
    with pytest.raises(ValidationError, match=mensaje):
        SubconjuntoCrear.model_validate(cuerpo)


@pytest.mark.parametrize("falta", ["conjunto", "partidas", "nombre"])
def test_subconjunto_sin_alguna_clave(falta):
    cuerpo = {"conjunto": ID, "partidas": [0], "nombre": "Mío"}
    del cuerpo[falta]
    with pytest.raises(ValidationError, match=falta):
        SubconjuntoCrear.model_validate(cuerpo)
