"""Tests de jugar y ver al experto en la API: el contrato de las sesiones (SesionCrear con
la vista, ArgumentosSesionApi y ProgresoSesionApi).

Las reglas de SesionCrear que son de antes (modo, partidas, experto) y las de
SesionGuardar se prueban en test_rutas_laboratorio.py.
"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from src.app.contrato import ArgumentosSesionApi, ProgresoSesionApi, SesionCrear

ID = "a" * 12


# --- SesionCrear: la vista ---------------------------------------------------------------------

@pytest.mark.parametrize("cuerpo, vista", [
    ({"entorno": "cartpole", "modo": "manual"}, True),
    ({"entorno": "mountaincar", "modo": "manual", "vista": True}, True),
    ({"entorno": "halfcheetah", "modo": "experto"}, True),
    ({"entorno": "halfcheetah", "modo": "experto", "vista": False}, False),
    ({"entorno": "acrobot", "modo": "experto", "partidas": 30, "experto": ID, "semilla": 4,
      "vista": True}, True),
])
def test_la_vista_por_defecto_y_en_modo_experto(cuerpo, vista):
    """Por defecto se ve (como pide la interfaz de Asier, que no la manda)."""
    assert SesionCrear.model_validate(cuerpo).vista is vista


def test_a_mano_no_se_puede_jugar_sin_ver():
    with pytest.raises(ValidationError, match="Para jugar a mano hay que ver el entorno"):
        SesionCrear.model_validate({"entorno": "cartpole", "modo": "manual", "vista": False})


@pytest.mark.parametrize("vista", ["true", 1, 0, None, "no"])
def test_la_vista_es_un_booleano_de_verdad(vista):
    with pytest.raises(ValidationError, match="vista"):
        SesionCrear.model_validate({"entorno": "cartpole", "modo": "experto", "vista": vista})


# --- ArgumentosSesionApi -----------------------------------------------------------------------

MANUAL = {"entorno": "cartpole", "modo": "manual", "partidas": None, "experto": None,
          "semilla": 0, "vista": True, "fps": 50}
EXPERTO = {"entorno": "halfcheetah", "modo": "experto", "partidas": 30, "experto": ID,
           "semilla": 7, "vista": False, "fps": 20}


@pytest.mark.parametrize("argumentos", [MANUAL, EXPERTO, {**EXPERTO, "vista": True},
                                        {**MANUAL, "entorno": "mountaincar", "fps": 30}])
def test_argumentos_publicos_que_valen(argumentos):
    assert ArgumentosSesionApi.model_validate(argumentos).model_dump(mode="json") == argumentos


@pytest.mark.parametrize("argumentos, mensaje", [
    ({**MANUAL, "partidas": 3}, "solo, y siempre, en modo experto"),
    ({**MANUAL, "experto": ID}, "solo, y siempre, en modo experto"),
    ({**EXPERTO, "partidas": None}, "solo, y siempre, en modo experto"),
    ({**EXPERTO, "experto": None}, "solo, y siempre, en modo experto"),
    ({**EXPERTO, "partidas": 0}, "greater than or equal to 1"),
    ({**MANUAL, "fps": 0}, "greater than or equal to 1"),
    ({**MANUAL, "semilla": None}, "semilla"),
    ({**MANUAL, "semilla": -1}, "greater than or equal to 0"),
    ({**MANUAL, "modo": "otro"}, "modo"),
    ({**MANUAL, "entorno": "pong"}, "entorno"),
])
def test_argumentos_publicos_que_no_valen(argumentos, mensaje):
    with pytest.raises(ValidationError, match=mensaje):
        ArgumentosSesionApi.model_validate(argumentos)


@pytest.mark.parametrize("falta", sorted(MANUAL))
def test_argumentos_publicos_sin_alguna_clave(falta):
    argumentos = dict(MANUAL)
    del argumentos[falta]
    with pytest.raises(ValidationError, match=falta):
        ArgumentosSesionApi.model_validate(argumentos)


# --- ProgresoSesionApi -------------------------------------------------------------------------

@pytest.mark.parametrize("medidas", [
    {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": True},
    {"partida": 3, "paso": 120, "retorno": 120.0, "esperando": False},
    {"partida": 2, "paso": 57, "retorno": -57.0, "esperando": False},
])
def test_progresos_que_valen(medidas):
    assert ProgresoSesionApi.model_validate(medidas).model_dump() == medidas


@pytest.mark.parametrize("cambio, mensaje", [
    ({"partida": 0}, "greater than or equal to 1"),
    ({"paso": -1}, "greater than or equal to 0"),
    ({"esperando": None}, "esperando"),
    ({"retorno": None}, "retorno"),
])
def test_progresos_que_no_valen(cambio, mensaje):
    medidas = {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": False, **cambio}
    with pytest.raises(ValidationError, match=mensaje):
        ProgresoSesionApi.model_validate(medidas)


@pytest.mark.parametrize("falta", ["partida", "paso", "retorno", "esperando"])
def test_progreso_sin_alguna_clave(falta):
    medidas = {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": False}
    del medidas[falta]
    with pytest.raises(ValidationError, match=falta):
        ProgresoSesionApi.model_validate(medidas)
