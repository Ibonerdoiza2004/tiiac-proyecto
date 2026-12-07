"""Tests de jugar y ver al experto en la API: el contrato de las sesiones (SesionCrear con
la vista, ArgumentosSesionApi y ProgresoSesionApi) y las rutas de crear, guardar y
descartar sesiones (src/app/rutas_laboratorio.py).

Las reglas de SesionCrear que son de antes (modo, partidas, experto) y las de
SesionGuardar se prueban en test_rutas_laboratorio.py.
"""

from __future__ import annotations

import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from gymnasium import spaces
from pydantic import ValidationError
from test_rutas_laboratorio import (DASHBOARD, cliente, cliente_y_gestor,  # noqa: F401
                                    configs_con_biblioteca, elemento, raiz)
from test_seleccion import CARTPOLE_OBS, _partida_cartpole

from src.app import rutas_laboratorio
from src.app.api import crear_app
from src.app.contrato import (ArgumentosSesionApi, ProgresoSesionApi, ResultadoGuardadoApi,
                              SesionCrear)
from src.app.trabajos import GestorTrabajos
from src.data.biblioteca import CARPETA_SESIONES
from src.data.sesiones import (ARCHIVO_GUARDANDO, ARCHIVO_PARTIDAS, carpeta_sesion,
                               escribir_sesion, metadatos_humanos)
from src.training.trabajadores import comprobar_argumentos_sesion
from src.utils.archivos import turno_exclusivo
from src.utils.configuracion import resolver_configuracion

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


# --- Rutas: crear, guardar y descartar --------------------------------------------------
# La sesión se encola con una tarea de juguete: aquí se prueba lo que hace la ruta. Con el
# trabajador de verdad, en test_tarea_jugar.py.

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIG = CONFIGS / "default.yaml"
CARTPOLE = resolver_configuracion(CONFIG, "cartpole")
PARTIDAS_PERFIL = (CARTPOLE["demostraciones"]["partidas_train"]
                   + CARTPOLE["demostraciones"]["partidas_validacion"])
ESPACIOS = (CARTPOLE_OBS, spaces.Discrete(2))


@pytest.fixture(autouse=True)
def sesion_de_juguete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las sesiones se encolan con una tarea que espera una orden (o termina al momento
    con ``segundos``)."""
    monkeypatch.setattr(rutas_laboratorio, "TAREA_JUGAR", "tareas_app:contar_hasta_orden")


@pytest.fixture
def encolados(cliente_y_gestor, monkeypatch) -> list[dict]:
    """Lo que la ruta pasa a gestor.crear en cada sesión que crea."""
    gestor = cliente_y_gestor[1]
    llamadas: list[dict] = []
    original = gestor.crear

    def espia(tipo, tarea, argumentos=None, interactivo=False, publicos=None,
              al_cancelar=None, solo_ultimo_progreso=False):
        llamadas.append({"tipo": tipo, "tarea": tarea, "argumentos": argumentos,
                         "interactivo": interactivo, "publicos": publicos,
                         "al_cancelar": al_cancelar,
                         "solo_ultimo_progreso": solo_ultimo_progreso})
        return original(tipo, tarea, argumentos, interactivo=interactivo, publicos=publicos,
                        al_cancelar=al_cancelar, solo_ultimo_progreso=solo_ultimo_progreso)

    monkeypatch.setattr(gestor, "crear", espia)
    return llamadas


def _terminar(gestor: GestorTrabajos, id_trabajo: str) -> None:
    """Termina la sesión de juguete (contar_hasta_orden para con cualquier orden)."""
    gestor.enviar_orden(id_trabajo, {"tipo": "finalizar"})
    assert gestor.esperar(id_trabajo, 30)["estado"] == "terminado"


def _con_partidas(raiz: Path, argumentos: dict, pasos=(3, 5, 4)) -> None:
    """Escribe las partidas que habría dejado el trabajador al acabar."""
    partidas = [_partida_cartpole(p, i) for i, p in enumerate(pasos)]
    escribir_sesion(raiz, argumentos["sesion"], partidas,
                    metadatos_humanos("CartPole-v1", "2026-12-02T10:00:00+00:00",
                                      dict.fromkeys(range(len(pasos)), 7)), *ESPACIOS)


def _esperar_hasta(condicion, limite: float = 30.0) -> None:
    fin = time.monotonic() + limite
    while not condicion():
        assert time.monotonic() < fin, "la condición no se cumplió a tiempo"
        time.sleep(0.02)


@pytest.mark.parametrize("entorno, sin_tecla", [("cartpole", None), ("mountaincar", 1)])
def test_a_mano_lo_que_recibe_el_trabajador_y_lo_que_ve_el_navegador(
        cliente, raiz, encolados, entorno, sin_tecla) -> None:
    respuesta = cliente.post("/api/sesiones", json={"entorno": entorno, "modo": "manual"})
    assert respuesta.status_code == 201, respuesta.json()
    (llamada,) = encolados
    cfg = resolver_configuracion(CONFIG, entorno)
    argumentos = llamada["argumentos"]
    assert argumentos == {
        "ruta_config": argumentos["ruta_config"], "biblioteca": str(raiz),
        "calidad_jpeg": DASHBOARD["vista"]["calidad_jpeg"],
        "imagen": DASHBOARD["vista"]["imagen"].get(entorno), "entorno": entorno,
        "modo": "manual", "partidas": None, "experto": None,
        "semilla": cfg["demostraciones"]["semilla"], "vista": True,
        "sesion": argumentos["sesion"], "accion_sin_tecla": sin_tecla}
    assert Path(argumentos["ruta_config"]).name == "default.yaml"
    # Es lo que pide el trabajador y su carpeta está en .sesiones de la biblioteca.
    assert comprobar_argumentos_sesion(argumentos) == argumentos
    assert carpeta_sesion(raiz, argumentos["sesion"]).parent == raiz / CARPETA_SESIONES
    assert (llamada["tipo"], llamada["tarea"], llamada["interactivo"],
            llamada["solo_ultimo_progreso"]) == (
        "sesion", "tareas_app:contar_hasta_orden", True, True)
    publicos = {"entorno": entorno, "modo": "manual", "partidas": None, "experto": None,
                "semilla": cfg["demostraciones"]["semilla"], "vista": True,
                "fps": rutas_laboratorio.fps_entorno(cfg["entorno"]["id"])}
    assert llamada["publicos"] == publicos == respuesta.json()["argumentos"]


def test_con_el_experto_por_defecto_el_congelado_y_las_partidas_del_perfil(
        cliente, raiz, encolados) -> None:
    elemento(raiz, "experto", "cartpole")  # del dashboard: no es el de por defecto
    congelado = elemento(raiz, "experto", "cartpole", origen="congelado")
    respuesta = cliente.post("/api/sesiones", json={"entorno": "cartpole", "modo": "experto",
                                                    "vista": False, "semilla": 4})
    assert respuesta.status_code == 201, respuesta.json()
    argumentos = encolados[0]["argumentos"]
    assert (argumentos["experto"], argumentos["partidas"], argumentos["semilla"],
            argumentos["vista"], argumentos["accion_sin_tecla"]) == (
        congelado, PARTIDAS_PERFIL, 4, False, None)
    assert comprobar_argumentos_sesion(argumentos) == argumentos
    assert encolados[0]["solo_ultimo_progreso"] is True
    assert respuesta.json()["argumentos"] == {
        "entorno": "cartpole", "modo": "experto", "partidas": PARTIDAS_PERFIL,
        "experto": congelado, "semilla": 4, "vista": False, "fps": 50}


def test_con_el_experto_no_hay_accion_sin_tecla(cliente, raiz, encolados) -> None:
    """MountainCar tiene una en configs/, pero solo vale para jugar a mano."""
    elemento(raiz, "experto", "mountaincar", origen="congelado")
    respuesta = cliente.post("/api/sesiones", json={"entorno": "mountaincar", "modo": "experto"})
    assert respuesta.status_code == 201, respuesta.json()
    argumentos = encolados[0]["argumentos"]
    assert argumentos["accion_sin_tecla"] is None
    assert comprobar_argumentos_sesion(argumentos) == argumentos


def test_ver_al_experto_de_mujoco_lleva_su_imagen(cliente, raiz, encolados) -> None:
    """La sesión recibe el tamaño y la cámara de vista.imagen de su entorno."""
    elemento(raiz, "experto", "reacher", origen="congelado")
    respuesta = cliente.post("/api/sesiones", json={"entorno": "reacher", "modo": "experto"})
    assert respuesta.status_code == 201, respuesta.json()
    argumentos = encolados[0]["argumentos"]
    assert argumentos["imagen"] == DASHBOARD["vista"]["imagen"]["reacher"]
    assert argumentos["calidad_jpeg"] == DASHBOARD["vista"]["calidad_jpeg"]
    assert comprobar_argumentos_sesion(argumentos) == argumentos


def test_con_el_experto_pedido_y_sus_partidas(cliente, raiz, encolados) -> None:
    elemento(raiz, "experto", "cartpole", origen="congelado")
    pedido = elemento(raiz, "experto", "cartpole")
    respuesta = cliente.post("/api/sesiones", json={
        "entorno": "cartpole", "modo": "experto", "experto": pedido, "partidas": 3})
    assert respuesta.status_code == 201
    assert respuesta.json()["argumentos"]["experto"] == pedido
    assert encolados[0]["argumentos"]["partidas"] == 3


def test_sin_experto_congelado_hay_que_elegir_uno(cliente, raiz, encolados) -> None:
    elemento(raiz, "experto", "cartpole")  # del dashboard
    elemento(raiz, "experto", "cartpole", valido=False, origen="congelado")  # roto
    elemento(raiz, "experto", "mountaincar", origen="congelado")  # de otro entorno
    respuesta = cliente.post("/api/sesiones", json={"entorno": "cartpole", "modo": "experto"})
    assert respuesta.status_code == 422
    assert "No hay un experto congelado válido de cartpole" in respuesta.json()["detail"]
    assert encolados == []


def test_las_partidas_del_perfil_tambien_tienen_maximo(tmp_path) -> None:
    base = configs_con_biblioteca(tmp_path)
    ruta = base.parent / "dashboard.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    datos["laboratorio"]["partidas_maximas"] = PARTIDAS_PERFIL - 1
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")
    elemento(tmp_path / "biblioteca", "experto", "cartpole", origen="congelado")
    gestor = GestorTrabajos(1)
    try:
        with TestClient(crear_app(base, gestor)) as cliente:
            respuesta = cliente.post("/api/sesiones",
                                     json={"entorno": "cartpole", "modo": "experto"})
            assert respuesta.status_code == 422
            assert (f"Como mucho {PARTIDAS_PERFIL - 1} partidas, no {PARTIDAS_PERFIL} "
                    "(las del perfil)") in respuesta.json()["detail"]
            assert gestor.listar() == []
    finally:
        gestor.cerrar()


def test_la_accion_sin_tecla_sale_de_configs(tmp_path, monkeypatch) -> None:
    base = configs_con_biblioteca(tmp_path)
    ruta = base.parent / "dashboard.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    datos["laboratorio"]["accion_sin_tecla"] = {"cartpole": 0}
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")
    gestor = GestorTrabajos(1)
    creados: list[dict] = []
    original = gestor.crear
    monkeypatch.setattr(gestor, "crear", lambda tipo, tarea, argumentos, **k: (
        creados.append(argumentos), original(tipo, tarea, argumentos, **k))[1])
    try:
        with TestClient(crear_app(base, gestor)) as cliente:
            for entorno in ("cartpole", "mountaincar"):
                respuesta = cliente.post("/api/sesiones",
                                         json={"entorno": entorno, "modo": "manual"})
                assert respuesta.status_code == 201
                gestor.cancelar(respuesta.json()["id"])
                gestor.esperar(respuesta.json()["id"], 30)
    finally:
        gestor.cerrar()
    assert [c["accion_sin_tecla"] for c in creados] == [0, None]


def test_sin_hueco_libre_la_sesion_se_rechaza(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    ocupado = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden", {})
    _esperar_hasta(lambda: gestor.obtener(ocupado["id"])["estado"] == "en_marcha")
    respuesta = cliente.post("/api/sesiones", json={"entorno": "cartpole", "modo": "manual"})
    assert respuesta.status_code == 503
    assert [t["id"] for t in gestor.listar()] == [ocupado["id"]]
    gestor.cancelar(ocupado["id"])


def test_cada_sesion_tiene_su_carpeta(cliente_y_gestor, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    for _ in range(3):
        sesion = cliente.post("/api/sesiones", json={"entorno": "cartpole", "modo": "manual"})
        _terminar(gestor, sesion.json()["id"])  # deja el hueco libre para la siguiente
    carpetas = {e["argumentos"]["sesion"] for e in encolados}
    assert len(carpetas) == 3
    # No es el id del trabajo: el trabajador no lo conoce.
    assert all(re.fullmatch(r"[0-9a-f]{32}", c) for c in carpetas)


@pytest.mark.parametrize("como", ["http", "websocket"])
def test_cancelar_una_sesion_la_descarta(cliente_y_gestor, raiz, encolados, como) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    argumentos = encolados[0]["argumentos"]
    _esperar_hasta(lambda: gestor.obtener(id_trabajo)["estado"] == "en_marcha")
    _con_partidas(raiz, argumentos)  # como si ya las hubiera escrito
    if como == "http":
        assert cliente.post(f"/api/trabajos/{id_trabajo}/cancelar").status_code == 200
    else:  # cerrar el WebSocket sin finalizar
        with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
            ws.receive_json()
    _esperar_hasta(lambda: not carpeta_sesion(raiz, argumentos["sesion"]).exists())
    assert gestor.esperar(id_trabajo, 30)["estado"] == "cancelado"


def test_guardar_las_partidas_elegidas(cliente_y_gestor, raiz, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _terminar(gestor, id_trabajo)
    argumentos = encolados[0]["argumentos"]
    _con_partidas(raiz, argumentos)
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "  Mis partidas  ", "partidas": [2, 0]})
    assert respuesta.status_code == 200, respuesta.json()
    guardado = respuesta.json()
    assert ResultadoGuardadoApi.model_validate(guardado).model_dump() == guardado
    assert (guardado["nombre"], guardado["partidas"], guardado["pares"]) == (
        "Mis partidas", 2, 3 + 4)
    # Sale en la biblioteca, válido, y sus partidas ya no esperan.
    elemento_nuevo = cliente.get(f"/api/biblioteca/{guardado['id']}").json()
    assert elemento_nuevo["valido"] and elemento_nuevo["tipo"] == "demostraciones"
    assert elemento_nuevo["entorno"] == "cartpole" and elemento_nuevo["origen"] == "dashboard"
    assert not carpeta_sesion(raiz, argumentos["sesion"]).exists()
    otra = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                        json={"nombre": "Otra", "partidas": [1]})
    assert otra.status_code == 409 and "ya se guardaron" in otra.json()["detail"]


def test_guardar_una_sesion_en_marcha(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409
    assert "sigue en marcha" in respuesta.json()["detail"]
    gestor.cancelar(id_trabajo)


def test_guardar_partidas_que_no_son_de_la_sesion(cliente_y_gestor, raiz, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _terminar(gestor, id_trabajo)
    _con_partidas(raiz, encolados[0]["argumentos"])
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0, 3]})
    assert respuesta.status_code == 422
    assert "Las partidas [3] no son de esta sesión" in respuesta.json()["detail"]
    assert str(raiz) not in respuesta.json()["detail"]
    # No se guarda nada y siguen esperando.
    assert cliente.get("/api/biblioteca/demostraciones").json() == []
    assert carpeta_sesion(raiz, encolados[0]["argumentos"]["sesion"]).exists()


def test_unas_partidas_danadas_dan_422_sin_la_ruta_del_servidor(cliente_y_gestor, raiz,
                                                                 encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _terminar(gestor, id_trabajo)
    argumentos = encolados[0]["argumentos"]
    _con_partidas(raiz, argumentos)
    (carpeta_sesion(raiz, argumentos["sesion"]) / ARCHIVO_PARTIDAS).write_bytes(b"roto")
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 422
    detalle = respuesta.json()["detail"]
    assert "dañado o ilegible" in detalle and str(raiz) not in detalle
    assert "<biblioteca>" in detalle


def test_guardar_sin_partidas_o_a_la_vez(cliente_y_gestor, raiz, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _terminar(gestor, id_trabajo)
    cuerpo = {"nombre": "X", "partidas": [0]}
    # Terminó sin ninguna partida completa: no hay nada que guardar.
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar", json=cuerpo)
    assert respuesta.status_code == 409 and "no tiene partidas" in respuesta.json()["detail"]
    argumentos = encolados[0]["argumentos"]
    _con_partidas(raiz, argumentos)
    carpeta = carpeta_sesion(raiz, argumentos["sesion"])
    with turno_exclusivo(carpeta / ARCHIVO_GUARDANDO):
        respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar", json=cuerpo)
    assert respuesta.status_code == 409 and "ya se está guardando" in respuesta.json()["detail"]
    assert cliente.post(f"/api/sesiones/{id_trabajo}/guardar", json=cuerpo).status_code == 200


def test_descartar_una_sesion_terminada(cliente_y_gestor, raiz, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _terminar(gestor, id_trabajo)
    argumentos = encolados[0]["argumentos"]
    _con_partidas(raiz, argumentos)
    assert cliente.delete(f"/api/sesiones/{id_trabajo}").status_code == 204
    assert not carpeta_sesion(raiz, argumentos["sesion"]).exists()
    assert cliente.delete(f"/api/sesiones/{id_trabajo}").status_code == 204  # otra vez: nada
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409 and "se descartaron" in respuesta.json()["detail"]
    assert gestor.obtener(id_trabajo)["estado"] == "terminado"  # sigue terminada


def test_descartar_una_sesion_en_marcha_la_cancela(cliente_y_gestor, raiz, encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _esperar_hasta(lambda: gestor.obtener(id_trabajo)["estado"] == "en_marcha")
    _con_partidas(raiz, encolados[0]["argumentos"])
    assert cliente.delete(f"/api/sesiones/{id_trabajo}").status_code == 204
    assert gestor.esperar(id_trabajo, 30)["estado"] == "cancelado"
    _esperar_hasta(lambda: not carpeta_sesion(raiz, encolados[0]["argumentos"]["sesion"])
                   .exists())


def test_descartar_una_sesion_en_marcha_la_borra_una_sola_vez(cliente_y_gestor, raiz, encolados,
                                                               monkeypatch) -> None:
    """Regresión: la ruta la borraba y al_cancelar también, a la vez (500 a veces)."""
    cliente, gestor = cliente_y_gestor
    borrados: list[str] = []
    original = rutas_laboratorio.borrar_sesion
    monkeypatch.setattr(rutas_laboratorio, "borrar_sesion",
                        lambda r, s: (borrados.append(s), original(r, s)))
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _esperar_hasta(lambda: gestor.obtener(id_trabajo)["estado"] == "en_marcha")
    assert cliente.delete(f"/api/sesiones/{id_trabajo}").status_code == 204
    gestor.esperar(id_trabajo, 30)
    _esperar_hasta(lambda: borrados)
    time.sleep(0.2)  # por si llegara otro
    assert borrados == [encolados[0]["argumentos"]["sesion"]]


def test_descartar_lo_que_no_es_una_sesion(cliente_y_gestor) -> None:
    cliente, gestor = cliente_y_gestor
    otro = gestor.crear("entrenamiento", "tareas_app:sumar", {"numeros": [1]})
    respuesta = cliente.delete(f"/api/sesiones/{otro['id']}")
    assert respuesta.status_code == 409 and "no es una sesión" in respuesta.json()["detail"]
    assert cliente.delete("/api/sesiones/no-existe").status_code == 404
    assert gestor.esperar(otro["id"], 30)["estado"] == "terminado"  # no lo cancela


def test_al_arrancar_se_borran_las_sesiones_sin_guardar(tmp_path) -> None:
    base = configs_con_biblioteca(tmp_path)
    raiz = tmp_path / "biblioteca"
    _con_partidas(raiz, {"sesion": "a" * 32})
    guardado = elemento(raiz, "demostraciones", "cartpole")
    gestor = GestorTrabajos(1)
    try:
        crear_app(base, gestor)
    finally:
        gestor.cerrar()
    assert not (raiz / CARPETA_SESIONES).exists()
    assert (raiz / "cartpole" / "demostraciones" / guardado).is_dir()  # la biblioteca, intacta


def test_la_api_no_carga_pytorch_con_las_sesiones() -> None:
    """Las rutas de las sesiones importan src/data/sesiones, que carga las demostraciones
    (y PyTorch) solo al leer o escribir partidas."""
    codigo = ("import sys, src.app.api, src.data.sesiones; "
              "print(sorted(m for m in ('torch', 'src.data.demostraciones') if m in sys.modules))")
    salida = subprocess.run([sys.executable, "-c", codigo], cwd=CONFIGS.parent,
                            capture_output=True, text=True, check=True).stdout.strip()
    assert salida == "[]"


def test_una_sesion_cancelada_no_se_guarda(cliente_y_gestor, raiz, encolados,
                                           monkeypatch) -> None:
    """Regresión: entre cancelarla y que al_cancelar borre sus partidas, guardar las
    guardaba (cancelar la descarta)."""
    cliente, gestor = cliente_y_gestor
    monkeypatch.setattr(rutas_laboratorio, "borrar_sesion", lambda r, s: None)  # aún no
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _esperar_hasta(lambda: gestor.obtener(id_trabajo)["estado"] == "en_marcha")
    _con_partidas(raiz, encolados[0]["argumentos"])
    assert cliente.post(f"/api/trabajos/{id_trabajo}/cancelar").status_code == 200
    assert gestor.esperar(id_trabajo, 30)["estado"] == "cancelado"
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409
    assert respuesta.json()["detail"] == "La sesión se canceló: sus partidas se descartaron"
    assert cliente.get("/api/biblioteca/demostraciones?entorno=cartpole").json() == []


def test_una_sesion_fallida_no_se_guarda(cliente_y_gestor, raiz, encolados,
                                         monkeypatch) -> None:
    cliente, gestor = cliente_y_gestor
    monkeypatch.setattr(rutas_laboratorio, "TAREA_JUGAR", "tareas_app:fallar")
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    assert gestor.esperar(id_trabajo, 30)["estado"] == "fallido"
    _con_partidas(raiz, encolados[0]["argumentos"])  # aunque hubiera dejado partidas
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409
    assert respuesta.json()["detail"] == "La sesión falló: sus partidas se descartaron"


def test_al_reconectarse_a_una_sesion_llega_solo_el_ultimo_progreso(cliente_y_gestor) -> None:
    """Una sesión manda un progreso por paso: guardarlos todos crecía sin límite (unos
    21 MB por 30 minutos a mano) y se reenviaban enteros al reconectarse."""
    cliente, gestor = cliente_y_gestor
    id_trabajo = cliente.post("/api/sesiones",
                              json={"entorno": "cartpole", "modo": "manual"}).json()["id"]
    _esperar_hasta(lambda: gestor.obtener(id_trabajo)["progresos"] >= 5)
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        assert ws.receive_json()["tipo"] == "estado"
        historial = ws.receive_json()
        assert historial["tipo"] == "historial" and len(historial["progreso"]) == 1
        ws.send_json({"tipo": "finalizar"})
        while ws.receive_json()["tipo"] != "estado":
            pass
    final = gestor.esperar(id_trabajo, 30)
    assert final["progresos"] > 1 and len(gestor.historial(id_trabajo)) == 1
