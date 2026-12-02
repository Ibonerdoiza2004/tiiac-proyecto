"""Tests de punta a punta de las sesiones en la API: POST /api/sesiones con el trabajador
de verdad (tarea_jugar) en el gestor de trabajos, seguidas y controladas por el WebSocket
/api/trabajos/{id} como lo hará el navegador, y guardadas o descartadas después.

Lo que hace la ruta por sí sola (argumentos, valores por defecto y errores) se prueba con
una tarea de juguete en test_rutas_jugar.py; el trabajador, en test_tarea_jugar.py.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from test_rutas_entrenar import _configs
from test_rutas_trabajos import cerrar_y_esperar, esperar_hasta, leer_hasta, leer_hasta_cierre
from test_trabajadores import CanalFalso, _argumentos

from src.app.api import crear_app
from src.app.contrato import (EventoPartidaTerminada, ProgresoSesionApi, ResultadoSesion,
                              TrabajoApi)
from src.app.trabajos import GestorTrabajos
from src.data.biblioteca import Biblioteca
from src.data.demostraciones import (ARCHIVO_DEMOSTRACIONES, cargar_demostraciones,
                                     semillas_grabacion)
from src.data.entornos import crear_entorno
from src.training.trabajadores import entornos_gym, tarea_entrenar_experto
from src.utils.configuracion import resolver_configuracion
from src.utils.seed import semilla_partida

LIMITE = 120
JPEG = b"\xff\xd8"


@pytest.fixture
def app(tmp_path) -> Iterator[tuple[TestClient, GestorTrabajos, Path, Path]]:
    """Cliente, gestor de un hueco, raíz de la biblioteca y YAML base de la app."""
    gestor = GestorTrabajos(1)
    ruta = _configs(tmp_path)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        yield cliente, gestor, tmp_path / "biblioteca", ruta
    gestor.cerrar()


def _experto(tmp_path: Path) -> str:
    """Entrena en la biblioteca de la app un experto de CartPole pequeño (smoke)."""
    return tarea_entrenar_experto(_argumentos(tmp_path), CanalFalso())["modelo"]["id"]


def _crear(cliente: TestClient, **cuerpo: Any) -> dict[str, Any]:
    respuesta = cliente.post("/api/sesiones", json={"entorno": "cartpole", **cuerpo})
    assert respuesta.status_code == 201, respuesta.json()
    return TrabajoApi.model_validate(respuesta.json()).model_dump(mode="json")


def _ultimo(gestor: GestorTrabajos, id_trabajo: str) -> dict[str, Any] | None:
    historial = gestor.historial(id_trabajo)
    return historial[-1] if historial else None


def _esperando(gestor: GestorTrabajos, id_trabajo: str, partida: int) -> bool:
    """Si la partida espera una tecla para empezar."""
    return _ultimo(gestor, id_trabajo) == {"partida": partida, "paso": 0, "retorno": 0.0,
                                           "esperando": True}


def _final(mensajes: list) -> dict[str, Any]:
    """El trabajo del último estado (el final), comprobado."""
    final = mensajes[-1]
    assert isinstance(final, dict) and final["tipo"] == "estado", final
    return final["trabajo"]


def _espacios(ruta: Path) -> tuple:
    entorno = crear_entorno(resolver_configuracion(ruta, "cartpole"), None)
    try:
        return entorno.observation_space, entorno.action_space
    finally:
        entorno.close()


def _guardadas(raiz: Path, ruta: Path, id_elemento: str) -> tuple[list, dict]:
    carpeta = Biblioteca(raiz, entornos_gym(ruta)).ruta(id_elemento)
    return cargar_demostraciones(carpeta / ARCHIVO_DEMOSTRACIONES, *_espacios(ruta))


def test_jugar_a_mano_y_guardar(app):
    cliente, gestor, raiz, ruta = app
    trabajo = _crear(cliente, modo="manual")
    id_trabajo = trabajo["id"]
    assert trabajo["argumentos"]["fps"] == 50 and trabajo["argumentos"]["vista"] is True
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        # Empieza parada, con la imagen del estado inicial, hasta que se pulsa una tecla.
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 1), LIMITE)
        assert gestor.ultima_imagen(id_trabajo)[:2] == JPEG
        ws.send_json({"tipo": "accion", "accion": 0})  # a la izquierda: cae enseguida
        leer_hasta(ws, lambda m: isinstance(m, dict) and m["tipo"] == "partida_terminada")
        # La siguiente espera otra vez, aunque la tecla siga pulsada.
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 2), LIMITE)
        ws.send_json({"tipo": "finalizar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    final = _final(mensajes)
    assert final["estado"] == "terminado", final
    (partida,) = ResultadoSesion.model_validate(final["resultado"]).partidas
    # La primera partida de la serie de demostraciones.semilla, como la grabación de la E1.
    serie = semillas_grabacion(final["argumentos"]["semilla"])[0]
    assert (partida.indice, partida.semilla) == (0, semilla_partida(serie, 0))
    # Los progresos del directo tienen la forma del contrato y las imágenes son JPEG.
    for mensaje in mensajes:
        if isinstance(mensaje, bytes):
            assert mensaje[:2] == JPEG
        elif mensaje["tipo"] == "progreso":
            ProgresoSesionApi.model_validate(mensaje["medidas"])
    eventos = gestor.eventos_propios(id_trabajo)
    assert [EventoPartidaTerminada.model_validate(e).partida for e in eventos] == [partida]
    # Guardarla: sale en la biblioteca, humana, con la partida entera.
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "Mi partida", "partidas": [0]})
    assert respuesta.status_code == 200, respuesta.json()
    guardado = respuesta.json()
    assert (guardado["partidas"], guardado["pares"]) == (1, partida.pasos)
    elemento = cliente.get(f"/api/biblioteca/{guardado['id']}").json()
    assert elemento["valido"] and elemento["fuente"] == "humano", elemento
    (en_biblioteca,) = cliente.get(f"/api/biblioteca/{guardado['id']}/partidas").json()
    assert (en_biblioteca["pasos"], en_biblioteca["retorno"]) == (partida.pasos,
                                                                 partida.retorno)
    (trayectoria,), metadatos = _guardadas(raiz, ruta, guardado["id"])
    assert (trayectoria.acciones == 0).all()
    assert metadatos["partidas"] == [{"id_episodio": 0, "semilla": partida.semilla}]


def test_ver_al_experto_sin_vista_y_guardar(app, tmp_path):
    cliente, gestor, raiz, ruta = app
    id_experto = _experto(tmp_path)
    trabajo = _crear(cliente, modo="experto", experto=id_experto, partidas=3, semilla=5,
                     vista=False)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo['id']}") as ws:
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    final = _final(mensajes)
    assert final["estado"] == "terminado", final
    partidas = ResultadoSesion.model_validate(final["resultado"]).partidas
    assert [p.indice for p in partidas] == [0, 1, 2]
    # Sin vista: ni imágenes ni un progreso por paso, uno por partida. El historial de
    # la conexión trae como mucho el último de antes de conectar y después llegan los
    # demás en directo; el gestor solo guarda el último, pero cuenta todos.
    assert not any(isinstance(m, bytes) for m in mensajes)
    esperados = [(i + 1, p.pasos) for i, p in enumerate(partidas)]
    vistos = [(m["partida"], m["paso"]) for m in
              [m for m in mensajes if isinstance(m, dict) and m["tipo"] == "historial"][0][
                  "progreso"]
              + [m["medidas"] for m in mensajes
                 if isinstance(m, dict) and m["tipo"] == "progreso"]]
    assert vistos and vistos == esperados[len(esperados) - len(vistos):]
    assert final["progresos"] == 3
    assert [(p["partida"], p["paso"]) for p in gestor.historial(trabajo["id"])] == [
        esperados[-1]]
    respuesta = cliente.post(f"/api/sesiones/{trabajo['id']}/guardar",
                             json={"nombre": "Del experto", "partidas": [0, 2]})
    assert respuesta.status_code == 200, respuesta.json()
    guardado = respuesta.json()
    elemento = cliente.get(f"/api/biblioteca/{guardado['id']}").json()
    assert elemento["valido"] and elemento["fuente"] == "experto", elemento
    trayectorias, metadatos = _guardadas(raiz, ruta, guardado["id"])
    assert [t.id_episodio for t in trayectorias] == [0, 2]
    assert metadatos["sesion"]["experto"] == id_experto
    assert [p["semilla"] for p in metadatos["sesion"]["partidas"]] == [
        partidas[0].semilla, partidas[2].semilla]


def test_ver_al_experto_con_vista(app, tmp_path):
    cliente, gestor, _, _ = app
    id_experto = _experto(tmp_path)
    trabajo = _crear(cliente, modo="experto", experto=id_experto, partidas=1)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo['id']}") as ws:
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    (partida,) = ResultadoSesion.model_validate(_final(mensajes)["resultado"]).partidas
    # Un progreso por paso y por el estado inicial (los cuenta todos, aunque el gestor
    # guarde solo el último), cada uno con su imagen.
    assert _final(mensajes)["progresos"] == partida.pasos + 1
    assert [p["paso"] for p in gestor.historial(trabajo["id"])] == [partida.pasos]
    imagenes = [m for m in mensajes if isinstance(m, bytes)]
    assert imagenes and all(i[:2] == JPEG for i in imagenes)


def test_reconectar_no_pierde_nada_y_cerrar_una_pestana_no_la_cancela(app):
    cliente, gestor, _, _ = app
    id_trabajo = _crear(cliente, modo="manual")["id"]
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as primera:
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 1), LIMITE)
        primera.send_json({"tipo": "accion", "accion": 1})
        esperar_hasta(lambda: len(gestor.eventos_propios(id_trabajo)) == 1, LIMITE)
        with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as segunda:
            segunda.receive_json()  # estado
            historial = segunda.receive_json()
            assert historial["tipo"] == "historial"
            assert historial["eventos"] == gestor.eventos_propios(id_trabajo)
            # Del progreso, solo el último (uno por paso sería demasiado); las partidas
            # terminadas, todas en los eventos.
            (ultimo,) = historial["progreso"]
            assert ultimo["partida"] >= 1
            # Como cerrar_y_esperar, pero queda la suscripción de la otra pestaña.
            primera.close()
            esperar_hasta(lambda: len(gestor._observadores) == 1, LIMITE)
            assert gestor.obtener(id_trabajo)["estado"] == "en_marcha"  # sigue la otra
            segunda.send_json({"tipo": "finalizar"})
            mensajes, codigo = leer_hasta_cierre(segunda)
    assert codigo == 1000 and _final(mensajes)["estado"] == "terminado"


def test_cerrar_el_websocket_sin_finalizar_la_descarta(app):
    cliente, gestor, _, _ = app
    id_trabajo = _crear(cliente, modo="manual")["id"]
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 1), LIMITE)
        ws.send_json({"tipo": "accion", "accion": 0})
        esperar_hasta(lambda: len(gestor.eventos_propios(id_trabajo)) == 1, LIMITE)
        cerrar_y_esperar(ws, gestor)
    assert gestor.esperar(id_trabajo, LIMITE)["estado"] == "cancelado"
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409


def test_finalizar_a_mitad_de_partida_en_mountaincar(app):
    """Sin tecla, MountainCar sigue sin acelerar; finalizar descarta la partida en curso."""
    cliente, gestor, _, _ = app
    id_trabajo = _crear(cliente, entorno="mountaincar", modo="manual")["id"]
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 1), LIMITE)
        ws.send_json({"tipo": "empezar"})
        esperar_hasta(lambda: _ultimo(gestor, id_trabajo)["paso"] >= 10, LIMITE)
        assert not _ultimo(gestor, id_trabajo)["esperando"]
        ws.send_json({"tipo": "finalizar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    assert _final(mensajes)["resultado"] == {"partidas": []}
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409 and "no tiene partidas" in respuesta.json()["detail"]


def test_descartar_tras_finalizar(app):
    cliente, gestor, _, _ = app
    id_trabajo = _crear(cliente, modo="manual")["id"]
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        esperar_hasta(lambda: _esperando(gestor, id_trabajo, 1), LIMITE)
        ws.send_json({"tipo": "accion", "accion": 1})
        leer_hasta(ws, lambda m: isinstance(m, dict) and m["tipo"] == "partida_terminada")
        ws.send_json({"tipo": "finalizar"})
        leer_hasta_cierre(ws)
    assert cliente.delete(f"/api/sesiones/{id_trabajo}").status_code == 204
    respuesta = cliente.post(f"/api/sesiones/{id_trabajo}/guardar",
                             json={"nombre": "X", "partidas": [0]})
    assert respuesta.status_code == 409 and "se descartaron" in respuesta.json()["detail"]
    assert cliente.get("/api/biblioteca/demostraciones").json() == []


def test_la_misma_semilla_juega_las_mismas_partidas(app, tmp_path):
    cliente, gestor, raiz, ruta = app
    id_experto = _experto(tmp_path)
    guardadas = []
    for _ in range(2):
        trabajo = _crear(cliente, modo="experto", experto=id_experto, partidas=2,
                         vista=False)
        gestor.esperar(trabajo["id"], LIMITE)
        respuesta = cliente.post(f"/api/sesiones/{trabajo['id']}/guardar",
                                 json={"nombre": "X", "partidas": [0, 1]})
        guardadas.append(_guardadas(raiz, ruta, respuesta.json()["id"])[0])
    for a, b in zip(*guardadas):
        np.testing.assert_array_equal(a.estados, b.estados)
        np.testing.assert_array_equal(a.acciones, b.acciones)
