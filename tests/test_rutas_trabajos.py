"""Tests de las rutas de trabajos (src/app/rutas_trabajos.py): HTTP y WebSocket.

Los trabajos se crean directamente en el gestor, con las tareas de juguete de
tareas_app.py, porque la API no tiene una ruta genérica para crearlos. Arrancan
procesos de verdad.
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from src.app.api import crear_app
from src.app.rutas_trabajos import CIERRE_NO_EXISTE, ColaEnvio, a_json_finito
from src.app.trabajos import GestorTrabajos, SinHueco
from test_rutas_laboratorio import configs_con_biblioteca

RAIZ = Path(__file__).resolve().parents[1]
LIMITE = 30.0


def vivo(pid: int) -> bool:
    """Si el proceso existe todavía (tampoco como zombi sin recoger)."""
    return Path(f"/proc/{pid}").exists()


def esperar_hasta(condicion: Callable[[], bool], limite: float = LIMITE) -> None:
    """Espera a que la condición se cumpla o falla el test."""
    fin = time.monotonic() + limite
    while not condicion():
        if time.monotonic() > fin:
            pytest.fail("la condición no se cumplió a tiempo")
        time.sleep(0.02)


def _sin_hueco() -> None:
    """Ruta de prueba para el manejador de SinHueco."""
    raise SinHueco("No hay núcleos libres")


@pytest.fixture
def app_y_gestor(tmp_path: Path) -> Iterator[tuple[TestClient, GestorTrabajos]]:
    """Aplicación con un gestor de dos procesos; al salir se apaga y lo cierra."""
    gestor = GestorTrabajos(2)
    app = crear_app(configs_con_biblioteca(tmp_path), gestor)
    # Delante de las demás rutas: si existe web/dist, la raíz atiende todo lo que quede
    # detrás, también esta ruta de prueba.
    app.router.routes.insert(0, APIRoute("/api/prueba-sin-hueco", _sin_hueco))
    with TestClient(app) as cliente:
        yield cliente, gestor
    gestor.cerrar()


def contar(gestor: GestorTrabajos, interactivo: bool = False) -> str:
    """Trabajo que cuenta hasta recibir {"tipo": "finalizar"}; espera a que avance si arranca."""
    trabajo = gestor.crear("sesion" if interactivo else "entrenamiento",
                           "tareas_app:contar_hasta_orden", interactivo=interactivo)
    if trabajo["estado"] == "en_marcha":
        esperar_hasta(lambda: len(gestor.historial(trabajo["id"])) >= 3)
    return trabajo["id"]


def leer(ws: Any) -> Any:
    """Siguiente mensaje: dict si es JSON, bytes si es binario; lanza si se cierra."""
    mensaje = ws.receive()
    if mensaje["type"] == "websocket.close":
        raise WebSocketDisconnect(mensaje.get("code", 1000))
    if mensaje.get("text") is not None:
        return json.loads(mensaje["text"])
    return mensaje["bytes"]


def leer_hasta_cierre(ws: Any, maximo: int = 100_000) -> tuple[list[Any], int]:
    """Lee todos los mensajes hasta que el servidor cierra; devuelve (mensajes, código)."""
    mensajes = []
    for _ in range(maximo):
        try:
            mensajes.append(leer(ws))
        except WebSocketDisconnect as cierre:
            return mensajes, cierre.code
    pytest.fail("el servidor no cerró la conexión")


def leer_hasta(ws: Any, condicion: Callable[[Any], bool], maximo: int = 100_000) -> list[Any]:
    """Lee mensajes hasta uno que cumpla la condición (incluido)."""
    mensajes = []
    for _ in range(maximo):
        mensajes.append(leer(ws))
        if condicion(mensajes[-1]):
            return mensajes
    pytest.fail("no llegó el mensaje esperado")


def cerrar_y_esperar(ws: Any, gestor: GestorTrabajos) -> None:
    """Cierra desde el navegador y espera a que el servidor termine con la conexión.

    El cliente de pruebas de Starlette interrumpe la función del WebSocket al salir
    del ``with`` aunque no haya acabado de procesar el cierre (Uvicorn no lo hace).
    Esperar a que se quite su suscripción evita esa carrera, que es del cliente de
    pruebas y no de la API.
    """
    ws.close()
    esperar_hasta(lambda: not gestor._observadores)


def es_estado(estado: str) -> Callable[[Any], bool]:
    """Condición: mensaje de estado con ese estado."""
    return lambda m: isinstance(m, dict) and m.get("tipo") == "estado" and \
        m["trabajo"]["estado"] == estado


# --- HTTP ---------------------------------------------------------------------------

def test_listar_obtener_y_filtrar(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    assert cliente.get("/api/trabajos").json() == []
    a = gestor.crear("entrenamiento", "tareas_app:sumar", {"numeros": [1, 2]},
                     publicos={"entorno": "cartpole"})["id"]
    b = gestor.crear("comparacion", "tareas_app:sumar", {"numeros": [3]})["id"]
    for id_ in (a, b):
        gestor.esperar(id_, LIMITE)
    lista = cliente.get("/api/trabajos").json()
    assert [t["id"] for t in lista] == [a, b]
    comparaciones = cliente.get("/api/trabajos", params={"tipo": "comparacion"}).json()
    assert [t["id"] for t in comparaciones] == [b]
    assert cliente.get("/api/trabajos", params={"tipo": "otro"}).json() == []
    uno = cliente.get(f"/api/trabajos/{a}").json()
    assert uno["estado"] == "terminado"
    assert uno["resultado"] == {"suma": 3}
    assert uno["progresos"] == 2
    assert uno["argumentos"] == {"entorno": "cartpole"}  # los públicos, no los de la tarea
    assert cliente.get(f"/api/trabajos/{b}").json()["argumentos"] == {}
    assert set(uno) == {"id", "tipo", "estado", "argumentos", "interactivo", "creado",
                        "iniciado", "terminado", "progresos", "resultado", "error"}


def test_un_trabajo_que_no_existe_da_404(app_y_gestor) -> None:
    cliente, _ = app_y_gestor
    for metodo, ruta in [("get", ""), ("post", "/pausar"), ("post", "/reanudar"),
                         ("post", "/cancelar")]:
        respuesta = getattr(cliente, metodo)(f"/api/trabajos/no-existe{ruta}")
        assert respuesta.status_code == 404
        assert respuesta.json() == {"detail": "No existe el trabajo no-existe"}


def test_pausar_reanudar_y_cancelar_por_http(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    assert cliente.post(f"/api/trabajos/{trabajo}/pausar").json()["estado"] == "pausado"
    assert cliente.post(f"/api/trabajos/{trabajo}/reanudar").json()["estado"] == "en_marcha"
    cliente.post(f"/api/trabajos/{trabajo}/cancelar")
    assert gestor.esperar(trabajo, LIMITE)["estado"] == "cancelado"
    assert cliente.get(f"/api/trabajos/{trabajo}").json()["estado"] == "cancelado"


@pytest.mark.parametrize("accion", ["reanudar", "cancelar"])
def test_una_operacion_que_no_vale_en_su_estado_da_409(app_y_gestor, accion) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("entrenamiento", "tareas_app:sumar", {"numeros": [1]})["id"]
    gestor.esperar(trabajo, LIMITE)
    respuesta = cliente.post(f"/api/trabajos/{trabajo}/{accion}")
    assert respuesta.status_code == 409
    assert "terminado" in respuesta.json()["detail"]


def test_pausar_uno_en_cola_da_409(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    ocupados = [contar(gestor), contar(gestor)]
    en_cola = gestor.crear("entrenamiento", "tareas_app:sumar", {"numeros": [1]})["id"]
    respuesta = cliente.post(f"/api/trabajos/{en_cola}/pausar")
    assert respuesta.status_code == 409
    assert "en_cola" in respuesta.json()["detail"]
    for trabajo in ocupados:
        gestor.enviar_orden(trabajo, {"tipo": "finalizar"})


def test_sin_hueco_da_503(app_y_gestor) -> None:
    cliente, _ = app_y_gestor
    respuesta = cliente.get("/api/prueba-sin-hueco")
    assert respuesta.status_code == 503
    assert respuesta.json() == {"detail": "No hay núcleos libres"}


def test_estado_cuenta_los_huecos_libres(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    assert cliente.get("/api/estado").json()["libres"] == 2
    trabajo = contar(gestor)
    estado = cliente.get("/api/estado").json()
    assert (estado["procesos"], estado["libres"]) == (2, 1)
    gestor.enviar_orden(trabajo, {"tipo": "finalizar"})
    gestor.esperar(trabajo, LIMITE)
    assert cliente.get("/api/estado").json()["libres"] == 2


def test_los_numeros_no_finitos_salen_como_null_por_http(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("entrenamiento", "tareas_app:progreso_no_finito")["id"]
    gestor.esperar(trabajo, LIMITE)
    respuesta = cliente.get(f"/api/trabajos/{trabajo}")
    assert respuesta.status_code == 200
    assert respuesta.json()["resultado"] == {"perdida": None}


def test_apagar_la_api_cancela_los_trabajos(tmp_path: Path) -> None:
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(configs_con_biblioteca(tmp_path), gestor)):
        trabajo = contar(gestor)
        proceso = gestor._trabajos[trabajo].proceso.pid
    assert gestor.obtener(trabajo)["estado"] == "cancelado"
    assert not vivo(proceso)


# --- WebSocket -------------------------------------------------------------------------

def test_conectarse_a_uno_acabado_da_la_foto_y_cierra(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("entrenamiento", "tareas_app:mandar_imagenes", {"cuantas": 3})["id"]
    gestor.esperar(trabajo, LIMITE)
    esperar_hasta(lambda: gestor.ultima_imagen(trabajo) == b"imagen-2")
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    assert mensajes[0]["tipo"] == "estado"
    assert mensajes[0]["trabajo"]["estado"] == "terminado"
    assert mensajes[1] == {"tipo": "historial", "progreso": [{"imagenes": 3}], "eventos": []}
    assert mensajes[2:] == [b"imagen-2"]


def test_seguir_en_directo_hasta_el_final(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        estado, historial = leer(ws), leer(ws)
        assert estado["trabajo"]["estado"] == "en_marcha"
        assert historial["tipo"] == "historial"
        en_directo = leer_hasta(ws, lambda m: m["tipo"] == "progreso")
        ws.send_json({"tipo": "finalizar"})  # una orden cualquiera pasa tal cual al trabajo
        resto, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    mensajes = en_directo + resto
    assert es_estado("terminado")(mensajes[-1])
    assert mensajes[-1]["trabajo"]["resultado"]["ordenes"] == [{"tipo": "finalizar"}]
    progresos = [m["medidas"] for m in mensajes if m["tipo"] == "progreso"]
    # Foto más directo: exactamente todo el progreso, sin huecos ni repetidos.
    assert historial["progreso"] + progresos == gestor.historial(trabajo)


def test_reconectarse_a_mitad_recupera_todo(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        leer_hasta(ws, lambda m: m["tipo"] == "progreso")
        cerrar_y_esperar(ws, gestor)
    # La conexión se cerró, pero un entrenamiento sigue.
    time.sleep(0.2)
    assert gestor.obtener(trabajo)["estado"] == "en_marcha"
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        _, historial = leer(ws), leer(ws)
        ws.send_json({"tipo": "finalizar"})
        resto, _ = leer_hasta_cierre(ws)
    progresos = [m["medidas"] for m in resto if m["tipo"] == "progreso"]
    assert historial["progreso"] + progresos == gestor.historial(trabajo)
    assert len(historial["progreso"]) >= 3


def test_controles_por_websocket(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_json({"tipo": "pausar"})
        leer_hasta(ws, es_estado("pausado"))
        ws.send_json({"tipo": "reanudar"})
        leer_hasta(ws, es_estado("en_marcha"))
        ws.send_json({"tipo": "cancelar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    assert es_estado("cancelado")(mensajes[-1])


@pytest.mark.parametrize("enviado, error", [
    ("esto no es json", "no es JSON"),
    ("[1, 2]", "«tipo»"),
    ('{"accion": 1}', "«tipo»"),
    ('{"tipo": ""}', "«tipo»"),
    ('{"tipo": 3}', "«tipo»"),
])
def test_un_mensaje_que_no_vale_da_error_y_la_conexion_sigue(app_y_gestor, enviado,
                                                              error) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_text(enviado)
        respuesta = leer_hasta(ws, lambda m: m["tipo"] == "error")[-1]
        assert error in respuesta["mensaje"]
        ws.send_json({"tipo": "finalizar"})
        leer_hasta_cierre(ws)
    assert gestor.obtener(trabajo)["estado"] == "terminado"


def test_un_control_que_no_vale_da_error_y_la_conexion_sigue(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_json({"tipo": "reanudar"})
        respuesta = leer_hasta(ws, lambda m: m["tipo"] == "error")[-1]
        assert "en_marcha" in respuesta["mensaje"]
        ws.send_json({"tipo": "finalizar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    assert es_estado("terminado")(mensajes[-1])


def test_un_trabajo_que_no_existe_da_error_y_cierra_con_4404(app_y_gestor) -> None:
    cliente, _ = app_y_gestor
    with cliente.websocket_connect("/api/trabajos/no-existe") as ws:
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == CIERRE_NO_EXISTE
    assert mensajes == [{"tipo": "error", "mensaje": "No existe el trabajo no-existe"}]


def test_cerrar_la_conexion_de_una_sesion_la_cancela(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    sesion = contar(gestor, interactivo=True)
    with cliente.websocket_connect(f"/api/trabajos/{sesion}") as ws:
        leer(ws), leer(ws)
        cerrar_y_esperar(ws, gestor)
    assert gestor.esperar(sesion, LIMITE)["estado"] == "cancelado"


def test_con_dos_pestanas_una_sesion_sigue_hasta_cerrar_la_ultima(app_y_gestor) -> None:
    """Regresión: con dos pestañas siguiendo una sesión, cerrar la segunda cancelaba la
    partida de la primera."""
    cliente, gestor = app_y_gestor
    sesion = contar(gestor, interactivo=True)
    with cliente.websocket_connect(f"/api/trabajos/{sesion}") as primera:
        leer(primera), leer(primera)
        with cliente.websocket_connect(f"/api/trabajos/{sesion}") as segunda:
            leer(segunda), leer(segunda)
            esperar_hasta(lambda: len(gestor._observadores) == 2)
            segunda.close()
            esperar_hasta(lambda: len(gestor._observadores) == 1)
        antes = len(gestor.historial(sesion))
        esperar_hasta(lambda: len(gestor.historial(sesion)) > antes + 3)
        assert gestor.obtener(sesion)["estado"] == "en_marcha"
        # La primera pestaña sigue recibiendo y mandando.
        primera.send_json({"tipo": "pausar"})
        leer_hasta(primera, es_estado("pausado"))
        cerrar_y_esperar(primera, gestor)
    assert gestor.esperar(sesion, LIMITE)["estado"] == "cancelado"


def test_un_mensaje_binario_da_error_y_la_conexion_sigue(app_y_gestor) -> None:
    """Regresión: un mensaje binario salía de receive_text con una excepción y la
    conexión se quedaba muda, sin eventos ni cierre."""
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_bytes(b"\x00\x01")
        respuesta = leer_hasta(ws, lambda m: isinstance(m, dict) and m["tipo"] == "error")[-1]
        assert "texto JSON" in respuesta["mensaje"]
        ws.send_json({"tipo": "finalizar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000 and es_estado("terminado")(mensajes[-1])


def test_un_error_inesperado_al_atender_un_mensaje_no_se_pierde(app_y_gestor,
                                                                 monkeypatch) -> None:
    """Regresión: una excepción del receptor se trataba como una desconexión y se perdía."""
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)

    def rota(id_trabajo: str) -> None:
        raise RuntimeError("fallo inesperado")

    monkeypatch.setattr(gestor, "pausar", rota)
    with pytest.raises(RuntimeError, match="fallo inesperado"):
        with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
            leer(ws), leer(ws)
            ws.send_json({"tipo": "pausar"})
            leer_hasta_cierre(ws)
    gestor.enviar_orden(trabajo, {"tipo": "finalizar"})


def test_finalizar_en_pausa_reanuda_y_termina(app_y_gestor) -> None:
    """Regresión: tras pausar y finalizar, el trabajo seguía en pausa ocupando su hueco."""
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_json({"tipo": "pausar"})
        leer_hasta(ws, es_estado("pausado"))
        ws.send_json({"tipo": "finalizar"})
        mensajes, codigo = leer_hasta_cierre(ws)
    estados = [m["trabajo"]["estado"] for m in mensajes
               if isinstance(m, dict) and m["tipo"] == "estado"]
    assert codigo == 1000 and estados == ["en_marcha", "terminado"]


def test_cerrar_la_conexion_de_un_entrenamiento_no_lo_para(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        cerrar_y_esperar(ws, gestor)
    antes = len(gestor.historial(trabajo))
    esperar_hasta(lambda: len(gestor.historial(trabajo)) > antes + 3)
    assert gestor.obtener(trabajo)["estado"] == "en_marcha"
    gestor.enviar_orden(trabajo, {"tipo": "finalizar"})


def numero(imagen: bytes) -> int:
    """Número de una imagen de juguete «imagen-N»."""
    return int(imagen.decode().split("-")[1])


def test_las_imagenes_llegan_en_binario_y_en_orden(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("entrenamiento", "tareas_app:imagenes_hasta_orden")["id"]
    esperar_hasta(lambda: gestor.ultima_imagen(trabajo) is not None)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        imagenes = leer_hasta(ws, lambda m: isinstance(m, bytes) and numero(m) >= 20)
        ws.send_json({"tipo": "finalizar"})
        resto, _ = leer_hasta_cierre(ws)
    numeros = [numero(m) for m in imagenes + resto if isinstance(m, bytes)]
    # Pueden saltarse imágenes si el navegador va lento, pero nunca van hacia atrás.
    assert numeros == sorted(numeros)
    assert len(set(numeros)) == len(numeros)


def test_los_numeros_no_finitos_salen_como_null_por_websocket(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("entrenamiento", "tareas_app:progreso_no_finito")["id"]
    gestor.esperar(trabajo, LIMITE)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        mensajes, _ = leer_hasta_cierre(ws)
    assert mensajes[1]["progreso"] == [{"nan": None, "infinito": None, "normal": 1.5}]
    assert mensajes[0]["trabajo"]["resultado"] == {"perdida": None}


# --- a_json_finito -------------------------------------------------------------------

def test_a_json_finito() -> None:
    entrada = {"a": float("nan"), "b": [float("inf"), -float("inf"), 2.0, (1, np.float64(0.5))],
               "c": {"d": np.int64(3), "e": np.float32("nan")}, "f": "texto", "g": None,
               "h": True, 4: 1}
    salida = a_json_finito(entrada)
    assert salida == {"a": None, "b": [None, None, 2.0, [1, 0.5]],
                      "c": {"d": 3, "e": None}, "f": "texto", "g": None, "h": True, "4": 1}
    assert type(salida["c"]["d"]) is int
    json.dumps(salida, allow_nan=False)


# --- ColaEnvio ---------------------------------------------------------------------

def _imagen(i: int) -> dict[str, Any]:
    return {"tipo": "imagen", "datos": f"imagen-{i}".encode()}


def test_cola_envio_manda_una_vez_la_ultima_de_varias_imagenes() -> None:
    async def probar() -> list[Any]:
        cola = ColaEnvio()
        for i in range(5):
            cola.poner(_imagen(i))
        primero = await cola.sacar()
        return [primero, cola.vacia()]
    assert asyncio.run(probar()) == [b"imagen-4", True]


def test_cola_envio_conserva_el_orden_de_los_eventos() -> None:
    progreso = {"tipo": "progreso", "medidas": {"paso": 1}}
    estado = {"tipo": "estado", "trabajo": {"estado": "terminado"}}

    async def probar() -> list[Any]:
        cola = ColaEnvio()
        cola.poner(_imagen(0))
        cola.poner(progreso)
        cola.poner(_imagen(1))  # después del progreso: no puede adelantarlo
        cola.poner(_imagen(2))  # seguida de la 1: la sustituye
        cola.poner(estado)
        sacados = [await cola.sacar() for _ in range(3)]
        assert cola.vacia()
        cola.poner(_imagen(3))  # tras enviar, una imagen nueva vuelve a entrar
        return sacados + [await cola.sacar()]

    # Regresión: antes salía [imagen-2, progreso, estado]: la imagen nueva ocupaba el
    # sitio de la 0 y adelantaba al progreso que había llegado antes que ella. Tampoco se
    # guarda la 0: la sustituye la 2, que va después del progreso.
    sacados = asyncio.run(probar())
    assert sacados[:3] == [progreso, b"imagen-2", estado] and sacados[3:] == [b"imagen-3"]


def test_cola_envio_no_acumula_imagenes_aunque_se_alternen_con_el_progreso() -> None:
    """Regresión: con imágenes y progreso alternados, un cliente lento recibía todas las
    imágenes. Ahora solo espera una, la última, y todo el progreso en orden."""
    async def probar() -> list[Any]:
        cola = ColaEnvio()
        for i in range(100):
            cola.poner(_imagen(i))
            cola.poner({"tipo": "progreso", "medidas": {"paso": i}})
        sacados = []
        while not cola.vacia():
            sacados.append(await cola.sacar())
        return sacados

    sacados = asyncio.run(probar())
    imagenes = [s for s in sacados if isinstance(s, bytes)]
    assert imagenes == [b"imagen-99"]
    assert [s["medidas"]["paso"] for s in sacados if isinstance(s, dict)] == list(range(100))
    assert sacados.index(b"imagen-99") == 99  # después del progreso 98, antes del 99


def test_cola_envio_una_imagen_que_llega_mientras_se_envia_la_anterior() -> None:
    async def probar() -> list[Any]:
        cola = ColaEnvio()
        cola.poner(_imagen(0))
        primera = await cola.sacar()  # ya salió: la 1 no puede sustituirla
        cola.poner(_imagen(1))
        cola.poner(_imagen(2))
        return [primera, await cola.sacar(), cola.vacia()]

    assert asyncio.run(probar()) == [b"imagen-0", b"imagen-2", True]


# --- Protocolo único: eventos propios y órdenes por tipo ----------------------------------

def test_los_eventos_propios_llegan_en_directo_y_al_reconectar(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("sesion", "tareas_app:eventos_propios", interactivo=True)["id"]
    esperar_hasta(lambda: len(gestor.eventos_propios(trabajo)) == 2)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        _, historial = leer(ws), leer(ws)
        ws.send_json({"tipo": "finalizar"})
        resto, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    assert [e["partida"]["indice"] for e in historial["eventos"]] == [0, 1]
    assert historial["eventos"][0] == {"tipo": "partida_terminada", "partida": {
        "indice": 0, "pasos": 10, "retorno": 1.5, "semilla": 7}}
    en_directo = [m for m in resto if m["tipo"] == "partida_terminada"]
    # Llega tal cual, sin su número interno.
    assert en_directo == [{"tipo": "partida_terminada", "partida": {
        "indice": 2, "pasos": 3, "retorno": 0.0, "semilla": 8}}]
    assert es_estado("terminado")(resto[-1])


def test_una_sesion_acepta_acciones_y_un_entrenamiento_no(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    sesion = contar(gestor, interactivo=True)
    with cliente.websocket_connect(f"/api/trabajos/{sesion}") as ws:
        leer(ws), leer(ws)
        ws.send_json({"tipo": "accion", "accion": 1})
        ws.send_json({"tipo": "accion", "accion": None})
        ws.send_json({"tipo": "vista", "activa": True})  # no vale en una sesión
        error = leer_hasta(ws, lambda m: m["tipo"] == "error")[-1]
        assert "no válida para un trabajo de tipo sesion" in error["mensaje"]
        ws.send_json({"tipo": "finalizar"})
        resto, _ = leer_hasta_cierre(ws)
    assert resto[-1]["trabajo"]["resultado"]["ordenes"] == [
        {"tipo": "accion", "accion": 1}, {"tipo": "accion", "accion": None},
        {"tipo": "finalizar"}]


def test_una_comparacion_acepta_la_velocidad_y_un_entrenamiento_no(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("comparacion", "tareas_app:contar_hasta_orden")["id"]
    esperar_hasta(lambda: len(gestor.historial(trabajo)) >= 3)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_json({"tipo": "velocidad", "factor": 2})
        ws.send_json({"tipo": "velocidad", "factor": 3})  # no es una de las admitidas
        error = leer_hasta(ws, lambda m: m["tipo"] == "error")[-1]
        assert "tiene que ser uno de 0.5, 1, 2" in error["mensaje"]
        ws.send_json({"tipo": "velocidad", "factor": 0.5})
        ws.send_json({"tipo": "finalizar"})
        resto, _ = leer_hasta_cierre(ws)
    assert resto[-1]["trabajo"]["resultado"]["ordenes"] == [
        {"tipo": "velocidad", "factor": 2.0}, {"tipo": "velocidad", "factor": 0.5},
        {"tipo": "finalizar"}]


@pytest.mark.parametrize("orden, mensaje", [
    ({"tipo": "accion", "accion": 1}, "no válida para un trabajo de tipo entrenamiento"),
    ({"tipo": "velocidad", "factor": 1}, "no válida para un trabajo de tipo entrenamiento"),
    ({"tipo": "vista"}, "activa"),
    ({"tipo": "vista", "activa": "si"}, "activa"),
])
def test_una_orden_que_no_vale_no_llega_al_trabajo(app_y_gestor, orden, mensaje) -> None:
    cliente, gestor = app_y_gestor
    trabajo = contar(gestor)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        leer(ws), leer(ws)
        ws.send_json(orden)
        error = leer_hasta(ws, lambda m: m["tipo"] == "error")[-1]
        assert mensaje in error["mensaje"]
        ws.send_json({"tipo": "vista", "activa": True})
        ws.send_json({"tipo": "finalizar"})
        resto, _ = leer_hasta_cierre(ws)
    assert resto[-1]["trabajo"]["resultado"]["ordenes"] == [
        {"tipo": "vista", "activa": True}, {"tipo": "finalizar"}]


def test_el_websocket_manda_los_argumentos_publicos(app_y_gestor) -> None:
    cliente, gestor = app_y_gestor
    trabajo = gestor.crear("comparacion", "tareas_app:sumar",
                           {"numeros": [1], "ruta": "/interna"}, publicos={"partidas": 2})["id"]
    gestor.esperar(trabajo, LIMITE)
    with cliente.websocket_connect(f"/api/trabajos/{trabajo}") as ws:
        estado = ws.receive_json()
    assert estado["tipo"] == "estado"
    assert estado["trabajo"]["argumentos"] == {"partidas": 2}


def test_el_error_de_un_trabajo_no_lleva_rutas_del_servidor(app_y_gestor, capfd) -> None:
    # Regresión: el error era el repr de la excepción de la tarea, con las rutas
    # absolutas del servidor (por ejemplo, la carpeta .en_curso de la biblioteca).
    cliente, gestor = app_y_gestor
    raiz = RAIZ
    biblioteca = cliente.app.state.biblioteca.raiz
    configs = biblioteca.parent / "configs"  # configs_con_biblioteca las pone juntas
    mensaje = (f"en {biblioteca}/.en_curso/abc, {configs / 'default.yaml'}, "
               f"{raiz}/src/a.py y {raiz}x/otra")
    trabajo = gestor.crear("entrenamiento", "tareas_app:fallar", {"mensaje": mensaje})
    gestor.esperar(trabajo["id"], LIMITE)
    esperado = ("ValueError('en <biblioteca>/.en_curso/abc, <configs>/default.yaml, "
                f"<proyecto>/src/a.py y {raiz}x/otra')")
    assert cliente.get(f"/api/trabajos/{trabajo['id']}").json()["error"] == esperado
    with cliente.websocket_connect(f"/api/trabajos/{trabajo['id']}") as ws:
        assert leer(ws)["trabajo"]["error"] == esperado
    # El texto completo, con las rutas, se queda en el registro del servidor.
    assert mensaje in capfd.readouterr().err
