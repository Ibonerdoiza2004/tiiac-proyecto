"""Tests de punta a punta de los entrenamientos en la API: POST /api/entrenamientos con
los trabajadores de verdad (src/training/trabajadores.py) en el gestor de trabajos, con
los tamaños del smoke en el perfil de CartPole.

Lo que hace la ruta por sí sola (argumentos, cantidad, carpeta y errores) se prueba con
una tarea de juguete en test_rutas_laboratorio.py.
"""

from __future__ import annotations

import os
import shutil
import signal
import time
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
import yaml
from fastapi.testclient import TestClient
from test_rutas_laboratorio import CONFIGS
from test_rutas_trabajos import (cerrar_y_esperar, es_estado, esperar_hasta, leer_hasta,
                                 leer_hasta_cierre)
from test_trabajadores import SMOKE, CanalFalso, _conjunto

from src.app.api import crear_app
from src.app.contrato import ResultadoEntrenamiento
from src.app.trabajos import GestorTrabajos
from src.data.biblioteca import CARPETA_EN_CURSO, Biblioteca
from src.data.en_curso import leer_argumentos
from src.training.trabajadores import entornos_gym, tarea_entrenar_bc

LIMITE = 300
# Secciones del smoke que se ponen en el perfil de CartPole (el perfil manda sobre la base).
SECCIONES_SMOKE = ("trpo", "experto", "demostraciones", "bc", "gail", "evaluacion")


def _mezclar(destino: dict, origen: dict) -> None:
    """Mezcla origen en destino, sección a sección."""
    for clave, valor in origen.items():
        if isinstance(valor, dict) and isinstance(destino.get(clave), dict):
            _mezclar(destino[clave], valor)
        else:
            destino[clave] = valor


def _configs(tmp_path: Path) -> Path:
    """Copia configs/ con la biblioteca en tmp_path y los tamaños del smoke en CartPole."""
    copia = tmp_path / "configs"
    shutil.copytree(CONFIGS, copia)
    base = copia / "default.yaml"
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    cfg["aplicativo"]["biblioteca"] = str(tmp_path / "biblioteca")
    base.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    perfil = copia / "entornos" / "cartpole.yaml"
    datos = yaml.safe_load(perfil.read_text(encoding="utf-8"))
    _mezclar(datos, {seccion: SMOKE[seccion] for seccion in SECCIONES_SMOKE})
    perfil.write_text(yaml.safe_dump(datos, allow_unicode=True, sort_keys=False),
                      encoding="utf-8")
    return base


@pytest.fixture
def app(tmp_path) -> Iterator[tuple[TestClient, GestorTrabajos, Path]]:
    """Cliente, gestor de un hueco y raíz de la biblioteca, con un conjunto de CartPole."""
    gestor = GestorTrabajos(1)
    ruta = _configs(tmp_path)
    raiz = tmp_path / "biblioteca"
    with TestClient(crear_app(ruta, gestor)) as cliente:
        yield cliente, gestor, raiz
    gestor.cerrar()


def _seguir(cliente: TestClient, id_trabajo: str) -> list:
    """Sigue el trabajo por el WebSocket hasta que el servidor cierra."""
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        mensajes, codigo = leer_hasta_cierre(ws)
    assert codigo == 1000
    return mensajes


def _progresos(mensajes: list) -> list[dict]:
    """Medidas de todos los progresos (historial al conectar y en directo)."""
    historial = next(m for m in mensajes if isinstance(m, dict) and m["tipo"] == "historial")
    return historial["progreso"] + [m["medidas"] for m in mensajes
                                    if isinstance(m, dict) and m["tipo"] == "progreso"]


def _en_curso(raiz: Path) -> list[str]:
    carpeta = raiz / CARPETA_EN_CURSO
    return sorted(p.name for p in carpeta.iterdir()) if carpeta.exists() else []


@pytest.mark.parametrize("metodo", ["experto", "bc", "gail"])
def test_entrenar_de_punta_a_punta(app, metodo):
    cliente, gestor, raiz = app
    datos = [_conjunto(raiz)] if metodo != "experto" else []
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": datos, "nombre": f"Mi {metodo}"})
    assert respuesta.status_code == 201, respuesta.json()
    trabajo = respuesta.json()
    mensajes = _seguir(cliente, trabajo["id"])
    final = mensajes[-1]
    assert final["tipo"] == "estado" and final["trabajo"]["estado"] == "terminado", final
    resultado = ResultadoEntrenamiento.model_validate(final["trabajo"]["resultado"])
    assert resultado.modelo.nombre == f"Mi {metodo}" and not resultado.modelo.incompleto
    assert resultado.semilla == trabajo["argumentos"]["semilla"]
    progresos = _progresos(mensajes)
    unidad = "epoca" if metodo == "bc" else "iteracion"
    assert [p[unidad] for p in progresos] == list(range(1, len(progresos) + 1))
    assert all(isinstance(p["paso"], int) for p in progresos)
    seccion = {"experto": "trpo/", "gail": "discriminador/", "bc": "bc/train/perdida"}[metodo]
    assert all(any(clave.startswith(seccion) for clave in p) for p in progresos)
    # Guardado en la biblioteca, válido, y su carpeta en curso ya no está.
    biblioteca = Biblioteca(raiz, entornos_gym(CONFIGS / "default.yaml"))
    guardado = biblioteca.obtener(resultado.modelo.id)
    assert guardado["tipo"] == metodo and guardado["valido"], guardado
    assert guardado["origen"] == "dashboard" and guardado["entorno"] == "cartpole"
    assert _en_curso(raiz) == []
    if metodo != "experto":
        # Por defecto, todas las de train: 4 de las 6 del conjunto (con sus splits).
        assert trabajo["argumentos"]["cantidad"] == 4
        assert resultado.resumen["datos_biblioteca"] == datos[0]


def test_un_bc_por_la_api_es_el_del_trabajador(app, tmp_path):
    """Con lo que resuelve la ruta (semilla y cantidad por defecto), el mismo modelo."""
    cliente, gestor, raiz = app
    datos = [_conjunto(raiz)]
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": datos, "cantidad": 2})
    publicos = respuesta.json()["argumentos"]
    final = gestor.esperar(respuesta.json()["id"], LIMITE)
    directo = tarea_entrenar_bc({
        "ruta_config": str(tmp_path / "configs" / "default.yaml"), "biblioteca": str(raiz),
        "calidad_jpeg": 80, "imagen": None, "entorno": "cartpole", "nombre": publicos["nombre"],
        "ajustes": {},
        "semilla": publicos["semilla"], "vista": False,
        "wandb": {"activo": False, "grupo": None}, "huella_config": None, "checkpoint": None,
        "datos": datos,
        "cantidad": 2}, CanalFalso())
    biblioteca = Biblioteca(raiz, entornos_gym(CONFIGS / "default.yaml"))

    def pesos(id_modelo: str) -> dict:
        ruta = biblioteca.ruta(id_modelo) / "politica.pt"
        return torch.load(ruta, map_location="cpu", weights_only=True)["state_dict"]

    por_api = pesos(final["resultado"]["modelo"]["id"])
    por_trabajador = pesos(directo["modelo"]["id"])
    assert por_api.keys() == por_trabajador.keys()
    assert all(torch.equal(por_api[k], por_trabajador[k]) for k in por_api)
    assert final["resultado"]["resumen"]["cantidad"] == directo["resumen"]["cantidad"] == 2


def test_vista_y_finalizar_por_el_websocket(app):
    cliente, gestor, raiz = app
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "experto", "vista": True,
        "ajustes": {"experto": {"pasos_totales": 10_000_000}}})
    id_trabajo = respuesta.json()["id"]
    with cliente.websocket_connect(f"/api/trabajos/{id_trabajo}") as ws:
        leer_hasta(ws, lambda m: isinstance(m, bytes))
        ws.send_json({"tipo": "vista", "activa": False})
        leer_hasta(ws, lambda m: isinstance(m, dict) and m.get("tipo") == "progreso")
        ws.send_json({"tipo": "finalizar"})
        mensajes = leer_hasta(ws, es_estado("terminado"))
        cerrar_y_esperar(ws, gestor)
    resultado = ResultadoEntrenamiento.model_validate(mensajes[-1]["trabajo"]["resultado"])
    assert resultado.modelo.incompleto
    assert resultado.resumen["pasos"] < 10_000_000
    assert _en_curso(raiz) == []


def test_sin_hueco_espera_en_la_cola_con_su_carpeta_ya_creada(app):
    cliente, gestor, raiz = app
    ocupado = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden")
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                          "metodo": "experto"})
    assert respuesta.status_code == 201 and respuesta.json()["estado"] == "en_cola"
    # Ya tiene su carpeta con los argumentos: si se apagara ahora, se podría retomar.
    [carpeta] = _en_curso(raiz)
    metodo, argumentos = leer_argumentos(raiz / CARPETA_EN_CURSO / carpeta)
    assert metodo == "experto"
    assert argumentos["semilla"] == respuesta.json()["argumentos"]["semilla"]
    gestor.enviar_orden(ocupado["id"], {"tipo": "finalizar"})
    assert gestor.esperar(respuesta.json()["id"], LIMITE)["estado"] == "terminado"
    assert _en_curso(raiz) == []


@pytest.mark.parametrize("metodo, ajustes, unidad", [
    ("bc", {"bc": {"epocas_maximas": 100_000, "paciencia": 100_000}}, "epoca"),
    ("experto", {"experto": {"pasos_totales": 10_000_000}}, "iteracion"),
    ("gail", {"gail": {"iteraciones": 100_000}}, "iteracion")])
def test_un_cortado_se_lista_y_se_reanuda_por_la_api(app, metodo, ajustes, unidad):
    """Un corte de verdad (el proceso muere) y la reanudación desde su checkpoint; el
    experto y GAIL, con la vista encendida al reanudar."""
    cliente, gestor, raiz = app
    datos = [_conjunto(raiz)] if metodo != "experto" else []
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": datos, "ajustes": ajustes})
    primero = respuesta.json()
    esperar_hasta(lambda: len(gestor.historial(primero["id"])) >= 3, LIMITE)
    os.kill(gestor._trabajos[primero["id"]].proceso.pid, signal.SIGKILL)
    assert gestor.esperar(primero["id"], LIMITE)["estado"] == "fallido"
    [cortado] = cliente.get("/api/entrenamientos/cortados").json()
    assert cortado["id"] == primero["argumentos"]["en_curso"] and cortado["checkpoint"]
    assert cortado["argumentos"] == primero["argumentos"]
    vista = metodo != "bc"
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{cortado['id']}/reanudar",
                             json={"vista": vista})
    assert respuesta.status_code == 201, respuesta.json()
    otro = respuesta.json()
    assert otro["argumentos"] == {**primero["argumentos"], "vista": vista}
    assert cliente.get("/api/entrenamientos/cortados").json() == []  # ya no está cortado
    guardadas = len(gestor.historial(primero["id"]))
    esperar_hasta(lambda: len(gestor.historial(otro["id"])) >= guardadas + 1, LIMITE)
    if vista:
        esperar_hasta(lambda: gestor.ultima_imagen(otro["id"]) is not None, LIMITE)
    gestor.enviar_orden(otro["id"], {"tipo": "finalizar"})
    final = gestor.esperar(otro["id"], LIMITE)
    assert final["estado"] == "terminado", final["error"]
    assert (gestor.ultima_imagen(otro["id"]) is not None) is vista
    resultado = ResultadoEntrenamiento.model_validate(final["resultado"])
    assert resultado.modelo.incompleto and resultado.resumen["reanudado_desde"]
    historial = gestor.historial(otro["id"])
    assert [m[unidad] for m in historial] == list(range(1, len(historial) + 1))
    assert _en_curso(raiz) == [] and cliente.get("/api/entrenamientos/cortados").json() == []


LARGO = {"experto": {"pasos_totales": 10_000_000}}


def test_cancelar_borra_el_checkpoint(app):
    cliente, gestor, raiz = app
    trabajo = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "experto", "ajustes": LARGO}).json()
    carpeta = raiz / CARPETA_EN_CURSO / trabajo["argumentos"]["en_curso"]
    esperar_hasta(lambda: (carpeta / "checkpoint.pt").is_file(), LIMITE)
    assert cliente.post(f"/api/trabajos/{trabajo['id']}/cancelar").status_code == 200
    assert gestor.esperar(trabajo["id"], LIMITE)["estado"] == "cancelado"
    esperar_hasta(lambda: not carpeta.exists(), LIMITE)
    assert cliente.get("/api/entrenamientos/cortados").json() == []


def test_apagar_conserva_el_checkpoint_y_se_retoma_al_volver(tmp_path):
    ruta, raiz = _configs(tmp_path), tmp_path / "biblioteca"
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        trabajo = cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": "experto", "ajustes": LARGO}).json()
        carpeta = raiz / CARPETA_EN_CURSO / trabajo["argumentos"]["en_curso"]
        esperar_hasta(lambda: len(gestor.historial(trabajo["id"])) >= 3, LIMITE)
    assert gestor.obtener(trabajo["id"])["estado"] == "cancelado"  # al apagar
    assert (carpeta / "checkpoint.pt").is_file()
    otro = GestorTrabajos(1)
    with TestClient(crear_app(ruta, otro)) as cliente:
        [cortado] = cliente.get("/api/entrenamientos/cortados").json()
        assert cortado["id"] == carpeta.name and cortado["checkpoint"]
        reanudado = cliente.post(f"/api/entrenamientos/cortados/{carpeta.name}/reanudar",
                                 json={}).json()
        guardadas = len(gestor.historial(trabajo["id"]))
        esperar_hasta(lambda: len(otro.historial(reanudado["id"])) > guardadas, LIMITE)
        otro.enviar_orden(reanudado["id"], {"tipo": "finalizar"})
        final = otro.esperar(reanudado["id"], LIMITE)
    otro.cerrar()
    assert final["estado"] == "terminado", final["error"]
    assert final["resultado"]["resumen"]["reanudado_desde"]
    assert not carpeta.exists()


def test_pausar_y_reanudar_por_la_api_da_el_mismo_experto(app):
    """Pausar detiene el proceso tal cual: sale el mismo modelo que sin pausa (los dos
    con un hilo de PyTorch, en el gestor)."""
    from src.training.trpo import huella_politica

    cliente, gestor, raiz = app
    cuerpo = {"entorno": "cartpole", "metodo": "experto",
              "ajustes": {"experto": {"pasos_totales": 5000}}}
    sin_pausa = cliente.post("/api/entrenamientos", json=cuerpo).json()
    sin_pausa = gestor.esperar(sin_pausa["id"], LIMITE)
    con_pausa = cliente.post("/api/entrenamientos", json=cuerpo).json()
    esperar_hasta(lambda: len(gestor.historial(con_pausa["id"])) >= 2, LIMITE)
    assert cliente.post(f"/api/trabajos/{con_pausa['id']}/pausar").json()["estado"] == "pausado"
    pausadas = len(gestor.historial(con_pausa["id"]))
    time.sleep(0.5)
    assert len(gestor.historial(con_pausa["id"])) == pausadas  # no avanza en pausa
    assert cliente.post(f"/api/trabajos/{con_pausa['id']}/reanudar").status_code == 200
    con_pausa = gestor.esperar(con_pausa["id"], LIMITE)
    assert con_pausa["estado"] == sin_pausa["estado"] == "terminado"
    biblioteca = Biblioteca(raiz, entornos_gym(CONFIGS / "default.yaml"))
    huellas = [huella_politica(biblioteca.ruta(t["resultado"]["modelo"]["id"]) / "modelo.zip")
               for t in (sin_pausa, con_pausa)]
    assert huellas[0] == huellas[1]
    assert gestor.historial(con_pausa["id"]) == gestor.historial(sin_pausa["id"])


@pytest.mark.parametrize("metodo", ["bc", "gail"])
def test_datos_combinados_y_cantidad_por_la_api(app, metodo):
    """Un conjunto y un subconjunto de otro: se combinan en la biblioteca y se entrena con
    las primeras partidas de train que se piden."""
    from src.data.seleccion import crear_subconjunto

    cliente, gestor, raiz = app
    gym = entornos_gym(CONFIGS / "default.yaml")
    con_splits = _conjunto(raiz)
    otro = _conjunto(raiz, partidas=9, splits=False)
    sub = crear_subconjunto(Biblioteca(raiz, gym), otro, [6, 7, 8], "tres")["id"]
    # Las 6 del primero (2 a validación) y las 3 del subconjunto (1 a validación): 6.
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": [con_splits, sub], "cantidad": 6})
    assert respuesta.status_code == 201, respuesta.json()
    assert cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": [con_splits, sub],
        "cantidad": 7}).status_code == 422
    final = gestor.esperar(respuesta.json()["id"], LIMITE)
    assert final["estado"] == "terminado", final["error"]
    resumen = final["resultado"]["resumen"]
    combinado = Biblioteca(raiz, gym).obtener(resumen["datos_biblioteca"])
    assert combinado["valido"] and combinado["fuente"] == "combinado"
    assert combinado["detalles"]["partidas"] == 9
    assert resumen["cantidad"] == 6


def test_si_configs_cambia_en_la_cola_no_entrena_y_se_puede_reanudar(tmp_path):
    """Regresión (revisión del PR): el trabajador entrenaba con la configuración nueva,
    que nadie había validado. Ahora falla antes de entrenar, la carpeta se queda como
    cortado y al reanudarlo se comprueba con la configuración nueva."""
    ruta, raiz = _configs(tmp_path), tmp_path / "biblioteca"
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        ocupado = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden")
        trabajo = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                            "metodo": "experto"}).json()
        assert trabajo["estado"] == "en_cola"
        perfil = ruta.parent / "entornos" / "cartpole.yaml"
        contenido = yaml.safe_load(perfil.read_text(encoding="utf-8"))
        contenido.setdefault("experto", {})["episodios_evaluacion"] = 3
        perfil.write_text(yaml.safe_dump(contenido, allow_unicode=True), encoding="utf-8")
        gestor.enviar_orden(ocupado["id"], {"tipo": "finalizar"})
        final = gestor.esperar(trabajo["id"], LIMITE)
        assert final["estado"] == "fallido"
        assert "configs/ cambió desde que se encoló" in final["error"]
        biblioteca = Biblioteca(raiz, entornos_gym(CONFIGS / "default.yaml"))
        assert [e for e in biblioteca.listar() if e["tipo"] == "experto"] == []
        [cortado] = cliente.get("/api/entrenamientos/cortados").json()
        assert cortado["id"] == trabajo["argumentos"]["en_curso"]
        reanudado = cliente.post(f"/api/entrenamientos/cortados/{cortado['id']}/reanudar",
                                 json={}).json()
        final = gestor.esperar(reanudado["id"], LIMITE)
    gestor.cerrar()
    assert final["estado"] == "terminado", final["error"]
