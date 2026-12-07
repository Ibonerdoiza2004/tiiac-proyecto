"""Tests del contrato (src/app/contrato.py) y de las rutas del Laboratorio
(src/app/rutas_laboratorio.py): configuración del juego, esquema de ajustes y crear
sesiones y entrenamientos.

Aquí las sesiones y los entrenamientos se encolan con una tarea de juguete
(tareas_de_juguete): se prueba lo que hace la ruta. Las sesiones, con más detalle, en
test_rutas_jugar.py; los entrenamientos de verdad, de punta a punta, en
test_rutas_entrenar.py.
"""

from __future__ import annotations

import itertools
import json
import re
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from test_biblioteca import escribir_archivos

from src.app.ajustes import METODOS, cargar_dashboard, esquema_ajustes
from src.app.api import crear_app
from src.app.contrato import ORDENES_POR_TIPO, validar_orden
from src.app import rutas_laboratorio
from src.app.rutas_laboratorio import TAREAS_ENTRENAMIENTO, fps_entorno
from src.app.trabajos import GestorTrabajos, OperacionNoValida
from src.data.biblioteca import ARCHIVOS, CARPETA_EN_CURSO, agregar, crear_ficha, nuevo_id
from src.utils.configuracion import TipoEntorno, resolver_configuracion
from src.utils.reglas_config import VELOCIDAD_INICIAL, VELOCIDADES

CONFIGS = Path(__file__).resolve().parents[1] / "configs"
CONFIG = CONFIGS / "default.yaml"
DASHBOARD = cargar_dashboard(CONFIGS / "dashboard.yaml")
ENTORNOS = [t.value for t in TipoEntorno]
FPS = {"cartpole": 50, "mountaincar": 30, "acrobot": 15, "reacher": 50, "halfcheetah": 20}
GYM = {entorno: resolver_configuracion(CONFIG, entorno)["entorno"]["id"] for entorno in ENTORNOS}


def configs_con_biblioteca(tmp_path: Path) -> Path:
    """Copia configs/ con la biblioteca en tmp_path/biblioteca; devuelve el YAML base."""
    copia = tmp_path / "configs"
    shutil.copytree(CONFIGS, copia)
    base = copia / "default.yaml"
    cfg = yaml.safe_load(base.read_text(encoding="utf-8"))
    cfg["aplicativo"]["biblioteca"] = str(tmp_path / "biblioteca")
    base.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return base


def elemento(raiz: Path, tipo: str, entorno: str, valido: bool = True,
             origen: str = "dashboard") -> str:
    """Añade a la biblioteca un elemento del tipo y entorno (roto si no es válido)."""
    ficha = crear_ficha(nuevo_id(), entorno, tipo, f"{tipo} de prueba", origen)
    carpeta = agregar(raiz, ficha, lambda c: escribir_archivos(c, tipo, GYM[entorno]))
    if not valido:
        (carpeta / ARCHIVOS[tipo][0]).unlink()
    return ficha["id"]


@pytest.fixture(autouse=True)
def tareas_de_juguete(monkeypatch: pytest.MonkeyPatch) -> None:
    """Las sesiones y los entrenamientos se encolan con una tarea que termina al momento."""
    monkeypatch.setattr(rutas_laboratorio, "TAREAS_ENTRENAMIENTO",
                        dict.fromkeys(TAREAS_ENTRENAMIENTO, "tareas_app:esperar"))
    monkeypatch.setattr(rutas_laboratorio, "TAREA_JUGAR", "tareas_app:esperar")


@pytest.fixture
def raiz(tmp_path: Path) -> Path:
    """Carpeta de la biblioteca de la aplicación de los tests."""
    return tmp_path / "biblioteca"


@pytest.fixture
def cliente_y_gestor(tmp_path: Path) -> Iterator[tuple[TestClient, GestorTrabajos]]:
    """Aplicación con un gestor pequeño y una biblioteca vacía propia; se cierra al acabar."""
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(configs_con_biblioteca(tmp_path), gestor)) as cliente:
        yield cliente, gestor
    gestor.cerrar()


@pytest.fixture
def cliente(cliente_y_gestor) -> TestClient:
    """Solo el cliente."""
    return cliente_y_gestor[0]


# --- Órdenes del WebSocket (contrato) ---------------------------------------------------

@pytest.mark.parametrize("tipo_trabajo, orden", [
    ("sesion", {"tipo": "accion", "accion": 0}),
    ("sesion", {"tipo": "accion", "accion": 2}),
    ("sesion", {"tipo": "accion", "accion": None}),
    ("sesion", {"tipo": "finalizar"}),
    ("sesion", {"tipo": "empezar"}),
    ("entrenamiento", {"tipo": "vista", "activa": True}),
    ("entrenamiento", {"tipo": "vista", "activa": False}),
    ("entrenamiento", {"tipo": "finalizar"}),
    ("comparacion", {"tipo": "vista", "activa": True}),
    ("comparacion", {"tipo": "finalizar"}),
    ("comparacion", {"tipo": "velocidad", "factor": 0.5}),
    ("comparacion", {"tipo": "velocidad", "factor": 1.0}),
    ("comparacion", {"tipo": "velocidad", "factor": 2.0}),
])
def test_ordenes_validas(tipo_trabajo, orden) -> None:
    assert validar_orden(tipo_trabajo, orden) == orden


@pytest.mark.parametrize("tipo_trabajo, orden, mensaje", [
    ("sesion", {"tipo": "vista", "activa": True}, "no válida para un trabajo de tipo sesion"),
    ("entrenamiento", {"tipo": "accion", "accion": 1}, "no válida para un trabajo"),
    ("entrenamiento", {"tipo": "otra"}, "valen: pausar, reanudar, cancelar, vista, finalizar"),
    ("desconocido", {"tipo": "finalizar"}, "valen: pausar, reanudar, cancelar"),
    ("sesion", {"tipo": "accion"}, "accion"),
    ("sesion", {"tipo": "accion", "accion": -1}, "accion"),
    ("sesion", {"tipo": "accion", "accion": True}, "accion"),
    ("sesion", {"tipo": "accion", "accion": "1"}, "accion"),
    ("sesion", {"tipo": "accion", "accion": 1.0}, "accion"),
    ("sesion", {"tipo": "accion", "accion": 1, "extra": 2}, "extra"),
    ("entrenamiento", {"tipo": "vista"}, "activa"),
    ("entrenamiento", {"tipo": "vista", "activa": "true"}, "activa"),
    ("entrenamiento", {"tipo": "vista", "activa": 1}, "activa"),
    ("entrenamiento", {"tipo": "finalizar", "ya": True}, "ya"),
    ("sesion", {"tipo": "empezar", "tecla": "x"}, "tecla"),
    ("entrenamiento", {"tipo": "empezar"}, "no válida para un trabajo de tipo entrenamiento"),
    ("comparacion", {"tipo": "empezar"}, "no válida para un trabajo de tipo comparacion"),
    ("sesion", [1], "no válida"),
    ("entrenamiento", {"tipo": "velocidad", "factor": 1},
     "no válida para un trabajo de tipo entrenamiento"),
    ("sesion", {"tipo": "velocidad", "factor": 1}, "no válida para un trabajo de tipo sesion"),
    ("comparacion", {"tipo": "velocidad"}, "factor"),
    ("comparacion", {"tipo": "velocidad", "factor": 1.5}, "tiene que ser uno de 0.5, 1, 2"),
    ("comparacion", {"tipo": "velocidad", "factor": 0}, "tiene que ser uno de"),
    ("comparacion", {"tipo": "velocidad", "factor": -1}, "tiene que ser uno de"),
    ("comparacion", {"tipo": "velocidad", "factor": 4}, "tiene que ser uno de"),
    ("comparacion", {"tipo": "velocidad", "factor": float("nan")}, "tiene que ser uno de"),
    ("comparacion", {"tipo": "velocidad", "factor": float("inf")}, "tiene que ser uno de"),
    ("comparacion", {"tipo": "velocidad", "factor": True}, "factor"),
    ("comparacion", {"tipo": "velocidad", "factor": "1"}, "factor"),
    ("comparacion", {"tipo": "velocidad", "factor": None}, "factor"),
    ("comparacion", {"tipo": "velocidad", "factor": 1, "extra": 0}, "extra"),
    ("comparacion", {"tipo": "otra"},
     "valen: pausar, reanudar, cancelar, vista, velocidad, finalizar"),
])
def test_ordenes_que_no_valen(tipo_trabajo, orden, mensaje) -> None:
    with pytest.raises(ValueError, match=mensaje):
        validar_orden(tipo_trabajo, orden)


@pytest.mark.parametrize("factor", [0.5, 1, 2])
def test_la_velocidad_entera_se_normaliza_a_real(factor) -> None:
    # El navegador manda 1 y 2 como enteros en JSON; al trabajo le llegan como reales.
    orden = validar_orden("comparacion", {"tipo": "velocidad", "factor": factor})
    assert orden == {"tipo": "velocidad", "factor": float(factor)}
    assert type(orden["factor"]) is float


def test_velocidades_del_contrato() -> None:
    assert VELOCIDADES == (0.5, 1.0, 2.0)
    assert VELOCIDAD_INICIAL in VELOCIDADES


def test_el_simulado_del_frontend_admite_las_mismas_ordenes() -> None:
    # El servidor simulado de web/ rechaza las órdenes que no son de cada tipo de trabajo,
    # como el real; las dos listas tienen que coincidir.
    ruta = CONFIGS.parent / "web" / "src" / "simulado" / "trabajos.js"
    codigo = ruta.read_text(encoding="utf-8")
    bloque = re.search(r"ORDENES_POR_TIPO = Object\.freeze\(\{(.*?)\}\);", codigo, re.S).group(1)
    simulado = {tipo: re.findall(r"'(\w+)'", lista)
                for tipo, lista in re.findall(r"(\w+): Object\.freeze\(\[(.*?)\]\)", bloque)}
    real = {tipo: [m.model_fields["tipo"].annotation.__args__[0] for m in modelos]
            for tipo, modelos in ORDENES_POR_TIPO.items()}
    assert simulado == real


def test_cada_tipo_de_trabajo_admite_finalizar() -> None:
    for tipo_trabajo in ORDENES_POR_TIPO:
        assert validar_orden(tipo_trabajo, {"tipo": "finalizar"}) == {"tipo": "finalizar"}


# --- Configuración del juego -------------------------------------------------------------

@pytest.mark.parametrize("entorno", ENTORNOS)
def test_configuracion_del_juego(cliente, entorno) -> None:
    respuesta = cliente.get(f"/api/laboratorio/{entorno}")
    assert respuesta.status_code == 200
    datos = respuesta.json()
    demostraciones = resolver_configuracion(CONFIG, entorno)["demostraciones"]
    assert datos == {"entorno": entorno, "fps": FPS[entorno],
                     "jugar_a_mano": entorno in ("cartpole", "mountaincar"),
                     "partidas_experto": demostraciones["partidas_train"]
                     + demostraciones["partidas_validacion"],
                     "partidas_maximas": 1000, "semilla": demostraciones["semilla"]}


def test_fps_se_calcula_una_vez() -> None:
    fps_entorno.cache_clear()
    for _ in range(3):
        fps_entorno("CartPole-v1")
    assert fps_entorno.cache_info().misses == 1


def test_entorno_desconocido_da_422(cliente) -> None:
    assert cliente.get("/api/laboratorio/pong").status_code == 422
    assert cliente.get("/api/laboratorio/pong/ajustes/bc").status_code == 422


# --- Esquema de ajustes --------------------------------------------------------------------

@pytest.mark.parametrize("entorno, metodo", list(itertools.product(ENTORNOS, METODOS)))
def test_esquema_de_ajustes(cliente, entorno, metodo) -> None:
    respuesta = cliente.get(f"/api/laboratorio/{entorno}/ajustes/{metodo}")
    assert respuesta.status_code == 200
    esperado = esquema_ajustes(CONFIG, entorno, metodo, DASHBOARD)
    for seccion in esperado["secciones"]:
        seccion["campos"] = [{k: v for k, v in campo.items() if v is not None}
                             for campo in seccion["campos"]]
    assert respuesta.json() == esperado


@pytest.mark.parametrize("entorno, metodo", list(itertools.product(ENTORNOS, METODOS)))
def test_el_esquema_no_manda_limites_ni_opciones_nulos(cliente, entorno, metodo) -> None:
    """Regresión: min: null hacía que el formulario rechazara retorno_objetivo −90 («como
    mínimo null»). Un límite que no existe no aparece."""
    esquema = cliente.get(f"/api/laboratorio/{entorno}/ajustes/{metodo}").json()
    campos = [c for s in esquema["secciones"] for c in s["campos"]]
    assert all(None not in campo.values() for campo in campos)
    objetivo = [c for c in campos if c["clave"] == "retorno_objetivo"]
    if metodo == "experto":
        assert objetivo and "min" not in objetivo[0] and "max" not in objetivo[0]


def test_metodo_desconocido_da_422(cliente) -> None:
    assert cliente.get("/api/laboratorio/cartpole/ajustes/ppo").status_code == 422


# --- Crear sesiones ------------------------------------------------------------------------

@pytest.mark.parametrize("cuerpo", [
    {"entorno": "cartpole", "modo": "manual"},
    {"entorno": "mountaincar", "modo": "manual", "semilla": 5},
    {"entorno": "halfcheetah", "modo": "experto"},
    {"entorno": "reacher", "modo": "experto", "partidas": 1000, "experto": "@", "semilla": 0},
])
def test_una_sesion_valida_se_crea(cliente, raiz, cuerpo) -> None:
    if cuerpo.get("experto") == "@":
        cuerpo = {**cuerpo, "experto": elemento(raiz, "experto", cuerpo["entorno"])}
    elif cuerpo["modo"] == "experto":  # sin experto pedido, el congelado
        elemento(raiz, "experto", cuerpo["entorno"], origen="congelado")
    respuesta = cliente.post("/api/sesiones", json=cuerpo)
    assert respuesta.status_code == 201, respuesta.json()
    assert respuesta.json()["tipo"] == "sesion" and respuesta.json()["interactivo"] is True


@pytest.mark.parametrize("cuerpo, mensaje", [
    ({"entorno": "reacher", "modo": "manual"}, "no se puede jugar a mano"),
    ({"entorno": "cartpole", "modo": "experto", "partidas": 1001}, "Como mucho 1000"),
])
def test_sesion_que_no_vale_por_la_configuracion(cliente, cuerpo, mensaje) -> None:
    respuesta = cliente.post("/api/sesiones", json=cuerpo)
    assert respuesta.status_code == 422
    assert mensaje in respuesta.json()["detail"]


@pytest.mark.parametrize("cuerpo", [
    {"entorno": "cartpole"},
    {"entorno": "pong", "modo": "manual"},
    {"entorno": "cartpole", "modo": "jugar"},
    {"entorno": "cartpole", "modo": "manual", "partidas": 3},
    {"entorno": "cartpole", "modo": "manual", "experto": "x"},
    {"entorno": "cartpole", "modo": "experto", "partidas": 0},
    {"entorno": "cartpole", "modo": "experto", "partidas": "3"},
    {"entorno": "cartpole", "modo": "experto", "partidas": 2.0},
    {"entorno": "cartpole", "modo": "experto", "semilla": -1},
    {"entorno": "cartpole", "modo": "manual", "otra": 1},
])
def test_sesion_que_no_vale_por_su_forma(cliente, cuerpo) -> None:
    assert cliente.post("/api/sesiones", json=cuerpo).status_code == 422


# --- Guardar sesiones ----------------------------------------------------------------------

GUARDAR = {"nombre": "cartpole_humano_1", "partidas": [0, 2]}


def test_una_sesion_que_no_creo_la_api_no_se_guarda(cliente_y_gestor) -> None:
    """Solo las de POST /api/sesiones tienen carpeta de partidas."""
    cliente, gestor = cliente_y_gestor
    sesion = gestor.crear("sesion", "tareas_app:sumar", {"numeros": [1]}, interactivo=True)
    gestor.esperar(sesion["id"], 30)
    respuesta = cliente.post(f"/api/sesiones/{sesion['id']}/guardar", json=GUARDAR)
    assert respuesta.status_code == 409
    assert "no es una sesión" in respuesta.json()["detail"]


def test_guardar_algo_que_no_es_una_sesion(cliente_y_gestor) -> None:
    cliente, gestor = cliente_y_gestor
    otro = gestor.crear("entrenamiento", "tareas_app:sumar", {"numeros": [1]})
    respuesta = cliente.post(f"/api/trabajos/{otro['id']}", json=GUARDAR)
    assert respuesta.status_code == 405
    respuesta = cliente.post(f"/api/sesiones/{otro['id']}/guardar", json=GUARDAR)
    assert respuesta.status_code == 409
    assert "no es una sesión" in respuesta.json()["detail"]
    assert cliente.post("/api/sesiones/no-existe/guardar", json=GUARDAR).status_code == 404


@pytest.mark.parametrize("cuerpo", [
    {"nombre": "", "partidas": GUARDAR["partidas"]},
    {"nombre": "   ", "partidas": GUARDAR["partidas"]},
    {"nombre": "x" * 101, "partidas": GUARDAR["partidas"]},
    {"nombre": "a", "partidas": []},
    {"nombre": "a", "partidas": [-1]},
    {"nombre": "a", "partidas": [0, 2, 0]},
    {"nombre": "a", "partidas": ["0"]},
    {"nombre": "a", "partidas": [1.5]},
    {"nombre": "a", "partidas": [True]},
    {"nombre": "a", "partidas": 0},
    # El formato anterior, con tramos, ya no vale.
    {"nombre": "a", "partidas": [{"indice": 0, "tramo": [0, 1]}]},
])
def test_guardar_con_un_cuerpo_que_no_vale(cliente_y_gestor, cuerpo) -> None:
    cliente, gestor = cliente_y_gestor
    sesion = gestor.crear("sesion", "tareas_app:sumar", {"numeros": [1]}, interactivo=True)
    assert cliente.post(f"/api/sesiones/{sesion['id']}/guardar", json=cuerpo).status_code == 422


# --- Crear entrenamientos ---------------------------------------------------------------------

@pytest.mark.parametrize("cuerpo", [
    {"entorno": "cartpole", "metodo": "experto"},
    {"entorno": "cartpole", "metodo": "experto", "vista": True, "semilla": 4,
     "ajustes": {"experto": {"pasos_totales": 2048, "trpo": {"gamma": 0.95}}}},
    {"entorno": "acrobot", "metodo": "bc", "datos": ["@", "@"],
     "ajustes": {"bc": {"learning_rate": 0.01}}},
    {"entorno": "halfcheetah", "metodo": "gail", "datos": ["@"], "vista": True,
     "ajustes": {"gail": {"iteraciones": 3, "discriminador": {"learning_rate": 0.1}}}},
    {"entorno": "cartpole", "metodo": "experto", "nombre": "Mi experto"},
    {"entorno": "cartpole", "metodo": "experto", "nombre": "x" * 100},
    {"entorno": "cartpole", "metodo": "experto", "nombre": None},
    {"entorno": "cartpole", "metodo": "bc", "datos": ["@"], "cantidad": 1},
    {"entorno": "cartpole", "metodo": "gail", "datos": ["@"], "cantidad": None},
])
def test_un_entrenamiento_valido_se_encola(cliente, raiz, cuerpo) -> None:
    if "datos" in cuerpo:
        cuerpo = {**cuerpo, "datos": [elemento(raiz, "demostraciones", cuerpo["entorno"])
                                      for _ in cuerpo["datos"]]}
    respuesta = cliente.post("/api/entrenamientos", json=cuerpo)
    assert respuesta.status_code == 201, respuesta.json()
    assert respuesta.json()["tipo"] == "entrenamiento"


@pytest.fixture
def encolados(cliente_y_gestor, monkeypatch) -> list[dict]:
    """Lo que la ruta pasa a gestor.crear en cada entrenamiento que encola."""
    gestor = cliente_y_gestor[1]
    llamadas: list[dict] = []
    original = gestor.crear

    def espia(tipo, tarea, argumentos=None, interactivo=False, publicos=None,
              al_cancelar=None):
        llamadas.append({"tipo": tipo, "tarea": tarea, "argumentos": argumentos,
                         "interactivo": interactivo, "publicos": publicos,
                         "al_cancelar": al_cancelar})
        return original(tipo, tarea, argumentos, interactivo=interactivo, publicos=publicos,
                        al_cancelar=al_cancelar)

    monkeypatch.setattr(gestor, "crear", espia)
    return llamadas


def _en_curso(raiz: Path) -> list[str]:
    """Carpetas de entrenamientos en curso de la biblioteca."""
    carpeta = raiz / CARPETA_EN_CURSO
    return sorted(p.name for p in carpeta.iterdir()) if carpeta.exists() else []


@pytest.mark.parametrize("metodo", METODOS)
def test_lo_que_recibe_el_trabajador_y_lo_que_ve_el_navegador(cliente, raiz, encolados,
                                                              metodo) -> None:
    from src.app.contrato import ArgumentosEntrenamientoApi
    from src.data.en_curso import leer_argumentos
    from src.training.trabajadores import (ARGUMENTOS_POR_METODO,
                                           comprobar_argumentos_entrenamiento)

    datos = [elemento(raiz, "demostraciones", "cartpole")] if metodo != "experto" else []
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": datos, "vista": metodo != "bc",
        "ajustes": {metodo if metodo != "experto" else "experto": {}}})
    assert respuesta.status_code == 201, respuesta.json()
    [llamada] = encolados
    assert llamada["tipo"] == "entrenamiento" and llamada["interactivo"] is False
    assert respuesta.json()["interactivo"] is False
    # El trabajador recibe justo sus argumentos, y valen.
    argumentos = llamada["argumentos"]
    assert set(argumentos) == ARGUMENTOS_POR_METODO[metodo]
    comprobar_argumentos_entrenamiento(argumentos, metodo)
    cfg = resolver_configuracion(CONFIG, "cartpole")
    semilla = (cfg["experto"]["semilla"] if metodo == "experto"
               else cfg["experimento"]["semilla_repeticiones"])
    assert argumentos["semilla"] == semilla
    assert argumentos["calidad_jpeg"] == DASHBOARD["vista"]["calidad_jpeg"]
    assert argumentos["biblioteca"] == str(raiz)
    assert Path(argumentos["ruta_config"]).name == "default.yaml"
    assert argumentos["wandb"] == {"activo": False, "grupo": None}
    assert argumentos["vista"] is (metodo != "bc")
    # La huella de la configuración que ha validado (la del trabajador al arrancar).
    from src.utils.configuracion import huella_configuracion
    assert argumentos["huella_config"] == huella_configuracion(resolver_configuracion(
        Path(argumentos["ruta_config"]), "cartpole", argumentos["ajustes"]))
    # Su carpeta, en .en_curso, con los argumentos ya escritos.
    carpeta = Path(argumentos["checkpoint"])
    assert carpeta.parent == raiz / CARPETA_EN_CURSO
    assert leer_argumentos(carpeta) == (metodo, argumentos)
    # El navegador ve los efectivos, sin rutas del servidor.
    publicos = respuesta.json()["argumentos"]
    assert publicos == llamada["publicos"]
    ArgumentosEntrenamientoApi.model_validate(publicos)
    assert publicos == {
        "entorno": "cartpole", "metodo": metodo, "nombre": argumentos["nombre"],
        "ajustes": argumentos["ajustes"], "datos": datos,
        # Las 2 partidas de los datos de prueba: 1 a train y 1 a validación.
        "cantidad": None if metodo == "experto" else 1,
        "semilla": semilla, "vista": metodo != "bc", "wandb": False, "grupo": None,
        "en_curso": carpeta.name}
    assert argumentos.get("cantidad") == publicos["cantidad"]
    assert publicos["nombre"].startswith(
        {"experto": "Experto", "bc": "BC", "gail": "GAIL"}[metodo] + " · CartPole · ")
    assert str(raiz) not in json.dumps(publicos) and "default.yaml" not in json.dumps(publicos)


def test_la_calidad_de_la_vista_sale_del_dashboard(tmp_path, monkeypatch) -> None:
    ruta = configs_con_biblioteca(tmp_path)
    dashboard = ruta.parent / "dashboard.yaml"
    dashboard.write_text(dashboard.read_text(encoding="utf-8").replace(
        "calidad_jpeg: 80", "calidad_jpeg: 30"), encoding="utf-8")
    gestor = GestorTrabajos(1)
    creados = []
    original = gestor.crear
    monkeypatch.setattr(gestor, "crear", lambda tipo, tarea, argumentos, **k: (
        creados.append(argumentos), original(tipo, tarea, argumentos, **k))[1])
    with TestClient(crear_app(ruta, gestor)) as cliente:
        assert cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": "experto", "vista": True}).status_code == 201
    gestor.cerrar()
    assert creados[0]["calidad_jpeg"] == 30


def test_argumentos_vista_da_la_calidad_y_la_imagen_de_cada_entorno() -> None:
    for entorno in TipoEntorno:
        assert rutas_laboratorio.argumentos_vista(DASHBOARD, entorno.value) == {
            "calidad_jpeg": DASHBOARD["vista"]["calidad_jpeg"],
            "imagen": DASHBOARD["vista"]["imagen"].get(entorno.value)}
    assert rutas_laboratorio.argumentos_vista(DASHBOARD, "reacher")["imagen"]["ancho"] == 720
    assert rutas_laboratorio.argumentos_vista(DASHBOARD, "cartpole")["imagen"] is None


@pytest.mark.parametrize("entorno", ["cartpole", "reacher", "halfcheetah"])
def test_el_trabajador_recibe_la_imagen_de_su_entorno(cliente, encolados, entorno) -> None:
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": entorno,
                                                          "metodo": "experto"})
    assert respuesta.status_code == 201, respuesta.json()
    assert encolados[0]["argumentos"]["imagen"] == DASHBOARD["vista"]["imagen"].get(entorno)
    assert "imagen" not in respuesta.json()["argumentos"]


def test_al_reanudar_lleva_la_imagen_de_ahora(cliente_y_gestor, raiz, encolados) -> None:
    """Un cortado de antes de vista.imagen (sin la clave) se reanuda con la de su entorno."""
    from src.data.en_curso import escribir_argumentos, leer_argumentos

    cliente, gestor = cliente_y_gestor
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "reacher",
                                                          "metodo": "experto"})
    assert respuesta.status_code == 201, respuesta.json()
    gestor.esperar(respuesta.json()["id"], 30)
    id_cortado = respuesta.json()["argumentos"]["en_curso"]
    carpeta = raiz / CARPETA_EN_CURSO / id_cortado
    metodo, guardados = leer_argumentos(carpeta)
    del guardados["imagen"]
    escribir_argumentos(carpeta, metodo, guardados)
    assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                        json={}).status_code == 201
    assert encolados[-1]["argumentos"]["imagen"] == DASHBOARD["vista"]["imagen"]["reacher"]
    assert leer_argumentos(carpeta)[1]["imagen"] == DASHBOARD["vista"]["imagen"]["reacher"]


def test_lo_que_pide_el_usuario_llega_tal_cual(cliente, raiz, encolados) -> None:
    from test_trabajadores import _conjunto

    datos = [_conjunto(raiz, 6, splits=False)]
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "gail", "datos": datos, "cantidad": 2,
        "semilla": 0, "nombre": "  Mi GAIL ", "ajustes": {"gail": {"iteraciones": 3}}})
    assert respuesta.status_code == 201, respuesta.json()
    argumentos = encolados[0]["argumentos"]
    assert argumentos["semilla"] == 0 and argumentos["nombre"] == "Mi GAIL"
    assert argumentos["cantidad"] == 2 and argumentos["datos"] == datos
    assert argumentos["ajustes"] == {"gail": {"iteraciones": 3}}
    publicos = respuesta.json()["argumentos"]
    assert (publicos["semilla"], publicos["nombre"], publicos["cantidad"]) == (0, "Mi GAIL", 2)


def test_un_id_repetido_no_pisa_a_un_cortado(cliente_y_gestor, raiz, monkeypatch) -> None:
    """Regresión: si el id nuevo era el de un cortado (muy improbable), sus argumentos se
    sobrescribían."""
    from src.data.en_curso import leer_argumentos

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, nombre="El cortado")
    antes = leer_argumentos(raiz / CARPETA_EN_CURSO / id_cortado)
    ids = iter([id_cortado, "b" * 12])
    monkeypatch.setattr(rutas_laboratorio, "nuevo_id", lambda: next(ids))
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "acrobot",
                                                          "metodo": "experto"})
    assert respuesta.status_code == 201
    assert respuesta.json()["argumentos"]["en_curso"] == "b" * 12
    assert leer_argumentos(raiz / CARPETA_EN_CURSO / id_cortado) == antes
    # Si todos los ids probados están ya, no encola nada ni toca el cortado.
    monkeypatch.setattr(rutas_laboratorio, "nuevo_id", lambda: id_cortado)
    with pytest.raises(RuntimeError, match="ids repetidos"):
        cliente.post("/api/entrenamientos", json={"entorno": "acrobot", "metodo": "experto"})
    assert len(gestor.listar()) == 2
    assert leer_argumentos(raiz / CARPETA_EN_CURSO / id_cortado) == antes


def test_cada_entrenamiento_tiene_su_carpeta(cliente, raiz, encolados) -> None:
    for _ in range(3):
        assert cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": "experto"}).status_code == 201
    carpetas = [Path(e["argumentos"]["checkpoint"]).name for e in encolados]
    assert len(set(carpetas)) == 3 and _en_curso(raiz) == sorted(carpetas)


@pytest.mark.parametrize("metodo", ["bc", "gail"])
def test_una_cantidad_mayor_que_train_da_422_sin_encolar(cliente, raiz, encolados,
                                                         metodo) -> None:
    from test_trabajadores import _conjunto

    # Con sus splits (4 de train) y combinado con otro (2 más de train, 1 a validación).
    con_splits = _conjunto(raiz, 6)
    otro = elemento(raiz, "demostraciones", "cartpole")
    for datos, train in (([con_splits], 4), ([con_splits, otro], 5)):
        respuesta = cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": metodo, "datos": datos, "cantidad": train + 1})
        assert respuesta.status_code == 422
        assert respuesta.json()["detail"] == (f"cantidad: los datos elegidos tienen {train} "
                                              f"partidas de train, no se pueden usar {train + 1}")
        assert encolados == [] and _en_curso(raiz) == []
    for datos, train in (([con_splits], 4), ([con_splits, otro], 5)):
        respuesta = cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": metodo, "datos": datos, "cantidad": train})
        assert respuesta.status_code == 201
        assert respuesta.json()["argumentos"]["cantidad"] == train


def test_unos_datos_con_una_sola_partida_dan_422(cliente, raiz, encolados) -> None:
    from src.data.biblioteca import Biblioteca
    from src.data.seleccion import crear_subconjunto

    conjunto = elemento(raiz, "demostraciones", "cartpole")
    sub = crear_subconjunto(Biblioteca(raiz, GYM), conjunto, [0], "una")["id"]
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": [sub]})
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"].startswith("datos: Hacen falta al menos dos partidas")
    assert encolados == [] and _en_curso(raiz) == []


def test_si_no_se_puede_encolar_no_queda_su_carpeta(cliente_y_gestor, raiz,
                                                    monkeypatch) -> None:
    cliente, gestor = cliente_y_gestor

    def falla(*_args, **_kwargs):
        raise OperacionNoValida("El gestor está cerrado")

    monkeypatch.setattr(gestor, "crear", falla)
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                          "metodo": "experto"})
    assert respuesta.status_code == 409
    assert _en_curso(raiz) == []


def test_las_tareas_son_las_de_los_trabajadores() -> None:
    import importlib

    from src.training import trabajadores
    esperadas = {"experto": trabajadores.tarea_entrenar_experto,
                 "bc": trabajadores.tarea_entrenar_bc, "gail": trabajadores.tarea_entrenar_gail}
    assert set(TAREAS_ENTRENAMIENTO) == set(METODOS)
    for metodo, tarea in TAREAS_ENTRENAMIENTO.items():
        modulo, funcion = tarea.split(":")
        assert getattr(importlib.import_module(modulo), funcion) is esperadas[metodo]


@pytest.mark.parametrize("cuerpo, mensaje", [
    ({"entorno": "cartpole", "metodo": "bc", "datos": ["a"], "ajustes": {"bc": {"batch_size": 0}}},
     "bc.batch_size: tiene que ser como mínimo 1"),
    ({"entorno": "cartpole", "metodo": "bc", "datos": ["a"], "ajustes": {"trpo": {"gamma": 0.5}}},
     "trpo.gamma: no es un ajuste de bc"),
    ({"entorno": "cartpole", "metodo": "gail", "datos": ["a"],
      "ajustes": {"gail": {"recompensa": "otra"}}}, "gail.recompensa"),
])
def test_entrenamiento_con_ajustes_que_no_valen(cliente, raiz, cuerpo, mensaje) -> None:
    respuesta = cliente.post("/api/entrenamientos", json=cuerpo)
    assert respuesta.status_code == 422
    assert mensaje in respuesta.json()["detail"]
    assert _en_curso(raiz) == []


@pytest.mark.parametrize("entorno, metodo, ajustes, mensaje", [
    # Cada campo en su rango, pero el entrenador lo rechaza (regresión: se aceptaban).
    ("cartpole", "bc", {"bc": {"learning_rate": 0}}, "bc.learning_rate debe ser un real positivo"),
    ("cartpole", "gail", {"trpo": {"gamma": 0}}, "trpo.gamma no es válido"),
    ("cartpole", "gail", {"trpo": {"n_entornos": 3}},
     "trpo.pasos_por_iteracion debe ser divisible por trpo.n_entornos"),
    ("cartpole", "gail", {"trpo": {"batch_size_valor": 300}},
     "trpo.batch_size_valor debe dividir trpo.pasos_por_iteracion"),
    ("cartpole", "gail", {"gail": {"discriminador": {"learning_rate": 0}}},
     "gail.discriminador.learning_rate debe ser positivo"),
    ("reacher", "experto", {"experto": {"trpo": {"n_entornos": 7}}},
     "trpo.pasos_por_iteracion debe ser divisible por trpo.n_entornos"),
    # Regresión: con la normalización activada, BC aceptaba épsilon 0 y la política lo
    # rechazaba al ajustar la normalización.
    ("cartpole", "bc", {"bc": {"epsilon_normalizacion": 0}},
     "bc.epsilon_normalizacion debe ser un real positivo si se normaliza"),
])
def test_entrenamiento_que_el_entrenador_rechazaria(cliente, raiz, entorno, metodo, ajustes,
                                                    mensaje) -> None:
    datos = [elemento(raiz, "demostraciones", entorno)] if metodo != "experto" else []
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": entorno, "metodo": metodo, "datos": datos, "ajustes": ajustes})
    assert respuesta.status_code == 422
    assert mensaje in respuesta.json()["detail"]


def test_bc_sin_normalizar_no_mira_el_epsilon(cliente, raiz) -> None:
    datos = [elemento(raiz, "demostraciones", "cartpole")]
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": datos,
        "ajustes": {"bc": {"normalizar_observaciones": False, "epsilon_normalizacion": 0}}})
    assert respuesta.status_code == 201


@pytest.mark.parametrize("objetivo", [10**20, 1e20, -10**20])
def test_un_objetivo_enorme_no_da_500(cliente, objetivo) -> None:
    """Regresión: 10**20 como entero daba 500 (np.isfinite no admite enteros de Python
    tan grandes) y como 1e20 pasaba."""
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "mountaincar", "metodo": "experto",
        "ajustes": {"experto": {"retorno_objetivo": objetivo}}})
    assert respuesta.status_code == 201


def test_un_objetivo_que_no_cabe_en_un_float_da_422(cliente) -> None:
    respuesta = cliente.post(
        "/api/entrenamientos",
        content=('{"entorno": "mountaincar", "metodo": "experto", "ajustes": '
                 '{"experto": {"retorno_objetivo": 1' + "0" * 400 + "}}}"),
        headers={"content-type": "application/json"})
    assert respuesta.status_code == 422
    assert "retorno_objetivo" in respuesta.json()["detail"]


# --- Entrenamientos cortados ---------------------------------------------------------------

def _cortado(cliente: TestClient, gestor: GestorTrabajos, raiz: Path, metodo: str = "experto",
             **cuerpo) -> str:
    """Un entrenamiento que terminó sin borrar su carpeta (la tarea de juguete no la borra):
    para la ruta, cortado. Devuelve el id de su carpeta."""
    datos = [elemento(raiz, "demostraciones", "cartpole")] if metodo != "experto" else []
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": metodo, "datos": datos, **cuerpo})
    assert respuesta.status_code == 201, respuesta.json()
    gestor.esperar(respuesta.json()["id"], 30)
    return respuesta.json()["argumentos"]["en_curso"]


def test_sin_cortados_la_lista_esta_vacia(cliente) -> None:
    assert cliente.get("/api/entrenamientos/cortados").json() == []


@pytest.mark.parametrize("metodo", METODOS)
def test_un_cortado_sale_en_la_lista_con_sus_argumentos(cliente_y_gestor, raiz, metodo) -> None:
    import time

    cliente, gestor = cliente_y_gestor
    antes = time.time()
    id_cortado = _cortado(cliente, gestor, raiz, metodo)
    [trabajo] = gestor.listar()
    [cortado] = cliente.get("/api/entrenamientos/cortados").json()
    assert cortado == {"id": id_cortado, "valido": True, "motivo": None, "metodo": metodo,
                       "argumentos": trabajo["argumentos"], "checkpoint": False,
                       "actualizado": cortado["actualizado"]}
    assert antes - 1 <= cortado["actualizado"] <= time.time() + 1
    assert str(raiz) not in json.dumps(cortado)


def test_con_checkpoint_y_fecha_del_ultimo(cliente_y_gestor, raiz) -> None:
    import os

    from src.data.en_curso import ARCHIVO_CHECKPOINT

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    checkpoint = raiz / CARPETA_EN_CURSO / id_cortado / ARCHIVO_CHECKPOINT
    checkpoint.write_bytes(b"x")
    os.utime(checkpoint, (4e9, 4e9))
    [cortado] = cliente.get("/api/entrenamientos/cortados").json()
    assert cortado["checkpoint"] is True and cortado["actualizado"] == 4e9


def test_los_cortados_van_del_ultimo_al_primero_y_por_entorno(cliente_y_gestor, raiz) -> None:
    import os

    from src.data.en_curso import ARCHIVO_ARGUMENTOS

    cliente, gestor = cliente_y_gestor
    ids = [_cortado(cliente, gestor, raiz) for _ in range(3)]
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "acrobot",
                                                          "metodo": "experto"})
    gestor.esperar(respuesta.json()["id"], 30)
    acrobot = respuesta.json()["argumentos"]["en_curso"]
    for segundos, id_cortado in zip((3e9, 1e9, 2e9, 5e8), [*ids, acrobot]):
        os.utime(raiz / CARPETA_EN_CURSO / id_cortado / ARCHIVO_ARGUMENTOS, (segundos, segundos))
    lista = cliente.get("/api/entrenamientos/cortados").json()
    assert [c["id"] for c in lista] == [ids[0], ids[2], ids[1], acrobot]
    filtrada = cliente.get("/api/entrenamientos/cortados", params={"entorno": "cartpole"}).json()
    assert [c["id"] for c in filtrada] == [ids[0], ids[2], ids[1]]
    assert [c["id"] for c in cliente.get("/api/entrenamientos/cortados",
                                         params={"entorno": "acrobot"}).json()] == [acrobot]
    assert cliente.get("/api/entrenamientos/cortados",
                       params={"entorno": "pong"}).status_code == 422


def test_los_que_estan_en_cola_o_en_marcha_no_estan_cortados(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    ocupado = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden",
                           publicos={"en_curso": "x"})
    respuesta = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                          "metodo": "experto"})
    assert respuesta.json()["estado"] == "en_cola"
    id_cortado = respuesta.json()["argumentos"]["en_curso"]
    assert cliente.get("/api/entrenamientos/cortados").json() == []
    for peticion in (lambda: cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                                          json={}),
                     lambda: cliente.delete(f"/api/entrenamientos/cortados/{id_cortado}")):
        respuesta_cortado = peticion()
        assert respuesta_cortado.status_code == 409
        assert "en la cola o en marcha" in respuesta_cortado.json()["detail"]
    gestor.enviar_orden(ocupado["id"], {"tipo": "finalizar"})
    gestor.esperar(respuesta.json()["id"], 30)
    assert [c["id"] for c in cliente.get("/api/entrenamientos/cortados").json()] == [id_cortado]


def test_una_carpeta_reservada_no_esta_cortada(cliente_y_gestor, raiz) -> None:
    from src.data.en_curso import en_uso

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    with en_uso(raiz / CARPETA_EN_CURSO / id_cortado):
        assert cliente.get("/api/entrenamientos/cortados").json() == []
        assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                            json={}).status_code == 409
        assert cliente.delete(f"/api/entrenamientos/cortados/{id_cortado}").status_code == 409
    assert len(cliente.get("/api/entrenamientos/cortados").json()) == 1


@pytest.mark.parametrize("contenido, motivo", [
    (None, "no tiene argumentos.json"),
    ("{", "argumentos.json válido"),
    ('{"metodo": "ppo", "argumentos": {}}', "método desconocido 'ppo'"),
    ('{"metodo": "bc", "argumentos": {"entorno": "cartpole"}}', "KeyError"),
    ('{"metodo": "experto", "argumentos": {"entorno": "pong", "nombre": "a", "ajustes": {}, '
     '"semilla": 1, "vista": false, "wandb": {"activo": false, "grupo": null}}}', "entorno"),
])
def test_una_carpeta_que_no_se_puede_leer_sale_como_no_valida(cliente, raiz, contenido,
                                                              motivo) -> None:
    from src.data.en_curso import ARCHIVO_ARGUMENTOS

    carpeta = raiz / CARPETA_EN_CURSO / nuevo_id()
    carpeta.mkdir(parents=True)
    if contenido is not None:
        (carpeta / ARCHIVO_ARGUMENTOS).write_text(contenido, encoding="utf-8")
    [cortado] = cliente.get("/api/entrenamientos/cortados").json()
    assert cortado["id"] == carpeta.name and cortado["valido"] is False
    # No dice de qué entorno es: sale al filtrar por cualquiera, para poder descartarlo
    # (regresión: solo salía en la lista sin filtrar).
    for entorno in ENTORNOS:
        assert cliente.get("/api/entrenamientos/cortados",
                           params={"entorno": entorno}).json() == [cortado]
    assert cortado["argumentos"] is None and cortado["metodo"] is None
    assert motivo in cortado["motivo"], cortado["motivo"]
    # No se puede reanudar, pero sí descartar.
    # Sin las rutas del servidor (regresión: el motivo las llevaba).
    assert str(raiz) not in json.dumps(cortado)
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{carpeta.name}/reanudar", json={})
    assert respuesta.status_code == 422 and "No se puede reanudar" in respuesta.json()["detail"]
    assert str(raiz) not in respuesta.json()["detail"]
    assert cliente.delete(f"/api/entrenamientos/cortados/{carpeta.name}").status_code == 204
    assert not carpeta.exists() and cliente.get("/api/entrenamientos/cortados").json() == []


def test_lo_que_no_es_una_carpeta_de_entrenamiento_no_sale(cliente, raiz) -> None:
    from src.data.en_curso import ARCHIVO_ARGUMENTOS

    en_curso = raiz / CARPETA_EN_CURSO
    (en_curso / "no-es-un-id").mkdir(parents=True)
    (en_curso / "no-es-un-id" / ARCHIVO_ARGUMENTOS).write_text("{}")
    (en_curso / nuevo_id()).write_text("un archivo")
    assert cliente.get("/api/entrenamientos/cortados").json() == []
    # Tampoco se reanuda ni se borra, aunque exista.
    for peticion in (cliente.post("/api/entrenamientos/cortados/no-es-un-id/reanudar", json={}),
                     cliente.delete("/api/entrenamientos/cortados/no-es-un-id")):
        assert peticion.status_code == 404
    assert (en_curso / "no-es-un-id" / ARCHIVO_ARGUMENTOS).is_file()


# ".." no llega a la ruta: el cliente normaliza la URL (y da 405).
@pytest.mark.parametrize("id_cortado", ["0" * 12, "no-es-un-id", "%2e%2e", "ABCDEF012345"])
def test_reanudar_o_descartar_lo_que_no_existe_da_404(cliente, id_cortado) -> None:
    assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                        json={}).status_code == 404
    assert cliente.delete(f"/api/entrenamientos/cortados/{id_cortado}").status_code == 404


@pytest.mark.parametrize("metodo", METODOS)
def test_reanudar_encola_lo_mismo_con_su_carpeta(cliente_y_gestor, raiz, encolados,
                                                 metodo) -> None:
    from src.data.en_curso import leer_argumentos

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, metodo, semilla=5, nombre="Cortado")
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar", json={})
    assert respuesta.status_code == 201, respuesta.json()
    primero, reanudado = encolados
    assert reanudado["tarea"] == primero["tarea"] and reanudado["interactivo"] is False
    assert reanudado["argumentos"] == primero["argumentos"]
    assert reanudado["publicos"] == primero["publicos"] == respuesta.json()["argumentos"]
    assert respuesta.json()["argumentos"]["en_curso"] == id_cortado
    assert leer_argumentos(raiz / CARPETA_EN_CURSO / id_cortado) == (metodo,
                                                                      primero["argumentos"])
    # Mientras está en la cola o en marcha ya no es un cortado.
    assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                        json={}).status_code in (201, 409)


def test_reanudar_cambia_la_vista_y_lo_guarda(cliente_y_gestor, raiz, encolados) -> None:
    from src.data.en_curso import leer_argumentos

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, vista=True)
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                             json={"vista": False})
    assert respuesta.status_code == 201
    assert encolados[-1]["argumentos"]["vista"] is False
    assert respuesta.json()["argumentos"]["vista"] is False
    _, guardados = leer_argumentos(raiz / CARPETA_EN_CURSO / id_cortado)
    assert guardados["vista"] is False
    # Lo demás no cambia.
    assert {k: v for k, v in encolados[-1]["argumentos"].items() if k != "vista"} == \
        {k: v for k, v in encolados[0]["argumentos"].items() if k != "vista"}


def test_bc_reanudado_no_admite_vista(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, "bc")
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                             json={"vista": True})
    assert respuesta.status_code == 422 and "no admite vista" in respuesta.json()["detail"]


@pytest.mark.parametrize("cuerpo", [{"vista": "true"}, {"wandb": 1}, {"grupo": "a/b"},
                                    {"otra": 1}, {"wandb": False, "grupo": "g"},
                                    {"entorno": "cartpole"}, {"semilla": 3}])
def test_reanudar_con_un_cuerpo_que_no_vale(cliente_y_gestor, raiz, cuerpo) -> None:
    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                        json=cuerpo).status_code == 422


def test_reanudar_con_datos_que_ya_no_estan_o_ajustes_que_ya_no_valen(cliente_y_gestor,
                                                                      raiz) -> None:
    import shutil as sh

    from src.data.biblioteca import Biblioteca
    from src.data.en_curso import escribir_argumentos, leer_argumentos

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, "bc")
    carpeta = raiz / CARPETA_EN_CURSO / id_cortado
    metodo, argumentos = leer_argumentos(carpeta)
    escribir_argumentos(carpeta, metodo, {**argumentos, "ajustes": {"bc": {"batch_size": 0}}})
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar", json={})
    assert respuesta.status_code == 422 and "bc.batch_size" in respuesta.json()["detail"]
    escribir_argumentos(carpeta, metodo, argumentos)
    sh.rmtree(Biblioteca(raiz, GYM).ruta(argumentos["datos"][0]))
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar", json={})
    assert respuesta.status_code == 422 and "No hay ningún elemento" in respuesta.json()["detail"]
    assert carpeta.is_dir()  # sigue cortado


def test_reanudar_tras_cambiar_configs_lleva_la_huella_nueva(tmp_path, monkeypatch) -> None:
    from src.utils.configuracion import huella_configuracion

    ruta = configs_con_biblioteca(tmp_path)
    raiz = tmp_path / "biblioteca"
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        id_cortado = _cortado(cliente, gestor, raiz)
        llamadas = []
        original = gestor.crear
        monkeypatch.setattr(gestor, "crear", lambda tipo, tarea, argumentos, **k: (
            llamadas.append(argumentos), original(tipo, tarea, argumentos, **k))[1])
        perfil = ruta.parent / "entornos" / "cartpole.yaml"
        contenido = yaml.safe_load(perfil.read_text(encoding="utf-8"))
        contenido.setdefault("experto", {})["evaluar_cada"] = 7
        perfil.write_text(yaml.safe_dump(contenido, allow_unicode=True), encoding="utf-8")
        assert cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                            json={}).status_code == 201
    gestor.cerrar()
    assert llamadas[0]["huella_config"] == huella_configuracion(
        resolver_configuracion(ruta, "cartpole", {}))


def test_reanudar_con_menos_partidas_de_train_da_422(tmp_path) -> None:
    """Si configs/ cambia el reparto y ya no caben las partidas guardadas, no se reanuda."""
    from test_trabajadores import _conjunto

    ruta = configs_con_biblioteca(tmp_path)
    raiz = tmp_path / "biblioteca"
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        datos = [_conjunto(raiz, 6, splits=False)]
        respuesta = cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": "bc", "datos": datos})
        assert respuesta.json()["argumentos"]["cantidad"] == 4  # 2 de 6 a validación
        gestor.esperar(respuesta.json()["id"], 30)
        perfil = ruta.parent / "entornos" / "cartpole.yaml"
        contenido = yaml.safe_load(perfil.read_text(encoding="utf-8"))
        contenido["demostraciones"]["partidas_validacion"] = 20  # 2/3: 4 de 6
        perfil.write_text(yaml.safe_dump(contenido, allow_unicode=True), encoding="utf-8")
        id_cortado = respuesta.json()["argumentos"]["en_curso"]
        respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar", json={})
        assert respuesta.status_code == 422
        assert respuesta.json()["detail"] == ("cantidad: los datos elegidos tienen 2 partidas "
                                              "de train, no se pueden usar 4")
    gestor.cerrar()


def test_si_no_se_puede_reanudar_el_cortado_se_queda(cliente_y_gestor, raiz,
                                                     monkeypatch) -> None:
    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz, vista=True)

    def falla(*_args, **_kwargs):
        raise OperacionNoValida("El gestor está cerrado")

    from src.data.en_curso import ARCHIVO_ARGUMENTOS

    archivo = raiz / CARPETA_EN_CURSO / id_cortado / ARCHIVO_ARGUMENTOS
    antes = archivo.read_text(encoding="utf-8")
    monkeypatch.setattr(gestor, "crear", falla)
    respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                             json={"vista": False})
    assert respuesta.status_code == 409
    assert [c["id"] for c in cliente.get("/api/entrenamientos/cortados").json()] == [id_cortado]
    # Regresión (revisión del PR): se quedaba con la vista pedida, que nunca se encoló.
    assert archivo.read_text(encoding="utf-8") == antes


def test_descartar_uno_que_otro_proceso_reserva_justo_entonces(cliente_y_gestor, raiz,
                                                               monkeypatch) -> None:
    """La reserva llega entre mirarla y borrar: 409, sin la ruta del servidor."""
    from src.data.en_curso import en_uso

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    monkeypatch.setattr(rutas_laboratorio, "ocupada", lambda carpeta: False)
    with en_uso(raiz / CARPETA_EN_CURSO / id_cortado):
        respuesta = cliente.delete(f"/api/entrenamientos/cortados/{id_cortado}")
    assert respuesta.status_code == 409
    assert id_cortado in respuesta.json()["detail"]
    assert str(raiz) not in respuesta.json()["detail"]
    assert (raiz / CARPETA_EN_CURSO / id_cortado).is_dir()


def test_descartar_borra_la_carpeta(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    ids = [_cortado(cliente, gestor, raiz) for _ in range(2)]
    respuesta = cliente.delete(f"/api/entrenamientos/cortados/{ids[0]}")
    assert respuesta.status_code == 204 and respuesta.content == b""
    assert _en_curso(raiz) == [ids[1]]
    assert [c["id"] for c in cliente.get("/api/entrenamientos/cortados").json()] == [ids[1]]
    assert cliente.delete(f"/api/entrenamientos/cortados/{ids[0]}").status_code == 404


def test_reanudar_con_wandb(tmp_path) -> None:
    """Sin pedir nada, se queda como estaba; el grupo, el pedido, el de antes o el del
    dashboard; y hace falta sesión si registra."""
    comprobacion = ComprobacionFalsa(None)
    gestor = GestorTrabajos(1)
    raiz = tmp_path / "biblioteca"
    with TestClient(crear_app(configs_con_biblioteca(tmp_path), gestor, comprobacion)) as cliente:
        _esperar_comprobado(cliente)
        sin, con = _cortado(cliente, gestor, raiz), _cortado(cliente, gestor, raiz, wandb=True,
                                                            grupo="g1")

        def reanudar(id_cortado: str, **cuerpo):
            respuesta = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                                     json=cuerpo)
            if respuesta.status_code == 201:
                gestor.esperar(respuesta.json()["id"], 30)
                argumentos = respuesta.json()["argumentos"]
                return argumentos["wandb"], argumentos["grupo"]
            return respuesta.status_code, respuesta.json()["detail"]

        assert reanudar(sin) == (False, None)
        assert reanudar(sin, wandb=True) == (True, "dashboard-cartpole")
        assert reanudar(sin) == (True, "dashboard-cartpole")  # lo último, guardado
        assert reanudar(con) == (True, "g1")
        assert reanudar(con, grupo="g2") == (True, "g2")
        assert reanudar(con, wandb=False) == (False, None)
        assert reanudar(con, grupo="g3")[0] == 422  # sin W&B, heredado
        assert reanudar(con, wandb=True) == (True, "dashboard-cartpole")
        comprobacion.motivo = "la clave no vale"
        cliente.post("/api/wandb/comprobar")
        codigo, detalle = reanudar(con)
        assert codigo == 503 and "la clave no vale" in detalle
        assert reanudar(con, wandb=False) == (False, None)
    gestor.cerrar()


# --- Cancelar borra la carpeta; cortarse no ----------------------------------------------

def _con_tarea(monkeypatch, tarea: str) -> None:
    """Los entrenamientos de este test se encolan con esta tarea de juguete."""
    monkeypatch.setattr(rutas_laboratorio, "TAREAS_ENTRENAMIENTO",
                        dict.fromkeys(TAREAS_ENTRENAMIENTO, tarea))


def _sin_carpeta(raiz: Path, id_cortado: str) -> bool:
    """Espera a que se borre la carpeta (al_cancelar va tras morir el proceso)."""
    from test_rutas_trabajos import esperar_hasta

    esperar_hasta(lambda: not (raiz / CARPETA_EN_CURSO / id_cortado).exists())
    return True


@pytest.mark.parametrize("como", ["http", "websocket"])
def test_cancelar_uno_en_marcha_borra_su_carpeta(cliente_y_gestor, raiz, monkeypatch,
                                                 como) -> None:
    from test_rutas_trabajos import esperar_hasta

    cliente, gestor = cliente_y_gestor
    _con_tarea(monkeypatch, "tareas_app:contar_hasta_orden")
    trabajo = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                        "metodo": "experto"}).json()
    id_cortado = trabajo["argumentos"]["en_curso"]
    esperar_hasta(lambda: len(gestor.historial(trabajo["id"])) >= 2)
    if como == "http":
        assert cliente.post(f"/api/trabajos/{trabajo['id']}/cancelar").status_code == 200
    else:
        with cliente.websocket_connect(f"/api/trabajos/{trabajo['id']}") as ws:
            ws.send_json({"tipo": "cancelar"})
            gestor.esperar(trabajo["id"], 30)
    assert gestor.esperar(trabajo["id"], 30)["estado"] == "cancelado"
    assert _sin_carpeta(raiz, id_cortado)
    assert cliente.get("/api/entrenamientos/cortados").json() == []


def test_cancelar_uno_en_cola_borra_su_carpeta(cliente_y_gestor, raiz) -> None:
    cliente, gestor = cliente_y_gestor
    ocupado = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden")
    trabajo = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                        "metodo": "experto"}).json()
    assert trabajo["estado"] == "en_cola"
    cliente.post(f"/api/trabajos/{trabajo['id']}/cancelar")
    assert not (raiz / CARPETA_EN_CURSO / trabajo["argumentos"]["en_curso"]).exists()
    gestor.enviar_orden(ocupado["id"], {"tipo": "finalizar"})


def test_cancelar_uno_reanudado_borra_el_cortado(cliente_y_gestor, raiz, monkeypatch) -> None:
    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    _con_tarea(monkeypatch, "tareas_app:contar_hasta_orden")
    trabajo = cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                           json={}).json()
    cliente.post(f"/api/trabajos/{trabajo['id']}/cancelar")
    assert _sin_carpeta(raiz, id_cortado)


def test_si_falla_su_carpeta_se_queda(cliente_y_gestor, raiz, monkeypatch) -> None:
    cliente, gestor = cliente_y_gestor
    _con_tarea(monkeypatch, "tareas_app:fallar")
    trabajo = cliente.post("/api/entrenamientos", json={"entorno": "cartpole",
                                                        "metodo": "experto"}).json()
    assert gestor.esperar(trabajo["id"], 30)["estado"] == "fallido"
    [cortado] = cliente.get("/api/entrenamientos/cortados").json()
    assert cortado["id"] == trabajo["argumentos"]["en_curso"]


def test_al_apagar_el_servidor_las_carpetas_se_quedan(tmp_path, monkeypatch) -> None:
    """Uno en marcha y otro en la cola: al apagar se cancelan, pero no los ha cancelado el
    usuario, así que al volver a arrancar salen como cortados."""
    _con_tarea(monkeypatch, "tareas_app:contar_hasta_orden")
    ruta = configs_con_biblioteca(tmp_path)
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(ruta, gestor)) as cliente:
        ids = [cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": "experto"}).json()["argumentos"]["en_curso"]
            for _ in range(2)]
    # Al salir del with se apaga la app, que cierra el gestor.
    assert all(t["estado"] == "cancelado" for t in gestor.listar())
    otro = GestorTrabajos(1)
    with TestClient(crear_app(ruta, otro)) as cliente:
        lista = cliente.get("/api/entrenamientos/cortados").json()
    otro.cerrar()
    assert sorted(c["id"] for c in lista) == sorted(ids)


# --- Turno de las carpetas en curso --------------------------------------------------------

def test_dos_reanudar_a_la_vez_encolan_uno(cliente_y_gestor, raiz, monkeypatch) -> None:
    """Regresión: los dos veían el cortado libre antes de que el otro lo encolara."""
    import threading
    import time

    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    original = gestor.crear

    def lento(*args, **kwargs):
        time.sleep(1.0)  # el otro «Reanudar» llega mientras se encola este
        return original(*args, **kwargs)

    monkeypatch.setattr(gestor, "crear", lento)
    _con_tarea(monkeypatch, "tareas_app:contar_hasta_orden")
    codigos = []
    salida = threading.Barrier(2)

    def reanudar() -> None:
        salida.wait()
        codigos.append(cliente.post(f"/api/entrenamientos/cortados/{id_cortado}/reanudar",
                                    json={}).status_code)

    hilos = [threading.Thread(target=reanudar) for _ in range(2)]
    for hilo in hilos:
        hilo.start()
    for hilo in hilos:
        hilo.join()
    assert sorted(codigos) == [201, 409]
    activos = [t for t in gestor.listar() if t["estado"] not in ("terminado", "cancelado")]
    assert len(activos) == 1


def test_al_cancelar_no_borra_una_carpeta_que_se_acaba_de_reanudar(cliente_y_gestor, raiz,
                                                                   encolados) -> None:
    cliente, gestor = cliente_y_gestor
    id_cortado = _cortado(cliente, gestor, raiz)
    borrar = encolados[0]["al_cancelar"]
    # Otro trabajo activo con la misma carpeta (como si se hubiera reanudado justo antes).
    activo = gestor.crear("entrenamiento", "tareas_app:contar_hasta_orden",
                          publicos={"en_curso": id_cortado})
    borrar()
    assert (raiz / CARPETA_EN_CURSO / id_cortado).is_dir()
    gestor.enviar_orden(activo["id"], {"tipo": "finalizar"})
    gestor.esperar(activo["id"], 30)
    borrar()
    assert not (raiz / CARPETA_EN_CURSO / id_cortado).exists()


# --- Referencias a la biblioteca -------------------------------------------------------------

def _referencias(raiz: Path, tipo: str) -> list[tuple[str, str]]:
    """Ids que no valen como tipo en cartpole, con el motivo esperado."""
    otro_tipo = "demostraciones" if tipo == "experto" else "experto"
    return [("0" * 12, "No hay ningún elemento"),
            ("no-es-un-id", "No hay ningún elemento"),
            (elemento(raiz, otro_tipo, "cartpole"), f"es de tipo {otro_tipo}"),
            (elemento(raiz, "bc", "cartpole"), "es de tipo bc"),
            (elemento(raiz, tipo, "mountaincar"), "es de mountaincar, no de cartpole"),
            (elemento(raiz, tipo, "cartpole", valido=False), "no es válido: faltan")]


def test_ver_un_experto_que_no_vale_da_422(cliente, raiz) -> None:
    for id_experto, motivo in _referencias(raiz, "experto"):
        respuesta = cliente.post("/api/sesiones", json={"entorno": "cartpole", "modo": "experto",
                                                        "experto": id_experto})
        assert respuesta.status_code == 422, id_experto
        assert motivo in respuesta.json()["detail"], respuesta.json()


@pytest.mark.parametrize("metodo", ["bc", "gail"])
def test_entrenar_con_datos_que_no_valen_da_422(cliente, raiz, metodo) -> None:
    bueno = elemento(raiz, "demostraciones", "cartpole")
    for id_datos, motivo in _referencias(raiz, "demostraciones"):
        respuesta = cliente.post("/api/entrenamientos", json={
            "entorno": "cartpole", "metodo": metodo, "datos": [bueno, id_datos]})
        assert respuesta.status_code == 422, id_datos
        assert motivo in respuesta.json()["detail"], respuesta.json()


@pytest.mark.parametrize("cuerpo", [
    {"entorno": "cartpole", "metodo": "experto", "datos": ["a"]},
    {"entorno": "cartpole", "metodo": "bc"},
    {"entorno": "cartpole", "metodo": "gail", "datos": []},
    {"entorno": "cartpole", "metodo": "bc", "datos": ["a", "a"]},
    {"entorno": "cartpole", "metodo": "bc", "datos": [""]},
    {"entorno": "cartpole", "metodo": "bc", "datos": ["a"], "vista": True},
    {"entorno": "cartpole", "metodo": "ppo"},
    {"entorno": "pong", "metodo": "experto"},
    {"entorno": "cartpole", "metodo": "experto", "semilla": -1},
    {"entorno": "cartpole", "metodo": "experto", "vista": "true"},
    {"entorno": "cartpole", "metodo": "experto", "wandb": 1},
    {"entorno": "cartpole", "metodo": "experto", "ajustes": [1]},
    {"entorno": "cartpole", "metodo": "experto", "otra": 1},
    {"entorno": "cartpole", "metodo": "experto", "nombre": ""},
    {"entorno": "cartpole", "metodo": "experto", "nombre": "   "},
    {"entorno": "cartpole", "metodo": "experto", "nombre": "x" * 101},
    {"entorno": "cartpole", "metodo": "experto", "nombre": 3},
    {"entorno": "cartpole", "metodo": "experto", "cantidad": 1},
])
def test_entrenamiento_que_no_vale_por_su_forma(cliente, cuerpo) -> None:
    assert cliente.post("/api/entrenamientos", json=cuerpo).status_code == 422


@pytest.mark.parametrize("metodo, cantidad", [
    ("bc", None), ("bc", 1), ("bc", 1000), ("gail", None), ("gail", 7)])
def test_cantidad_de_partidas_al_imitar(metodo, cantidad) -> None:
    from src.app.contrato import EntrenamientoCrear

    cuerpo = {"entorno": "cartpole", "metodo": metodo, "datos": ["a"]}
    if cantidad is not None:
        cuerpo["cantidad"] = cantidad
    assert EntrenamientoCrear.model_validate(cuerpo).cantidad == cantidad


# Contra el modelo y no contra la ruta: allí unos datos que no existen ya darían 422.
@pytest.mark.parametrize("metodo", ["bc", "gail"])
@pytest.mark.parametrize("cantidad, mensaje", [
    (0, "greater than or equal to 1"), (-2, "greater than or equal to 1"),
    (True, "valid integer"), ("3", "valid integer"), (2.0, "valid integer")])
def test_cantidad_que_no_vale(metodo, cantidad, mensaje) -> None:
    from pydantic import ValidationError

    from src.app.contrato import EntrenamientoCrear

    with pytest.raises(ValidationError, match=mensaje):
        EntrenamientoCrear.model_validate(
            {"entorno": "cartpole", "metodo": metodo, "datos": ["a"], "cantidad": cantidad})


def test_el_experto_no_admite_cantidad() -> None:
    from pydantic import ValidationError

    from src.app.contrato import EntrenamientoCrear

    assert EntrenamientoCrear(entorno="cartpole", metodo="experto").cantidad is None
    with pytest.raises(ValidationError, match="no admite cantidad"):
        EntrenamientoCrear(entorno="cartpole", metodo="experto", cantidad=1)


ARGUMENTOS_ENTRENAMIENTO = {
    "entorno": "cartpole", "metodo": "gail", "nombre": "GAIL · CartPole · 28/11 10:00",
    "ajustes": {"gail": {"iteraciones": 3}}, "datos": ["a", "b"], "cantidad": 4,
    "semilla": 3000, "vista": True, "wandb": True, "grupo": "dashboard-cartpole",
    "en_curso": "0123456789ab"}


@pytest.mark.parametrize("cambio", [
    {}, {"metodo": "experto", "datos": [], "cantidad": None, "ajustes": {}},
    {"metodo": "bc", "vista": False, "wandb": False, "grupo": None}, {"semilla": 0}])
def test_argumentos_publicos_de_un_entrenamiento(cambio) -> None:
    from src.app.contrato import ArgumentosEntrenamientoApi

    datos = {**ARGUMENTOS_ENTRENAMIENTO, **cambio}
    argumentos = ArgumentosEntrenamientoApi.model_validate(datos)
    assert argumentos.model_dump(mode="json") == datos


@pytest.mark.parametrize("cambio", [
    {"semilla": None}, {"semilla": -1}, {"cantidad": 0}, {"metodo": "ppo"},
    {"entorno": "pong"}, {"nombre": None}])
def test_argumentos_publicos_que_no_valen(cambio) -> None:
    from pydantic import ValidationError

    from src.app.contrato import ArgumentosEntrenamientoApi

    with pytest.raises(ValidationError):
        ArgumentosEntrenamientoApi.model_validate({**ARGUMENTOS_ENTRENAMIENTO, **cambio})


@pytest.mark.parametrize("clave", sorted(ARGUMENTOS_ENTRENAMIENTO))
def test_argumentos_publicos_sin_alguna_clave(clave) -> None:
    from pydantic import ValidationError

    from src.app.contrato import ArgumentosEntrenamientoApi

    datos = dict(ARGUMENTOS_ENTRENAMIENTO)
    del datos[clave]
    with pytest.raises(ValidationError):
        ArgumentosEntrenamientoApi.model_validate(datos)


# --- Documentación ---------------------------------------------------------------------------

def test_la_documentacion_tiene_todo_el_contrato(cliente) -> None:
    esquema = cliente.get("/openapi.json").json()
    for ruta in ("/api/estado", "/api/trabajos", "/api/trabajos/{id_trabajo}",
                 "/api/laboratorio/{entorno}", "/api/laboratorio/{entorno}/ajustes/{metodo}",
                 "/api/sesiones", "/api/sesiones/{id_trabajo}/guardar",
                 "/api/sesiones/{id_trabajo}", "/api/entrenamientos",
                 "/api/entrenamientos/cortados",
                 "/api/entrenamientos/cortados/{id_cortado}/reanudar",
                 "/api/entrenamientos/cortados/{id_cortado}"):
        assert ruta in esquema["paths"], ruta
    for modelo in ("SesionCrear", "SesionGuardar", "EntrenamientoCrear", "EsquemaAjustesApi",
                   "ConfiguracionJuegoApi", "TrabajoApi", "ResultadoGuardadoApi",
                   "EntrenamientoCortadoApi", "ArgumentosEntrenamientoApi",
                   "ReanudarEntrenamiento"):
        assert modelo in esquema["components"]["schemas"], modelo


@pytest.mark.parametrize("cambio, mensaje", [
    (lambda d: d["campos"]["bc"].pop("learning_rate"), "no describe bc.learning_rate"),
    (lambda d: d["campos"]["trpo"].pop("gamma"), "no describe experto.trpo.gamma"),
    (lambda d: d["laboratorio"].update(jugar_a_mano="cartpole"), "jugar_a_mano"),
    (lambda d: d["laboratorio"].update(jugar_a_mano=["pong"]), "jugar_a_mano"),
    (lambda d: d["laboratorio"].update(jugar_a_mano=5), "jugar_a_mano"),
    # Regresión: con un título de sección numérico la app arrancaba y el formulario de
    # BC daba 500 (el arranque no validaba contra el modelo de la respuesta).
    (lambda d: d["secciones"].update(bc=7), "título de la sección bc"),
    (lambda d: d["secciones"].update(bc="  "), "título de la sección bc"),
])
def test_un_formulario_roto_impide_crear_la_app(tmp_path, cambio, mensaje) -> None:
    """Regresión: sin la descripción de un campo, la app arrancaba y ese formulario daba
    500; con jugar_a_mano que no es una lista, TypeError en lugar de ValueError."""
    base = configs_con_biblioteca(tmp_path)
    ruta = base.parent / "dashboard.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    cambio(datos)
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")
    with pytest.raises(ValueError, match=mensaje):
        crear_app(base, GestorTrabajos(1))


def test_jugar_a_mano_puede_ir_vacio(tmp_path) -> None:
    base = configs_con_biblioteca(tmp_path)
    ruta = base.parent / "dashboard.yaml"
    datos = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    datos["laboratorio"]["jugar_a_mano"] = []
    datos["laboratorio"]["accion_sin_tecla"] = {}  # solo de entornos que se juegan a mano
    ruta.write_text(yaml.safe_dump(datos, allow_unicode=True), encoding="utf-8")
    assert cargar_dashboard(ruta)["laboratorio"]["jugar_a_mano"] == []


def test_un_dashboard_que_no_vale_impide_crear_la_app(tmp_path) -> None:
    copia = tmp_path / "configs"
    shutil.copytree(CONFIGS, copia)
    (copia / "dashboard.yaml").write_text("laboratorio: {}\n", encoding="utf-8")
    with pytest.raises(ValueError, match="falta la sección"):
        crear_app(copia / "default.yaml", GestorTrabajos(1))


# --- Nombre del modelo ---------------------------------------------------------------------

def test_nombre_del_modelo_el_del_usuario_o_uno_generado() -> None:
    from datetime import datetime

    from src.app.contrato import EntrenamientoCrear
    from src.app.rutas_laboratorio import nombre_modelo
    from src.data.biblioteca import nombre_por_defecto

    con = EntrenamientoCrear(entorno="cartpole", metodo="experto", nombre="  Mi experto ")
    assert nombre_modelo(con, "CartPole-v1") == "Mi experto"
    sin = EntrenamientoCrear(entorno="reacher", metodo="gail", datos=["a"])
    generado = nombre_modelo(sin, "Reacher-v5")
    assert generado.startswith("GAIL · Reacher · ")
    momento = datetime(2026, 11, 24, 18, 30)
    assert nombre_por_defecto("gail", "CartPole-v1", momento) == "GAIL · CartPole · 24/11 18:30"
    assert nombre_por_defecto("bc", "HalfCheetah-v5", momento) == "BC · HalfCheetah · 24/11 18:30"
    assert nombre_por_defecto("experto", "MountainCar-v0", momento) == \
        "Experto · MountainCar · 24/11 18:30"


# --- W&B ---------------------------------------------------------------------------------------

class ComprobacionFalsa:
    """Comprobación de W&B que devuelve lo que se le diga y cuenta las llamadas."""

    def __init__(self, motivo: str | None = None):
        self.motivo, self.llamadas = motivo, 0

    def __call__(self) -> str | None:
        self.llamadas += 1
        return self.motivo


def _cliente_wandb(comprobacion, tmp_path: Path) -> tuple[TestClient, GestorTrabajos]:
    """App con una comprobación de W&B dada (hay que cerrar el gestor).

    Con una biblioteca temporal: los entrenamientos que encola dejan su carpeta en
    .en_curso, que con configs/ tal cual sería la biblioteca local.
    """
    gestor = GestorTrabajos(1)
    return TestClient(crear_app(configs_con_biblioteca(tmp_path), gestor, comprobacion)), gestor


def _esperar_comprobado(cliente: TestClient) -> dict:
    """Espera a que termine la comprobación de W&B del arranque."""
    import time

    for _ in range(200):
        estado = cliente.get("/api/estado").json()["wandb"]
        if estado["disponible"] is not None:
            return estado
        time.sleep(0.02)
    pytest.fail("no terminó la comprobación de W&B")


def test_al_arrancar_se_comprueba_wandb_y_se_puede_repetir(tmp_path: Path) -> None:
    comprobacion = ComprobacionFalsa("no hay sesión")
    cliente, gestor = _cliente_wandb(comprobacion, tmp_path)
    with cliente:
        assert _esperar_comprobado(cliente) == {"disponible": False, "motivo": "no hay sesión"}
        comprobacion.motivo = None  # el usuario hace wandb login
        assert cliente.post("/api/wandb/comprobar").json() == {"disponible": True,
                                                              "motivo": None}
        assert cliente.get("/api/estado").json()["wandb"]["disponible"] is True
    gestor.cerrar()
    assert comprobacion.llamadas == 2


ENTRENAR_CON_WANDB = {"entorno": "cartpole", "metodo": "experto", "wandb": True}


def test_entrenar_con_wandb_sin_sesion_da_503_con_el_motivo(tmp_path: Path) -> None:
    cliente, gestor = _cliente_wandb(ComprobacionFalsa("la clave no vale"), tmp_path)
    with cliente:
        _esperar_comprobado(cliente)
        respuesta = cliente.post("/api/entrenamientos", json=ENTRENAR_CON_WANDB)
        assert respuesta.status_code == 503
        assert "la clave no vale" in respuesta.json()["detail"]
        assert gestor.listar() == []
        assert "wandb login" in respuesta.json()["detail"]
        # Sin W&B no hace falta sesión.
        assert cliente.post("/api/entrenamientos",
                            json={**ENTRENAR_CON_WANDB, "wandb": False}).status_code == 201
    gestor.cerrar()


def test_entrenar_con_wandb_con_sesion_sigue_adelante(tmp_path: Path) -> None:
    cliente, gestor = _cliente_wandb(ComprobacionFalsa(None), tmp_path)
    with cliente:
        _esperar_comprobado(cliente)
        grupos = []
        for cuerpo in (ENTRENAR_CON_WANDB, {**ENTRENAR_CON_WANDB, "grupo": "mis-pruebas.1"}):
            respuesta = cliente.post("/api/entrenamientos", json=cuerpo)
            assert respuesta.status_code == 201
            assert respuesta.json()["argumentos"]["wandb"] is True
            grupos.append(respuesta.json()["argumentos"]["grupo"])
        assert grupos == ["dashboard-cartpole", "mis-pruebas.1"]
    gestor.cerrar()


@pytest.mark.parametrize("cuerpo", [
    {"entorno": "cartpole", "metodo": "experto", "grupo": "a"},  # grupo sin wandb
    {**ENTRENAR_CON_WANDB, "grupo": ""},
    {**ENTRENAR_CON_WANDB, "grupo": "con espacios"},
    {**ENTRENAR_CON_WANDB, "grupo": "a/b"},
    {**ENTRENAR_CON_WANDB, "grupo": "x" * 129},
    {**ENTRENAR_CON_WANDB, "grupo": 3},
])
def test_grupos_que_no_valen(cliente, cuerpo) -> None:
    assert cliente.post("/api/entrenamientos", json=cuerpo).status_code == 422


def test_config_wandb_de_un_entrenamiento() -> None:
    from src.app.contrato import EntrenamientoCrear
    from src.app.rutas_laboratorio import config_wandb

    sin = EntrenamientoCrear(entorno="cartpole", metodo="experto")
    assert config_wandb(sin, DASHBOARD) == {"activo": False, "grupo": None}
    por_defecto = EntrenamientoCrear(entorno="halfcheetah", metodo="experto", wandb=True)
    assert config_wandb(por_defecto, DASHBOARD) == {"activo": True,
                                                    "grupo": "dashboard-halfcheetah"}
    propio = EntrenamientoCrear(entorno="cartpole", metodo="gail", datos=["a"], wandb=True,
                                grupo="x" * 128)
    assert config_wandb(propio, DASHBOARD)["grupo"] == "x" * 128


def test_una_comprobacion_antigua_no_pisa_a_una_mas_reciente() -> None:
    """Regresión: la comprobación lenta del arranque (sin sesión) acababa después de otra
    pedida más tarde (con sesión) y la sobrescribía."""
    import threading

    from src.app.estado_wandb import EstadoWandb

    dentro, soltar = threading.Event(), threading.Event()
    respuestas = iter(["sin sesión todavía", None])

    def comprobacion() -> str | None:
        respuesta = next(respuestas)
        if respuesta is not None:  # la primera, lenta
            dentro.set()
            soltar.wait(5)
        return respuesta

    estado = EstadoWandb(comprobacion)
    resultados = []
    lenta = threading.Thread(target=lambda: resultados.append(estado.comprobar()))
    lenta.start()
    assert dentro.wait(5)
    assert estado.comprobar() == {"disponible": True, "motivo": None}
    soltar.set()
    lenta.join(5)
    assert estado.describir() == {"disponible": True, "motivo": None}
    assert resultados == [{"disponible": True, "motivo": None}]


def test_estado_wandb() -> None:
    from src.app.estado_wandb import EstadoWandb

    comprobacion = ComprobacionFalsa(None)
    estado = EstadoWandb(comprobacion)
    assert estado.describir() == {"disponible": None, "motivo": None}
    estado.exigir()  # sin comprobar todavía: comprueba ahora
    assert comprobacion.llamadas == 1
    estado.exigir()  # ya comprobado: no vuelve a hacerlo
    assert comprobacion.llamadas == 1

    def rota() -> str | None:
        raise ConnectionError("sin red")

    roto = EstadoWandb(rota)
    with pytest.raises(RuntimeError, match="no se pudo comprobar W&B"):
        roto.exigir()
    assert roto.describir()["disponible"] is False


def test_comprobar_sesion_wandb_devuelve_el_motivo(monkeypatch) -> None:
    from src.app import estado_wandb

    monkeypatch.undo()  # quita la comprobación falsa de conftest.py

    def sin_sesion(cfg, exigir_sesion=False):
        raise RuntimeError("no hay una sesión válida de W&B")

    monkeypatch.setattr(estado_wandb, "comprobar_wandb", sin_sesion)
    assert estado_wandb.comprobar_sesion_wandb() == "no hay una sesión válida de W&B"
    monkeypatch.setattr(estado_wandb, "comprobar_wandb", lambda cfg, exigir_sesion=False: None)
    assert estado_wandb.comprobar_sesion_wandb() is None
