"""Tests de las partidas y los subconjuntos de la biblioteca en la API: el contrato
(PartidaBibliotecaApi y SubconjuntoCrear) y las rutas GET /api/biblioteca/{id}/partidas
y POST /api/biblioteca/subconjuntos, con una biblioteca propia.

Las rutas de listar y consultar, que son de antes, se prueban en test_biblioteca.py.
"""

from __future__ import annotations

import json
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError
from test_rutas_laboratorio import GYM, configs_con_biblioteca, elemento
from test_trabajadores import _conjunto

from src.app import rutas_laboratorio
from src.app.api import crear_app
from src.app.contrato import (DemostracionApi, ElementoBibliotecaApi, PartidaBibliotecaApi,
                              SubconjuntoCrear)
from src.app.trabajos import GestorTrabajos
from src.data.biblioteca import Biblioteca
from src.data.seleccion import partidas_de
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


# --- Rutas ------------------------------------------------------------------------------------

@pytest.fixture
def app(tmp_path: Path) -> Iterator[tuple[TestClient, GestorTrabajos, Path]]:
    """Cliente, gestor y raíz de una biblioteca propia (vacía)."""
    gestor = GestorTrabajos(1)
    with TestClient(crear_app(configs_con_biblioteca(tmp_path), gestor)) as cliente:
        yield cliente, gestor, tmp_path / "biblioteca"
    gestor.cerrar()


def _indice(raiz: Path) -> Biblioteca:
    return Biblioteca(raiz, GYM)


def _sin_ruta(respuesta, raiz: Path) -> None:
    """El detalle de un error no lleva la ruta de la biblioteca en el servidor."""
    texto = json.dumps(respuesta.json())
    assert str(raiz) not in texto and str(raiz.resolve()) not in texto, texto


@pytest.mark.parametrize("splits", [True, False])
def test_partidas_de_un_conjunto(app, splits):
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 6, splits=splits)
    respuesta = cliente.get(f"/api/biblioteca/{conjunto}/partidas")
    assert respuesta.status_code == 200
    partidas = respuesta.json()
    assert partidas == partidas_de(_indice(raiz), conjunto)
    assert [p["id_episodio"] for p in partidas] == list(range(6))
    for partida in partidas:
        PartidaBibliotecaApi.model_validate(partida)
    assert any(p["split"] == "train" for p in partidas) is splits


def test_crear_un_subconjunto_y_usarlo(app, monkeypatch):
    """Se crea, sale en la biblioteca y para entrenar, da sus partidas y sirve para
    entrenar un BC con cantidad."""
    cliente, gestor, raiz = app
    conjunto = _conjunto(raiz, 6)
    respuesta = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [5, 1, 3], "nombre": "  Las impares  "})
    assert respuesta.status_code == 201, respuesta.json()
    nuevo = ElementoBibliotecaApi.model_validate(respuesta.json())
    assert nuevo.tipo == "demostraciones" and nuevo.valido and nuevo.entorno == "cartpole"
    assert nuevo.nombre == "Las impares" and nuevo.origen == "dashboard"
    assert nuevo.detalles["tipo"] == "subconjunto" and nuevo.detalles["conjunto"] == conjunto
    assert nuevo.detalles["partidas"] == 3
    assert cliente.get(f"/api/biblioteca/{nuevo.id}").json() == respuesta.json()
    # En la lista de demostraciones (la del formulario de entrenar), como subconjunto.
    lista = cliente.get("/api/biblioteca/demostraciones", params={"entorno": "cartpole"}).json()
    [como_dato] = [d for d in lista if d["id"] == nuevo.id]
    assert DemostracionApi.model_validate(como_dato).tipo == "subconjunto"
    # Sus partidas, las elegidas, del NPZ del conjunto y sin reparto.
    partidas = cliente.get(f"/api/biblioteca/{nuevo.id}/partidas").json()
    del_conjunto = {p["id_episodio"]: p for p in
                    cliente.get(f"/api/biblioteca/{conjunto}/partidas").json()}
    assert [p["id_episodio"] for p in partidas] == [1, 3, 5]
    assert all(p == {**del_conjunto[p["id_episodio"]], "split": None, "orden_train": None}
               for p in partidas)
    # Sirve para entrenar (con una tarea de juguete): 3 partidas, 1 a validación, 2 a train.
    monkeypatch.setattr(rutas_laboratorio, "TAREAS_ENTRENAMIENTO",
                        dict.fromkeys(rutas_laboratorio.TAREAS_ENTRENAMIENTO,
                                      "tareas_app:esperar"))
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": [nuevo.id], "cantidad": 2})
    assert respuesta.status_code == 201, respuesta.json()
    gestor.esperar(respuesta.json()["id"], 30)
    assert cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": [nuevo.id],
        "cantidad": 3}).status_code == 422


def test_con_las_mismas_partidas_se_crea_otro(app):
    """Decisión del usuario: otro subconjunto, con su nombre."""
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 4)
    ids = [cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [0, 2], "nombre": nombre}).json()["id"]
        for nombre in ("Primero", "Segundo")]
    assert ids[0] != ids[1]
    nombres = {e["id"]: e["nombre"] for e in
               cliente.get("/api/biblioteca/demostraciones").json()}
    assert (nombres[ids[0]], nombres[ids[1]]) == ("Primero", "Segundo")


def test_un_subconjunto_de_un_combinado(app):
    cliente, _, raiz = app
    from src.data.seleccion import preparar_datos
    from src.utils.configuracion import resolver_configuracion

    conjunto = _conjunto(raiz, 6, splits=False)
    ruta = raiz.parent / "configs" / "default.yaml"
    combinado = preparar_datos(_indice(raiz), [conjunto],
                               resolver_configuracion(ruta, "cartpole"))
    respuesta = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": combinado, "partidas": [0, 1], "nombre": "Del combinado"})
    assert respuesta.status_code == 201, respuesta.json()
    assert respuesta.json()["fuente"] == "combinado"


def test_partidas_de_lo_que_no_existe_o_no_vale(app):
    cliente, _, raiz = app
    respuesta = cliente.get(f"/api/biblioteca/{'b' * 12}/partidas")
    assert respuesta.status_code == 404
    assert respuesta.json() == {"detail": f"No existe el elemento {'b' * 12}"}
    experto = elemento(raiz, "experto", "cartpole")
    respuesta = cliente.get(f"/api/biblioteca/{experto}/partidas")
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"] == f"{experto} no son demostraciones: es de tipo experto"
    rotas = elemento(raiz, "demostraciones", "cartpole", valido=False)
    respuesta = cliente.get(f"/api/biblioteca/{rotas}/partidas")
    assert respuesta.status_code == 422 and "no son válidas" in respuesta.json()["detail"]
    _sin_ruta(respuesta, raiz)


def test_un_subconjunto_cuyo_conjunto_ya_no_esta(app):
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 4)
    sub = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [0], "nombre": "Huérfano"}).json()["id"]
    shutil.rmtree(_indice(raiz).ruta(conjunto))
    respuesta = cliente.get(f"/api/biblioteca/{sub}/partidas")
    assert respuesta.status_code == 422 and "no son válidas" in respuesta.json()["detail"]
    _sin_ruta(respuesta, raiz)


def test_los_errores_no_llevan_la_ruta_de_la_biblioteca(app):
    """Con un splits.json dañado, el motivo del índice lleva la ruta del archivo: las dos
    rutas lo dan sin ella (con <biblioteca>)."""
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 6)
    (_indice(raiz).ruta(conjunto) / "splits.json").write_text("{", encoding="utf-8")
    assert str(raiz) in _indice(raiz).obtener(conjunto)["motivo"]  # el caso existe
    for respuesta in (cliente.get(f"/api/biblioteca/{conjunto}/partidas"),
                      cliente.post("/api/biblioteca/subconjuntos", json={
                          "conjunto": conjunto, "partidas": [0], "nombre": "X"})):
        assert respuesta.status_code == 422
        _sin_ruta(respuesta, raiz)
        assert "<biblioteca>/cartpole/demostraciones/" in respuesta.json()["detail"]


def test_los_listados_no_llevan_la_ruta_en_el_motivo(app):
    """Regresión: el motivo de un elemento no válido llevaba la ruta del servidor en los
    listados y en el detalle (rutas de antes de esta rama)."""
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 6)
    (_indice(raiz).ruta(conjunto) / "splits.json").write_text("{", encoding="utf-8")
    respuestas = [cliente.get("/api/biblioteca/demostraciones"),
                  cliente.get("/api/biblioteca/demostraciones", params={"entorno": "cartpole"}),
                  cliente.get(f"/api/biblioteca/{conjunto}")]
    for respuesta in respuestas:
        assert respuesta.status_code == 200
        _sin_ruta(respuesta, raiz)
    [listado] = respuestas[0].json()
    assert listado["valido"] is False
    assert "<biblioteca>/cartpole/demostraciones/" in listado["motivo"]
    assert respuestas[2].json()["motivo"] == listado["motivo"]


def test_los_modelos_no_llevan_la_ruta_en_el_motivo(app, monkeypatch):
    """Lo mismo en GET /modelos, con un motivo que lleve la ruta (el índice lo da tal cual)."""
    cliente, _, raiz = app
    experto = elemento(raiz, "experto", "cartpole")
    original = Biblioteca.listar

    def con_ruta(self, *args, **kwargs):
        return [{**e, "valido": False, "motivo": f"no se pudo leer {self.raiz.resolve()}/x"}
                for e in original(self, *args, **kwargs)]

    monkeypatch.setattr(Biblioteca, "listar", con_ruta)
    respuesta = cliente.get("/api/biblioteca/modelos")
    _sin_ruta(respuesta, raiz)
    assert respuesta.json()[0]["id"] == experto
    assert respuesta.json()[0]["motivo"] == "no se pudo leer <biblioteca>/x"


def test_entrenar_con_datos_no_validos_no_da_la_ruta(app):
    """Regresión: comprobar_referencia copiaba el motivo del índice, con la ruta."""
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 6)
    (_indice(raiz).ruta(conjunto) / "splits.json").write_text("{", encoding="utf-8")
    respuesta = cliente.post("/api/entrenamientos", json={
        "entorno": "cartpole", "metodo": "bc", "datos": [conjunto]})
    assert respuesta.status_code == 422 and "no es válido" in respuesta.json()["detail"]
    _sin_ruta(respuesta, raiz)


def test_partidas_de_un_subconjunto_cuyo_conjunto_se_borra_a_la_vez(app, monkeypatch):
    """Regresión (auditoría): daba 404 «No existe el elemento» del subconjunto."""
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 6)
    sub = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [0, 1], "nombre": "S"}).json()["id"]
    visto = _indice(raiz).obtener(sub)
    monkeypatch.setattr(Biblioteca, "obtener", lambda self, i: visto)
    shutil.rmtree(_indice(raiz).ruta(conjunto))
    respuesta = cliente.get(f"/api/biblioteca/{sub}/partidas")
    assert respuesta.status_code == 422
    assert respuesta.json()["detail"].startswith(f"Las demostraciones {sub} no se pudieron leer")
    _sin_ruta(respuesta, raiz)


def test_crear_subconjuntos_que_no_valen(app):
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 4)
    sub = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [0, 1], "nombre": "Sub"}).json()["id"]
    experto = elemento(raiz, "experto", "cartpole")
    rotas = elemento(raiz, "demostraciones", "cartpole", valido=False)
    casos = [({"conjunto": "b" * 12}, "No existe el conjunto"),
             ({"conjunto": sub}, "no es un conjunto de demostraciones"),
             ({"conjunto": experto}, "no es un conjunto de demostraciones"),
             ({"conjunto": rotas}, "no es válido"),
             ({"partidas": [0, 9]}, "[9] no están en el conjunto"),
             ({"partidas": [-1]}, "no están en el conjunto")]
    antes = len(cliente.get("/api/biblioteca/demostraciones").json())
    for cambio, mensaje in casos:
        respuesta = cliente.post("/api/biblioteca/subconjuntos", json={
            "conjunto": conjunto, "partidas": [0], "nombre": "X", **cambio})
        assert respuesta.status_code == 422, cambio
        assert mensaje in respuesta.json()["detail"], respuesta.json()
        _sin_ruta(respuesta, raiz)
    assert len(cliente.get("/api/biblioteca/demostraciones").json()) == antes  # nada nuevo


@pytest.mark.parametrize("cuerpo", [
    {"partidas": [0, 0]}, {"partidas": []}, {"nombre": " "}, {"nombre": "x" * 101},
    {"partidas": [0.0]}, {"otra": 1}, {"conjunto": ""}])
def test_crear_un_subconjunto_con_un_cuerpo_que_no_vale(app, cuerpo):
    cliente, _, raiz = app
    conjunto = _conjunto(raiz, 3)
    respuesta = cliente.post("/api/biblioteca/subconjuntos", json={
        "conjunto": conjunto, "partidas": [0], "nombre": "X", **cuerpo})
    assert respuesta.status_code == 422


def test_las_rutas_nuevas_estan_en_la_documentacion(app):
    cliente, _, _ = app
    esquema = cliente.get("/openapi.json").json()
    assert "post" in esquema["paths"]["/api/biblioteca/subconjuntos"]
    assert "get" in esquema["paths"]["/api/biblioteca/{id_elemento}/partidas"]
    for modelo in ("PartidaBibliotecaApi", "SubconjuntoCrear"):
        assert modelo in esquema["components"]["schemas"], modelo


def test_sin_ruta_biblioteca(tmp_path):
    from src.app.rutas_biblioteca import sin_ruta_biblioteca

    biblioteca = _indice(tmp_path / "b")
    assert sin_ruta_biblioteca(f"no se pudo leer {tmp_path / 'b'}/x/y.npz", biblioteca) == \
        "no se pudo leer <biblioteca>/x/y.npz"
    # Con la biblioteca relativa (la de por defecto): solo la ruta absoluta, no la palabra.
    relativa = Biblioteca(Path("biblioteca"), GYM)
    assert sin_ruta_biblioteca(f"en {Path('biblioteca').resolve()}/a de la biblioteca",
                               relativa) == "en <biblioteca>/a de la biblioteca"
    assert sin_ruta_biblioteca("sin rutas", biblioteca) == "sin rutas"
    # Un enlace bib → bib2: las dos rutas se solapan y va primero la más larga (si no,
    # quedaría «<biblioteca>2/…»).
    (tmp_path / "bib2").mkdir()
    (tmp_path / "bib").symlink_to(tmp_path / "bib2")
    enlazada = _indice(tmp_path / "bib")
    assert sin_ruta_biblioteca(f"{tmp_path / 'bib2'}/a y {tmp_path / 'bib'}/b", enlazada) == \
        "<biblioteca>/a y <biblioteca>/b"
