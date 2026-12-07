"""Tests del trabajador de las sesiones de jugar y de ver al experto (tarea_jugar en
src/training/trabajadores.py).

Primero los argumentos; después la tarea en este proceso con un canal falso que guarda
en orden imágenes, progresos y eventos (a mano, con órdenes de teclado que llegan en
cada lectura, y con el experto, comparado con la grabación de la E1), y por último con
el gestor de trabajos de verdad, como la lanzará la API.
"""

from __future__ import annotations

import functools
import time
import uuid
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from test_trabajadores import (CONFIG, LIMITE, CanalFalso, _argumentos, _conjunto, _escribir,
                               _esperar_hasta, gestor)  # noqa: F401 (gestor es un fixture)

from src.app.contrato import EventoPartidaTerminada, ProgresoSesionApi, ResultadoSesion
from src.data.biblioteca import ARCHIVOS, Biblioteca, agregar_nuevo
from src.data.demostraciones import (cargar_demostraciones, grabar_demostraciones,
                                     jugar_partida, semillas_grabacion)
from src.data.entornos import crear_entorno
from src.data.sesiones import ARCHIVO_PARTIDAS, carpeta_sesion, guardar_sesion
from src.training import trabajadores
from src.training.trabajadores import (comprobar_argumentos_sesion, tarea_entrenar_experto,
                                       tarea_jugar)
from src.training.trpo import cargar_politica_experto
from src.training.vista import EntornoVista
from src.utils.configuracion import resolver_configuracion
from src.utils.seed import semilla_partida

TAREA_JUGAR = "src.training.trabajadores:tarea_jugar"
ENTORNOS = {"cartpole": "CartPole-v1", "mountaincar": "MountainCar-v0"}
SEMILLA = 2024
LECTURAS_MAXIMAS = 50_000


class Canal(CanalFalso):
    """CanalFalso que también recibe eventos y guarda todo en orden en ``registro``.

    ``dar_ordenes`` decide las órdenes de cada lectura a partir de lo recibido hasta
    entonces (así se puede pulsar una tecla tras el aviso de espera o finalizar tras
    unas partidas).
    """

    def __init__(self, dar_ordenes: Callable[[Canal], list[dict]] | None = None) -> None:
        super().__init__()
        self.eventos: list[dict] = []
        self.registro: list[tuple[str, object]] = []
        self.dar_ordenes = dar_ordenes
        self.lecturas = 0

    def progreso(self, medidas: dict) -> None:
        super().progreso(medidas)
        self.registro.append(("progreso", dict(medidas)))

    def imagen(self, datos: bytes) -> None:
        super().imagen(datos)
        self.registro.append(("imagen", datos))

    def evento(self, tipo: str, datos: dict | None = None) -> None:
        self.eventos.append({"tipo": tipo, **(datos or {})})
        self.registro.append(("evento", {"tipo": tipo, **(datos or {})}))

    def ordenes(self) -> list[dict]:
        self.lecturas += 1
        # Una partida que espera una tecla que nunca llega lee sin parar: así falla en
        # vez de colgarse.
        if self.lecturas > LECTURAS_MAXIMAS:
            raise RuntimeError("Demasiadas lecturas de órdenes: ¿espera una tecla?")
        return self.dar_ordenes(self) if self.dar_ordenes else []


def _sin_esperas(monkeypatch) -> None:
    """La vista dibuja igual pero sin dormir: los tests no van a velocidad real."""
    monkeypatch.setattr(trabajadores, "EntornoVista",
                        functools.partial(EntornoVista, dormir=lambda segundos: None))
    monkeypatch.setattr(trabajadores, "ESPERA_TECLA", 0.0)


def _sesion(raiz: Path, **cambios) -> dict:
    """Argumentos de una sesión a mano de CartPole."""
    argumentos = {"ruta_config": str(CONFIG), "biblioteca": str(raiz), "calidad_jpeg": 80,
                  "imagen": None, "entorno": "cartpole", "modo": "manual", "partidas": None,
                  "experto": None, "semilla": SEMILLA, "vista": True,
                  "sesion": uuid.uuid4().hex, "accion_sin_tecla": None}
    argumentos.update(cambios)
    return argumentos


def _experto(raiz: Path, id_experto: str, **cambios) -> dict:
    return _sesion(raiz, **{"modo": "experto", "partidas": 3, "experto": id_experto,
                            **cambios})


def _escritas(argumentos: dict) -> tuple[list, dict]:
    """Partidas y metadatos que dejó la sesión esperando a guardarse."""
    cfg = resolver_configuracion(CONFIG, argumentos["entorno"])
    entorno = crear_entorno(cfg, None)
    try:
        return cargar_demostraciones(
            carpeta_sesion(Path(argumentos["biblioteca"]), argumentos["sesion"])
            / ARCHIVO_PARTIDAS, entorno.observation_space, entorno.action_space)
    finally:
        entorno.close()


def _esperando(canal: Canal) -> bool:
    return bool(canal.progresos) and canal.progresos[-1]["esperando"]


def _finalizar_tras(partidas: int, tecla: int | None = None) -> Callable[[Canal], list[dict]]:
    """Empieza cada partida en cuanto espera, pulsando ``tecla`` (o, sin ella, otra
    cualquiera: ``empezar``), y finaliza cuando han terminado ``partidas`` partidas."""
    def dar(canal: Canal) -> list[dict]:
        if len(canal.eventos) >= partidas:
            return [{"tipo": "finalizar"}]
        if _esperando(canal):
            return ([{"tipo": "empezar"}] if tecla is None
                    else [{"tipo": "accion", "accion": tecla}])
        return []
    return dar


@pytest.fixture(scope="module")
def experto(tmp_path_factory) -> tuple[Path, str]:
    """Biblioteca con un experto de CartPole pequeño (tamaños del smoke)."""
    base = tmp_path_factory.mktemp("jugar")
    resultado = tarea_entrenar_experto(_argumentos(base), CanalFalso())
    return base / "biblioteca", resultado["modelo"]["id"]


# --- argumentos ------------------------------------------------------------------------

def test_argumentos_validos(tmp_path):
    for argumentos in (_sesion(tmp_path), _sesion(tmp_path, accion_sin_tecla=1),
                       _experto(tmp_path, "a" * 12), _experto(tmp_path, "a" * 12, vista=False)):
        assert comprobar_argumentos_sesion(argumentos) == argumentos
        assert comprobar_argumentos_sesion(argumentos) is not argumentos


@pytest.mark.parametrize("cambio, mensaje", [
    ({"modo": "otro"}, "modo debe ser manual o experto"),
    ({"partidas": 3}, "A mano no hay partidas ni experto"),
    ({"experto": "a" * 12}, "A mano no hay partidas ni experto"),
    ({"vista": False}, "Para jugar a mano hay que ver el entorno"),
    ({"accion_sin_tecla": -1}, "accion_sin_tecla debe ser una acción"),
    ({"accion_sin_tecla": True}, "accion_sin_tecla debe ser una acción"),
    ({"accion_sin_tecla": "1"}, "accion_sin_tecla debe ser una acción"),
    ({"semilla": -1}, "semilla"), ({"semilla": None}, "semilla"),
    ({"vista": "true"}, "vista debe ser true o false"),
    ({"sesion": "../fuera"}, "No es el id de una sesión"),
    ({"sesion": None}, "No es el id de una sesión"),
    ({"calidad_jpeg": 0}, "calidad"),
    ({"imagen": {"ancho": 720, "alto": 480, "camara": {"fovy": 45}}}, "imagen: camara"),
    ({"ruta_config": ""}, "ruta_config"), ({"biblioteca": 3}, "biblioteca"),
    ({"entorno": " "}, "entorno"),
])
def test_argumentos_a_mano_que_no_valen(tmp_path, cambio, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        comprobar_argumentos_sesion({**_sesion(tmp_path), **cambio})


@pytest.mark.parametrize("cambio, mensaje", [
    ({"partidas": None}, "partidas debe ser un entero positivo"),
    ({"partidas": 0}, "partidas debe ser un entero positivo"),
    ({"partidas": True}, "partidas debe ser un entero positivo"),
    ({"experto": None}, "experto debe ser el id"),
    ({"experto": ""}, "experto debe ser el id"),
    ({"accion_sin_tecla": 1}, "accion_sin_tecla solo vale para jugar a mano"),
])
def test_argumentos_con_el_experto_que_no_valen(tmp_path, cambio, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        comprobar_argumentos_sesion({**_experto(tmp_path, "a" * 12), **cambio})


@pytest.mark.parametrize("argumentos", [None, [], "x"])
def test_argumentos_que_no_son_un_diccionario(argumentos):
    with pytest.raises(ValueError, match="exactamente"):
        comprobar_argumentos_sesion(argumentos)


@pytest.mark.parametrize("cambio", ["quitar", "añadir"])
def test_argumentos_con_claves_de_mas_o_de_menos(tmp_path, cambio):
    argumentos = _sesion(tmp_path)
    if cambio == "quitar":
        del argumentos["accion_sin_tecla"]
    else:
        argumentos["otra"] = 1
    with pytest.raises(ValueError, match="exactamente"):
        comprobar_argumentos_sesion(argumentos)


# --- con el experto ---------------------------------------------------------------------

def test_el_experto_juega_las_mismas_partidas_que_la_grabacion_de_la_e1(experto):
    raiz, id_experto = experto
    argumentos = _experto(raiz, id_experto, partidas=4, vista=False)
    canal = Canal()
    resultado = tarea_jugar(argumentos, canal)
    # Las de grabar_demostraciones con la serie de demostraciones.semilla (generar_dataset).
    cfg = resolver_configuracion(CONFIG, "cartpole")
    politica, metadatos = cargar_politica_experto(Biblioteca(raiz, ENTORNOS).ruta(id_experto),
                                                  cfg)
    entorno = crear_entorno(cfg, None)
    serie = semillas_grabacion(SEMILLA)[0]
    try:
        esperadas = grabar_demostraciones(entorno, politica, 4, serie)
    finally:
        entorno.close()
    partidas, guardados = _escritas(argumentos)
    assert len(partidas) == 4
    for partida, esperada in zip(partidas, esperadas):
        assert partida.id_episodio == esperada.id_episodio
        for campo in ("estados", "acciones", "siguientes_estados", "recompensas_originales",
                      "terminados", "truncados"):
            np.testing.assert_array_equal(getattr(partida, campo), getattr(esperada, campo))
    semillas = [semilla_partida(serie, i) for i in range(4)]
    assert ResultadoSesion.model_validate(resultado).model_dump() == resultado
    assert resultado == {"partidas": [
        {"indice": i, "pasos": p.numero_pasos,
         "retorno": float(np.sum(p.recompensas_originales)), "semilla": semillas[i]}
        for i, p in enumerate(esperadas)]}
    # Los metadatos del experto, como en la E1, y la sesión: fecha, experto y semillas.
    sesion = guardados.pop("sesion")
    assert guardados == metadatos
    assert sesion["experto"] == id_experto and sesion["fecha"].endswith("+00:00")
    assert sesion["partidas"] == [{"id_episodio": i, "semilla": s}
                                  for i, s in enumerate(semillas)]
    # Sin vista: sin imágenes, un progreso al acabar cada partida y su evento después.
    assert canal.imagenes == []
    assert [tipo for tipo, _ in canal.registro] == ["progreso", "evento"] * 4
    for i, (progreso, evento) in enumerate(zip(canal.progresos, canal.eventos)):
        partida = resultado["partidas"][i]
        assert progreso == {"partida": i + 1, "paso": partida["pasos"],
                            "retorno": partida["retorno"], "esperando": False}
        assert evento == {"tipo": "partida_terminada", "partida": partida}
        EventoPartidaTerminada.model_validate(evento)


def test_con_la_vista_una_imagen_y_un_progreso_por_paso_sin_cambiar_las_partidas(
        experto, monkeypatch):
    _sin_esperas(monkeypatch)
    raiz, id_experto = experto
    sin = tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    canal = Canal()
    con = tarea_jugar(_experto(raiz, id_experto, vista=True), canal)
    assert con == sin
    # Por partida: el estado inicial y cada paso, cada uno con su imagen y después su
    # progreso; al acabar, el evento.
    esperado = []
    for i, partida in enumerate(con["partidas"]):
        esperado += ["imagen", "progreso"] * (partida["pasos"] + 1) + ["evento"]
    assert [tipo for tipo, _ in canal.registro] == esperado
    assert canal.imagenes[0][:2] == b"\xff\xd8"
    primera = [p for p in canal.progresos if p["partida"] == 1]
    assert [p["paso"] for p in primera] == list(range(con["partidas"][0]["pasos"] + 1))
    assert primera[-1]["retorno"] == con["partidas"][0]["retorno"]
    assert all(ProgresoSesionApi.model_validate(p).model_dump() == p for p in canal.progresos)
    assert not any(p["esperando"] for p in canal.progresos)


def test_el_experto_ignora_las_teclas(experto):
    raiz, id_experto = experto
    sin = tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    canal = Canal(lambda c: [{"tipo": "accion", "accion": 1 - c.lecturas % 2},
                             {"tipo": "empezar"}])
    assert tarea_jugar(_experto(raiz, id_experto, vista=False), canal) == sin


@pytest.mark.parametrize("tras", [0, 1, 2])
def test_finalizar_con_el_experto_descarta_la_partida_en_curso(experto, tras):
    raiz, id_experto = experto
    completo = tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    argumentos = _experto(raiz, id_experto, vista=False)
    # Finaliza en la primera lectura tras ``tras`` partidas: a mitad de la siguiente.
    canal = Canal(lambda c: [{"tipo": "finalizar"}] if len(c.eventos) >= tras else [])
    resultado = tarea_jugar(argumentos, canal)
    assert resultado == {"partidas": completo["partidas"][:tras]}
    carpeta = carpeta_sesion(raiz, argumentos["sesion"])
    if tras == 0:
        assert not carpeta.exists()  # nada que guardar: no se escribe nada
    else:
        partidas, _ = _escritas(argumentos)
        assert [p.id_episodio for p in partidas] == list(range(tras))


def test_la_misma_semilla_da_las_mismas_partidas_y_otra_otras(experto):
    raiz, id_experto = experto
    a = tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    b = tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    c = tarea_jugar(_experto(raiz, id_experto, vista=False, semilla=SEMILLA + 1), Canal())
    assert a == b
    assert [p["semilla"] for p in a["partidas"]] != [p["semilla"] for p in c["partidas"]]


def test_las_primeras_partidas_no_dependen_de_cuantas_se_pidan(experto):
    raiz, id_experto = experto
    dos = tarea_jugar(_experto(raiz, id_experto, partidas=2, vista=False), Canal())
    cuatro = tarea_jugar(_experto(raiz, id_experto, partidas=4, vista=False), Canal())
    assert cuatro["partidas"][:2] == dos["partidas"]


@pytest.mark.parametrize("caso, mensaje", [
    ("no_existe", "no está en la biblioteca"), ("demostraciones", "no un experto"),
    ("bc", "no un experto"), ("otro_entorno", "es de mountaincar"), ("roto", "no es válido"),
])
def test_expertos_que_no_valen(experto, tmp_path, caso, mensaje):
    raiz, id_experto = experto
    if caso == "no_existe":
        id_experto = "0" * 12
    elif caso == "demostraciones":
        raiz = tmp_path / "biblioteca"
        id_experto = _conjunto(raiz)
    else:
        raiz = tmp_path / "biblioteca"
        entorno = "mountaincar" if caso == "otro_entorno" else "cartpole"
        tipo = "bc" if caso == "bc" else "experto"
        id_experto = agregar_nuevo(
            raiz, entorno, tipo, "Roto", "dashboard",
            lambda carpeta: [_escribir(carpeta / a) for a in ARCHIVOS[tipo]])["id"]
    canal = Canal()
    argumentos = _experto(raiz, id_experto)
    with pytest.raises(ValueError, match=mensaje):
        tarea_jugar(argumentos, canal)
    assert canal.registro == []
    assert not carpeta_sesion(raiz, argumentos["sesion"]).exists()


# --- a mano -----------------------------------------------------------------------------

def test_a_mano_juega_la_tecla_pulsada_y_finaliza(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)
    argumentos = _sesion(tmp_path)
    canal = Canal(_finalizar_tras(2, tecla=0))
    resultado = tarea_jugar(argumentos, canal)
    # Dos partidas empujando siempre a la izquierda; la tercera, en curso, se descarta.
    cfg = resolver_configuracion(CONFIG, "cartpole")
    entorno = crear_entorno(cfg, None)
    serie = semillas_grabacion(SEMILLA)[0]
    try:
        esperadas = [jugar_partida(entorno, lambda o: 0, semilla_partida(serie, i), i)
                     for i in range(2)]
    finally:
        entorno.close()
    partidas, metadatos = _escritas(argumentos)
    assert [p.numero_pasos for p in partidas] == [p.numero_pasos for p in esperadas]
    for partida, esperada in zip(partidas, esperadas):
        np.testing.assert_array_equal(partida.estados, esperada.estados)
        assert (partida.acciones == 0).all()
    assert resultado["partidas"] == [
        {"indice": i, "pasos": p.numero_pasos,
         "retorno": float(np.sum(p.recompensas_originales)),
         "semilla": semilla_partida(serie, i)} for i, p in enumerate(esperadas)]
    assert metadatos["fuente"] == "humano" and metadatos["entorno"] == "CartPole-v1"
    assert metadatos["partidas"] == [{"id_episodio": i, "semilla": semilla_partida(serie, i)}
                                     for i in range(2)]
    # Cada partida empieza esperando una tecla y lo avisa una vez, en su paso 0.
    assert canal.progresos[:2] == [
        {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": False},
        {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": True}]
    assert [(p["partida"], p["paso"]) for p in canal.progresos if p["esperando"]] == [
        (1, 0), (2, 0)]
    assert [e["partida"] for e in canal.eventos] == resultado["partidas"]


def test_soltar_la_tecla_para_la_partida_hasta_pulsar_otra(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)
    estado = {"esperas": 0, "atendido": None}

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        if _esperando(canal) and estado["atendido"] != len(canal.progresos):
            estado["atendido"] = len(canal.progresos)  # cada aviso, una sola vez
            estado["esperas"] += 1
            # Primera espera (al empezar): pulsa 0; segunda (al soltar): pulsa 1.
            return [{"tipo": "accion", "accion": estado["esperas"] - 1}]
        if canal.progresos and canal.progresos[-1]["paso"] == 3 and estado["esperas"] == 1:
            return [{"tipo": "accion", "accion": None}]
        return []

    canal = Canal(dar)
    argumentos = _sesion(tmp_path)
    tarea_jugar(argumentos, canal)
    (partida,), _ = _escritas(argumentos)
    assert partida.acciones[:3].tolist() == [0, 0, 0]
    assert (partida.acciones[3:] == 1).all()
    esperas = [p for p in canal.progresos if p["esperando"]]
    assert [(p["partida"], p["paso"]) for p in esperas] == [(1, 0), (1, 3)]


def test_el_aviso_de_espera_sale_una_vez_aunque_la_espera_dure(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        return [{"tipo": "accion", "accion": 0}] if canal.lecturas == 20 else []

    canal = Canal(dar)
    tarea_jugar(_sesion(tmp_path), canal)
    assert [p for p in canal.progresos if p["esperando"]] == [
        {"partida": 1, "paso": 0, "retorno": 0.0, "esperando": True}]


@pytest.mark.parametrize("entorno, sin_tecla", [("cartpole", None), ("mountaincar", 1)])
def test_cada_partida_espera_una_tecla_para_empezar(tmp_path, monkeypatch, entorno, sin_tecla):
    """Hasta ``empezar`` no se da ningún paso, también con una tecla pulsada desde la
    partida anterior; la que empieza con ``empezar`` juega la tecla que siga pulsada."""
    _sin_esperas(monkeypatch)
    tecla = 0

    def dar(canal: Canal) -> list[dict]:
        if len(canal.eventos) >= 2:
            return [{"tipo": "finalizar"}]
        if canal.lecturas == 1:  # pulsada antes de empezar: empieza con ella
            return [{"tipo": "accion", "accion": tecla}]
        if _esperando(canal) and canal.lecturas % 30 == 0:
            return [{"tipo": "empezar"}]
        return []

    canal = Canal(dar)
    argumentos = _sesion(tmp_path, entorno=entorno, accion_sin_tecla=sin_tecla)
    tarea_jugar(argumentos, canal)
    primera, segunda = _escritas(argumentos)[0]
    # La segunda espera aunque la tecla siga pulsada y, al empezar, juega con ella.
    assert (primera.acciones == tecla).all() and (segunda.acciones == tecla).all()
    esperas = [i for i, p in enumerate(canal.progresos) if p["esperando"]]
    assert [canal.progresos[i]["partida"] for i in esperas] == [2]
    # Mientras espera no avanza: el progreso siguiente es su paso 1.
    assert canal.progresos[esperas[0] + 1]["paso"] == 1


def test_una_tecla_de_control_empieza_y_es_la_primera_accion(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        if _esperando(canal):
            return [{"tipo": "accion", "accion": 2}]  # a la derecha
        if canal.progresos and canal.progresos[-1]["paso"] == 1:
            return [{"tipo": "accion", "accion": None}]  # suelta: no acelerar
        return []

    argumentos = _sesion(tmp_path, entorno="mountaincar", accion_sin_tecla=1)
    tarea_jugar(argumentos, Canal(dar))
    (partida,), _ = _escritas(argumentos)
    assert partida.acciones[0] == 2 and (partida.acciones[1:] == 1).all()


def test_ni_soltar_ni_una_accion_que_no_vale_ni_otra_orden_empiezan(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        if canal.lecturas < 10:
            return [{"tipo": "accion", "accion": None}, {"tipo": "accion", "accion": 3},
                    {"tipo": "vista", "activa": True}, {"tipo": "otra"}]
        if canal.lecturas == 10:
            return [{"tipo": "empezar"}]
        # Sin pasos antes de la lectura 10.
        assert canal.progresos[-1]["paso"] > 0 or canal.lecturas == 11
        return []

    argumentos = _sesion(tmp_path, entorno="mountaincar", accion_sin_tecla=1)
    canal = Canal(dar)
    tarea_jugar(argumentos, canal)
    pasos_0 = [p for p in canal.progresos if p["partida"] == 1 and p["paso"] == 0]
    assert len(pasos_0) == 2  # el estado inicial y el aviso de espera, una sola vez


def test_empezar_a_mitad_de_partida_no_hace_nada(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        if _esperando(canal):
            return [{"tipo": "accion", "accion": 0}]
        return [{"tipo": "empezar"}]

    argumentos = _sesion(tmp_path)
    con = Canal(dar)
    tarea_jugar(argumentos, con)
    (partida,), _ = _escritas(argumentos)
    sin_empezar = _sesion(tmp_path)
    tarea_jugar(sin_empezar, Canal(_finalizar_tras(1, tecla=0)))
    (otra,), _ = _escritas(sin_empezar)
    np.testing.assert_array_equal(partida.acciones, otra.acciones)
    assert sum(p["esperando"] for p in con.progresos) == 1


def test_las_acciones_que_no_son_del_entorno_se_ignoran(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)

    def dar(canal: Canal) -> list[dict]:
        if canal.eventos:
            return [{"tipo": "finalizar"}]
        if canal.lecturas == 1:
            return [{"tipo": "accion", "accion": 1}]
        if canal.lecturas == 3:  # ni 2 ni -1 son de CartPole: sigue pulsada la 1
            return [{"tipo": "accion", "accion": 2}, {"tipo": "accion", "accion": -1},
                    {"tipo": "accion", "accion": True}, {"tipo": "otra"}]
        return []

    argumentos = _sesion(tmp_path)
    tarea_jugar(argumentos, Canal(dar))
    (partida,), _ = _escritas(argumentos)
    assert (partida.acciones == 1).all()


def test_sin_tecla_mountaincar_sigue_sin_acelerar(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)
    argumentos = _sesion(tmp_path, entorno="mountaincar", accion_sin_tecla=1)
    canal = Canal(_finalizar_tras(1))
    tarea_jugar(argumentos, canal)
    (partida,), metadatos = _escritas(argumentos)
    assert (partida.acciones == 1).all() and partida.numero_pasos == 200
    # Solo espera para empezar; después, sin tecla, no se para.
    assert [(p["partida"], p["paso"]) for p in canal.progresos if p["esperando"]] == [(1, 0)]
    assert metadatos["entorno"] == "MountainCar-v0"


def test_una_accion_sin_tecla_que_no_es_del_entorno(tmp_path):
    canal = Canal()
    with pytest.raises(ValueError, match="accion_sin_tecla 3 no es una acción"):
        tarea_jugar(_sesion(tmp_path, entorno="mountaincar", accion_sin_tecla=3), canal)
    assert canal.registro == []


def test_finalizar_mientras_espera_una_tecla(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)
    argumentos = _sesion(tmp_path)
    canal = Canal(lambda c: [{"tipo": "finalizar"}] if c.lecturas > 3 else [])
    assert tarea_jugar(argumentos, canal) == {"partidas": []}
    assert not carpeta_sesion(tmp_path, argumentos["sesion"]).exists()


def test_a_mano_va_a_la_velocidad_del_entorno(tmp_path):
    canal = Canal(_finalizar_tras(1, tecla=0))
    inicio = time.monotonic()
    resultado = tarea_jugar(_sesion(tmp_path), canal)
    pasos = resultado["partidas"][0]["pasos"]
    # CartPole dibuja a 50 fps: la partida dura al menos pasos / 50 s.
    assert time.monotonic() - inicio >= pasos / 50


def test_lo_que_deja_la_sesion_se_puede_guardar(tmp_path, monkeypatch):
    _sin_esperas(monkeypatch)
    argumentos = _sesion(tmp_path)
    resultado = tarea_jugar(argumentos, Canal(_finalizar_tras(3, tecla=1)))
    cfg = resolver_configuracion(CONFIG, "cartpole")
    entorno = crear_entorno(cfg, None)
    try:
        guardado = guardar_sesion(tmp_path, argumentos["sesion"], "cartpole", [2, 0], "Mías",
                                  entorno.observation_space, entorno.action_space)
    finally:
        entorno.close()
    elemento = Biblioteca(tmp_path, ENTORNOS).obtener(guardado["id"])
    assert elemento["valido"], elemento["motivo"]
    assert guardado["pares"] == (resultado["partidas"][0]["pasos"]
                                 + resultado["partidas"][2]["pasos"])


# --- con el gestor ----------------------------------------------------------------------

def test_con_el_gestor_a_mano(gestor, tmp_path):
    argumentos = _sesion(tmp_path)
    trabajo = gestor.crear("sesion", TAREA_JUGAR, argumentos, interactivo=True)
    _esperar_hasta(lambda: gestor.ultima_imagen(trabajo["id"]) is not None)
    _esperar_hasta(lambda: any(p.get("esperando") for p in gestor.historial(trabajo["id"])))
    gestor.enviar_orden(trabajo["id"], {"tipo": "accion", "accion": 0})
    _esperar_hasta(lambda: len(gestor.eventos_propios(trabajo["id"])) >= 1)
    # La segunda partida espera, aunque la tecla siga pulsada, hasta otra tecla cualquiera.
    _esperar_hasta(lambda: gestor.historial(trabajo["id"])[-1] == {
        "partida": 2, "paso": 0, "retorno": 0.0, "esperando": True})
    gestor.enviar_orden(trabajo["id"], {"tipo": "empezar"})
    _esperar_hasta(lambda: len(gestor.eventos_propios(trabajo["id"])) >= 2)
    gestor.enviar_orden(trabajo["id"], {"tipo": "finalizar"})
    final = gestor.esperar(trabajo["id"], LIMITE)
    assert final["estado"] == "terminado", final["error"]
    resultado = ResultadoSesion.model_validate(final["resultado"]).model_dump()
    assert len(resultado["partidas"]) >= 1
    eventos = gestor.eventos_propios(trabajo["id"])
    assert [EventoPartidaTerminada.model_validate(e).partida.model_dump() for e in eventos] \
        == resultado["partidas"]
    partidas, _ = _escritas(argumentos)
    assert len(partidas) == len(resultado["partidas"])


def test_con_el_gestor_el_experto_sin_vista(gestor, experto):
    raiz, id_experto = experto
    argumentos = _experto(raiz, id_experto, vista=False)
    trabajo = gestor.crear("sesion", TAREA_JUGAR, argumentos, interactivo=True)
    final = gestor.esperar(trabajo["id"], LIMITE)
    assert final["estado"] == "terminado", final["error"]
    assert final["resultado"] == tarea_jugar(_experto(raiz, id_experto, vista=False), Canal())
    assert gestor.ultima_imagen(trabajo["id"]) is None
    assert len(gestor.historial(trabajo["id"])) == 3


def test_con_el_gestor_un_experto_que_no_existe_deja_la_sesion_fallida(gestor, tmp_path):
    trabajo = gestor.crear("sesion", TAREA_JUGAR, _experto(tmp_path, "0" * 12),
                           interactivo=True)
    final = gestor.esperar(trabajo["id"], LIMITE)
    assert final["estado"] == "fallido" and "no está en la biblioteca" in final["error"]


def test_la_sesion_crea_el_entorno_con_la_imagen(tmp_path, monkeypatch):
    """La imagen de los argumentos llega al entorno que dibuja la sesión."""
    recibidas = []

    def espia(cfg, semilla, render_mode=None, imagen=None):
        recibidas.append((render_mode, imagen))
        raise RuntimeError("parado")

    monkeypatch.setattr(trabajadores, "crear_entorno", espia)
    imagen = {"ancho": 96, "alto": 64, "camara": {}}
    with pytest.raises(RuntimeError, match="parado"):
        tarea_jugar(_sesion(tmp_path, imagen=imagen), CanalFalso())
    assert recibidas == [("rgb_array", imagen)]
