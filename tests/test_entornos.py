"""Pruebas de creación, siembra y monitorización de entornos."""

import sys
from pathlib import Path

import gymnasium as gym
import numpy as np
import pytest
from gymnasium import spaces

from src.data.entornos import crear_entorno, crear_entorno_vectorizado
from src.utils.seed import (crear_generador, generador_torch_aislado, reiniciar_con_semilla,
                            sembrar_entorno,
                            sembrar_entorno_vectorizado, semilla_partida,
                            semillas_independientes, validar_semilla)


CFG = {"entorno": {"id": "CartPole-v1"}}


def test_entorno_repite_observacion_trayectoria_y_muestra_de_accion():
    entornos = [crear_entorno(CFG, 27), crear_entorno(CFG, 27)]
    try:
        iniciales = [env.reset()[0] for env in entornos]
        assert np.array_equal(iniciales[0], iniciales[1])
        for accion in (0, 1, 1, 0, 0):
            salidas = [env.step(accion) for env in entornos]
            assert np.array_equal(salidas[0][0], salidas[1][0])
            assert salidas[0][1:] == salidas[1][1:]
        assert entornos[0].action_space.sample() == entornos[1].action_space.sample()
    finally:
        for env in entornos:
            env.close()


def test_semillas_distintas_cambian_observacion_inicial():
    env_a, env_b = crear_entorno(CFG, 27), crear_entorno(CFG, 28)
    try:
        assert not np.array_equal(env_a.reset()[0], env_b.reset()[0])
    finally:
        env_a.close()
        env_b.close()


@pytest.mark.parametrize("semilla", [-1, 1.5, True])
def test_sembrar_entorno_rechaza_semilla_invalida(semilla):
    env = crear_entorno(CFG, None)
    try:
        with pytest.raises(ValueError, match="entero no negativo"):
            sembrar_entorno(env, semilla)
    finally:
        env.close()


@pytest.mark.parametrize("cfg", [{}, {"entorno": {}}, {"entorno": {"id": "NoExiste-v0"}}])
def test_crear_entorno_rechaza_configuracion_o_id_desconocidos(cfg):
    with pytest.raises(ValueError, match="entorno.id|No se pudo crear"):
        crear_entorno(cfg, None)


@pytest.mark.parametrize("cantidad", [0, -1, True, 1.5])
def test_vectorizado_rechaza_numero_de_entornos_invalido(cantidad):
    with pytest.raises(ValueError, match="n_entornos"):
        crear_entorno_vectorizado(CFG, cantidad, 5)


@pytest.mark.parametrize("semilla", [-1, 2.5, True])
def test_vectorizado_rechaza_semilla_invalida(semilla):
    with pytest.raises(ValueError, match="semilla"):
        crear_entorno_vectorizado(CFG, 1, semilla)


def test_vectorizado_tiene_forma_semillas_distintas_y_monitor_por_entorno():
    venv = crear_entorno_vectorizado(CFG, 2, 31)
    try:
        observaciones = venv.reset()
        assert observaciones.shape == (2, 4)
        assert not np.array_equal(observaciones[0], observaciones[1])
        for _ in range(600):
            _, _, dones, infos = venv.step(np.zeros(2, dtype=np.int64))
            if dones.all():
                break
        assert dones.all()
        assert all("episode" in info for info in infos)
        assert all(type(env).__name__ == "Monitor" for env in venv.envs)
    finally:
        venv.close()


def _recorrido(semilla: int, pasos: int = 300) -> tuple[np.ndarray, list]:
    """Observaciones de un vectorizado de 2 instancias con acciones fijas."""
    venv = crear_entorno_vectorizado(CFG, 2, semilla)
    try:
        observaciones = [venv.reset()]
        muestras = [int(venv.action_space.sample()) for _ in range(5)]
        acciones = crear_generador(0).integers(0, 2, size=(pasos, 2))
        for accion in acciones:
            observaciones.append(venv.step(accion)[0])
        return np.array(observaciones), muestras
    finally:
        venv.close()


def test_dos_vectorizados_con_la_misma_semilla_son_identicos():
    # 300 pasos con acciones al azar incluyen varios reinicios automáticos.
    (a, muestras_a), (b, muestras_b) = _recorrido(5), _recorrido(5)
    assert np.array_equal(a, b)
    assert muestras_a == muestras_b
    c, _ = _recorrido(6)
    assert not np.array_equal(a, c)


@pytest.mark.parametrize("n_entornos", [2, 3])
def test_bases_cercanas_no_comparten_instancias(n_entornos):
    # Regresión: con semilla + i, la base 5 y la 6 compartían una instancia.
    iniciales = []
    for base in range(5, 9):
        venv = crear_entorno_vectorizado(CFG, n_entornos, base)
        try:
            iniciales += [tuple(fila) for fila in venv.reset()]
        finally:
            venv.close()
    assert len(set(iniciales)) == len(iniciales)


def test_semillas_independientes_son_deterministas_y_no_se_solapan():
    assert semillas_independientes(5, 3) == semillas_independientes(np.int64(5), 3)
    todas = [s for base in range(50) for s in semillas_independientes(base, 4)]
    assert len(set(todas)) == len(todas)
    assert all(isinstance(s, int) and s >= 0 for s in todas)
    assert semillas_independientes(5, 1) == semillas_independientes(5, 3)[:1]


@pytest.mark.parametrize("semilla,cantidad,mensaje", [
    (-1, 2, "entero no negativo"), (True, 2, "entero no negativo"), (1.0, 2, "entero no negativo"),
    (1, 0, "cantidad"), (1, -1, "cantidad"), (1, True, "cantidad"), (1, 2.0, "cantidad"),
])
def test_semillas_independientes_rechaza_argumentos_no_validos(semilla, cantidad, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        semillas_independientes(semilla, cantidad)


@pytest.mark.parametrize("semilla", [0, 7, 3000, 2**32 - 1, np.int64(11)])
def test_semilla_partida_es_la_de_la_serie_sin_saber_cuantas_hay(semilla):
    """Para jugar a mano: la partida i tiene la semilla i de la serie, haya las que haya."""
    for cantidad in (1, 5, 40):
        assert [semilla_partida(semilla, i) for i in range(cantidad)] == \
            semillas_independientes(semilla, cantidad)
    assert semilla_partida(semilla, np.int64(3)) == semillas_independientes(semilla, 4)[3]


@pytest.mark.parametrize("semilla, indice, mensaje", [
    (-1, 0, "entero no negativo"), (True, 0, "entero no negativo"), (1.0, 0, "entero no negativo"),
    (1, -1, "indice"), (1, True, "indice"), (1, 2.0, "indice"), (1, "2", "indice"),
])
def test_semilla_partida_rechaza_argumentos_no_validos(semilla, indice, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        semilla_partida(semilla, indice)


def test_la_validacion_de_semillas_es_la_misma_en_todas_las_funciones():
    # Antes el vectorizado rechazaba np.int64 y el resto lo aceptaba.
    assert validar_semilla(np.int64(3)) == 3 and type(validar_semilla(np.int64(3))) is int
    crear_entorno(CFG, np.int64(3)).close()
    crear_entorno_vectorizado(CFG, np.int64(1), np.int64(3)).close()
    crear_generador(np.int64(3))
    for funcion in (validar_semilla, crear_generador, lambda s: crear_entorno(CFG, s),
                    lambda s: crear_entorno_vectorizado(CFG, 1, s)):
        with pytest.raises(ValueError, match="La semilla debe ser un entero no negativo"):
            funcion(-1)


class _EntornoQueMuestreaEnReset(gym.Env):
    """Entorno cuyo reset devuelve observation_space.sample() y lo apunta."""

    def __init__(self) -> None:
        self.observation_space = spaces.Box(-1, 1, (3,), np.float32)
        self.action_space = spaces.Discrete(2)
        self.observaciones_reset = []

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        observacion = self.observation_space.sample()
        self.observaciones_reset.append(observacion)
        return observacion, {}

    def step(self, accion):
        return self.observation_space.sample(), 0.0, False, False, {}


def test_los_espacios_se_siembran_antes_del_reset():
    # Regresión: el reset de siembra muestreaba el espacio antes de sembrarlo.
    a, b = _EntornoQueMuestreaEnReset(), _EntornoQueMuestreaEnReset()
    sembrar_entorno(a, 9)
    sembrar_entorno(b, 9)
    assert np.array_equal(a.observaciones_reset[0], b.observaciones_reset[0])


def test_crear_entorno_admite_render_mode():
    env = crear_entorno(CFG, 0, render_mode="rgb_array")
    try:
        assert env.render_mode == "rgb_array"
        env.reset()
        assert env.render().ndim == 3
    finally:
        env.close()


def test_sembrar_rechaza_objetos_que_no_son_entornos():
    with pytest.raises(TypeError, match="entorno Gymnasium"):
        sembrar_entorno(object(), 1)
    with pytest.raises(TypeError, match="VecEnv"):
        sembrar_entorno_vectorizado(object(), 1)


def test_reiniciar_con_semilla_da_la_primera_partida_de_esa_semilla():
    env, otro = crear_entorno(CFG, None), crear_entorno(CFG, None)
    try:
        # Sin gastar ningún reset: coincide con reset(seed=...) directo.
        observacion, _ = reiniciar_con_semilla(env, 12)
        assert np.array_equal(observacion, otro.reset(seed=12)[0])
        # Tras otras partidas, la misma semilla vuelve a dar la misma partida.
        env.reset()
        assert np.array_equal(reiniciar_con_semilla(env, 12)[0], observacion)
        assert not np.array_equal(reiniciar_con_semilla(env, 13)[0], observacion)
        # Siembra también los espacios.
        reiniciar_con_semilla(env, 12)
        reiniciar_con_semilla(otro, 12)
        assert env.action_space.sample() == otro.action_space.sample()
        with pytest.raises(ValueError, match="entero no negativo"):
            reiniciar_con_semilla(env, -1)
        with pytest.raises(TypeError, match="entorno Gymnasium"):
            reiniciar_con_semilla(object(), 1)
    finally:
        env.close()
        otro.close()


def test_generador_torch_aislado_depende_de_su_semilla_y_restaura_el_global():
    import torch
    estado = torch.get_rng_state()
    with generador_torch_aislado(4):
        a = torch.rand(3)
    assert torch.equal(torch.get_rng_state(), estado)
    torch.rand(5)
    with generador_torch_aislado(4):
        b = torch.rand(3)
    with generador_torch_aislado(5):
        c = torch.rand(3)
    assert torch.equal(a, b) and not torch.equal(a, c)
    with pytest.raises(ValueError, match="entero no negativo"):
        with generador_torch_aislado(-1):
            pass


def test_semillas_repeticion_dan_una_semilla_por_uso_y_repeticion():
    from src.utils.seed import USOS_REPETICION, semillas_repeticion
    # Más repeticiones que las 7 de la config, por si un perfil usa más.
    semillas = [semillas_repeticion(3000, r) for r in range(20)]
    assert all(set(s) == set(USOS_REPETICION) for s in semillas)
    todas = [valor for s in semillas for valor in s.values()]
    # Ninguna se repite entre repeticiones ni entre usos.
    assert len(set(todas)) == len(todas)
    # Ni entre bases cercanas: con base + repetición, (3000, 1) sería (3001, 0).
    vecinas = [v for base in range(3000, 3006) for r in range(6)
               for v in semillas_repeticion(base, r).values()]
    assert len(set(vecinas)) == len(vecinas)
    assert all(isinstance(v, int) and v >= 0 for v in todas)
    # Cada repetición depende solo de su número y de la base, no de cuántas haya.
    assert semillas_repeticion(3000, 3) == semillas[3]
    assert semillas_repeticion(np.int64(3000), np.int64(3)) == semillas[3]
    assert semillas_repeticion(3001, 3) != semillas[3]


def test_semillas_repeticion_no_toca_los_generadores_globales():
    import random

    import torch

    from src.utils.seed import semillas_repeticion
    estados = random.getstate(), np.random.get_state()[1].copy(), torch.get_rng_state()
    semillas_repeticion(3000, 2)
    assert random.getstate() == estados[0]
    assert np.array_equal(np.random.get_state()[1], estados[1])
    assert torch.equal(torch.get_rng_state(), estados[2])


@pytest.mark.parametrize("semilla,repeticion,mensaje", [
    (-1, 0, "entero no negativo"), (True, 0, "entero no negativo"),
    (3000, -1, "repeticion"), (3000, True, "repeticion"), (3000, 1.0, "repeticion"),
])
def test_semillas_repeticion_rechaza_argumentos_no_validos(semilla, repeticion, mensaje):
    from src.utils.seed import semillas_repeticion
    with pytest.raises(ValueError, match=mensaje):
        semillas_repeticion(semilla, repeticion)


def test_semilla_reanudacion_no_coincide_con_otras_semillas():
    from src.utils.seed import semilla_reanudacion, semillas_repeticion
    por_iteracion = [semilla_reanudacion(77, i) for i in range(1, 50)]
    assert len(set(por_iteracion)) == len(por_iteracion)
    assert all(isinstance(v, int) and v >= 0 for v in por_iteracion)
    # Ni con las instancias de los entornos originales ni con las de una repetición.
    instancias = semillas_independientes(77, 50)
    repeticiones = [v for r in range(5) for v in semillas_repeticion(77, r).values()]
    assert not set(por_iteracion) & (set(instancias) | set(repeticiones))
    # Depende de la base y de la iteración, también con enteros de NumPy.
    assert semilla_reanudacion(np.int64(77), np.int64(3)) == por_iteracion[2]
    assert semilla_reanudacion(78, 3) != por_iteracion[2]


@pytest.mark.parametrize("semilla, iteracion, mensaje", [
    (-1, 1, "entero no negativo"), (True, 1, "entero no negativo"),
    (5, 0, "iteracion"), (5, -1, "iteracion"), (5, True, "iteracion"), (5, 1.0, "iteracion"),
])
def test_semilla_reanudacion_rechaza_argumentos_no_validos(semilla, iteracion, mensaje):
    from src.utils.seed import semilla_reanudacion
    with pytest.raises(ValueError, match=mensaje):
        semilla_reanudacion(semilla, iteracion)


# --- Filtro del aviso settotalmass de MuJoCo ---------------------------------------------

AVISO_SETTOTALMASS = ("compiler attribute 'settotalmass' is deprecated and will be removed in a "
                      "future release: scale the masses and densities in the model, or call "
                      "mj_setTotalmass and mj_setConst on the compiled model")


@pytest.fixture
def mujoco_sin_gestor():
    """Deja MuJoCo sin gestor de avisos, como un proceso nuevo, y restaura el anterior."""
    mujoco = pytest.importorskip("mujoco")
    anterior = mujoco.get_mju_user_warning()
    mujoco.set_mju_user_warning(None)
    yield mujoco
    mujoco.set_mju_user_warning(anterior)


def test_filtrar_aviso_mujoco_calla_settotalmass_y_reenvia_los_demas(capsys):
    from src.data.entornos import filtrar_aviso_mujoco
    filtrar_aviso_mujoco(AVISO_SETTOTALMASS)
    assert capsys.readouterr() == ("", "")
    filtrar_aviso_mujoco("Nan, Inf or huge value in QACC at DOF 0")
    salida = capsys.readouterr()
    assert salida.out == ""
    assert salida.err == "WARNING: Nan, Inf or huge value in QACC at DOF 0\n"


def test_sin_filtro_mujoco_avisa_de_settotalmass(mujoco_sin_gestor, capfd, tmp_path,
                                                 monkeypatch):
    """Control del test siguiente: el modelo de HalfCheetah sí da el aviso sin el filtro."""
    monkeypatch.chdir(tmp_path)
    env = gym.make("HalfCheetah-v5")
    env.close()
    salida = capfd.readouterr()
    assert "settotalmass" in salida.out + salida.err


@pytest.mark.parametrize("entorno_id", ["HalfCheetah-v5", "Reacher-v5"])
def test_crear_entorno_mujoco_no_avisa_de_settotalmass_ni_deja_registro(
    entorno_id, mujoco_sin_gestor, capfd, tmp_path, monkeypatch
):
    from src.data.entornos import filtrar_aviso_mujoco
    monkeypatch.chdir(tmp_path)
    env = crear_entorno({"entorno": {"id": entorno_id}}, 3)
    env.close()
    salida = capfd.readouterr()
    assert "settotalmass" not in salida.out + salida.err
    assert not (tmp_path / "MUJOCO_LOG.TXT").exists()
    assert mujoco_sin_gestor.get_mju_user_warning() is filtrar_aviso_mujoco


def test_crear_entorno_respeta_un_gestor_de_avisos_ya_puesto(mujoco_sin_gestor):
    avisos = []
    gestor = avisos.append
    mujoco_sin_gestor.set_mju_user_warning(gestor)
    crear_entorno({"entorno": {"id": "HalfCheetah-v5"}}, None).close()
    assert mujoco_sin_gestor.get_mju_user_warning() is gestor
    assert any("settotalmass" in aviso for aviso in avisos)


def test_crear_entorno_funciona_sin_mujoco_instalado(monkeypatch):
    """Sin MuJoCo, los entornos clásicos se crean igual."""
    monkeypatch.setitem(sys.modules, "mujoco", None)
    env = crear_entorno(CFG, 5)
    try:
        assert env.observation_space.shape == (4,)
    finally:
        env.close()


# --- entorno dibujable (vista del dashboard) -------------------------------------------

def test_vectorizado_dibujable_crea_instancias_que_se_pueden_dibujar():
    venv = crear_entorno_vectorizado(CFG, 3, 4, dibujable=True)
    try:
        assert venv.get_attr("render_mode") == ["rgb_array"] * 3
        venv.reset()
        imagen = venv.env_method("render", indices=0)[0]
        assert imagen.dtype == np.uint8 and imagen.ndim == 3 and imagen.shape[2] == 3
    finally:
        venv.close()
    normal = crear_entorno_vectorizado(CFG, 2, 4)
    try:
        assert normal.get_attr("render_mode") == [None, None]
    finally:
        normal.close()


@pytest.mark.parametrize("entorno_id", ["CartPole-v1", "MountainCar-v0", "Acrobot-v1",
                                        "Reacher-v5", "HalfCheetah-v5"])
def test_dibujar_no_cambia_las_partidas(entorno_id):
    """Con la primera instancia dibujable y dibujando en cada paso, las partidas son las
    mismas que sin dibujar: la vista no altera el entrenamiento."""
    cfg = {"entorno": {"id": entorno_id}}

    def recorrido(dibujable: bool) -> list:
        venv = crear_entorno_vectorizado(cfg, 2, 7, dibujable=dibujable)
        try:
            espacio = venv.action_space
            generador = crear_generador(1)
            pasos = [venv.reset()]
            for _ in range(40):
                if isinstance(espacio, spaces.Discrete):
                    acciones = generador.integers(0, espacio.n, size=2)
                else:
                    acciones = generador.uniform(espacio.low, espacio.high,
                                                 size=(2, *espacio.shape)).astype(np.float32)
                obs, recompensas, terminadas, _ = venv.step(acciones)
                if dibujable:
                    assert venv.env_method("render", indices=0)[0] is not None
                pasos.append((obs, recompensas, terminadas))
            return pasos
        finally:
            venv.close()

    np.testing.assert_equal(recorrido(False), recorrido(True))



# --- Tamaño y cámara de la vista (vista.imagen de configs/dashboard.yaml) ----------------

IMAGEN_PEQUENA = {"ancho": 96, "alto": 64, "camara": {"trackbodyid": 1, "distance": 5.0,
                                                      "elevation": -10.0}}


@pytest.mark.parametrize("entorno_id", ["Reacher-v5", "HalfCheetah-v5"])
def test_la_imagen_da_su_tamano_en_mujoco(entorno_id):
    entorno = crear_entorno({"entorno": {"id": entorno_id}}, 3, "rgb_array", IMAGEN_PEQUENA)
    try:
        assert entorno.render().shape == (64, 96, 3)
    finally:
        entorno.close()


def test_las_imagenes_del_dashboard_dan_su_tamano():
    """Cada entorno de vista.imagen se crea con su tamaño y su cámara."""
    import yaml

    from src.utils.configuracion import resolver_configuracion

    raiz = Path(__file__).resolve().parents[1]
    datos = yaml.safe_load((raiz / "configs" / "dashboard.yaml").read_text(encoding="utf-8"))
    for clave, imagen in datos["vista"]["imagen"].items():
        cfg = resolver_configuracion(raiz / "configs" / "default.yaml", clave)
        entorno = crear_entorno(cfg, 0, "rgb_array", imagen)
        try:
            assert entorno.render().shape == (imagen["alto"], imagen["ancho"], 3)
            camara = entorno.unwrapped.mujoco_renderer.default_cam_config
            assert set(camara) == set(imagen["camara"])
        finally:
            entorno.close()


@pytest.mark.parametrize("entorno_id", ["Reacher-v5", "HalfCheetah-v5"])
def test_la_imagen_no_cambia_las_partidas(entorno_id):
    """Otro tamaño y otra cámara solo cambian lo que se ve."""
    cfg = {"entorno": {"id": entorno_id}}

    def recorrido(imagen) -> list:
        entorno = crear_entorno(cfg, 11, "rgb_array", imagen)
        try:
            generador = crear_generador(2)
            espacio = entorno.action_space
            pasos = [entorno.reset(seed=5)[0]]
            for _ in range(30):
                accion = generador.uniform(espacio.low, espacio.high).astype(np.float32)
                obs, recompensa, terminada, truncada, _ = entorno.step(accion)
                entorno.render()
                pasos.append((obs, recompensa, terminada, truncada))
            return pasos
        finally:
            entorno.close()

    np.testing.assert_equal(recorrido(None), recorrido(IMAGEN_PEQUENA))


def test_la_imagen_sin_dibujar_no_vale():
    with pytest.raises(ValueError, match="solo se usa con render_mode"):
        crear_entorno({"entorno": {"id": "Reacher-v5"}}, None, None, IMAGEN_PEQUENA)
    with pytest.raises(ValueError, match="solo se usa con dibujable"):
        crear_entorno_vectorizado({"entorno": {"id": "Reacher-v5"}}, 1, 0, False, IMAGEN_PEQUENA)


def test_la_imagen_no_valida_no_crea_nada():
    with pytest.raises(ValueError, match="ancho"):
        crear_entorno({"entorno": {"id": "Reacher-v5"}}, None, "rgb_array",
                      {**IMAGEN_PEQUENA, "ancho": 0})
    with pytest.raises(ValueError, match="ancho"):
        crear_entorno_vectorizado({"entorno": {"id": "Reacher-v5"}}, 1, 0, True,
                                  {**IMAGEN_PEQUENA, "ancho": 0})


def test_un_entorno_sin_mujoco_no_admite_imagen():
    with pytest.raises(ValueError, match="No se pudo crear el entorno 'CartPole-v1'"):
        crear_entorno({"entorno": {"id": "CartPole-v1"}}, None, "rgb_array", IMAGEN_PEQUENA)


def test_el_vectorizado_dibuja_la_primera_con_la_imagen():
    venv = crear_entorno_vectorizado({"entorno": {"id": "Reacher-v5"}}, 2, 4, True,
                                     IMAGEN_PEQUENA)
    try:
        assert venv.env_method("render", indices=0)[0].shape == (64, 96, 3)
    finally:
        venv.close()
