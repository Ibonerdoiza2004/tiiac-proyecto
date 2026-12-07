"""Pruebas de la vista en directo: JPEG, ritmo, encendido en marcha y que no cambia nada."""

import io
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from PIL import Image
from stable_baselines3.common.callbacks import BaseCallback

from src.data.entornos import crear_entorno_vectorizado
from src.training.trpo import crear_trpo, entrenar_experto, iteracion_trpo
from src.training import vista as modulo_vista
from src.training.vista import (CallbackVista, EntornoCaptura, PaseMosaico, RondaMosaico,
                                 casilla_jpeg, codificar_jpeg, componer_mosaico,
                                 disposicion_mosaico, letra_etiquetas, referencia_siguiente,
                                 sin_tildes)
from src.utils.configuracion import resolver_configuracion
from src.utils.reglas_config import (CALIDAD_JPEG_MAXIMA, comprobar_calidad, comprobar_casilla,
                                     comprobar_imagen)
from src.utils.seed import fijar_seed

RAIZ = Path(__file__).resolve().parent.parent


def _cfg(n_entornos: int = 2) -> dict:
    """CartPole con bloques de 64 pasos y una red pequeña."""
    cfg = resolver_configuracion(RAIZ / "configs" / "default.yaml", "cartpole")
    cfg["trpo"].update(pasos_por_iteracion=64, batch_size_valor=32, n_entornos=n_entornos,
                       capas_ocultas=[16, 16])
    cfg["experto"].update(pasos_totales=256, evaluar_cada=2, episodios_evaluacion=2)
    return cfg


def _imagen(alto: int = 20, ancho: int = 30) -> np.ndarray:
    gradiente = np.linspace(0, 255, alto * ancho * 3).reshape(alto, ancho, 3)
    return gradiente.astype(np.uint8)


# --- JPEG ------------------------------------------------------------------------------

def test_codificar_jpeg_da_un_jpeg_del_mismo_tamano():
    datos = codificar_jpeg(_imagen(), 80)
    assert datos[:2] == b"\xff\xd8"
    with Image.open(io.BytesIO(datos)) as imagen:
        assert imagen.format == "JPEG" and imagen.size == (30, 20) and imagen.mode == "RGB"


def test_mas_calidad_pesa_mas():
    ruido = np.random.default_rng(0).integers(0, 256, size=(64, 64, 3), dtype=np.uint8)
    assert len(codificar_jpeg(ruido, 10)) < len(codificar_jpeg(ruido, 90))


def test_codificar_admite_imagenes_no_contiguas():
    """render puede devolver vistas recortadas o traspuestas."""
    recorte = _imagen(40, 40)[::2, ::2]
    assert not recorte.flags["C_CONTIGUOUS"]
    assert codificar_jpeg(recorte, 50)[:2] == b"\xff\xd8"


@pytest.mark.parametrize("imagen", [
    _imagen().astype(np.float32), _imagen()[:, :, 0], np.zeros((4, 4, 4), np.uint8),
    np.zeros((0, 4, 3), np.uint8), [[[0, 0, 0]]], None,
], ids=["float", "gris", "rgba", "vacia", "lista", "none"])
def test_codificar_rechaza_lo_que_no_es_una_imagen_rgb(imagen):
    with pytest.raises(ValueError, match="uint8 RGB"):
        codificar_jpeg(imagen, 80)


@pytest.mark.parametrize("calidad", [0, -1, CALIDAD_JPEG_MAXIMA + 1, 80.0, True, "80", None])
def test_calidades_no_validas(calidad):
    with pytest.raises(ValueError, match="calidad JPEG"):
        comprobar_calidad(calidad)
    with pytest.raises(ValueError, match="calidad JPEG"):
        codificar_jpeg(_imagen(), calidad)


@pytest.mark.parametrize("calidad", [1, 50, CALIDAD_JPEG_MAXIMA, np.int64(70)])
def test_calidades_validas(calidad):
    assert comprobar_calidad(calidad) == int(calidad)


def test_la_calidad_del_dashboard_es_valida():
    datos = yaml.safe_load((RAIZ / "configs" / "dashboard.yaml").read_text(encoding="utf-8"))
    assert comprobar_calidad(datos["vista"]["calidad_jpeg"])



# --- Tamaño y cámara de la imagen (vista.imagen) ----------------------------------------

def _imagen_valida(**camara) -> dict:
    return {"ancho": 720, "alto": 480, "camara": camara}


def test_imagen_none_es_la_de_gymnasium():
    assert comprobar_imagen(None) is None


def test_imagen_valida_se_normaliza():
    imagen = {"ancho": np.int64(720), "alto": 480,
              "camara": {"trackbodyid": np.int64(1), "distance": 5, "elevation": -10,
                         "azimuth": 90, "lookat": (0, 0.5, np.float32(1))}}
    resultado = comprobar_imagen(imagen)
    assert resultado == {"ancho": 720, "alto": 480,
                         "camara": {"trackbodyid": 1, "distance": 5.0, "elevation": -10.0,
                                    "azimuth": 90.0, "lookat": [0.0, 0.5, 1.0]}}
    assert type(resultado["ancho"]) is int and type(resultado["camara"]["trackbodyid"]) is int
    assert all(type(v) is float for v in resultado["camara"]["lookat"])
    # Es una copia: cambiarla no toca la original.
    resultado["camara"]["lookat"][0] = 9.0
    assert imagen["camara"]["lookat"][0] == 0


@pytest.mark.parametrize("camara", [{}, {"trackbodyid": -1}, {"trackbodyid": 0},
                                    {"distance": 0.1}, {"elevation": -90},
                                    {"azimuth": 0.0}, {"lookat": [0, 0, 0]}])
def test_cada_clave_de_la_camara_es_opcional(camara):
    assert comprobar_imagen(_imagen_valida(**camara))["camara"].keys() == camara.keys()


@pytest.mark.parametrize("imagen, mensaje", [
    ([720, 480], "exactamente"),
    ({"ancho": 720, "alto": 480}, "exactamente"),
    ({"ancho": 720, "alto": 480, "camara": {}, "otra": 1}, "exactamente"),
    ({"ancho": 0, "alto": 480, "camara": {}}, "ancho"),
    ({"ancho": 720.0, "alto": 480, "camara": {}}, "ancho"),
    ({"ancho": True, "alto": 480, "camara": {}}, "ancho"),
    ({"ancho": 720, "alto": -1, "camara": {}}, "alto"),
    ({"ancho": 720, "alto": "480", "camara": {}}, "alto"),
    ({"ancho": 720, "alto": 480, "camara": None}, "camara solo admite"),
    (_imagen_valida(fovy=45), "camara solo admite"),
    (_imagen_valida(trackbodyid=-2), "trackbodyid"),
    (_imagen_valida(trackbodyid=1.0), "trackbodyid"),
    (_imagen_valida(trackbodyid=False), "trackbodyid"),
    (_imagen_valida(distance=0), "distance debe ser un número positivo"),
    (_imagen_valida(distance=-1), "distance"),
    (_imagen_valida(distance=float("nan")), "distance"),
    (_imagen_valida(elevation="arriba"), "elevation debe ser un número"),
    (_imagen_valida(elevation=float("inf")), "elevation"),
    (_imagen_valida(azimuth=None), "azimuth"),
    (_imagen_valida(lookat=[0, 0]), "lookat"),
    (_imagen_valida(lookat=[0, 0, 0, 0]), "lookat"),
    (_imagen_valida(lookat=[0, "a", 0]), "lookat"),
    (_imagen_valida(lookat="000"), "lookat"),
])
def test_imagen_que_no_vale(imagen, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        comprobar_imagen(imagen)


def test_las_imagenes_del_dashboard_son_validas_y_de_mujoco():
    """Las de configs/dashboard.yaml valen, son 3:2 como el panel y solo de MuJoCo (los
    demás no admiten tamaño ni cámara)."""
    datos = yaml.safe_load((RAIZ / "configs" / "dashboard.yaml").read_text(encoding="utf-8"))
    imagenes = datos["vista"]["imagen"]
    assert set(imagenes) == {"halfcheetah", "reacher"}
    for imagen in imagenes.values():
        imagen = comprobar_imagen(imagen)
        assert imagen["ancho"] * 2 == imagen["alto"] * 3


# --- CallbackVista ---------------------------------------------------------------------

class _Reloj:
    """Reloj falso que avanza lo que se le diga en cada lectura."""

    def __init__(self, paso: float) -> None:
        self.ahora = 0.0
        self.paso = paso

    def __call__(self) -> float:
        self.ahora += self.paso
        return self.ahora


@pytest.mark.parametrize("argumentos, mensaje", [
    ({"emitir": None}, "emitir"),
    ({"fps": 0}, "fps"), ({"fps": -5}, "fps"), ({"fps": float("nan")}, "fps"),
    ({"fps": True}, "fps"), ({"fps": "50"}, "fps"),
    ({"calidad": 0}, "calidad JPEG"),
])
def test_callback_rechaza_argumentos_no_validos(argumentos, mensaje):
    base = {"emitir": lambda datos: None, "fps": 50, "calidad": 80}
    with pytest.raises(ValueError, match=mensaje):
        CallbackVista(**{**base, **argumentos})


def _iteraciones(callback: BaseCallback, veces: int = 1, dibujable: bool = True) -> None:
    """Da iteraciones de TRPO en CartPole (2 entornos, 32 pasos de VecEnv por iteración)."""
    cfg = _cfg()
    fijar_seed(0)
    venv = crear_entorno_vectorizado(cfg, 2, 3, dibujable=dibujable)
    try:
        agente = crear_trpo(cfg, venv)
        for _ in range(veces):
            iteracion_trpo(agente, callback)
    finally:
        venv.close()


def test_apagada_no_emite():
    emitidas = []
    _iteraciones(CallbackVista(emitidas.append, 50, 80, reloj=_Reloj(1.0)))
    assert emitidas == []


def test_encendida_emite_jpeg_como_mucho_a_los_fps():
    # 32 llamadas. El reloj avanza 0,01 s por lectura y fps 25 piden 0,04 s entre
    # imágenes: sale una de cada cuatro.
    emitidas = []
    _iteraciones(CallbackVista(emitidas.append, 25, 80, activa=True, reloj=_Reloj(0.01)))
    assert len(emitidas) == 8
    assert all(datos[:2] == b"\xff\xd8" for datos in emitidas)
    with Image.open(io.BytesIO(emitidas[0])) as imagen:
        assert imagen.size == (600, 400)  # el render de CartPole


def test_con_un_reloj_lento_emite_en_cada_paso():
    emitidas = []
    _iteraciones(CallbackVista(emitidas.append, 25, 80, activa=True, reloj=_Reloj(1.0)))
    assert len(emitidas) == 32


def test_al_encenderla_la_primera_imagen_sale_sin_esperar():
    emitidas = []
    # El reloj no avanza: solo sale una imagen tras cada encendido.
    vista = CallbackVista(emitidas.append, 25, 80, activa=True, reloj=_Reloj(0.0))

    class Alternar(BaseCallback):
        """Apaga y vuelve a encender la vista cada 8 pasos, antes de que ella actúe."""

        def _init_callback(self) -> None:
            vista.init_callback(self.model)

        def _on_step(self) -> bool:
            if self.n_calls % 8 == 0:
                vista.activa = False
                vista.activa = True
            return vista.on_step()

    _iteraciones(Alternar())
    # La primera al empezar y una tras cada reencendido: pasos 8, 16, 24 y 32.
    assert len(emitidas) == 5


def test_encender_lo_que_ya_estaba_encendido_no_adelanta_la_siguiente():
    vista = CallbackVista(lambda datos: None, 25, 80, activa=True)
    vista._ultima = 5.0
    vista.activa = True
    assert vista._ultima == 5.0
    vista.activa = False
    assert vista._ultima == 5.0 and not vista.activa


def test_sin_entorno_dibujable_avisa_al_empezar():
    with pytest.raises(ValueError, match="dibujable=True"):
        _iteraciones(CallbackVista(lambda datos: None, 25, 80), dibujable=False)


def test_un_render_sin_imagen_no_emite(monkeypatch):
    emitidas = []
    cfg = _cfg()
    fijar_seed(0)
    venv = crear_entorno_vectorizado(cfg, 2, 3, dibujable=True)
    try:
        agente = crear_trpo(cfg, venv)
        monkeypatch.setattr(venv, "env_method", lambda *args, **kwargs: [None])
        iteracion_trpo(agente, CallbackVista(emitidas.append, 25, 80, activa=True,
                                             reloj=_Reloj(1.0)))
    finally:
        venv.close()
    assert emitidas == []


# --- la vista no cambia el entrenamiento -----------------------------------------------

class _Encender(BaseCallback):
    """Enciende y apaga la vista según el paso, como haría el usuario en marcha."""

    def __init__(self, vista: CallbackVista, cada: int) -> None:
        super().__init__()
        self.vista = vista
        self.cada = cada

    def _init_callback(self) -> None:
        self.vista.init_callback(self.model)

    def _on_step(self) -> bool:
        if self.n_calls % self.cada == 0:
            self.vista.activa = not self.vista.activa
        return self.vista.on_step()


def _pesos(modelo) -> dict[str, torch.Tensor]:
    return {k: v.clone() for k, v in modelo.policy.state_dict().items()}


@pytest.mark.parametrize("caso", ["apagada", "encendida", "alternando"])
def test_el_experto_es_el_mismo_con_y_sin_vista(caso):
    cfg = _cfg()
    sin_modelo, sin_resumen = entrenar_experto(cfg)
    emitidas = []
    vista = CallbackVista(emitidas.append, 50, 80, activa=caso == "encendida", reloj=_Reloj(1.0))
    callback = _Encender(vista, 20) if caso == "alternando" else vista
    con_modelo, con_resumen = entrenar_experto(cfg, callback=callback, dibujable=True)
    pesos_sin, pesos_con = _pesos(sin_modelo), _pesos(con_modelo)
    assert all(torch.equal(pesos_sin[k], pesos_con[k]) for k in pesos_sin)
    assert sin_resumen["evaluaciones"] == con_resumen["evaluaciones"]
    # 256 pasos en 2 entornos: 128 llamadas.
    assert len(emitidas) == {"apagada": 0, "encendida": 128, "alternando": 60}[caso]


# --- EntornoVista: partidas a velocidad real ---------------------------------------------

class _Dormir:
    """Espera falsa: apunta lo que se pide y adelanta el reloj falso."""

    def __init__(self, reloj: _Reloj) -> None:
        self.reloj = reloj
        self.esperas: list[float] = []

    def __call__(self, segundos: float) -> None:
        self.esperas.append(segundos)
        self.reloj.ahora += segundos


def _vista_partidas(paso: float, **argumentos):
    """CartPole dibujable con reloj y espera falsos; devuelve vista, emitidas y espera."""
    from src.data.entornos import crear_entorno
    from src.training.vista import EntornoVista
    emitidas: list[bytes] = []
    reloj = _Reloj(paso)
    dormir = _Dormir(reloj)
    entorno = crear_entorno(_cfg(), None, render_mode="rgb_array")
    vista = EntornoVista(entorno, emitidas.append, 25, 80, reloj=reloj, dormir=dormir,
                         **argumentos)
    return vista, emitidas, dormir


def _jugar(vista, semilla: int = 7):
    from src.data.demostraciones import jugar_partida
    return jugar_partida(vista, lambda observacion: int(observacion[2] > 0), semilla, 0)


def test_apagada_no_dibuja_ni_espera():
    vista, emitidas, dormir = _vista_partidas(0.0)
    try:
        _jugar(vista)
    finally:
        vista.close()
    assert emitidas == [] and dormir.esperas == []


def test_encendida_dibuja_cada_paso_a_los_fps():
    # El reloj no avanza solo: cada imagen espera el intervalo entero (1/25 s), salvo la
    # primera, que sale al momento.
    vista, emitidas, dormir = _vista_partidas(0.0, activa=True)
    try:
        partida = _jugar(vista)
    finally:
        vista.close()
    assert len(emitidas) == partida.numero_pasos + 1  # el estado inicial y cada paso
    assert all(datos[:2] == b"\xff\xd8" for datos in emitidas)
    assert dormir.esperas == pytest.approx([0.04] * partida.numero_pasos)


def test_con_retraso_no_espera_ni_acumula():
    # Cada lectura del reloj adelanta 0,1 s, más que el intervalo: nunca espera.
    vista, emitidas, dormir = _vista_partidas(0.1, activa=True)
    try:
        partida = _jugar(vista)
    finally:
        vista.close()
    assert dormir.esperas == [] and len(emitidas) == partida.numero_pasos + 1


def test_espera_solo_lo_que_falta():
    vista, _, dormir = _vista_partidas(0.01, activa=True)
    try:
        _jugar(vista)
    finally:
        vista.close()
    # Entre dos imágenes el reloj avanza 0,01 s por la lectura: falta 0,03 s.
    assert dormir.esperas and dormir.esperas == pytest.approx([0.03] * len(dormir.esperas))


def test_al_encenderla_en_marcha_la_primera_sale_sin_esperar():
    vista, emitidas, dormir = _vista_partidas(0.0)
    try:
        vista.reset(seed=3)
        vista.step(0)
        vista.activa = True
        vista.step(1)
        vista.step(0)
        vista.activa = False
        vista.step(1)
        vista.activa = True
        vista.step(0)
    finally:
        vista.close()
    assert len(emitidas) == 3
    assert dormir.esperas == pytest.approx([0.04])


def test_la_vista_no_cambia_la_partida():
    sin, _, _ = _vista_partidas(0.0)
    con, emitidas, _ = _vista_partidas(0.0, activa=True)
    try:
        a, b = _jugar(sin), _jugar(con)
    finally:
        sin.close()
        con.close()
    assert emitidas
    for campo in ("estados", "acciones", "recompensas_originales", "terminados", "truncados"):
        assert np.array_equal(getattr(a, campo), getattr(b, campo))


def test_entorno_vista_necesita_rgb_array_y_argumentos_validos():
    from src.data.entornos import crear_entorno
    from src.training.vista import EntornoVista
    sin_dibujo = crear_entorno(_cfg(), None)
    with pytest.raises(ValueError, match="rgb_array"):
        EntornoVista(sin_dibujo, lambda datos: None, 25, 80)
    sin_dibujo.close()
    for argumentos, mensaje in [({"emitir": None}, "emitir"), ({"fps": 0}, "fps"),
                                ({"fps": True}, "fps"), ({"calidad": 0}, "calidad JPEG")]:
        entorno = crear_entorno(_cfg(), None, render_mode="rgb_array")
        base = {"emitir": lambda datos: None, "fps": 25, "calidad": 80}
        with pytest.raises(ValueError, match=mensaje):
            EntornoVista(entorno, **{**base, **argumentos})
        entorno.close()


# --- pase del mosaico: ritmo y órdenes en marcha -------------------------------------------

@pytest.mark.parametrize("objetivo, ahora, periodo, esperada", [
    (10.0, 10.0, 0.05, 10.0),     # a tiempo: conserva el ritmo
    (10.0, 10.049, 0.05, 10.0),   # con menos de un periodo de retraso: tampoco se acumula
    (10.0, 10.05, 0.05, 10.05),   # con un periodo: se cuenta desde ahora
    (10.0, 13.0, 0.05, 13.0),     # tras una pausa: desde ahora, sin ráfaga
    (10.0, 10.3, 0.5, 10.0),      # el mismo retraso a menos velocidad sí conserva el ritmo
])
def test_referencia_siguiente(objetivo, ahora, periodo, esperada):
    assert referencia_siguiente(objetivo, ahora, periodo) == esperada


def _ronda_pase(imagenes: int, terminada: threading.Event | None = None) -> RondaMosaico:
    casilla = casilla_jpeg(np.zeros((32, 48, 3), dtype=np.uint8), 48, 32, 80)
    return RondaMosaico([[casilla] * imagenes], ["Aleatorio"],
                        terminada.set if terminada else lambda: None)


class _Momentos:
    """emitir que apunta cuándo empieza y acaba cada imagen; puede quedarse parado."""

    def __init__(self, parar_en: int | None = None, parado: float = 0.0) -> None:
        self.empiezan: list[float] = []
        self.acaban: list[float] = []
        self.parar_en, self.parado = parar_en, parado
        self.primera = threading.Event()

    def __call__(self, datos: bytes) -> None:
        self.empiezan.append(time.monotonic())
        self.primera.set()
        if len(self.empiezan) - 1 == self.parar_en:
            time.sleep(self.parado)
        self.acaban.append(time.monotonic())


def _pase(emitir, fps: float, velocidad: float = 1.0) -> PaseMosaico:
    return PaseMosaico(emitir, fps, 48, 32, 80, activa=True, velocidad=velocidad)


def test_tras_una_pausa_sigue_sin_rafaga():
    """Un parón (como una pausa del trabajo) no se recupera con imágenes seguidas: tras
    él, cada imagen sigue esperando su periodo."""
    fps = 20
    emitir = _Momentos(parar_en=2, parado=0.3)
    pase = _pase(emitir, fps)
    pase.encolar(_ronda_pase(6))
    pase.cerrar()
    huecos = [empieza - acaba for acaba, empieza in zip(emitir.acaban[2:], emitir.empiezan[3:])]
    assert len(huecos) == 3
    assert min(huecos) >= 0.9 / fps


def test_entre_rondas_se_conserva_el_ritmo():
    """La primera imagen de una ronda no sale pegada a la última de la anterior."""
    fps = 20
    emitir = _Momentos()
    pase = _pase(emitir, fps)
    pase.encolar(_ronda_pase(3))
    pase.encolar(_ronda_pase(3))
    pase.cerrar()
    assert len(emitir.empiezan) == 6
    assert emitir.empiezan[3] - emitir.acaban[2] >= 0.9 / fps


def test_cambiar_la_velocidad_vale_ya_para_la_imagen_que_se_espera():
    """A ×0,5 y 2 fps la segunda imagen tocaría al cabo de 1 s; pasar a ×2 mientras se
    espera la adelanta a 0,25 s."""
    emitir = _Momentos()
    pase = _pase(emitir, fps=2, velocidad=0.5)
    pase.encolar(_ronda_pase(2))
    assert emitir.primera.wait(10)
    pase.velocidad = 2.0
    pase.cerrar()
    hueco = emitir.empiezan[1] - emitir.empiezan[0]
    assert 0.2 <= hueco < 0.75


def test_la_primera_imagen_sale_sin_esperar():
    emitir = _Momentos()
    pase = _pase(emitir, fps=1)  # un segundo entre imágenes
    inicio = time.monotonic()
    pase.encolar(_ronda_pase(2))
    assert emitir.primera.wait(10)
    assert emitir.empiezan[0] - inicio < 0.5
    pase.cortar()
    pase.cerrar()


@pytest.mark.parametrize("velocidad", [0.5, 1.0, 2.0])
def test_cada_velocidad_respeta_su_periodo(velocidad):
    fps = 40
    emitir = _Momentos()
    pase = _pase(emitir, fps, velocidad)
    pase.encolar(_ronda_pase(5))
    pase.cerrar()
    periodo = 1 / (fps * velocidad)
    huecos = np.diff(emitir.empiezan)
    assert len(huecos) == 4 and huecos.min() >= 0.9 * periodo


def test_mas_velocidad_tarda_menos():
    fps = 20

    def duracion(velocidad: float) -> float:
        emitir = _Momentos()
        pase = _pase(emitir, fps, velocidad)
        pase.encolar(_ronda_pase(9))
        pase.cerrar()
        return emitir.empiezan[-1] - emitir.empiezan[0]

    # Ocho periodos: al menos 0,2 s a ×2 y 0,8 s a ×0,5.
    rapida = duracion(2.0)
    assert 8 / (fps * 2) * 0.9 <= rapida < 8 / (fps * 0.5) * 0.9 <= duracion(0.5)


def test_cortar_mientras_se_espera_deja_de_ensenar_y_termina_la_ronda():
    terminada = threading.Event()
    emitir = _Momentos()
    pase = _pase(emitir, fps=1)  # un segundo entre imágenes
    pase.encolar(_ronda_pase(5, terminada))
    assert emitir.primera.wait(10)
    inicio = time.monotonic()
    pase.cortar()
    assert terminada.wait(10)
    pase.cerrar()
    assert len(emitir.empiezan) == 1
    assert time.monotonic() - inicio < 0.9  # no esperó el segundo de la siguiente imagen


@pytest.mark.parametrize("valor", [0, -1, float("nan"), float("inf"), True, "2"])
def test_velocidades_que_no_valen(valor):
    pase = _pase(lambda datos: None, fps=10)
    try:
        with pytest.raises(ValueError, match="velocidad"):
            pase.velocidad = valor
        assert pase.velocidad == 1.0
    finally:
        pase.cerrar()


# --- piezas del mosaico ---------------------------------------------------------------------

def _rgb(datos: bytes) -> np.ndarray:
    return np.asarray(Image.open(io.BytesIO(datos)).convert("RGB")).astype(int)


def _casilla(color: tuple[int, int, int], ancho: int = 48, alto: int = 32) -> bytes:
    return casilla_jpeg(np.full((alto, ancho, 3), color, dtype=np.uint8), ancho, alto, 95)


@pytest.mark.parametrize("valor", [{"ancho": 360, "alto": 240}, {"ancho": np.int64(1),
                                                                   "alto": 2}])
def test_casillas_que_valen(valor):
    casilla = comprobar_casilla(valor)
    assert casilla == {"ancho": int(valor["ancho"]), "alto": int(valor["alto"])}
    assert all(type(v) is int for v in casilla.values())
    assert casilla is not valor


@pytest.mark.parametrize("valor, mensaje", [
    (None, "exactamente"), ([360, 240], "exactamente"), ({"ancho": 360}, "exactamente"),
    ({"ancho": 360, "alto": 240, "x": 1}, "exactamente"), ({"ancho": 0, "alto": 240}, "ancho"),
    ({"ancho": 360, "alto": -1}, "alto"), ({"ancho": 36.0, "alto": 24}, "ancho"),
    ({"ancho": True, "alto": 24}, "ancho"), ({"ancho": 36, "alto": "24"}, "alto"),
])
def test_casillas_que_no_valen(valor, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        comprobar_casilla(valor)


@pytest.mark.parametrize("alto, ancho", [(32, 48), (100, 100), (20, 200), (200, 20), (1, 1)])
def test_la_casilla_tiene_su_tamano_sin_deformar(alto, ancho):
    """Cualquier proporción se encaja entera en 48 × 32: lo que sobra, en negro."""
    blanca = np.full((alto, ancho, 3), 255, dtype=np.uint8)
    casilla = _rgb(casilla_jpeg(blanca, 48, 32, 95))
    assert casilla.shape == (32, 48, 3)
    proporcion = ancho / alto
    if proporcion < 48 / 32 - 0.01:  # más alta: bandas a los lados
        assert casilla[16, 0].max() < 40 and casilla[16, 24].min() > 215
    elif proporcion > 48 / 32 + 0.01:  # más ancha: bandas arriba y abajo
        assert casilla[0, 24].max() < 40 and casilla[16, 24].min() > 215
    else:
        assert casilla[16, 0].min() > 215 and casilla[0, 24].min() > 215


@pytest.mark.parametrize("imagen", [
    np.zeros((4, 4, 3), dtype=np.float32), np.zeros((4, 4), dtype=np.uint8),
    np.zeros((4, 4, 4), dtype=np.uint8), np.zeros((0, 4, 3), dtype=np.uint8), [[0, 0, 0]],
])
def test_la_casilla_rechaza_lo_que_no_es_una_imagen_rgb(imagen):
    with pytest.raises(ValueError, match="uint8 RGB"):
        casilla_jpeg(imagen, 48, 32, 80)


@pytest.mark.parametrize("ancho, alto, calidad", [(0, 32, 80), (48, 32.5, 80), (48, 32, 0),
                                                  (48, 32, 96)])
def test_la_casilla_rechaza_tamanos_y_calidades_que_no_valen(ancho, alto, calidad):
    with pytest.raises(ValueError):
        casilla_jpeg(_imagen(), ancho, alto, calidad)


@pytest.mark.parametrize("n, esperada", [(1, (1, 1)), (2, (2, 1)), (3, (2, 2)), (4, (2, 2)),
                                         (5, (3, 2)), (6, (3, 2)), (7, (3, 3)), (10, (4, 3))])
def test_disposicion_de_algunos_mosaicos(n, esperada):
    assert disposicion_mosaico(n) == esperada


@pytest.mark.parametrize("n", range(1, 101))
def test_disposicion_cabe_sin_filas_vacias_y_casi_cuadrada(n):
    """De 1 a 100 casillas (no hay límite de modelos, pero más no caben en pantalla)."""
    columnas, filas = disposicion_mosaico(n)
    assert columnas * filas >= n > columnas * (filas - 1)
    assert columnas - filas in (0, 1)


@pytest.mark.parametrize("n", [0, -1, True, 2.0, "2", None])
def test_disposicion_que_no_vale(n):
    with pytest.raises(ValueError, match="al menos una casilla"):
        disposicion_mosaico(n)


@pytest.mark.parametrize("texto, esperado", [
    ("BC · 1 partida · repetición 0", "BC · 1 partida · repeticion 0"),
    ("Año", "Ano"), ("Pingüino ÁÉÍÓÚ", "Pinguino AEIOU"), ("Largo…", "Largo..."),
    ("Coste 5€", "Coste 5?"), ("日本", "??"), ("", ""),
])
def test_sin_tildes(texto, esperado):
    assert sin_tildes(texto) == esperado


def test_la_letra_es_dejavu_si_esta_y_la_de_pillow_si_no(monkeypatch):
    letra_etiquetas.cache_clear()
    try:
        letra, completa = letra_etiquetas()
        assert completa and "DejaVu" in letra.getname()[0]

        truetype = modulo_vista.ImageFont.truetype

        def sin_dejavu(fuente, *args, **kwargs):
            # La de Pillow también se carga con truetype, desde memoria.
            if fuente == modulo_vista.ARCHIVO_LETRA:
                raise OSError("no está")
            return truetype(fuente, *args, **kwargs)

        monkeypatch.setattr(modulo_vista.ImageFont, "truetype", sin_dejavu)
        letra_etiquetas.cache_clear()
        letra, completa = letra_etiquetas()
        assert not completa and letra.getlength("a") > 0
    finally:
        monkeypatch.undo()
        letra_etiquetas.cache_clear()


def test_ajustar_corta_con_puntos_suspensivos_lo_que_no_cabe():
    letra, _ = letra_etiquetas()
    assert modulo_vista._ajustar("Corto", letra, 200) == "Corto"
    largo = modulo_vista._ajustar("Un nombre muy largo que no cabe", letra, 80)
    assert largo.endswith("…") and letra.getlength(largo) <= 80
    assert "Un nombre muy largo que no cabe".startswith(largo[:-1])
    assert modulo_vista._ajustar("Nada cabe", letra, 1) == "…"


@pytest.mark.parametrize("n", [1, 2, 3, 4, 5])
def test_el_mosaico_pone_cada_casilla_en_su_sitio(n):
    """Por filas, en el orden recibido, separadas por gris; las que sobran, en negro."""
    colores = [(220, 30, 30), (30, 220, 30), (30, 30, 220), (220, 220, 30), (30, 220, 220)]
    mosaico = _rgb(componer_mosaico([_casilla(c) for c in colores[:n]], [""] * n,
                                    [False] * n, 48, 32, 95))
    columnas, filas = disposicion_mosaico(n)
    separacion = modulo_vista.SEPARACION_MOSAICO
    assert mosaico.shape == (filas * 32 + (filas - 1) * separacion,
                             columnas * 48 + (columnas - 1) * separacion, 3)
    for k in range(columnas * filas):
        x = (k % columnas) * (48 + separacion)
        y = (k // columnas) * (32 + separacion)
        centro = mosaico[y + 24, x + 24]  # abajo del centro, lejos de las etiquetas
        esperado = colores[k] if k < n else (0, 0, 0)
        assert np.abs(centro - esperado).max() < 30, (k, centro)


def test_las_casillas_se_separan_con_una_linea_gris():
    blanca = _casilla((255, 255, 255))
    mosaico = _rgb(componer_mosaico([blanca] * 4, [""] * 4, [False] * 4, 48, 32, 95))
    separacion = modulo_vista.SEPARACION_MOSAICO
    for linea in (mosaico[24, 48:48 + separacion], mosaico[32:32 + separacion, 24]):
        assert np.abs(linea - modulo_vista.COLOR_SEPARACION).max() < 10
    assert mosaico[24, 48 - 1].min() > 240 and mosaico[24, 48 + separacion].min() > 240


def test_el_mosaico_rotula_el_nombre_y_terminada():
    """El nombre se dibuja arriba a la izquierda y «Terminada», arriba a la derecha; el
    resto de la casilla no cambia."""
    gris = _casilla((128, 128, 128), 240, 80)

    def mosaico(nombre: str, terminada: bool) -> np.ndarray:
        return _rgb(componer_mosaico([gris], [nombre], [terminada], 240, 80, 95))

    limpio = mosaico("", False)
    con_nombre = mosaico("Experto", False)
    terminada = mosaico("", True)
    izquierda, derecha, abajo = np.s_[:30, :80], np.s_[:30, 140:], np.s_[40:, :]
    assert np.abs(con_nombre[izquierda] - limpio[izquierda]).max() > 60
    assert np.abs(con_nombre[derecha] - limpio[derecha]).max() < 30
    assert np.abs(terminada[derecha] - limpio[derecha]).max() > 60
    assert np.abs(terminada[izquierda] - limpio[izquierda]).max() < 30
    for imagen in (con_nombre, terminada):
        assert np.abs(imagen[abajo] - limpio[abajo]).max() < 30


def test_sin_dejavu_los_nombres_salen_sin_tildes(monkeypatch):
    letra = modulo_vista.ImageFont.load_default(size=modulo_vista.LETRA_ETIQUETA)
    monkeypatch.setattr(modulo_vista, "letra_etiquetas", lambda: (letra, False))
    casilla = _casilla((128, 128, 128), 120, 80)
    con = componer_mosaico([casilla], ["Repetición"], [False], 120, 80, 95)
    sin = componer_mosaico([casilla], ["Repeticion"], [False], 120, 80, 95)
    assert con == sin


@pytest.mark.parametrize("casillas, nombres, terminadas, mensaje", [
    ([b"x"], ["a", "b"], [False], "misma longitud"),
    ([b"x"], ["a"], [], "misma longitud"),
    ([], [], [], "al menos una casilla"),
])
def test_mosaicos_que_no_valen(casillas, nombres, terminadas, mensaje):
    with pytest.raises(ValueError, match=mensaje):
        componer_mosaico(casillas, nombres, terminadas, 48, 32, 80)


@pytest.mark.parametrize("ancho, alto, calidad", [(0, 32, 80), (48, 32, 0), (48, 32, 96)])
def test_el_mosaico_rechaza_tamanos_y_calidades_que_no_valen(ancho, alto, calidad):
    with pytest.raises(ValueError):
        componer_mosaico([_casilla((0, 0, 0))], ["a"], [False], ancho, alto, calidad)


def _cartpole(render_mode: str | None = "rgb_array"):
    from src.data.entornos import crear_entorno

    return crear_entorno(resolver_configuracion(RAIZ / "configs" / "default.yaml",
                                                "cartpole"), 5, render_mode=render_mode)


def _jugar_pasos(entorno, pasos: int) -> list[np.ndarray]:
    observaciones = [entorno.reset(seed=3)[0]]
    for _ in range(pasos):
        observaciones.append(entorno.step(0)[0])
    return observaciones


def test_la_captura_guarda_una_casilla_por_estado_solo_mientras_captura():
    entorno = EntornoCaptura(_cartpole(), 48, 32, 80)
    try:
        _jugar_pasos(entorno, 3)
        assert entorno.imagenes == []
        entorno.empezar()
        _jugar_pasos(entorno, 3)
        imagenes = entorno.tomar()
        assert len(imagenes) == 4  # el estado inicial y cada paso
        assert {Image.open(io.BytesIO(datos)).size for datos in imagenes} == {(48, 32)}
        assert entorno.imagenes == [] and not entorno.capturando
        _jugar_pasos(entorno, 2)
        assert entorno.imagenes == []
        entorno.empezar()
        entorno.step(0)
        entorno.empezar()  # vacía lo de antes
        _jugar_pasos(entorno, 1)
        assert len(entorno.tomar()) == 2
    finally:
        entorno.close()


def test_capturar_no_cambia_la_partida():
    sin = _cartpole()
    con = EntornoCaptura(_cartpole(), 48, 32, 80)
    try:
        con.empezar()
        for a, b in zip(_jugar_pasos(sin, 8), _jugar_pasos(con, 8), strict=True):
            np.testing.assert_array_equal(a, b)
    finally:
        sin.close()
        con.close()


@pytest.mark.parametrize("cambio, mensaje", [
    ({"render_mode": None}, "rgb_array"), ({"ancho": 0}, "ancho"), ({"calidad": 0}, "calidad"),
])
def test_la_captura_rechaza_lo_que_no_vale(cambio, mensaje):
    entorno = _cartpole(cambio.get("render_mode", "rgb_array"))
    argumentos = {"ancho": 48, "alto": 32, "calidad": 80}
    argumentos.update({k: v for k, v in cambio.items() if k != "render_mode"})
    try:
        with pytest.raises(ValueError, match=mensaje):
            EntornoCaptura(entorno, **argumentos)
    finally:
        entorno.close()


# --- pase del mosaico: qué enseña y cuándo avisa -------------------------------------------

@pytest.fixture
def compuestos(monkeypatch) -> list[tuple]:
    """Espía de componer_mosaico: apunta (casillas, nombres, terminadas) de cada imagen."""
    apuntados: list[tuple] = []

    def espia(casillas, nombres, terminadas, ancho, alto, calidad):
        apuntados.append((list(casillas), list(nombres), list(terminadas)))
        return b"mosaico"

    monkeypatch.setattr(modulo_vista, "componer_mosaico", espia)
    return apuntados


def _rapido(registro: list, **kwargs) -> PaseMosaico:
    return PaseMosaico(lambda datos: registro.append("imagen"), 1000, 48, 32, 80,
                       activa=kwargs.pop("activa", True), **kwargs)


def test_cada_imagen_junta_la_k_esima_de_cada_agente(compuestos):
    """Partidas de distinta duración: la que acaba se queda en su última imagen y sale
    como terminada; la ronda dura lo que la más larga."""
    registro = []
    pase = _rapido(registro)
    pase.encolar(RondaMosaico([[b"a0", b"a1", b"a2"], [b"b0"], [b"c0", b"c1"]],
                              ["A", "B", "C"], lambda: registro.append("fin")))
    pase.cerrar()
    assert compuestos == [
        ([b"a0", b"b0", b"c0"], ["A", "B", "C"], [False, True, False]),
        ([b"a1", b"b0", b"c1"], ["A", "B", "C"], [False, True, True]),
        ([b"a2", b"b0", b"c1"], ["A", "B", "C"], [True, True, True]),
    ]
    assert registro == ["imagen"] * 3 + ["fin"]


def test_las_rondas_se_ensenan_en_orden_y_avisan_al_acabar(compuestos):
    registro = []
    pase = _rapido(registro)
    for r in range(3):
        pase.encolar(RondaMosaico([[b"x"] * (r + 1)], ["A"],
                                  lambda r=r: registro.append(f"fin {r}")))
    pase.cerrar()
    assert registro == ["imagen", "fin 0", "imagen", "imagen", "fin 1",
                        "imagen", "imagen", "imagen", "fin 2"]
    assert pase.ocioso and pase.en_espera == 0


@pytest.mark.parametrize("casillas", [None, [], [[]], [[b"x"], []]])
def test_una_ronda_sin_imagenes_solo_avisa(compuestos, casillas):
    registro = []
    pase = _rapido(registro)
    pase.encolar(RondaMosaico(casillas, ["A", "B"][:len(casillas or [])],
                              lambda: registro.append("fin")))
    pase.cerrar()
    assert registro == ["fin"] and compuestos == []


def test_con_la_vista_apagada_no_ensena_pero_avisa(compuestos):
    registro = []
    pase = _rapido(registro, activa=False)
    pase.encolar(RondaMosaico([[b"x"] * 3], ["A"], lambda: registro.append("fin")))
    pase.cerrar()
    assert registro == ["fin"]


def test_encenderla_despues_ensena_las_rondas_siguientes(compuestos):
    registro = []
    pase = _rapido(registro, activa=False)
    pase.encolar(RondaMosaico([[b"x"]], ["A"], lambda: registro.append("fin 0")))
    _esperar(lambda: pase.ocioso)
    pase.activa = True
    pase.encolar(RondaMosaico([[b"x"]], ["A"], lambda: registro.append("fin 1")))
    pase.cerrar()
    assert registro == ["fin 0", "imagen", "fin 1"]


def _esperar(condicion, limite: float = 10.0) -> None:
    fin = time.monotonic() + limite
    while not condicion():
        assert time.monotonic() < fin, "la condición no se cumplió a tiempo"
        time.sleep(0.01)


class _Retenido:
    """emitir que se queda parado en la primera imagen hasta que se suelte."""

    def __init__(self) -> None:
        self.imagenes = 0
        self.dentro = threading.Event()
        self.soltar = threading.Event()

    def __call__(self, datos: bytes) -> None:
        self.imagenes += 1
        if self.imagenes == 1:
            self.dentro.set()
            assert self.soltar.wait(10)


@pytest.mark.parametrize("accion", ["apagar", "cortar"])
def test_apagar_o_cortar_a_mitad_deja_de_ensenar_y_avisa_de_todas(compuestos, accion):
    emitir = _Retenido()
    registro = []
    pase = PaseMosaico(emitir, 1000, 48, 32, 80, activa=True)
    for r in range(3):
        pase.encolar(RondaMosaico([[b"x"] * 5], ["A"], lambda r=r: registro.append(r)))
    assert emitir.dentro.wait(10)
    assert pase.en_espera == 2 and not pase.ocioso  # una se enseña y dos esperan
    if accion == "apagar":
        pase.activa = False
    else:
        pase.cortar()
    emitir.soltar.set()
    pase.cerrar()
    assert emitir.imagenes == 1 and registro == [0, 1, 2]


def test_tras_cortar_no_se_ensena_aunque_se_encienda(compuestos):
    registro = []
    pase = _rapido(registro)
    pase.cortar()
    pase.activa = True
    pase.encolar(RondaMosaico([[b"x"]], ["A"], lambda: registro.append("fin")))
    pase.cerrar()
    assert registro == ["fin"]


def test_un_error_al_avisar_para_el_pase_y_lo_lanza_comprobar(compuestos):
    registro = []

    def falla() -> None:
        raise RuntimeError("se cayó el canal")

    pase = _rapido(registro)
    pase.encolar(RondaMosaico([[b"x"]], ["A"], falla))
    pase.encolar(RondaMosaico([[b"x"]], ["A"], lambda: registro.append("fin")))
    _esperar(lambda: pase.ocioso)
    with pytest.raises(RuntimeError, match="se cayó"):
        pase.comprobar()
    with pytest.raises(RuntimeError, match="se cayó"):
        pase.cerrar()
    assert registro == ["imagen"]  # la segunda ni se enseña ni avisa


def test_un_error_al_emitir_tambien_se_lanza(compuestos):
    def falla(datos: bytes) -> None:
        raise OSError("tubería rota")

    pase = PaseMosaico(falla, 1000, 48, 32, 80, activa=True)
    pase.encolar(RondaMosaico([[b"x"]], ["A"]))
    with pytest.raises(OSError, match="tubería"):
        pase.cerrar()


def test_cerrar_descartando_no_avisa_de_las_pendientes_ni_lanza(compuestos):
    emitir = _Retenido()
    registro = []
    pase = PaseMosaico(emitir, 1000, 48, 32, 80, activa=True)
    pase.encolar(RondaMosaico([[b"x"] * 3], ["A"], lambda: registro.append(0)))
    pase.encolar(RondaMosaico([[b"x"]], ["A"], lambda: registro.append(1)))
    assert emitir.dentro.wait(10)
    hilo = threading.Thread(target=pase.cerrar, kwargs={"descartar": True})
    hilo.start()
    _esperar(lambda: pase._descartar)
    emitir.soltar.set()
    hilo.join(10)
    assert not hilo.is_alive()
    assert registro == [] and emitir.imagenes == 1


@pytest.mark.parametrize("cambio, mensaje", [
    ({"emitir": None}, "emitir"), ({"fps": 0}, "fps"), ({"fps": float("nan")}, "fps"),
    ({"fps": True}, "fps"), ({"ancho": 0}, "ancho"), ({"alto": 2.5}, "alto"),
    ({"calidad": 96}, "calidad"), ({"velocidad": 0}, "velocidad"),
])
def test_pases_que_no_valen(cambio, mensaje):
    argumentos = {"emitir": lambda datos: None, "fps": 10, "ancho": 48, "alto": 32,
                  "calidad": 80, "velocidad": 1.0}
    argumentos.update(cambio)
    with pytest.raises(ValueError, match=mensaje):
        PaseMosaico(**argumentos)


def test_solo_se_encolan_rondas():
    pase = _rapido([])
    try:
        with pytest.raises(ValueError, match="RondaMosaico"):
            pase.encolar([[b"x"]])
    finally:
        pase.cerrar()


def test_cerrar_descartando_tras_un_error_no_lo_lanza(compuestos):
    def falla() -> None:
        raise RuntimeError("se cayó el canal")

    pase = _rapido([])
    pase.encolar(RondaMosaico([[b"x"]], ["A"], falla))
    _esperar(lambda: pase.ocioso)
    pase.cerrar(descartar=True)  # la comparación ya falló por su cuenta
