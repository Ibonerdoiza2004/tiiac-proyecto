"""Vista en directo del dashboard: dibujar una partida mientras se entrena.

Mientras la vista está encendida, CallbackVista dibuja la primera instancia del VecEnv
de entrenamiento (creado con ``crear_entorno_vectorizado(..., dibujable=True)``) y
manda cada imagen en JPEG a quien la pida, como mucho a los fotogramas por segundo del
entorno (``render_fps``): si el entrenamiento va más rápido, se salta imágenes. Dibujar
no usa ningún generador aleatorio ni cambia el estado del entorno, así que el
entrenamiento es el mismo con la vista encendida, apagada o cambiando en marcha.

EntornoVista hace lo mismo con las partidas de una sesión, pero a velocidad real:
mientras está encendida, cada paso espera lo que falte para ir a los fps del entorno, así
que las partidas se ven como se jugarían; apagada, van a toda velocidad.

En una comparación, en cambio, todos los modelos se ven a la vez en un mosaico:
EntornoCaptura guarda en JPEG, reducida a una casilla, cada imagen de la partida de cada
modelo, y PaseMosaico, en un hilo aparte, enseña cada ronda ya jugada componiendo en cada
imagen las casillas de todos (componer_mosaico) a los fps del entorno por la velocidad
elegida, mientras se juega la ronda siguiente.
"""

from __future__ import annotations

import functools
import io
import math
import queue
import threading
import time
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, SupportsFloat

import gymnasium as gym
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
from stable_baselines3.common.callbacks import BaseCallback

from src.utils.reglas_config import comprobar_calidad, comprobar_casilla
from src.utils.validacion import es_real_finito

# Instancia del VecEnv que se dibuja (todas tienen render_mode="rgb_array").
INDICE_DIBUJABLE = 0


def codificar_jpeg(imagen: np.ndarray, calidad: int) -> bytes:
    """Codifica en JPEG una imagen RGB de Gymnasium (``render_mode="rgb_array"``).

    Args:
        imagen: Matriz uint8 de forma (alto, ancho, 3).
        calidad: Calidad JPEG, de 1 a CALIDAD_JPEG_MAXIMA.

    Returns:
        Los bytes del JPEG.

    Raises:
        ValueError: Si la imagen no es RGB uint8 o la calidad no es válida.
    """
    calidad = comprobar_calidad(calidad)
    if (not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8 or imagen.ndim != 3
            or imagen.shape[2] != 3 or 0 in imagen.shape):
        raise ValueError("La imagen debe ser un array uint8 RGB de forma (alto, ancho, 3)")
    salida = io.BytesIO()
    Image.fromarray(imagen, "RGB").save(salida, "JPEG", quality=calidad)
    return salida.getvalue()


class CallbackVista(BaseCallback):
    """Callback de sb3 que dibuja la partida del entorno 0 mientras se entrena.

    Se pasa como ``callback`` a entrenar_experto o entrenar_gail junto con
    ``dibujable=True``. Con la vista apagada no hace nada; se enciende y se apaga en
    marcha con ``activa``. Cada imagen llega a ``emitir`` en JPEG.
    """

    def __init__(self, emitir: Callable[[bytes], None], fps: float, calidad: int,
                 activa: bool = False, reloj: Callable[[], float] = time.monotonic) -> None:
        """Prepara la vista.

        Args:
            emitir: Recibe cada imagen en JPEG.
            fps: Imágenes por segundo como mucho (render_fps del entorno).
            calidad: Calidad JPEG (vista.calidad_jpeg).
            activa: Si empieza encendida.
            reloj: Segundos de un reloj monótono (los tests pasan uno falso).

        Raises:
            ValueError: Si fps o calidad no son válidos o emitir no es invocable.
        """
        super().__init__()
        if not callable(emitir):
            raise ValueError("emitir debe ser invocable")
        if not es_real_finito(fps) or fps <= 0:
            raise ValueError("fps debe ser un número positivo")
        self.emitir = emitir
        self.intervalo = 1.0 / float(fps)
        self.calidad = comprobar_calidad(calidad)
        self.reloj = reloj
        self._activa = bool(activa)
        self._ultima: float | None = None

    @property
    def activa(self) -> bool:
        """Si la vista está encendida."""
        return self._activa

    @activa.setter
    def activa(self, valor: bool) -> None:
        # Al encenderla, la primera imagen sale en el siguiente paso, sin esperar.
        if valor and not self._activa:
            self._ultima = None
        self._activa = bool(valor)

    def _init_callback(self) -> None:
        """Comprueba que el entorno 0 se puede dibujar antes de empezar."""
        modo = self.training_env.get_attr("render_mode", indices=INDICE_DIBUJABLE)[0]
        if modo != "rgb_array":
            raise ValueError("La vista necesita un VecEnv creado con dibujable=True "
                             "(render_mode='rgb_array')")

    def _on_step(self) -> bool:
        """Tras cada paso, dibuja y emite una imagen si toca."""
        if not self._activa:
            return True
        ahora = self.reloj()
        if self._ultima is not None and ahora - self._ultima < self.intervalo:
            return True
        self._ultima = ahora
        imagen = self.training_env.env_method("render", indices=INDICE_DIBUJABLE)[0]
        if imagen is not None:
            self.emitir(codificar_jpeg(imagen, self.calidad))
        return True


class EntornoVista(gym.Wrapper):
    """Envoltorio que dibuja las partidas a velocidad real mientras está encendido.

    Tras cada ``reset`` y cada ``step``, con la vista encendida, espera hasta que toque la
    siguiente imagen (una cada 1/fps segundos), dibuja el estado y lo emite en JPEG.
    Apagada no espera ni dibuja. Dibujar no cambia el entorno, así que las partidas son
    las mismas con la vista encendida, apagada o cambiando en marcha. Se enciende y se
    apaga con ``activa``; al encenderla, la primera imagen sale sin esperar.
    """

    def __init__(self, entorno: gym.Env, emitir: Callable[[bytes], None], fps: float,
                 calidad: int, activa: bool = False,
                 reloj: Callable[[], float] = time.monotonic,
                 dormir: Callable[[float], None] = time.sleep) -> None:
        """Prepara la vista.

        Args:
            entorno: Entorno creado con ``render_mode="rgb_array"``.
            emitir: Recibe cada imagen en JPEG.
            fps: Imágenes por segundo (render_fps del entorno).
            calidad: Calidad JPEG (vista.calidad_jpeg).
            activa: Si empieza encendida.
            reloj: Segundos de un reloj monótono (los tests pasan uno falso).
            dormir: Espera los segundos que se le digan (los tests pasan una falsa).

        Raises:
            ValueError: Si el entorno no se puede dibujar, fps o calidad no son válidos
                o emitir no es invocable.
        """
        super().__init__(entorno)
        if entorno.render_mode != "rgb_array":
            raise ValueError("La vista necesita un entorno con render_mode='rgb_array'")
        if not callable(emitir):
            raise ValueError("emitir debe ser invocable")
        if not es_real_finito(fps) or fps <= 0:
            raise ValueError("fps debe ser un número positivo")
        self.emitir = emitir
        self.intervalo = 1.0 / float(fps)
        self.calidad = comprobar_calidad(calidad)
        self.reloj, self.dormir = reloj, dormir
        self._activa = bool(activa)
        self._siguiente: float | None = None

    @property
    def activa(self) -> bool:
        """Si la vista está encendida."""
        return self._activa

    @activa.setter
    def activa(self, valor: bool) -> None:
        # Al encenderla, la primera imagen sale sin esperar.
        if valor and not self._activa:
            self._siguiente = None
        self._activa = bool(valor)

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reinicia el entorno y, con la vista encendida, dibuja el estado inicial."""
        resultado = self.env.reset(**kwargs)
        self._mostrar()
        return resultado

    def step(self, accion: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Da un paso y, con la vista encendida, lo dibuja a su ritmo."""
        resultado = self.env.step(accion)
        self._mostrar()
        return resultado

    def _mostrar(self) -> None:
        """Espera lo que falte para la siguiente imagen, dibuja y emite."""
        if not self._activa:
            return
        ahora = self.reloj()
        if self._siguiente is not None and ahora < self._siguiente:
            self.dormir(self._siguiente - ahora)
            ahora = self._siguiente
        # Si se va con retraso (o tras una pausa), no se acumula: sigue desde ahora.
        self._siguiente = ahora + self.intervalo
        imagen = self.env.render()
        if imagen is not None:
            self.emitir(codificar_jpeg(imagen, self.calidad))


# --- Mosaico de una comparación ---------------------------------------------------------

# Separación entre casillas y su color (gris oscuro), y fondo de las casillas vacías.
SEPARACION_MOSAICO = 2
COLOR_SEPARACION = (48, 48, 48)
# Etiquetas de cada casilla: letra (DejaVu Sans del sistema, paquete fonts-dejavu-core;
# si no está, la de Pillow, que solo tiene ASCII, y los nombres salen sin tildes), tamaño,
# margen y colores (fondo negro, texto claro).
ARCHIVO_LETRA = "DejaVuSans.ttf"
LETRA_ETIQUETA = 14
# Caracteres no ASCII que sí tiene la letra de Pillow (el «…» de los nombres cortados
# también, pero sin_tildes ya lo pasa a «...»).
NO_ASCII_DE_PILLOW = frozenset("·")
MARGEN_ETIQUETA = 4
COLOR_TEXTO = (235, 235, 235)
TEXTO_TERMINADA = "Terminada"
# Cada cuánto, como mucho, mira el pase del mosaico mientras espera si hay que dejar de
# enseñar o si cambió la velocidad.
ESPERA_MAXIMA = 0.05


def referencia_siguiente(objetivo: float, ahora: float, periodo: float) -> float:
    """Momento desde el que se cuenta el periodo de la imagen siguiente.

    Una imagen que sale con menos de un periodo de retraso conserva el ritmo (la
    siguiente toca un periodo después de cuando tocaba esta), así los pequeños retrasos
    de componer y esperar no se acumulan. Si sale con un periodo o más (tras una pausa o
    en un equipo lento), se cuenta desde ahora: la siguiente sale un periodo después, sin
    ráfaga para recuperar lo perdido.

    Args:
        objetivo: Cuándo tocaba la imagen que acaba de salir.
        ahora: Cuándo terminó de salir.
        periodo: Segundos entre imágenes a la velocidad actual.

    Returns:
        El momento al que se suma el periodo para la imagen siguiente.
    """
    return objetivo if ahora - objetivo < periodo else ahora


def casilla_jpeg(imagen: np.ndarray, ancho: int, alto: int, calidad: int) -> bytes:
    """Reduce una imagen RGB a una casilla del mosaico, sin deformarla, y la codifica.

    La imagen se encaja entera en ``ancho`` × ``alto`` con bandas negras si su proporción
    es otra (Acrobot es cuadrado).

    Raises:
        ValueError: Si la imagen no es RGB uint8 o el tamaño o la calidad no son válidos.
    """
    casilla = comprobar_casilla({"ancho": ancho, "alto": alto})
    calidad = comprobar_calidad(calidad)
    if (not isinstance(imagen, np.ndarray) or imagen.dtype != np.uint8 or imagen.ndim != 3
            or imagen.shape[2] != 3 or 0 in imagen.shape):
        raise ValueError("La imagen debe ser un array uint8 RGB de forma (alto, ancho, 3)")
    reducida = ImageOps.pad(Image.fromarray(imagen, "RGB"),
                            (casilla["ancho"], casilla["alto"]), color=(0, 0, 0))
    salida = io.BytesIO()
    reducida.save(salida, "JPEG", quality=calidad)
    return salida.getvalue()


def disposicion_mosaico(n: int) -> tuple[int, int]:
    """Columnas y filas del mosaico de n casillas: lo más cuadrado posible, por filas.

    Raises:
        ValueError: Si n no es un entero positivo.
    """
    if isinstance(n, bool) or not isinstance(n, int) or n < 1:
        raise ValueError("El mosaico necesita al menos una casilla")
    columnas = math.ceil(math.sqrt(n))
    return columnas, math.ceil(n / columnas)


@functools.cache
def letra_etiquetas() -> tuple[Any, bool]:
    """La letra de las etiquetas del mosaico y si dibuja tildes y eñes.

    Returns:
        DejaVu Sans y True si está en el sistema; si no, la de Pillow y False.
    """
    try:
        return ImageFont.truetype(ARCHIVO_LETRA, LETRA_ETIQUETA), True
    except OSError:
        return ImageFont.load_default(size=LETRA_ETIQUETA), False


def sin_tildes(texto: str) -> str:
    """El texto con lo que dibuja la letra de Pillow: sin tildes ni diéresis (ñ → n) y
    los demás caracteres que no tiene, como «?»."""
    letras = [c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c)]
    return "".join(c if c.isascii() or c in NO_ASCII_DE_PILLOW else "?" for c in letras)


def _ajustar(texto: str, letra: Any, ancho: int) -> str:
    """El texto, cortado con «…» si no cabe en ``ancho`` píxeles."""
    if letra.getlength(texto) <= ancho:
        return texto
    while texto and letra.getlength(texto + "…") > ancho:
        texto = texto[:-1]
    return texto + "…"


def componer_mosaico(casillas: Sequence[bytes], nombres: Sequence[str],
                     terminadas: Sequence[bool], ancho: int, alto: int,
                     calidad: int) -> bytes:
    """Una imagen con todas las casillas en cuadrícula, cada una con su nombre.

    Las casillas van por filas en el orden recibido, separadas por una línea gris; las
    que sobran de la última fila quedan en negro. Arriba a la izquierda de cada casilla,
    su nombre; arriba a la derecha, «Terminada» si su partida ya acabó. Los nombres van con
    letra_etiquetas (sin tildes si el sistema no tiene DejaVu Sans).

    Args:
        casillas: JPEG de cada casilla, de ``ancho`` × ``alto`` (casilla_jpeg).
        nombres: Nombre de cada una.
        terminadas: Si la partida de cada una ya acabó.
        ancho, alto: Tamaño de cada casilla (vista.mosaico de configs/dashboard.yaml).
        calidad: Calidad JPEG del mosaico.

    Returns:
        El mosaico en JPEG.

    Raises:
        ValueError: Si las listas no tienen la misma longitud o están vacías, o el tamaño
            o la calidad no son válidos.
    """
    tamano = comprobar_casilla({"ancho": ancho, "alto": alto})
    ancho, alto = tamano["ancho"], tamano["alto"]
    calidad = comprobar_calidad(calidad)
    if not len(casillas) == len(nombres) == len(terminadas):
        raise ValueError("casillas, nombres y terminadas deben tener la misma longitud")
    columnas, filas = disposicion_mosaico(len(casillas))
    lienzo = Image.new("RGB", (columnas * ancho + (columnas - 1) * SEPARACION_MOSAICO,
                               filas * alto + (filas - 1) * SEPARACION_MOSAICO),
                       COLOR_SEPARACION)
    dibujo = ImageDraw.Draw(lienzo)
    letra, completa = letra_etiquetas()
    for k in range(columnas * filas):
        x = (k % columnas) * (ancho + SEPARACION_MOSAICO)
        y = (k // columnas) * (alto + SEPARACION_MOSAICO)
        if k >= len(casillas):
            dibujo.rectangle((x, y, x + ancho - 1, y + alto - 1), fill=(0, 0, 0))
            continue
        with Image.open(io.BytesIO(casillas[k])) as imagen:
            lienzo.paste(imagen.convert("RGB").resize((ancho, alto)), (x, y))
        derecha = _etiqueta_derecha(dibujo, letra, x, y, ancho, terminadas[k])
        nombre = str(nombres[k]) if completa else sin_tildes(str(nombres[k]))
        texto = _ajustar(nombre, letra, derecha - x - 4 * MARGEN_ETIQUETA)
        _etiqueta(dibujo, letra, texto, x + MARGEN_ETIQUETA, y + MARGEN_ETIQUETA)
    salida = io.BytesIO()
    lienzo.save(salida, "JPEG", quality=calidad)
    return salida.getvalue()


def _etiqueta(dibujo: Any, letra: Any, texto: str, x: int, y: int) -> int:
    """Dibuja un texto con fondo negro desde (x, y); devuelve su borde derecho."""
    if not texto:
        return x
    izquierda, arriba, derecha, abajo = dibujo.textbbox((x + MARGEN_ETIQUETA,
                                                         y + MARGEN_ETIQUETA), texto, font=letra)
    dibujo.rectangle((x, y, derecha + MARGEN_ETIQUETA, abajo + MARGEN_ETIQUETA), fill=(0, 0, 0))
    dibujo.text((x + MARGEN_ETIQUETA, y + MARGEN_ETIQUETA), texto, font=letra, fill=COLOR_TEXTO)
    return derecha + MARGEN_ETIQUETA


def _etiqueta_derecha(dibujo: Any, letra: Any, x: int, y: int, ancho: int,
                      terminada: bool) -> int:
    """Dibuja «Terminada» arriba a la derecha si toca; devuelve dónde empieza."""
    final = x + ancho - MARGEN_ETIQUETA
    if not terminada:
        return final
    largo = int(math.ceil(letra.getlength(TEXTO_TERMINADA))) + 2 * MARGEN_ETIQUETA
    inicio = final - largo
    _etiqueta(dibujo, letra, TEXTO_TERMINADA, inicio, y + MARGEN_ETIQUETA)
    return inicio


class EntornoCaptura(gym.Wrapper):
    """Envoltorio que guarda las imágenes de una partida, reducidas a casillas en JPEG.

    Mientras ``capturando`` es True, tras cada ``reset`` y cada ``step`` dibuja el estado
    y añade su casilla (casilla_jpeg) a ``imagenes``. No espera ni emite nada: la partida
    va a toda velocidad, y dibujar no cambia el entorno.
    """

    def __init__(self, entorno: gym.Env, ancho: int, alto: int, calidad: int) -> None:
        """Prepara la captura, apagada.

        Raises:
            ValueError: Si el entorno no se puede dibujar o el tamaño o la calidad no son
                válidos.
        """
        super().__init__(entorno)
        if entorno.render_mode != "rgb_array":
            raise ValueError("La captura necesita un entorno con render_mode='rgb_array'")
        casilla = comprobar_casilla({"ancho": ancho, "alto": alto})
        self.ancho, self.alto = casilla["ancho"], casilla["alto"]
        self.calidad = comprobar_calidad(calidad)
        self.capturando = False
        self.imagenes: list[bytes] = []

    def empezar(self) -> None:
        """Vacía las imágenes guardadas y empieza a capturar."""
        self.imagenes = []
        self.capturando = True

    def tomar(self) -> list[bytes]:
        """Deja de capturar y devuelve las imágenes guardadas, vaciándolas."""
        imagenes, self.imagenes = self.imagenes, []
        self.capturando = False
        return imagenes

    def reset(self, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
        """Reinicia el entorno y, si captura, guarda el estado inicial."""
        resultado = self.env.reset(**kwargs)
        self._capturar()
        return resultado

    def step(self, accion: Any) -> tuple[Any, SupportsFloat, bool, bool, dict[str, Any]]:
        """Da un paso y, si captura, lo guarda."""
        resultado = self.env.step(accion)
        self._capturar()
        return resultado

    def _capturar(self) -> None:
        if self.capturando:
            imagen = self.env.render()
            if imagen is not None:
                self.imagenes.append(casilla_jpeg(imagen, self.ancho, self.alto, self.calidad))


@dataclass
class RondaMosaico:
    """Una ronda ya jugada, lista para enseñarse.

    Attributes:
        casillas: Imágenes de la partida de cada agente (EntornoCaptura), o None si no se
            capturó entera (por ejemplo, porque se apagó la vista): entonces no se enseña.
        nombres: Nombre de cada agente.
        al_terminar: Se llama al acabar de enseñarla (o al saltarla): manda sus progresos.
    """

    casillas: list[list[bytes]] | None
    nombres: list[str]
    al_terminar: Callable[[], None] = field(default=lambda: None)


class PaseMosaico:
    """Enseña en un hilo aparte las rondas de una comparación, una tras otra.

    Cada ronda encolada se enseña imagen a imagen: la k-ésima compone la imagen k de
    cada agente (el que ya acabó se queda en la última, marcado como terminado), a
    ``fps × velocidad`` imágenes por segundo sin acumular retraso (tras una pausa, sigue
    desde ese momento, sin ráfaga) y, entre rondas, con el mismo ritmo. Un cambio de
    velocidad vale ya para la imagen que se espera (como mucho ``ESPERA_MAXIMA``
    después). Al acabar de enseñarla, o si se salta, llama a su ``al_terminar``. Con la
    vista apagada, o tras ``cortar``, las rondas no se enseñan: solo se llama a su
    ``al_terminar``. Un error en el hilo se guarda y lo lanza ``comprobar``.
    """

    def __init__(self, emitir: Callable[[bytes], None], fps: float, ancho: int, alto: int,
                 calidad: int, activa: bool = False, velocidad: float = 1.0) -> None:
        """Arranca el hilo.

        Args:
            emitir: Recibe cada mosaico en JPEG.
            fps: Imágenes por segundo a velocidad 1 (render_fps del entorno).
            ancho, alto: Tamaño de cada casilla (vista.mosaico).
            calidad: Calidad JPEG (vista.calidad_jpeg).
            activa: Si la vista empieza encendida.
            velocidad: Factor de los fps (una de VELOCIDADES del contrato).

        Raises:
            ValueError: Si emitir no es invocable o fps, velocidad, tamaño o calidad no
                son válidos.
        """
        if not callable(emitir):
            raise ValueError("emitir debe ser invocable")
        if not es_real_finito(fps) or fps <= 0:
            raise ValueError("fps debe ser un número positivo")
        casilla = comprobar_casilla({"ancho": ancho, "alto": alto})
        self.emitir = emitir
        self.fps = float(fps)
        self.ancho, self.alto = casilla["ancho"], casilla["alto"]
        self.calidad = comprobar_calidad(calidad)
        # Cuándo tocaba la última imagen enseñada (referencia_siguiente); None, ninguna.
        self._referencia: float | None = None
        self.activa = bool(activa)
        self.velocidad = velocidad
        self._cortar = False
        self._descartar = False
        self._error: BaseException | None = None
        self._cola: queue.Queue[RondaMosaico | None] = queue.Queue()
        self._hilo = threading.Thread(target=self._bucle, name="pase-mosaico", daemon=True)
        self._hilo.start()

    @property
    def velocidad(self) -> float:
        """Factor de los fps al que se enseña."""
        return self._velocidad

    @velocidad.setter
    def velocidad(self, valor: float) -> None:
        if not es_real_finito(valor) or valor <= 0:
            raise ValueError("velocidad debe ser un número positivo")
        self._velocidad = float(valor)

    def _periodo(self) -> float:
        return 1.0 / (self.fps * self._velocidad)

    @property
    def activa(self) -> bool:
        """Si la vista está encendida; apagarla deja de enseñar la ronda en curso."""
        return self._activa

    @activa.setter
    def activa(self, valor: bool) -> None:
        self._activa = bool(valor)

    def encolar(self, ronda: RondaMosaico) -> None:
        """Añade una ronda para enseñar después de las que ya hay."""
        if not isinstance(ronda, RondaMosaico):
            raise ValueError("Solo se encolan RondaMosaico")
        self._cola.put(ronda)

    @property
    def en_espera(self) -> int:
        """Rondas encoladas que todavía no se han empezado a enseñar."""
        return self._cola.qsize()

    @property
    def ocioso(self) -> bool:
        """Si no queda ninguna ronda por enseñar ni enseñándose."""
        return self._cola.unfinished_tasks == 0

    def comprobar(self) -> None:
        """Lanza el error del hilo, si lo hubo."""
        if self._error is not None:
            raise self._error

    def cortar(self) -> None:
        """Deja de enseñar: la ronda en curso y las encoladas solo llaman a al_terminar."""
        self._cortar = True

    def cerrar(self, descartar: bool = False) -> None:
        """Termina el hilo tras las rondas encoladas y espera a que acabe.

        Args:
            descartar: Si es True, deja de enseñar y no llama a ningún al_terminar más
                (tras un error de la comparación).

        Raises:
            Exception: El error del hilo, si lo hubo (salvo al descartar).
        """
        if descartar:
            self._descartar = True
            self.cortar()
        self._cola.put(None)
        self._hilo.join()
        if not descartar:
            self.comprobar()

    def _bucle(self) -> None:
        while True:
            ronda = self._cola.get()
            try:
                if ronda is None:
                    return
                if self._error is None and not self._descartar:
                    if ronda.casillas:
                        self._ensenar(ronda)
                    # Se mira otra vez: se puede descartar mientras se enseña.
                    if not self._descartar:
                        ronda.al_terminar()
            except BaseException as error:  # se lanza en el hilo principal
                self._error = error
            finally:
                self._cola.task_done()

    def _seguir(self) -> bool:
        return self._activa and not self._cortar

    def _ensenar(self, ronda: RondaMosaico) -> None:
        largos = [len(imagenes) for imagenes in ronda.casillas]
        if not largos or min(largos) == 0:
            return
        for k in range(max(largos)):
            # Apagar, cortar o cambiar la velocidad valen como mucho ESPERA_MAXIMA después:
            # se mira otra vez y el objetivo se recalcula en cada vuelta.
            while True:
                if not self._seguir():
                    return
                ahora = time.monotonic()
                objetivo = (ahora if self._referencia is None
                            else self._referencia + self._periodo())
                if objetivo <= ahora:
                    break
                time.sleep(min(objetivo - ahora, ESPERA_MAXIMA))
            casillas = [imagenes[min(k, len(imagenes) - 1)] for imagenes in ronda.casillas]
            terminadas = [k >= len(imagenes) - 1 for imagenes in ronda.casillas]
            self.emitir(componer_mosaico(casillas, ronda.nombres, terminadas, self.ancho,
                                         self.alto, self.calidad))
            self._referencia = referencia_siguiente(objetivo, time.monotonic(),
                                                    self._periodo())
