#!/usr/bin/env python3
"""
Punto de entrada único del proyecto: el experimento completo de un entorno.

    python run.py --smoke                    # flujo real en miniatura, < 5 min en CPU
    python run.py --entorno cartpole         # experimento sobre los datos congelados
    python run.py --entorno cartpole --datos-propios --sin-wandb   # sin acceso a W&B
    python run.py --solo-evaluar --salida <carpeta de una ejecución anterior>

Orquesta, no implementa: las etapas viven en src/training/flujo.py.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from pathlib import Path

import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent))

from src.training.flujo import (  # noqa: E402
    comprobar_datos_congelados,
    comprobar_experimento,
    ejecutar_experimento,
    entrenar_y_guardar_experto,
    evaluar_carpeta,
    generar_y_registrar_datos,
    imprimir_resultados,
    obtener_datos_congelados,
    preparar_datos_propios,
    rutas_datos_propios,
)
from src.utils.archivos import marca_de_tiempo  # noqa: E402
from src.utils.configuracion import (  # noqa: E402
    crear_parser,
    dato_congelado,
    resolver_configuracion,
)
from src.utils.tracking import CODIGO_INTERRUMPIDO, comprobar_wandb, crear_grupo  # noqa: E402


def _argumentos() -> argparse.Namespace:
    """Lee los argumentos de la línea de comandos (ver «Argumentos de run.py» en el README)."""
    ap = crear_parser(__doc__)
    ap.add_argument("--smoke", action="store_true", help="flujo real en miniatura")
    ap.add_argument("--solo-evaluar", action="store_true",
                    help="evalúa una ejecución anterior (--salida), sin entrenar")
    ap.add_argument("--salida", type=Path, default=None,
                    help="carpeta nueva (por defecto checkpoints/run/<entorno>/<fecha>)")
    ap.add_argument("--datos", type=Path, default=None, help="sustituye datos.demostraciones")
    ap.add_argument("--experto", type=Path, default=None, help="sustituye datos.experto")
    ap.add_argument("--descargar", action="store_true",
                    help="baja de W&B los datos y el experto congelados que falten")
    ap.add_argument("--datos-propios", action="store_true",
                    help="genera (o reutiliza) en local el experto y las demostraciones, "
                         "en vez de los congelados")
    return ap.parse_args()


def _datos_propios(args: argparse.Namespace, cfg: dict, grupo: str) -> tuple[Path, Path]:
    """Prepara el experto y las demostraciones propias y cuenta qué se hizo.

    Returns:
        ``(datos, experto)``: las carpetas de --datos y --experto, o las de
        rutas_datos_propios.
    """
    experto_propio, datos_propios = rutas_datos_propios(args.entorno)
    datos, experto = args.datos or datos_propios, args.experto or experto_propio
    info = preparar_datos_propios(cfg, datos, experto, grupo)
    for nombre, carpeta, nuevo in (("experto", experto, info["experto_nuevo"]),
                                   ("demostraciones", datos, info["datos_nuevos"])):
        print(f"datos propios: {nombre} {'generado' if nuevo else 'reutilizado'} en {carpeta}")
    if info["coincide_con_congelado"] is not None:
        print("datos propios: las partidas "
              + ("coinciden con las congeladas" if info["coincide_con_congelado"] else
                 "no son las congeladas (es normal en otra máquina o con otro número de "
                 "hilos: el experto redondea algo distinto)"))
    return datos, experto


def _un_hilo() -> None:
    """Deja PyTorch con un hilo, como cada proceso del barrido.

    Con varios cambia el redondeo y los modelos saldrían distintos en serie y en
    paralelo. El experto y las demostraciones propias se generan antes, con los hilos
    por defecto, como scripts/entrenar_experto.py y get_data.py, que generaron los
    congelados: así, en una máquina como la suya, salen las mismas partidas.
    """
    torch.set_num_threads(1)


def _solo_evaluar(args: argparse.Namespace, cfg: dict, grupo: str) -> dict:
    """Vuelve a evaluar la ejecución de --salida (--solo-evaluar).

    El experto es el de --experto o, si falta, el propio con --datos-propios y el
    congelado si no.
    """
    if args.salida is None:
        raise ValueError("--solo-evaluar necesita --salida")
    experto = args.experto or (rutas_datos_propios(args.entorno)[0] if args.datos_propios
                               else Path(dato_congelado(cfg, "experto")))
    _un_hilo()
    return evaluar_carpeta(cfg, args.salida, experto, grupo)


def _smoke(cfg: dict, grupo: str) -> dict:
    """El flujo real en miniatura, con experto, datos y salida en una carpeta temporal."""
    _un_hilo()
    with tempfile.TemporaryDirectory() as temporal:
        carpeta = Path(temporal)
        experto = carpeta / "experto"
        datos = carpeta / "datos"
        entrenar_y_guardar_experto(cfg, experto, grupo)
        generar_y_registrar_datos(cfg, experto, datos, grupo)
        return ejecutar_experimento(cfg, datos, experto, carpeta / "run", grupo, "smoke")


def _experimento_propio(args: argparse.Namespace, cfg: dict, grupo: str,
                        salida: Path) -> dict:
    """El experimento con un experto y demostraciones propios (--datos-propios)."""
    # Antes de generar el experto y los datos, que pueden tardar horas.
    comprobar_experimento(cfg, salida)
    datos, experto = _datos_propios(args, cfg, grupo)
    _un_hilo()
    return ejecutar_experimento(cfg, datos, experto, salida, grupo, "propios")


def _experimento_congelado(args: argparse.Namespace, cfg: dict, grupo: str,
                           salida: Path) -> dict:
    """El experimento con el experto y las demostraciones congelados (y --descargar)."""
    _un_hilo()
    datos = args.datos or Path(dato_congelado(cfg, "demostraciones"))
    experto = args.experto or Path(dato_congelado(cfg, "experto"))
    if args.descargar:
        obtener_datos_congelados(cfg, datos, experto)
    comprobar_datos_congelados(cfg, datos, experto)
    return ejecutar_experimento(cfg, datos, experto, salida, grupo, "congelados")


def _ejecutar(args: argparse.Namespace, cfg: dict, grupo: str) -> dict:
    """Ejecuta el modo pedido (solo evaluar, smoke o experimento) y devuelve su resultado.

    Raises:
        ValueError: Si --solo-evaluar no trae --salida, si se piden --datos-propios y
            --descargar a la vez, o si la configuración, los datos o la salida no son
            válidos.
        OSError, RuntimeError: Si falla la lectura, la escritura o la descarga.
    """
    if args.datos_propios and args.descargar:
        raise ValueError("--datos-propios y --descargar no se pueden usar juntos")
    if args.solo_evaluar:
        return _solo_evaluar(args, cfg, grupo)
    if args.smoke:
        return _smoke(cfg, grupo)
    salida = args.salida or Path("checkpoints") / "run" / args.entorno / marca_de_tiempo()
    if args.datos_propios:
        return _experimento_propio(args, cfg, grupo, salida)
    return _experimento_congelado(args, cfg, grupo, salida)


def main() -> int:
    """Ejecuta el experimento (o el smoke, o solo evaluación) y devuelve su código.

    Returns:
        0 si todo va bien; 1 si falla algún entrenamiento; 2 si la configuración, los
        datos o la salida no son válidos; CODIGO_INTERRUMPIDO (130) con Ctrl+C.
    """
    args = _argumentos()
    try:
        ajustes = (yaml.safe_load(Path("configs/smoke.yaml").read_text(encoding="utf-8"))
                   if args.smoke else {})
        if args.sin_wandb:
            ajustes["wandb"] = {"modo": "disabled"}
        cfg = resolver_configuracion(args.config, args.entorno, ajustes)
        comprobar_wandb(cfg, exigir_sesion=True)
    except (OSError, ValueError, RuntimeError, yaml.YAMLError) as error:
        print(f"error de configuración: {error}", file=sys.stderr)
        return 2
    grupo = args.grupo or crear_grupo()
    print(f"grupo W&B: {grupo}")

    try:
        resultado = _ejecutar(args, cfg, grupo)
    except (OSError, RuntimeError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("interrumpido", file=sys.stderr)
        return CODIGO_INTERRUMPIDO
    imprimir_resultados(resultado["resultados"])
    for fallo in resultado["fallos"]:
        print(f"falló {fallo}", file=sys.stderr)
    return 1 if resultado["fallos"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
