"""Pruebas de la interfaz de línea de comandos del experimento completo."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest
import yaml

from src.data.demostraciones import generar_dataset
from src.utils.configuracion import resolver_configuracion

RAIZ = Path(__file__).resolve().parents[1]


def _ejecutar(*argumentos: str) -> subprocess.CompletedProcess[str]:
    """Ejecuta run.py desde la raíz del repositorio."""
    return subprocess.run([sys.executable, "run.py", *argumentos], cwd=RAIZ, text=True,
                          capture_output=True, check=False)


def _archivos(ruta: Path) -> set[Path]:
    """Devuelve las rutas relativas de los archivos, si el directorio existe."""
    return ({archivo.relative_to(ruta) for archivo in ruta.rglob("*") if archivo.is_file()}
            if ruta.exists() else set())


def _configs_con_datos(tmp_path: Path, entorno: str, datos: dict[str, str]) -> str:
    """Copia la config base y el perfil del entorno cambiando claves de datos; da la base."""
    configs = tmp_path / "configs"
    (configs / "entornos").mkdir(parents=True)
    (configs / "default.yaml").write_bytes((RAIZ / "configs" / "default.yaml").read_bytes())
    perfil = yaml.safe_load((RAIZ / "configs" / "entornos" / f"{entorno}.yaml").read_text(
        encoding="utf-8"))
    perfil["datos"].update(datos)
    (configs / "entornos" / f"{entorno}.yaml").write_text(yaml.safe_dump(perfil),
                                                          encoding="utf-8")
    return str(configs / "default.yaml")


def test_smoke_llega_a_metricas_y_no_deja_datos_del_experimento(tmp_path):
    antes = {nombre: _archivos(RAIZ / nombre) for nombre in ("checkpoints", "data")}
    inicio = time.perf_counter()
    resultado = _ejecutar("--smoke", "--sin-wandb")
    transcurrido = time.perf_counter() - inicio
    assert resultado.returncode == 0, resultado.stderr
    assert "retorno_medio " in resultado.stdout
    assert transcurrido < 300
    assert {nombre: _archivos(RAIZ / nombre) for nombre in antes} == antes


def test_huella_de_datos_incorrecta_y_solo_evaluar_sin_salida_salen_con_2(tmp_path):
    cfg = resolver_configuracion(RAIZ / "configs" / "default.yaml", "cartpole",
                                 {"wandb": {"modo": "disabled"}})
    cfg["demostraciones"].update(partidas_train=2, partidas_validacion=1, subconjuntos=[1, 2])
    datos = tmp_path / "datos"
    generar_dataset(cfg, lambda observacion: np.int64(observacion[2] > 0), datos,
                    {"entorno": "CartPole-v1", "experto": "política de prueba",
                     "procedencia": "test_run", "configuracion_experto": {}})
    experto = tmp_path / "experto"
    experto.mkdir()
    (experto / "modelo.zip").write_bytes(b"modelo de prueba")
    (experto / "experto.json").write_text("{}", encoding="utf-8")

    distinto = _ejecutar("--datos", str(datos), "--experto", str(experto), "--sin-wandb")
    sin_salida = _ejecutar("--solo-evaluar", "--sin-wandb")
    assert distinto.returncode == 2
    assert "huella de las partidas" in distinto.stderr
    assert sin_salida.returncode == 2
    assert "--solo-evaluar necesita --salida" in sin_salida.stderr


def test_error_al_descargar_datos_sale_con_2(monkeypatch, capsys):
    """Una descarga fallida se comunica como error de configuración, código 2."""
    import run

    monkeypatch.setattr(sys, "argv", ["run.py", "--entorno", "cartpole", "--descargar",
                                       "--sin-wandb"])

    def fallar(*_args):
        raise RuntimeError("descarga de prueba")

    monkeypatch.setattr(run, "obtener_datos_congelados", fallar)
    assert run.main() == 2
    assert "descarga de prueba" in capsys.readouterr().err


def test_un_perfil_con_datos_pendientes_hace_el_smoke_pero_no_el_experimento(tmp_path):
    """El marcador deja generar (el smoke recorre experto y datos) y para el experimento."""
    cfg = resolver_configuracion(RAIZ / "configs" / "default.yaml", "cartpole")
    base = _configs_con_datos(tmp_path, "cartpole",
                              {clave: "pendiente" for clave in cfg["datos"]})

    smoke = _ejecutar("--config", base, "--smoke", "--sin-wandb")
    experimento = _ejecutar("--config", base, "--sin-wandb")
    reevaluar = _ejecutar("--config", base, "--solo-evaluar", "--salida",
                          str(tmp_path / "run"), "--sin-wandb")
    assert smoke.returncode == 0, smoke.stderr
    for resultado in (experimento, reevaluar):
        assert resultado.returncode == 2
        assert "sigue «pendiente»" in resultado.stderr


def test_una_carpeta_pendiente_se_nombra_aunque_las_huellas_esten(tmp_path):
    """Con solo la ruta pendiente, el error dice cuál y no busca una carpeta «pendiente»."""
    base = _configs_con_datos(tmp_path, "cartpole", {"demostraciones": "pendiente"})
    resultado = _ejecutar("--config", base, "--sin-wandb")
    assert resultado.returncode == 2
    assert "datos.demostraciones sigue «pendiente»" in resultado.stderr



@pytest.mark.parametrize("entorno", ["mountaincar", "acrobot", "reacher", "halfcheetah"])
def test_los_entornos_nuevos_pasan_el_smoke(entorno):
    """El flujo real en miniatura de cada entorno nuevo llega a las métricas."""
    resultado = _ejecutar("--smoke", "--entorno", entorno, "--sin-wandb")
    assert resultado.returncode == 0, resultado.stderr
    assert resultado.stdout.count("retorno_medio ") == 6


def test_el_experimento_de_un_entorno_pendiente_nombra_su_entorno(tmp_path):
    base = _configs_con_datos(tmp_path, "mountaincar", {"huella_partidas": "pendiente"})
    resultado = _ejecutar("--config", base, "--entorno", "mountaincar", "--sin-wandb")
    assert resultado.returncode == 2
    assert "sigue «pendiente» en el perfil de MountainCar-v0" in resultado.stderr


# --- --datos-propios ------------------------------------------------------------------

def _mezclar(base: dict, capa: dict) -> dict:
    """Mezcla capa sobre base, sección a sección."""
    for clave, valor in capa.items():
        if isinstance(valor, dict) and isinstance(base.get(clave), dict):
            _mezclar(base[clave], valor)
        else:
            base[clave] = valor
    return base


def _configs_pequenas(tmp_path: Path) -> str:
    """Copia configs/ con los tamaños del smoke en el perfil de CartPole; da la base.

    Sin --smoke, run.py no aplica configs/smoke.yaml, así que el experimento con datos
    propios sería el de verdad (minutos). Los tamaños van en el perfil porque mandan
    sobre la base; experimento.procesos, que solo admite la base, va en la base.
    """
    configs = tmp_path / "configs"
    shutil.copytree(RAIZ / "configs", configs)
    smoke = yaml.safe_load((configs / "smoke.yaml").read_text(encoding="utf-8"))
    base = yaml.safe_load((configs / "default.yaml").read_text(encoding="utf-8"))
    base["experimento"]["procesos"] = smoke["experimento"].pop("procesos")
    (configs / "default.yaml").write_text(yaml.safe_dump(base, allow_unicode=True),
                                          encoding="utf-8")
    ruta = configs / "entornos" / "cartpole.yaml"
    perfil = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    ruta.write_text(yaml.safe_dump(_mezclar(perfil, smoke), allow_unicode=True),
                    encoding="utf-8")
    return str(configs / "default.yaml")


def test_datos_propios_ejecutan_el_experimento_sin_los_congelados(tmp_path):
    base = _configs_pequenas(tmp_path)
    experto, datos = tmp_path / "experto", tmp_path / "datos"
    argumentos = ("--config", base, "--datos-propios", "--sin-wandb",
                  "--experto", str(experto), "--datos", str(datos))
    primero = _ejecutar(*argumentos, "--salida", str(tmp_path / "run1"))
    assert primero.returncode == 0, primero.stderr
    assert f"datos propios: experto generado en {experto}" in primero.stdout
    assert f"datos propios: demostraciones generado en {datos}" in primero.stdout
    assert "no son las congeladas" in primero.stdout
    assert primero.stdout.count("retorno_medio ") == 6
    segundo = _ejecutar(*argumentos, "--salida", str(tmp_path / "run2"))
    assert segundo.returncode == 0, segundo.stderr
    assert f"datos propios: experto reutilizado en {experto}" in segundo.stdout
    assert f"datos propios: demostraciones reutilizado en {datos}" in segundo.stdout
    for run in ("run1", "run2"):
        guardado = json.loads((tmp_path / run / "evaluacion.json").read_text(encoding="utf-8"))
        assert guardado["origen_datos"] == "propios"
    # Mismos datos y semillas: mismos retornos.
    retornos = [[f["retornos"] for f in json.loads(
        (tmp_path / run / "evaluacion.json").read_text(encoding="utf-8"))["resultados"]]
        for run in ("run1", "run2")]
    assert retornos[0] == retornos[1]
    # --solo-evaluar con --datos-propios usa ese experto.
    reevaluar = _ejecutar("--config", base, "--datos-propios", "--sin-wandb", "--experto",
                          str(experto), "--solo-evaluar", "--salida", str(tmp_path / "run1"))
    assert reevaluar.returncode == 0, reevaluar.stderr


def test_datos_propios_no_tocan_los_datos_del_repositorio(tmp_path):
    antes = {nombre: _archivos(RAIZ / nombre) for nombre in ("checkpoints", "data")}
    base = _configs_pequenas(tmp_path)
    resultado = _ejecutar("--config", base, "--datos-propios", "--sin-wandb", "--experto",
                          str(tmp_path / "e"), "--datos", str(tmp_path / "d"), "--salida",
                          str(tmp_path / "run"))
    assert resultado.returncode == 0, resultado.stderr
    assert {nombre: _archivos(RAIZ / nombre) for nombre in antes} == antes


def test_datos_propios_y_descargar_a_la_vez_salen_con_2(tmp_path):
    resultado = _ejecutar("--datos-propios", "--descargar", "--sin-wandb", "--experto",
                          str(tmp_path / "e"), "--datos", str(tmp_path / "d"))
    assert resultado.returncode == 2
    assert "no se pueden usar juntos" in resultado.stderr
    assert not (tmp_path / "e").exists() and not (tmp_path / "d").exists()


def test_datos_propios_sin_su_experto_salen_con_2(tmp_path):
    base = _configs_pequenas(tmp_path)
    datos = tmp_path / "datos"
    datos.mkdir()
    (datos / "demostraciones.npz").write_bytes(b"de otro experto")
    resultado = _ejecutar("--config", base, "--datos-propios", "--sin-wandb", "--experto",
                          str(tmp_path / "experto"), "--datos", str(datos))
    assert resultado.returncode == 2
    assert "falta su experto" in resultado.stderr


def _salida_con(metodo: str):
    """Prepara una salida que ya tiene resultados de ese método."""
    def preparar(tmp_path: Path) -> Path:
        salida = tmp_path / "run"
        (salida / metodo).mkdir(parents=True)
        (salida / metodo / "algo.txt").write_text("de otra ejecución", encoding="utf-8")
        return salida
    return preparar


def _salida_con_evaluacion(tmp_path: Path) -> Path:
    """Una salida que ya tiene evaluacion.json."""
    salida = tmp_path / "run"
    salida.mkdir()
    (salida / "evaluacion.json").write_text("{}", encoding="utf-8")
    return salida


def _evaluacion_no_valida(tmp_path: Path) -> Path:
    """Una salida libre, con evaluacion.episodios 0 en el perfil copiado."""
    ruta = tmp_path / "configs" / "entornos" / "cartpole.yaml"
    perfil = yaml.safe_load(ruta.read_text(encoding="utf-8"))
    perfil.setdefault("evaluacion", {})["episodios"] = 0
    ruta.write_text(yaml.safe_dump(perfil, allow_unicode=True), encoding="utf-8")
    return tmp_path / "run"


@pytest.mark.parametrize("preparar,mensaje", [
    (_salida_con("bc"), "bc ya existe con contenido"),
    (_salida_con("gail"), "gail ya existe con contenido"),
    (_salida_con_evaluacion, "evaluacion.json ya existe"),
    (_evaluacion_no_valida, "episodios"),
])
def test_datos_propios_comprueban_salida_y_config_antes_de_generar(preparar, mensaje,
                                                                   tmp_path):
    # Regresión: entrenaba el experto (horas en MuJoCo) y fallaba después, al barrer o
    # al evaluar.
    base = _configs_pequenas(tmp_path)
    salida = preparar(tmp_path)
    experto, datos = tmp_path / "experto", tmp_path / "datos"
    resultado = _ejecutar("--config", base, "--datos-propios", "--sin-wandb", "--experto",
                          str(experto), "--datos", str(datos), "--salida", str(salida))
    assert resultado.returncode == 2, resultado.stderr
    assert mensaje in resultado.stderr
    assert not experto.exists() and not datos.exists()


@pytest.mark.parametrize("propios,esperado", [
    (True, Path("checkpoints/expertos/cartpole/propio")),
    (False, Path("checkpoints/expertos/cartpole/congelado")),
])
def test_solo_evaluar_usa_el_experto_propio_o_el_congelado(propios, esperado, tmp_path,
                                                           monkeypatch):
    """Sin --experto, --solo-evaluar toma el experto propio si se piden datos propios."""
    import run

    llamadas = []
    monkeypatch.setattr(run, "evaluar_carpeta", lambda cfg, carpeta, experto, grupo:
                        llamadas.append(experto) or {"resultados": [], "fallos": []})
    monkeypatch.setattr(sys, "argv", ["run.py", "--solo-evaluar", "--sin-wandb", "--salida",
                                       str(tmp_path), *(["--datos-propios"] if propios else [])])
    assert run.main() == 0
    assert llamadas == [esperado]


def test_datos_propios_se_generan_con_los_hilos_por_defecto_y_el_resto_con_uno(tmp_path,
                                                                                monkeypatch):
    """El experto propio se entrena como los congelados; BC, GAIL y evaluación, con uno."""
    import torch

    import run

    hilos = {}

    def preparar(cfg, datos, experto, grupo):
        hilos["datos"] = torch.get_num_threads()
        return {"experto_nuevo": False, "datos_nuevos": False, "huella_partidas": "0" * 64,
                "coincide_con_congelado": None}

    def experimento(cfg, datos, experto, salida, grupo, origen):
        hilos["experimento"] = torch.get_num_threads()
        return {"resultados": [], "fallos": []}

    monkeypatch.setattr(run, "preparar_datos_propios", preparar)
    monkeypatch.setattr(run, "ejecutar_experimento", experimento)
    monkeypatch.setattr(sys, "argv", ["run.py", "--datos-propios", "--sin-wandb", "--salida",
                                       str(tmp_path / "run")])
    antes = torch.get_num_threads()
    torch.set_num_threads(3)
    try:
        assert run.main() == 0
    finally:
        torch.set_num_threads(antes)
    assert hilos == {"datos": 3, "experimento": 1}
