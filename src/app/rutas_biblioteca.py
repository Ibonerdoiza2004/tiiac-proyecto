"""Rutas de la biblioteca: listar y consultar modelos y demostraciones, ver las partidas
de unas demostraciones y crear subconjuntos.

- ``GET /biblioteca/modelos?entorno=&tipo=``  Expertos, BC y GAIL.
- ``GET /biblioteca/demostraciones?entorno=``  Conjuntos y subconjuntos de demostraciones.
- ``GET /biblioteca/{id}``                     Un elemento cualquiera (404 si no existe).
- ``GET /biblioteca/{id}/partidas``            Las partidas de unas demostraciones, con
  su retorno y dónde van al entrenar (PartidaBibliotecaApi).
- ``POST /biblioteca/subconjuntos``            Crea un subconjunto (SubconjuntoCrear).

Los elementos que no se pueden leer salen con ``valido: false`` y el motivo, también
si sus metadatos no encajan con el modelo de la respuesta: un elemento raro nunca
convierte el listado en un error 500. Ni los errores ni el motivo de un elemento no
válido llevan la ruta de la biblioteca en el servidor (sin_ruta_biblioteca).
"""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, ValidationError

from src.app.contrato import (DemostracionApi, ElementoBibliotecaApi, PartidaBibliotecaApi,
                              SubconjuntoCrear)
from src.data.biblioteca import TIPOS_MODELO, Biblioteca
from src.utils.configuracion import TipoEntorno


def como_demostracion(elemento: dict[str, Any]) -> dict[str, Any]:
    """Pasa un elemento de demostraciones del índice a la forma de DemostracionApi."""
    detalles = elemento["detalles"]
    return {"id": elemento["id"], "entorno": elemento["entorno"], "nombre": elemento["nombre"],
            "tipo": detalles.get("tipo", "conjunto"), "partidas": detalles.get("partidas"),
            "pares": detalles.get("pares"), "fuente": elemento["fuente"],
            "origen": elemento["origen"], "valido": elemento["valido"],
            "motivo": elemento["motivo"]}


def como_respuesta(modelo: type[BaseModel], datos: dict[str, Any]) -> dict[str, Any]:
    """Los datos si encajan con el modelo de la respuesta; si no, el elemento como no válido.

    Se queda con el id, el entorno y el tipo, que salen de la carpeta, y pone a None lo
    que viene de los metadatos.

    Args:
        modelo: ElementoBibliotecaApi o DemostracionApi.
        datos: El elemento con la forma del modelo.

    Returns:
        Un diccionario que el modelo acepta.
    """
    try:
        return modelo.model_validate(datos).model_dump()
    except ValidationError as error:
        motivo = "; ".join(f"{'.'.join(map(str, e['loc']))}: {e['msg']}"
                           for e in error.errors())
        vacio = {campo: None for campo in modelo.model_fields}
        respaldo = {**vacio, "id": datos["id"], "entorno": datos["entorno"],
                    "nombre": datos["id"], "valido": False,
                    "motivo": f"metadatos con una forma no válida: {motivo}"}
        respaldo.update({k: datos[k] for k in ("tipo",) if k in vacio})
        if "detalles" in vacio:
            respaldo["detalles"] = {}
        return modelo.model_validate(respaldo).model_dump()


def sin_ruta_biblioteca(texto: str, biblioteca: Biblioteca) -> str:
    """Un mensaje sin la ruta de la biblioteca en el servidor: las rutas no salen de él.

    Args:
        texto: Mensaje de error.
        biblioteca: Índice de la biblioteca.

    Returns:
        El mensaje con la ruta absoluta de la raíz de la biblioteca (resuelta y tal como
        se configuró, si es absoluta) cambiada por ``<biblioteca>``. Una relativa no se
        cambia: no dice nada del servidor y sería la palabra «biblioteca» de cualquier
        mensaje.
    """
    rutas = {str(biblioteca.raiz.resolve())}
    if biblioteca.raiz.is_absolute():
        rutas.add(str(biblioteca.raiz))
    for ruta in sorted(rutas, key=len, reverse=True):
        texto = texto.replace(ruta, "<biblioteca>")
    return texto


def crear_router_biblioteca(biblioteca: Biblioteca) -> APIRouter:
    """Rutas de la biblioteca.

    Args:
        biblioteca: Índice de la biblioteca.

    Returns:
        Un router con las rutas bajo /biblioteca (se monta con el prefijo /api).
    """
    router = APIRouter(prefix="/biblioteca", tags=["biblioteca"])

    def publico(elemento: dict[str, Any]) -> dict[str, Any]:
        """El elemento del índice con su motivo sin la ruta de la biblioteca."""
        if not elemento.get("motivo"):
            return elemento
        return {**elemento, "motivo": sin_ruta_biblioteca(elemento["motivo"], biblioteca)}

    @router.get("/modelos", response_model=list[ElementoBibliotecaApi])
    def modelos(entorno: TipoEntorno | None = None,
                tipo: Literal["experto", "bc", "gail"] | None = None) -> list[dict[str, Any]]:
        """Expertos, BC y GAIL, por entorno, tipo y fecha; con filtros opcionales."""
        tipos = (tipo,) if tipo else TIPOS_MODELO
        return [como_respuesta(ElementoBibliotecaApi, publico(e))
                for e in biblioteca.listar(entorno.value if entorno else None, tipos)]

    @router.get("/demostraciones", response_model=list[DemostracionApi])
    def demostraciones(entorno: TipoEntorno | None = None) -> list[dict[str, Any]]:
        """Conjuntos de demostraciones, con su número de partidas y de pares."""
        return [como_respuesta(DemostracionApi, como_demostracion(publico(e))) for e in
                biblioteca.listar(entorno.value if entorno else None, ("demostraciones",))]

    def no_valida(error: Exception) -> HTTPException:
        """Error 422 con el motivo, sin rutas del servidor."""
        return HTTPException(status_code=422, detail=sin_ruta_biblioteca(str(error), biblioteca))

    @router.post("/subconjuntos", response_model=ElementoBibliotecaApi, status_code=201)
    def crear_subconjunto(peticion: SubconjuntoCrear) -> dict[str, Any]:
        """Crea un subconjunto con esas partidas, enteras, de un conjunto válido.

        No de otro subconjunto. Con las mismas partidas que otro subconjunto se crea uno
        nuevo, con su nombre. Responde con el elemento nuevo; 422 si el conjunto no
        existe o no vale, o las partidas no son suyas.
        """
        # Al pedirlo: carga NumPy y PyTorch, que la API no necesita para arrancar.
        from src.data.seleccion import crear_subconjunto as crear  # noqa: PLC0415

        try:
            ficha = crear(biblioteca, peticion.conjunto, peticion.partidas,
                          peticion.nombre.strip())
        except ValueError as error:
            raise no_valida(error) from error
        return como_respuesta(ElementoBibliotecaApi, publico(biblioteca.obtener(ficha["id"])))

    @router.get("/{id_elemento}/partidas", response_model=list[PartidaBibliotecaApi])
    def partidas(id_elemento: str) -> list[dict[str, Any]]:
        """Las partidas de un conjunto o subconjunto, en orden de id_episodio.

        Con su retorno y, en un conjunto con splits, si son de train o de validación y su
        posición en train: con N partidas, BC y GAIL usan las N primeras. 404 si no
        existe; 422 si no son demostraciones o no son válidas.
        """
        from src.data.seleccion import partidas_de  # noqa: PLC0415

        try:
            return partidas_de(biblioteca, id_elemento)
        except KeyError:
            raise HTTPException(status_code=404,
                                detail=f"No existe el elemento {id_elemento}") from None
        except ValueError as error:
            raise no_valida(error) from error

    @router.get("/{id_elemento}", response_model=ElementoBibliotecaApi)
    def elemento(id_elemento: str) -> dict[str, Any]:
        """Un modelo o unas demostraciones por su id."""
        try:
            return como_respuesta(ElementoBibliotecaApi, publico(biblioteca.obtener(id_elemento)))
        except KeyError:
            raise HTTPException(status_code=404,
                                detail=f"No existe el elemento {id_elemento}") from None

    return router
