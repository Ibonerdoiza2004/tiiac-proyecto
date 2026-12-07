import { useCallback, useEffect, useRef, useState } from 'react';

import { CLAVES_POSICION } from '../api/entrenamiento.js';
import { CIERRE_NO_EXISTE, ESTADOS_FINALES, ESTADOS_TRABAJO } from '../api/trabajos.js';
import { ESTADOS_CONEXION } from '../api/websocket.js';
import { agregarProgreso } from './curvas.js';

/** Fases de un entrenamiento en la interfaz. */
export const FASES_ENTRENO = Object.freeze({
  INACTIVO: 'inactivo',
  PREPARANDO: 'preparando',
  ENTRENANDO: 'entrenando',
  TERMINANDO: 'terminando',
  TERMINADO: 'terminado',
  DESCONECTADO: 'desconectado',
});

/** Fases con un entrenamiento abierto, en las que no se debe cambiar de entorno. */
export const FASES_ENTRENO_OCUPADAS = Object.freeze(new Set([FASES_ENTRENO.PREPARANDO,
  FASES_ENTRENO.ENTRENANDO, FASES_ENTRENO.TERMINANDO]));

/** Milisegundos que se espera la respuesta al crear o reanudar el entrenamiento. */
export const ESPERA_CREAR_MS = 15_000;

/**
 * Milisegundos que se espera el estado final tras finalizar: el servidor tiene que parar y
 * guardar el modelo, así que se le da más margen que a una sesión de juego.
 */
export const ESPERA_FIN_ENTRENO_MS = 60_000;

const CONEXION_PERDIDA = 'Se perdió la conexión con el servidor. El entrenamiento puede seguir allí: reconecta para verlo.';
const FIN_SIN_RESPUESTA = 'El servidor no confirmó el final del entrenamiento. Reconecta para ver cómo va.';
const CREAR_SIN_RESPUESTA = 'El servidor no respondió al crear el entrenamiento.';
const AUN_CONECTANDO = 'Todavía se está conectando con el servidor: vuelve a intentarlo en un momento.';
const NO_EXISTE = 'El servidor ya no tiene este entrenamiento (quizá se reinició). Si se cortó, aparece en «Entrenamientos cortados».';
const CANCELADO = 'Entrenamiento cancelado: no se ha guardado nada.';
// Lo que pasó porque el usuario lo pidió o es pasajero: se muestra como aviso, no como error.
const AVISOS = new Set([CANCELADO, AUN_CONECTANDO]);
const FALLIDO = 'El entrenamiento falló. Lo entrenado hasta el último checkpoint aparece en «Entrenamientos cortados».';

const mensajeDe = (error) => (error instanceof Error ? error.message : String(error));

/**
 * Las medidas de un progreso que se dibujan: sin las claves que solo dicen en qué punto va
 * (paso, iteracion, epoca y los contadores trpo/pasos, evaluacion/pasos o
 * evaluacion/iteracion), que darían una recta.
 */
export function medidasDe(progreso) {
  return Object.fromEntries(Object.entries(progreso ?? {})
    .filter(([clave]) => !CLAVES_POSICION.has(clave) && !/\/(pasos|iteracion)$/.test(clave)));
}

/** Series de las curvas desde una lista de progresos (el historial al conectar). */
const seriesDe = (progresos) => progresos.reduce(
  (series, p) => agregarProgreso(series, { paso: p.paso, medidas: medidasDe(p) }), {});

/**
 * Un entrenamiento de experto, BC o GAIL con el protocolo único de trabajos: lo crea (o
 * reanuda uno cortado), lo sigue por /api/trabajos/{id} y lo pausa, reanuda, cancela,
 * finaliza o cambia la vista.
 *
 * El entrenamiento corre en el servidor: si se pierde la conexión, si el final no llega en
 * ESPERA_FIN_ENTRENO_MS tras finalizar o si se cierra la página, sigue allí. La fase pasa
 * a DESCONECTADO (no bloquea la interfaz) y reconectar trae todo el historial. Si crear no
 * responde en ESPERA_CREAR_MS, vuelve a INACTIVO con un error.
 *
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} api
 * @returns {object} Estado (fase, trabajo, estado, pausado, pendiente, duracion, paso,
 *   series, imagen, vista, resultado, error, aviso) y acciones (iniciar, reanudarCortado, ver,
 *   reconectar, pausar, reanudar, cancelar, cambiarVista, finalizar, nuevo).
 */
export default function useEntrenamiento(api) {
  const [fase, setFase] = useState(FASES_ENTRENO.INACTIVO);
  const [trabajo, setTrabajo] = useState(null);
  const [pendiente, setPendiente] = useState(null);
  const [duracion, setDuracion] = useState(null);
  const [paso, setPaso] = useState(0);
  const [series, setSeries] = useState({});
  const [imagen, setImagen] = useState(null);
  const [vista, setVista] = useState(false);
  const [resultado, setResultado] = useState(null);
  const [error, setError] = useState(null);
  const conexion = useRef(null);
  const ultimo = useRef(null);
  const esperaFin = useRef(null);
  const vistaActiva = useRef(false);
  const montado = useRef(true);

  const cerrarConexion = useCallback(() => {
    clearTimeout(esperaFin.current);
    conexion.current?.cerrar();
    conexion.current = null;
  }, []);

  const desconectar = useCallback((motivo, nuevaFase = FASES_ENTRENO.DESCONECTADO) => {
    cerrarConexion();
    setPendiente(null);
    setFase(nuevaFase);
    setError(motivo);
  }, [cerrarConexion]);

  useEffect(() => {
    montado.current = true;
    return () => {
      montado.current = false;
      cerrarConexion();
    };
  }, [cerrarConexion]);

  const seguir = useCallback((id) => {
    cerrarConexion();
    setFase(FASES_ENTRENO.ENTRENANDO);
    setPendiente(null);
    setImagen(null);
    ultimo.current = null;
    // El cliente avisa de «conectando» dentro de esta llamada, cuando propia aún es null:
    // un cierre solo cuenta si es de la conexión actual.
    let propia = null;
    propia = api.seguir(id, {
      alEstado: (nuevo) => {
        ultimo.current = nuevo;
        setTrabajo(nuevo);
        setPendiente(null);
        if (!ESTADOS_FINALES.has(nuevo.estado)) {
          setError(null);
          return;
        }
        clearTimeout(esperaFin.current);
        setFase(FASES_ENTRENO.TERMINADO);
        if (nuevo.estado === ESTADOS_TRABAJO.TERMINADO) {
          setResultado(nuevo.resultado);
          setError(null);
        } else {
          setError(nuevo.estado === ESTADOS_TRABAJO.CANCELADO ? CANCELADO
            : `${nuevo.error ? `${nuevo.error.replace(/[.\s]+$/, '')}. ` : ''}${FALLIDO}`);
        }
      },
      alHistorial: ({ progreso }) => {
        setSeries(seriesDe(progreso));
        setPaso(progreso.at(-1)?.paso ?? 0);
      },
      alProgreso: (medidas) => {
        if (Number.isFinite(medidas.paso)) {
          setPaso(medidas.paso);
        }
        setSeries((anteriores) => agregarProgreso(anteriores, { paso: medidas.paso, medidas: medidasDe(medidas) }));
      },
      alImagen: (nueva) => {
        if (vistaActiva.current) {
          setImagen(nueva);
        }
      },
      alError: (e) => setError(mensajeDe(e)),
      // El servidor cierra tras el estado final; cerrar antes es perder la conexión.
      alCambiarEstado: (estadoConexion, cierre) => {
        if (estadoConexion !== ESTADOS_CONEXION.CERRADA || conexion.current !== propia) {
          return;
        }
        if (cierre?.codigo === CIERRE_NO_EXISTE) {
          desconectar(NO_EXISTE, FASES_ENTRENO.TERMINADO);
        } else if (!ESTADOS_FINALES.has(ultimo.current?.estado)) {
          desconectar(cierre?.error ? `${cierre.error.replace(/[.\s]+$/, '')}. ${CONEXION_PERDIDA}`
            : CONEXION_PERDIDA);
        } else {
          conexion.current = null;
        }
      },
    });
    conexion.current = propia;
  }, [api, cerrarConexion, desconectar]);

  /** Crea (o reanuda) con la petición dada y lo sigue. */
  const empezar = useCallback(async (pedir, { duracion: total, vista: conVista }) => {
    cerrarConexion();
    setFase(FASES_ENTRENO.PREPARANDO);
    setError(null);
    setResultado(null);
    setTrabajo(null);
    setSeries({});
    setPaso(0);
    setImagen(null);
    setPendiente(null);
    setDuracion(total ?? null);
    const control = new AbortController();
    const espera = setTimeout(() => control.abort(), ESPERA_CREAR_MS);
    let nuevo;
    try {
      nuevo = await pedir(control.signal);
    } catch (e) {
      if (montado.current) {
        setFase(FASES_ENTRENO.INACTIVO);
        setError(control.signal.aborted ? CREAR_SIN_RESPUESTA : mensajeDe(e));
      }
      return;
    } finally {
      clearTimeout(espera);
    }
    if (!montado.current) {
      return;
    }
    vistaActiva.current = Boolean(conVista ?? nuevo.argumentos?.vista);
    setVista(vistaActiva.current);
    setTrabajo(nuevo);
    seguir(nuevo.id);
  }, [cerrarConexion, seguir]);

  const iniciar = useCallback((peticion, opciones = {}) => empezar(
    (senal) => api.crear(peticion, { senal }), { ...opciones, vista: peticion.vista }), [api, empezar]);

  const reanudarCortado = useCallback((id, datos = {}, opciones = {}) => empezar(
    (senal) => api.reanudar(id, datos, { senal }), { ...opciones, vista: datos.vista }), [api, empezar]);

  /** Vuelve a seguir un entrenamiento que ya estaba en el servidor (de la lista «En marcha»). */
  const ver = useCallback((existente, { duracion: total } = {}) => {
    cerrarConexion();
    setError(null);
    setResultado(null);
    setSeries({});
    setPaso(0);
    setImagen(null);
    setPendiente(null);
    setDuracion(total ?? null);
    // La vista con la que se creó o reanudó; si se cambió después, se puede volver a cambiar.
    vistaActiva.current = Boolean(existente.argumentos?.vista);
    setVista(vistaActiva.current);
    setTrabajo(existente);
    seguir(existente.id);
  }, [cerrarConexion, seguir]);

  const reconectar = useCallback(() => {
    if (trabajo) {
      setError(null);
      seguir(trabajo.id);
    }
  }, [seguir, trabajo]);

  const ordenar = useCallback((enviar, alEnviar) => {
    if (!conexion.current) {
      return;
    }
    // El aviso anterior se quita antes: la respuesta puede llegar dentro del envío.
    setError(null);
    if (!enviar(conexion.current)) {
      // Aún conectando se puede reintentar; si no, la conexión se ha perdido.
      if (conexion.current.conectando?.()) {
        setError(AUN_CONECTANDO);
      } else {
        desconectar(CONEXION_PERDIDA);
      }
      return;
    }
    alEnviar?.();
  }, [desconectar]);

  // El estado nuevo llega por el WebSocket; mientras, el botón no repite la orden. Si ya
  // llegó durante el envío (el simulado responde dentro), no hay nada que esperar.
  const conPendiente = (orden, estadoEsperado) => () => {
    if (ultimo.current?.estado !== estadoEsperado) {
      setPendiente(orden);
    }
  };
  const pausar = useCallback(() => ordenar((c) => c.pausar(),
    conPendiente('pausar', ESTADOS_TRABAJO.PAUSADO)), [ordenar]);
  const reanudar = useCallback(() => ordenar((c) => c.reanudar(),
    conPendiente('reanudar', ESTADOS_TRABAJO.EN_MARCHA)), [ordenar]);
  const cancelar = useCallback(() => ordenar((c) => c.cancelar()), [ordenar]);

  const cambiarVista = useCallback((activa) => ordenar((c) => c.ordenar({ tipo: 'vista', activa }), () => {
    vistaActiva.current = activa;
    setVista(activa);
    if (!activa) {
      setImagen(null);
    }
  }), [ordenar]);

  const finalizar = useCallback(() => ordenar((c) => c.ordenar({ tipo: 'finalizar' }), () => {
    if (ESTADOS_FINALES.has(ultimo.current?.estado)) {
      return;
    }
    setFase(FASES_ENTRENO.TERMINANDO);
    clearTimeout(esperaFin.current);
    esperaFin.current = setTimeout(() => desconectar(FIN_SIN_RESPUESTA), ESPERA_FIN_ENTRENO_MS);
  }), [desconectar, ordenar]);

  const nuevo = useCallback(() => {
    cerrarConexion();
    setFase(FASES_ENTRENO.INACTIVO);
    setTrabajo(null);
    setError(null);
    setResultado(null);
    setSeries({});
    setImagen(null);
    setPaso(0);
    setDuracion(null);
  }, [cerrarConexion]);

  const estado = trabajo?.estado ?? null;
  return { fase, trabajo, estado, pausado: estado === ESTADOS_TRABAJO.PAUSADO, pendiente, duracion,
    paso, series, imagen, vista, resultado,
    error: AVISOS.has(error) ? null : error, aviso: AVISOS.has(error) ? error : null,
    iniciar, reanudarCortado, ver, reconectar, pausar, reanudar, cancelar, cambiarVista, finalizar, nuevo };
}
