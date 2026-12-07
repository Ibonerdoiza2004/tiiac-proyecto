import { useCallback, useEffect, useRef, useState } from 'react';

import { ErrorApi } from '../api/http.js';
import { PARTIDA_TERMINADA } from '../api/laboratorio.js';
import { ESTADOS_FINALES, ESTADOS_TRABAJO } from '../api/trabajos.js';
import { ESTADOS_CONEXION } from '../api/websocket.js';

/** Fases de una sesión de juego. */
export const FASES = Object.freeze({
  INACTIVA: 'inactiva',
  PREPARANDO: 'preparando',
  JUGANDO: 'jugando',
  TERMINANDO: 'terminando',
  REVISION: 'revision',
  GUARDANDO: 'guardando',
  GUARDADA: 'guardada',
});

/** Fases en las que hay una sesión abierta y no se debe cambiar de entorno. */
export const FASES_OCUPADAS = Object.freeze(new Set([FASES.PREPARANDO, FASES.JUGANDO,
  FASES.TERMINANDO, FASES.REVISION, FASES.GUARDANDO]));

/**
 * Milisegundos que se espera el estado final tras pedir finalizar. Hace falta además de
 * vigilar el cierre: un servidor colgado o una red cortada no siempre cierran el WebSocket.
 */
export const ESPERA_FIN_MS = 10_000;

const NO_GUARDADAS = 'Las partidas de esta sesión no se han guardado.';
const CONEXION_PERDIDA = `Se perdió la conexión con el servidor. ${NO_GUARDADAS}`;
const FIN_SIN_RESPUESTA = `El servidor no respondió al finalizar. ${NO_GUARDADAS}`;
const AUN_CONECTANDO = 'Todavía se está conectando con el servidor: vuelve a intentarlo en un momento.';
const OCUPADO = 'El servidor está ocupado con otros trabajos: prueba en un rato.';
const SIN_PARTIDAS = 'La sesión terminó sin ninguna partida completa: no hay nada que guardar.';
const CANCELADA = `La sesión se canceló. ${NO_GUARDADAS}`;
// Lo que pasó porque el usuario lo pidió o es pasajero: se muestra como aviso, no como error.
const AVISOS = new Set([SIN_PARTIDAS, CANCELADA, AUN_CONECTANDO]);

/** Estado antes del primer progreso. */
export const ESTADO_INICIAL = Object.freeze({ partida: 1, paso: 0, retorno: 0, esperando: false });

const mensajeDe = (error) => (error instanceof Error ? error.message : String(error));
const sinPunto = (texto) => texto.replace(/[.\s]+$/, '');

/** Por qué se perdió la sesión: el error del servidor si avisó antes de cerrar. */
const motivoCierre = (cierre) => (cierre?.error ? `${sinPunto(cierre.error)}. ${NO_GUARDADAS}` : CONEXION_PERDIDA);

/** Añade una partida terminada si no estaba (el historial y el directo pueden repetirla). */
const conPartida = (partidas, partida) => (partida && !partidas.some((p) => p.indice === partida.indice)
  ? [...partidas, partida].sort((a, b) => a.indice - b.indice) : partidas);

/**
 * Sesión de «Jugar tú» o «Ver agente» con el protocolo único de trabajos: la crea, la
 * sigue por /api/trabajos/{id} (imágenes, progreso y partidas terminadas), la termina y
 * guarda o descarta sus partidas.
 *
 * Una sesión vive mientras la sigue alguna pestaña: si la conexión se cierra antes del
 * estado final, o este no llega en ESPERA_FIN_MS tras finalizar, la sesión se da por
 * perdida y vuelve a INACTIVA con un error.
 *
 * @param {import('../api/laboratorio.js').ApiLaboratorio} api
 * @returns {object} Estado de la sesión (fase, sesion, estado, imagen, partidas,
 *   terminadas, error, aviso, guardado) y acciones (iniciar, enviarAccion, empezar, finalizar,
 *   guardar y descartar).
 */
export default function useSesionJuego(api) {
  const [fase, setFase] = useState(FASES.INACTIVA);
  const [sesion, setSesion] = useState(null);
  const [estado, setEstado] = useState(ESTADO_INICIAL);
  const [imagen, setImagen] = useState(null);
  const [terminadas, setTerminadas] = useState([]);
  const [partidas, setPartidas] = useState([]);
  const [error, setError] = useState(null);
  const [guardado, setGuardado] = useState(null);
  const conexion = useRef(null);
  const ultimo = useRef(null);
  const esperaFin = useRef(null);
  const montado = useRef(true);

  const cerrarConexion = useCallback(() => {
    clearTimeout(esperaFin.current);
    conexion.current?.cerrar();
    conexion.current = null;
  }, []);

  const abandonar = useCallback((motivo) => {
    cerrarConexion();
    setFase(FASES.INACTIVA);
    setError(motivo);
  }, [cerrarConexion]);

  useEffect(() => {
    montado.current = true;
    return () => {
      montado.current = false;
      cerrarConexion();
    };
  }, [cerrarConexion]);

  // Con partidas por revisar, salir de la página pide confirmación y, si se sale, descarta
  // la sesión en el servidor (si no, sus partidas esperarían hasta reiniciar la API).
  // Desmontar el panel en la revisión también la descarta.
  const enRevision = useRef(null);
  enRevision.current = fase === FASES.REVISION ? sesion?.id ?? null : null;
  useEffect(() => {
    if (fase !== FASES.REVISION || !sesion) {
      return undefined;
    }
    const avisar = (evento) => {
      evento.preventDefault();
      evento.returnValue = '';
    };
    const salir = () => {
      api.descartar(sesion.id, { alSalir: true }).catch(() => {});
    };
    window.addEventListener('beforeunload', avisar);
    window.addEventListener('pagehide', salir);
    return () => {
      window.removeEventListener('beforeunload', avisar);
      window.removeEventListener('pagehide', salir);
    };
  }, [api, fase, sesion]);
  useEffect(() => () => {
    if (enRevision.current) {
      api.descartar(enRevision.current, { alSalir: true }).catch(() => {});
    }
  }, [api]);

  const alTerminar = useCallback((trabajo) => {
    clearTimeout(esperaFin.current);
    if (trabajo.estado === ESTADOS_TRABAJO.TERMINADO) {
      const todas = trabajo.resultado?.partidas ?? [];
      setPartidas(todas);
      setFase(todas.length ? FASES.REVISION : FASES.INACTIVA);
      setError(todas.length ? null : SIN_PARTIDAS);
    } else {
      setFase(FASES.INACTIVA);
      setError(trabajo.estado === ESTADOS_TRABAJO.CANCELADO ? CANCELADA
        : `${trabajo.error ? `${sinPunto(trabajo.error)}. ` : 'La sesión falló. '}${NO_GUARDADAS}`);
    }
  }, []);

  const iniciar = useCallback(async ({ entorno, modo, partidas: pedidas, vista, experto, semilla }) => {
    cerrarConexion();
    setFase(FASES.PREPARANDO);
    setError(null);
    setGuardado(null);
    setImagen(null);
    setEstado(ESTADO_INICIAL);
    setTerminadas([]);
    setPartidas([]);
    ultimo.current = null;
    let nueva;
    try {
      nueva = await api.crearSesion({ entorno, modo, ...(pedidas ? { partidas: pedidas } : {}),
        ...(experto ? { experto } : {}), ...(semilla === undefined ? {} : { semilla }),
        ...(vista === undefined ? {} : { vista }) });
    } catch (e) {
      if (montado.current) {
        setFase(FASES.INACTIVA);
        setError(e instanceof ErrorApi && e.estado === 503 ? OCUPADO : mensajeDe(e));
      }
      return;
    }
    if (!montado.current) {
      return;
    }
    setSesion(nueva);
    setFase(FASES.JUGANDO);
    // El cliente avisa de «conectando» dentro de esta llamada, cuando propia aún es null.
    let propia = null;
    propia = api.seguir(nueva.id, {
      alEstado: (trabajo) => {
        ultimo.current = trabajo;
        setSesion(trabajo);
        if (ESTADOS_FINALES.has(trabajo.estado)) {
          alTerminar(trabajo);
        }
      },
      alHistorial: ({ progreso, eventos }) => {
        setEstado(progreso.at(-1) ?? ESTADO_INICIAL);
        setTerminadas(eventos.filter((e) => e.tipo === PARTIDA_TERMINADA)
          .reduce((todas, e) => conPartida(todas, e.partida), []));
      },
      alProgreso: (medidas) => setEstado(medidas),
      alEvento: (evento) => {
        if (evento.tipo === PARTIDA_TERMINADA) {
          setTerminadas((anteriores) => conPartida(anteriores, evento.partida));
        }
      },
      alImagen: setImagen,
      alError: (e) => setError(mensajeDe(e)),
      // El servidor cierra tras el estado final; cerrar antes es perder la sesión.
      alCambiarEstado: (estadoConexion, cierre) => {
        if (estadoConexion !== ESTADOS_CONEXION.CERRADA || conexion.current !== propia) {
          return;
        }
        if (ESTADOS_FINALES.has(ultimo.current?.estado)) {
          conexion.current = null;
        } else {
          abandonar(motivoCierre(cierre));
        }
      },
    });
    conexion.current = propia;
  }, [abandonar, alTerminar, api, cerrarConexion]);

  const ordenar = useCallback((orden) => {
    if (!conexion.current) {
      return false;
    }
    if (conexion.current.ordenar(orden)) {
      return true;
    }
    // Aún conectando se puede reintentar; si no, la conexión se ha perdido.
    if (conexion.current.conectando?.()) {
      setError(AUN_CONECTANDO);
    } else {
      abandonar(CONEXION_PERDIDA);
    }
    return false;
  }, [abandonar]);

  const enviarAccion = useCallback((accion) => ordenar({ tipo: 'accion', accion }), [ordenar]);
  const empezar = useCallback(() => ordenar({ tipo: 'empezar' }), [ordenar]);

  const finalizar = useCallback(() => {
    setError(null);  // antes de enviar: la respuesta puede llegar dentro del envío
    if (!ordenar({ tipo: 'finalizar' }) || ESTADOS_FINALES.has(ultimo.current?.estado)) {
      return;
    }
    setFase(FASES.TERMINANDO);
    clearTimeout(esperaFin.current);
    esperaFin.current = setTimeout(() => abandonar(FIN_SIN_RESPUESTA), ESPERA_FIN_MS);
  }, [abandonar, ordenar]);

  // Tras guardar o descartar, la sesión ya no existe: los contadores y la vista vuelven a
  // como estaban antes de empezarla.
  const limpiar = useCallback(() => {
    setSesion(null);
    setEstado(ESTADO_INICIAL);
    setImagen(null);
    setTerminadas([]);
    setPartidas([]);
    ultimo.current = null;
  }, []);

  const guardar = useCallback(async (nombre, indices) => {
    setFase(FASES.GUARDANDO);
    setError(null);
    try {
      const resultado = await api.guardar(sesion.id, { nombre: nombre.trim(), partidas: indices });
      if (montado.current) {
        limpiar();
        setGuardado(resultado);
        setFase(FASES.GUARDADA);
      }
    } catch (e) {
      if (montado.current) {
        setFase(FASES.REVISION);
        setError(mensajeDe(e));
      }
    }
  }, [api, limpiar, sesion]);

  const descartar = useCallback(async () => {
    setError(null);
    try {
      await api.descartar(sesion.id);
      if (montado.current) {
        limpiar();
        setFase(FASES.INACTIVA);
      }
    } catch (e) {
      if (montado.current) {
        setError(mensajeDe(e));
      }
    }
  }, [api, limpiar, sesion]);

  return { fase, sesion, estado, imagen, terminadas, partidas, guardado,
    error: AVISOS.has(error) ? null : error, aviso: AVISOS.has(error) ? error : null,
    iniciar, enviarAccion, empezar, finalizar, guardar, descartar };
}
