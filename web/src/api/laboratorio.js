/**
 * Cliente de «Jugar tú» y «Ver agente» (src/app/rutas_laboratorio.py; los modelos, en
 * src/app/contrato.py y en /docs).
 *
 * - GET    /api/laboratorio/{entorno}   ConfiguracionJuego: fps, si se juega a mano,
 *   partidas por defecto y máximas y semilla por defecto.
 * - GET    /api/biblioteca/modelos?entorno=   de donde salen los expertos que se pueden ver.
 * - POST   /api/sesiones {entorno, modo, partidas?, experto?, semilla?, vista?} → TrabajoApi
 *   de tipo sesion, con los valores efectivos en argumentos (entorno, modo, partidas,
 *   experto, semilla, vista, fps). Sin hueco libre responde 503: la sesión no espera.
 * - POST   /api/sesiones/{id}/guardar {nombre, partidas: [índices]} → ResultadoGuardado.
 *   Partidas enteras; 409 si la sesión sigue en marcha, se canceló o ya se guardó.
 * - DELETE /api/sesiones/{id}   la descarta (si sigue en marcha, la cancela).
 *
 * La sesión se sigue con el protocolo único de trabajos (./trabajos.js): progreso
 * {partida (desde 1), paso, retorno, esperando}, con su imagen antes si hay vista; el
 * evento partida_terminada {partida: {indice, pasos, retorno, semilla}} y, al terminar, el
 * último estado con resultado {partidas}. Al reconectar, el historial trae solo el último
 * progreso y todas las partidas terminadas en sus eventos. Órdenes: accion (la tecla
 * mantenida o null), empezar (cualquier tecla: cada partida a mano espera a empezar) y
 * finalizar. Cerrar la última conexión sin finalizar descarta la sesión.
 */

import { crearClienteHttp } from './http.js';
import { crearApiTrabajos } from './trabajos.js';

/** Modos de una sesión. */
export const MODOS = Object.freeze({ MANUAL: 'manual', EXPERTO: 'experto' });

/** Los expertos de una lista de modelos de la biblioteca. */
export const soloExpertos = (modelos) => modelos.filter((m) => m.tipo === 'experto');

/** Evento propio de las sesiones: acaba una partida. */
export const PARTIDA_TERMINADA = 'partida_terminada';

/**
 * @typedef {object} ConfiguracionJuego ConfiguracionJuegoApi de src/app/contrato.py.
 * @property {string} entorno
 * @property {number} fps Imágenes por segundo (render_fps del entorno: velocidad ×1).
 * @property {boolean} jugar_a_mano
 * @property {number} partidas_experto Partidas por defecto al grabar con el experto.
 * @property {number} partidas_maximas Máximo de partidas por sesión (y por comparación).
 * @property {number} semilla Semilla por defecto de las partidas.
 */

/**
 * @typedef {object} EstadoJuego ProgresoSesionApi de src/app/contrato.py.
 * @property {number} partida Número de la partida en curso, desde 1.
 * @property {number} paso Pasos jugados en la partida en curso.
 * @property {number} retorno Recompensa acumulada en la partida en curso.
 * @property {boolean} esperando Parada esperando una tecla: con paso 0, al empezar la
 *   partida (cualquier tecla); con más, CartPole sin ninguna tecla pulsada.
 */

/**
 * @typedef {object} Partida PartidaApi de src/app/contrato.py.
 * @property {number} indice Posición en la sesión, desde 0.
 * @property {number} pasos Pasos (pares) de la partida.
 * @property {number} retorno Recompensa total.
 * @property {number} semilla Semilla con la que empezó.
 */

/**
 * @typedef {object} ResultadoGuardado ResultadoGuardadoApi de src/app/contrato.py.
 * @property {string} id Id del conjunto en la biblioteca.
 * @property {string} nombre
 * @property {number} partidas Partidas guardadas.
 * @property {number} pares Pares guardados.
 */

/**
 * @typedef {object} ApiLaboratorio
 * @property {(entorno: string) => Promise<ConfiguracionJuego>} configuracion
 * @property {(entorno: string) => Promise<import('./biblioteca.js').ElementoBiblioteca[]>} expertos
 *   Expertos del entorno en la biblioteca (también los no válidos, con su motivo).
 * @property {(datos: {entorno: string, modo: string, partidas?: number, experto?: string,
 *   semilla?: number, vista?: boolean}) => Promise<import('./trabajos.js').Trabajo>} crearSesion
 * @property {(id: string, callbacks: import('./trabajos.js').CallbacksTrabajo)
 *   => import('./trabajos.js').ConexionTrabajo} seguir Órdenes con ordenar: {tipo: 'accion',
 *   accion}, {tipo: 'empezar'} y {tipo: 'finalizar'}.
 * @property {(id: string, datos: {nombre: string, partidas: number[]})
 *   => Promise<ResultadoGuardado>} guardar
 * @property {(id: string, opciones?: {alSalir?: boolean}) => Promise<void>} descartar Con
 *   alSalir, la petición sigue aunque se cierre la página.
 */

/**
 * Crea la API del laboratorio sobre el backend real.
 *
 * @param {object} [opciones]
 * @param {import('./http.js').ClienteHttp} [opciones.http] Cliente HTTP.
 * @param {import('./trabajos.js').ApiTrabajos} [opciones.trabajos] Cliente de trabajos (los
 *   tests pasan uno con un WebSocket simulado).
 * @returns {ApiLaboratorio}
 */
export function crearApiLaboratorio({ http = crearClienteHttp(), trabajos = crearApiTrabajos({ http }) } = {}) {
  const ruta = (id) => `/sesiones/${encodeURIComponent(id)}`;
  return {
    configuracion: (entorno) => http.obtener(`/laboratorio/${encodeURIComponent(entorno)}`),
    expertos: async (entorno) => soloExpertos(await http.obtener('/biblioteca/modelos', { parametros: { entorno } })),
    crearSesion: (datos) => http.enviar('/sesiones', datos),
    seguir: (id, callbacks) => trabajos.seguir(id, callbacks),
    guardar: (id, datos) => http.enviar(`${ruta(id)}/guardar`, datos),
    descartar: async (id, { alSalir = false } = {}) => {
      await (alSalir ? http.borrar(ruta(id), { alSalir }) : http.borrar(ruta(id)));
    },
  };
}
