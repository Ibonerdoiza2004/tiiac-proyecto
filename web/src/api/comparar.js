/**
 * Cliente de la pestaña Comparar (src/app/rutas_comparar.py; los modelos, en
 * src/app/contrato.py y en /docs).
 *
 * - GET  /api/biblioteca/modelos?entorno=   modelos con su historial de entrenamiento.
 * - GET  /api/laboratorio/{entorno}   partidas_maximas: el máximo de partidas por modelo.
 * - GET  /api/trabajos?tipo=comparacion   las comparaciones anteriores.
 * - POST /api/comparaciones {entorno, modelos, aleatorio, partidas?, vista} → TrabajoApi de
 *   tipo comparacion, con los valores efectivos en argumentos (entorno, modelos, aleatorio,
 *   partidas, semilla, vista). Sin partidas, las de la evaluación de la E1
 *   (evaluacion.episodios); semilla y determinismo, los de evaluacion, para que todas las
 *   comparaciones sean comparables.
 *
 * Se sigue con el protocolo único de trabajos (./trabajos.js): un progreso por partida
 * terminada de cada modelo, {modelo, partida, retorno, pasos}, con modelo = id de la
 * biblioteca o «aleatorio» y partida desde 0 (todos juegan la partida i con la misma
 * semilla antes de la i + 1), y al terminar el resultado {partidas, semilla, incompleta,
 * modelos: [{id, retornos}]}, del que la interfaz calcula media y desviación. Con la
 * vista, todos los modelos se ven a la vez en un mosaico que dibuja el servidor, una
 * ronda tras otra, y los progresos de cada ronda llegan al acabar de enseñarla. Órdenes:
 * vista, velocidad ({tipo: 'velocidad', factor}, uno de VELOCIDADES; cambia el ritmo del
 * mosaico, no lo que se juega) y finalizar (se queda con las rondas completas).
 */

import { crearClienteHttp } from './http.js';
import { crearApiTrabajos } from './trabajos.js';

/** Id con el que se identifica el agente aleatorio en el progreso y el resultado. */
export const ALEATORIO = 'aleatorio';

/** Factores de la orden velocidad (VELOCIDADES de src/utils/reglas_config.py). */
export const VELOCIDADES = Object.freeze([0.5, 1, 2]);
/** Velocidad con la que empieza una comparación (VELOCIDAD_INICIAL de reglas_config.py). */
export const VELOCIDAD_INICIAL = 1;

/** Tipos de modelo que se pueden comparar: los de la biblioteca. */
export { TIPOS_MODELO } from './biblioteca.js';

/**
 * @typedef {object} ElementoBiblioteca
 * @property {string} id
 * @property {string} entorno
 * @property {'experto' | 'bc' | 'gail'} tipo
 * @property {string} nombre
 * @property {'congelado' | 'entrega' | 'dashboard' | null} origen
 * @property {string | null} creado Fecha ISO.
 * @property {boolean} valido
 * @property {string | null} motivo Por qué no es válido.
 * @property {Record<string, unknown>} detalles Lo principal de su entrenamiento (pasos,
 *   iteraciones, segundos, subconjunto o cantidad, repetición…).
 */

/**
 * @typedef {object} PeticionComparacion
 * @property {string} entorno
 * @property {string[]} modelos Ids de la biblioteca.
 * @property {boolean} aleatorio Si se añade el agente aleatorio como referencia.
 * @property {number} [partidas] Por modelo; sin ella, las de la evaluación de la E1.
 * @property {boolean} vista Dibujar las partidas.
 */

/**
 * @typedef {object} ApiComparar
 * @property {(entorno: string) => Promise<ElementoBiblioteca[]>} modelos
 * @property {(entorno: string) => Promise<import('./laboratorio.js').ConfiguracionJuego>}
 *   configuracion Para el máximo de partidas (partidas_maximas).
 * @property {(entorno: string) => Promise<import('./trabajos.js').Trabajo[]>} comparaciones
 *   Las de este entorno, de la más reciente a la más antigua.
 * @property {(peticion: PeticionComparacion, opciones?: {senal?: AbortSignal})
 *   => Promise<import('./trabajos.js').Trabajo>} crear
 * @property {(id: string, callbacks: import('./trabajos.js').CallbacksTrabajo)
 *   => import('./trabajos.js').ConexionTrabajo} seguir
 */

/**
 * Comparaciones de un entorno, de la más reciente a la más antigua.
 *
 * @param {import('./trabajos.js').Trabajo[]} trabajos
 * @param {string} entorno
 * @returns {import('./trabajos.js').Trabajo[]}
 */
export function comparacionesDe(trabajos, entorno) {
  return trabajos
    .filter((t) => t.tipo === 'comparacion' && t.argumentos?.entorno === entorno)
    .sort((a, b) => b.creado - a.creado);
}

/**
 * Crea la API de Comparar sobre el backend real.
 *
 * @param {object} [opciones]
 * @param {import('./http.js').ClienteHttp} [opciones.http]
 * @param {import('./trabajos.js').ApiTrabajos} [opciones.trabajos]
 * @returns {ApiComparar}
 */
export function crearApiComparar({ http = crearClienteHttp(), trabajos = crearApiTrabajos({ http }) } = {}) {
  return {
    modelos: (entorno) => http.obtener('/biblioteca/modelos', { parametros: { entorno } }),
    configuracion: (entorno) => http.obtener(`/laboratorio/${encodeURIComponent(entorno)}`),
    comparaciones: async (entorno) => comparacionesDe(await trabajos.listar({ tipo: 'comparacion' }), entorno),
    crear: (peticion, { senal } = {}) => http.enviar('/comparaciones', peticion, { senal }),
    seguir: (id, callbacks) => trabajos.seguir(id, callbacks),
  };
}
