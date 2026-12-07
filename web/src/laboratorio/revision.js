/**
 * Revisión de las partidas de una sesión antes de guardarlas: qué partidas se guardan,
 * siempre enteras (el contrato manda sus índices, SesionGuardar en src/app/contrato.py).
 */

import { errorNombre } from '../biblioteca/textos.js';

/**
 * Cantidad con su palabra en singular o plural: «1 partida», «3 partidas».
 *
 * @param {number} cantidad
 * @param {string} singular
 * @param {string} plural
 * @returns {string}
 */
export const contar = (cantidad, singular, plural) => `${cantidad} ${cantidad === 1 ? singular : plural}`;

const dosCifras = (n) => String(n).padStart(2, '0');

/**
 * Nombre del conjunto si no se escribe ninguno, con la forma de los modelos del dashboard
 * («GAIL · CartPole · dd/mm hh:mm», nombre_por_defecto de src/data/biblioteca.py):
 * «Partidas a mano · CartPole · 05/12 13:20» o «Partidas del experto · …».
 *
 * @param {string} modo 'manual' o 'experto' (MODOS de api/laboratorio.js).
 * @param {string} entorno Nombre del entorno para mostrar («CartPole»).
 * @param {Date} [fecha]
 * @returns {string}
 */
export function nombreSesionPorDefecto(modo, entorno, fecha = new Date()) {
  const quien = modo === 'manual' ? 'Partidas a mano' : 'Partidas del experto';
  return `${quien} · ${entorno} · ${dosCifras(fecha.getDate())}/${dosCifras(fecha.getMonth() + 1)} `
    + `${dosCifras(fecha.getHours())}:${dosCifras(fecha.getMinutes())}`;
}

/**
 * Elección inicial: todas las partidas.
 *
 * @param {import('../api/laboratorio.js').Partida[]} partidas
 * @returns {Set<number>} Índices elegidos.
 */
export const eleccionInicial = (partidas) => new Set(partidas.map((p) => p.indice));

/**
 * Comprueba la revisión y la convierte en lo que pide guardar.
 *
 * @param {import('../api/laboratorio.js').Partida[]} partidas Partidas de la sesión.
 * @param {Set<number>} elegidas Índices de las partidas elegidas.
 * @param {string} nombre Nombre del conjunto.
 * @returns {{valida: boolean, errores: {nombre?: string, general?: string}, seleccion: number[],
 *   totales: {partidas: number, pares: number}}} seleccion son los índices, en el orden de
 *   las partidas.
 */
export function validarRevision(partidas, elegidas, nombre) {
  // Las partidas llegan en orden de índice (ResultadoSesion): la selección también.
  const dentro = partidas.filter((p) => elegidas.has(p.indice));
  const errores = {};
  const problemaNombre = typeof nombre === 'string' ? errorNombre(nombre) : 'Escribe un nombre.';
  if (problemaNombre) {
    errores.nombre = problemaNombre === 'Escribe un nombre.' ? 'Escribe un nombre para el conjunto.' : problemaNombre;
  }
  if (!dentro.length) {
    errores.general = 'Elige al menos una partida.';
  }
  return {
    valida: !errores.nombre && !errores.general,
    errores,
    seleccion: dentro.map((p) => p.indice),
    totales: { partidas: dentro.length, pares: dentro.reduce((total, p) => total + p.pasos, 0) },
  };
}
