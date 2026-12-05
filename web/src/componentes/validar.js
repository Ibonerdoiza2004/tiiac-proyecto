/**
 * Lectura de campos opcionales con las reglas de src/app/contrato.py. Cada función
 * devuelve undefined si el campo está vacío (el servidor pone su valor por defecto), null
 * si lo escrito no vale y el valor si vale.
 */

/** Largo máximo de un nombre (NombreUsuario de src/app/contrato.py). */
export const LARGO_NOMBRE = 100;

/** Largo máximo de un grupo de W&B (GrupoWandb de src/app/contrato.py). */
export const LARGO_GRUPO = 128;

const GRUPO = /^[A-Za-z0-9_.-]+$/;

/**
 * Nombre de un modelo o conjunto: de 1 a LARGO_NOMBRE caracteres, con alguno visible.
 *
 * @param {string} texto
 * @returns {string | null | undefined} Sin espacios a los lados.
 */
export function leerNombre(texto) {
  const limpio = String(texto).trim();
  if (!limpio) {
    return undefined;
  }
  return limpio.length <= LARGO_NOMBRE ? limpio : null;
}

/**
 * Semilla: un entero no negativo (Natural), como mucho el mayor entero exacto de JavaScript.
 *
 * @param {string} texto
 * @returns {number | null | undefined}
 */
export function leerSemilla(texto) {
  const limpio = String(texto).trim();
  if (!limpio) {
    return undefined;
  }
  const valor = /^\d+$/.test(limpio) ? Number(limpio) : NaN;
  return Number.isSafeInteger(valor) ? valor : null;
}

/**
 * Grupo de W&B: letras, números, «.», «_» y «-», hasta LARGO_GRUPO caracteres.
 *
 * @param {string} texto
 * @returns {string | null | undefined}
 */
export function leerGrupo(texto) {
  const limpio = String(texto).trim();
  if (!limpio) {
    return undefined;
  }
  return limpio.length <= LARGO_GRUPO && GRUPO.test(limpio) ? limpio : null;
}
