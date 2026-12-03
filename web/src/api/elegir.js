/**
 * Elige el backend del dashboard: el real (FastAPI, src/app) o el simulado en el navegador.
 *
 * Por defecto, el real: todo el backend existe. Con VITE_API=simulado (por ejemplo
 * `VITE_API=simulado npm run dev`) se usa el simulado, que no entrena ni guarda nada de
 * verdad: sirve para ver la interfaz sin Python y lo usan los tests y Playwright.
 */

import { crearAlmacen } from '../simulado/almacen.js';
import { crearApiBibliotecaSimulada } from '../simulado/biblioteca.js';
import { crearServidorTrabajosSimulado } from '../simulado/trabajos.js';
import { crearApiCompararSimulada } from '../simulado/comparar.js';
import { crearApiEntrenamientoSimulada } from '../simulado/entrenamiento.js';
import { crearApiLaboratorioSimulada } from '../simulado/laboratorio.js';
import { crearApiBiblioteca } from './biblioteca.js';
import { crearApiComparar } from './comparar.js';
import { crearApiEntrenamiento } from './entrenamiento.js';
import { crearApiLaboratorio } from './laboratorio.js';

/**
 * Crea las APIs del dashboard según la variable VITE_API. Las simuladas comparten
 * biblioteca y servidor de trabajos: lo que se guarda al jugar aparece en los datos para
 * entrenar, y lo que se entrena, en los modelos para comparar.
 *
 * @param {string | undefined} [modo] 'simulado' para el simulado; cualquier otro valor
 *   (o ninguno), el real. Por defecto, VITE_API.
 * @returns {{laboratorio: import('./laboratorio.js').ApiLaboratorio,
 *   entrenamiento: import('./entrenamiento.js').ApiEntrenamiento,
 *   comparar: import('./comparar.js').ApiComparar,
 *   biblioteca: import('./biblioteca.js').ApiBiblioteca}}
 */
export function crearApisPorDefecto(modo = import.meta.env.VITE_API) {
  if (modo !== 'simulado') {
    return { laboratorio: crearApiLaboratorio(), entrenamiento: crearApiEntrenamiento(),
      comparar: crearApiComparar(), biblioteca: crearApiBiblioteca() };
  }
  const almacen = crearAlmacen();
  const servidor = crearServidorTrabajosSimulado();
  return {
    laboratorio: crearApiLaboratorioSimulada({ almacen, servidor }),
    entrenamiento: crearApiEntrenamientoSimulada({ almacen, servidor }),
    comparar: crearApiCompararSimulada({ almacen, servidor }),
    biblioteca: crearApiBibliotecaSimulada({ almacen }),
  };
}
