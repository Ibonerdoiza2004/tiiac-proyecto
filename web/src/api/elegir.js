/**
 * Elige el backend del dashboard: el real (FastAPI, src/app) o el simulado en el navegador.
 *
 * Por defecto, el real: todo el backend existe. Con VITE_API=simulado (por ejemplo
 * `VITE_API=simulado npm run dev`) se usa el simulado, que no entrena ni guarda nada de
 * verdad: sirve para ver la interfaz sin Python y lo usan los tests y Playwright.
 *
 * VITE_API se lee al compilar: Vite la sustituye por su valor y, en la build normal, la
 * rama del simulado queda muerta y sus módulos no entran en el paquete.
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
 * Crea las APIs del dashboard según la variable VITE_API: con 'simulado', las simuladas;
 * con cualquier otro valor (o ninguno), las reales. Las simuladas comparten
 * biblioteca y servidor de trabajos: lo que se guarda al jugar aparece en los datos para
 * entrenar, y lo que se entrena, en los modelos para comparar.
 *
 * @returns {{laboratorio: import('./laboratorio.js').ApiLaboratorio,
 *   entrenamiento: import('./entrenamiento.js').ApiEntrenamiento,
 *   comparar: import('./comparar.js').ApiComparar,
 *   biblioteca: import('./biblioteca.js').ApiBiblioteca}}
 */
export function crearApisPorDefecto() {
  // Comparación directa con import.meta.env: así Vite la resuelve al compilar.
  if (import.meta.env.VITE_API !== 'simulado') {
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
