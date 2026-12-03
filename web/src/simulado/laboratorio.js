/**
 * Jugar simulado: la misma ApiLaboratorio que src/api/laboratorio.js, en el navegador
 * (VITE_API=simulado y tests), con el protocolo único de trabajos del servidor simulado
 * (./trabajos.js) y las mismas respuestas y errores que el backend real (404, 409, 422).
 *
 * CartPole y MountainCar siguen las ecuaciones de Gymnasium; los demás, animaciones de
 * ejemplo. Como el real: a mano cada partida espera a empezar (orden empezar o una tecla
 * de control), sin tecla CartPole se para y MountainCar juega la acción de
 * configs/dashboard.yaml; un progreso por paso con su imagen antes, el evento
 * partida_terminada y, al reconectar, solo el último progreso. Sin vista, el experto juega
 * cada partida de golpe y manda un progreso por partida. Las partidas terminadas esperan
 * a guardarse o descartarse; se guardan enteras en la biblioteca simulada.
 */

import { ErrorApi } from '../api/http.js';
import { MODOS, PARTIDA_TERMINADA, soloExpertos } from '../api/laboratorio.js';
import { ESTADOS_FINALES, ESTADOS_TRABAJO } from '../api/trabajos.js';
import { ENTORNOS } from '../entornos.js';
import { crearAlmacen } from './almacen.js';
import { modelosSimulados } from './biblioteca.js';
import DEMOSTRACIONES from './demostraciones.json';
import { CONFIGURACION_SIMULADA, crearAleatorio, crearSimulacion } from './entornos.js';
import LABORATORIO from './laboratorio.json';
import { crearServidorTrabajosSimulado } from './trabajos.js';

const LARGO_NOMBRE = 100;
// Acciones de cada entorno que se juega a mano (Discrete de Gymnasium).
const ACCIONES = Object.freeze({ cartpole: 2, mountaincar: 3 });

function rechazar(estado, mensaje) {
  return Promise.reject(new ErrorApi(mensaje, { estado, detalle: { detail: mensaje } }));
}

const esNatural = (valor) => Number.isInteger(valor) && valor >= 0;

/**
 * Configuración de juego de un entorno (ConfiguracionJuegoApi), desde configs/.
 *
 * @param {string} entorno
 * @returns {import('../api/laboratorio.js').ConfiguracionJuego}
 */
export function configuracionSimulada(entorno) {
  const { partidas_train: train, partidas_validacion: validacion, semilla } = DEMOSTRACIONES[entorno];
  return { entorno, fps: CONFIGURACION_SIMULADA[entorno].fps, jugar_a_mano: LABORATORIO.jugar_a_mano.includes(entorno),
    partidas_experto: train + validacion, partidas_maximas: LABORATORIO.partidas_maximas, semilla };
}

/**
 * Crea la API simulada.
 *
 * @param {object} [opciones]
 * @param {(entorno: string, foto: object) => Promise<Blob>} [opciones.dibujar] Dibuja
 *   cada imagen (por defecto, dibujarFotograma de ./dibujo.js, que necesita un navegador).
 * @param {import('./almacen.js').Almacen} [opciones.almacen] Biblioteca simulada donde se
 *   guardan los conjuntos (la comparten las demás APIs simuladas).
 * @param {ReturnType<typeof crearServidorTrabajosSimulado>} [opciones.servidor]
 * @returns {import('../api/laboratorio.js').ApiLaboratorio}
 */
export function crearApiLaboratorioSimulada({ dibujar, almacen = crearAlmacen(),
  servidor = crearServidorTrabajosSimulado() } = {}) {
  // Partidas terminadas que esperan a guardarse o descartarse, por id de la sesión.
  const pendientes = new Map();
  const pintar = dibujar
    ?? ((entorno, foto) => import('./dibujo.js').then((m) => m.dibujarFotograma(entorno, foto)));

  const tarea = (publicos, sesion) => (canal) => {
    const { entorno, modo, partidas: objetivo, semilla, vista } = publicos;
    const manual = modo === MODOS.MANUAL;
    const simulacion = crearSimulacion(entorno, crearAleatorio(semilla));
    const aleatorio = crearAleatorio(semilla + 1);
    const terminadas = [];
    let partida = 1;
    let paso = 0;
    let retorno = 0;
    let pulsada = null;
    let porEmpezar = manual;
    let avisada = false;
    let parada = false;

    const imagen = () => pintar(entorno, simulacion.foto()).then(canal.imagen).catch(() => {});
    const progreso = (esperando = false) => canal.progreso({ partida, paso, retorno, esperando });
    const cerrar = () => {
      pendientes.set(sesion.id, { publicos, partidas: terminadas.map((p) => ({ ...p })) });
      canal.terminar({ partidas: terminadas });
    };
    const acabarPartida = () => {
      const hecha = { indice: terminadas.length, pasos: paso, retorno, semilla: semilla + terminadas.length };
      terminadas.push(hecha);
      canal.evento(PARTIDA_TERMINADA, { partida: hecha });
      if (!manual && terminadas.length >= objetivo) {
        cerrar();
        return true;
      }
      simulacion.reiniciar();
      partida += 1;
      paso = 0;
      retorno = 0;
      // Una tecla que sigue pulsada no empieza la siguiente partida (sí cuenta después).
      porEmpezar = manual;
      avisada = false;
      if (vista && !manual) {
        imagen();
        progreso();
      }
      return false;
    };
    const avanzar = (accion) => {
      const { recompensa, terminado, truncado } = simulacion.paso(accion);
      paso += 1;
      retorno += recompensa;
      return terminado || truncado;
    };

    if (vista) {
      imagen();
    }
    if (!manual && vista) {
      progreso();
    }
    return {
      paso() {
        if (porEmpezar) {
          if (!avisada) {
            avisada = true;
            progreso(true);
          }
          return;
        }
        if (!vista) {
          // Sin vista, la partida entera de golpe y un progreso al acabarla.
          while (!avanzar(simulacion.accionExperto(aleatorio)));
          progreso();
          acabarPartida();
          return;
        }
        const accion = manual ? pulsada ?? LABORATORIO.accion_sin_tecla[entorno] ?? null
          : simulacion.accionExperto(aleatorio);
        if (accion === null) {
          if (!parada) {
            parada = true;
            progreso(true);
          }
          return;
        }
        parada = false;
        const fin = avanzar(accion);
        imagen();
        progreso();
        if (fin) {
          acabarPartida();
        }
      },
      orden(orden) {
        if (orden.tipo === 'finalizar') {
          // La partida en curso se descarta: solo cuentan las completas.
          cerrar();
        } else if (orden.tipo === 'empezar') {
          porEmpezar = false;
        } else if (orden.tipo === 'accion' && manual) {
          const valida = orden.accion === null
            || (Number.isInteger(orden.accion) && orden.accion >= 0 && orden.accion < ACCIONES[entorno]);
          if (!valida) {
            return;
          }
          pulsada = orden.accion;
          if (orden.accion !== null) {
            porEmpezar = false;
          }
        }
      },
    };
  };

  return {
    configuracion(entorno) {
      return DEMOSTRACIONES[entorno] ? Promise.resolve(configuracionSimulada(entorno))
        : rechazar(422, `Entorno desconocido: ${entorno}`);
    },

    expertos(entorno) {
      return DEMOSTRACIONES[entorno]
        ? Promise.resolve(JSON.parse(JSON.stringify(soloExpertos(modelosSimulados(almacen, entorno)))))
        : rechazar(422, `Entorno desconocido: ${entorno}`);
    },

    crearSesion({ entorno, modo, partidas, experto, semilla, vista = true } = {}) {
      if (!ENTORNOS.some((e) => e.id === entorno)) {
        return rechazar(422, `Entorno desconocido: ${entorno}`);
      }
      if (modo !== MODOS.MANUAL && modo !== MODOS.EXPERTO) {
        return rechazar(422, `Modo desconocido: ${modo}`);
      }
      const configuracion = configuracionSimulada(entorno);
      if (modo === MODOS.MANUAL && (partidas !== undefined || experto !== undefined)) {
        return rechazar(422, 'En modo manual no se indican partidas ni experto');
      }
      if (modo === MODOS.MANUAL && !vista) {
        return rechazar(422, 'Para jugar a mano hay que ver el entorno: vista debe ser true');
      }
      if (modo === MODOS.MANUAL && !configuracion.jugar_a_mano) {
        return rechazar(422, `${entorno} no se juega a mano`);
      }
      if (semilla !== undefined && !esNatural(semilla)) {
        return rechazar(422, 'semilla debe ser un entero no negativo');
      }
      let objetivo = null;
      let idExperto = null;
      if (modo === MODOS.EXPERTO) {
        objetivo = partidas ?? configuracion.partidas_experto;
        if (!Number.isInteger(objetivo) || objetivo < 1 || objetivo > configuracion.partidas_maximas) {
          return rechazar(422, `Las partidas deben ser un entero entre 1 y ${configuracion.partidas_maximas}`);
        }
        idExperto = experto ?? `experto-${entorno}`;
        if (idExperto !== `experto-${entorno}` && !almacen.modelos.some((m) => m.id === idExperto
          && m.metodo === 'experto' && m.entorno === entorno)) {
          return rechazar(422, `No existe el experto ${idExperto} de ${entorno}`);
        }
      }
      const publicos = { entorno, modo, partidas: objetivo, experto: idExperto,
        semilla: semilla ?? configuracion.semilla, vista, fps: configuracion.fps };
      const sesion = { id: null };
      const trabajo = servidor.crear('sesion', publicos, tarea(publicos, sesion), {
        interactivo: true, soloUltimoProgreso: true, intervalo: vista ? 1000 / configuracion.fps : 20,
        alCancelar: () => pendientes.delete(sesion.id) });
      sesion.id = trabajo.id;
      return Promise.resolve(trabajo);
    },

    seguir: (id, callbacks) => servidor.seguir(id, callbacks),

    guardar(id, { nombre, partidas } = {}) {
      const trabajo = servidor.obtener(id);
      if (!trabajo || trabajo.tipo !== 'sesion') {
        return rechazar(404, `No existe la sesión ${id}`);
      }
      if (!ESTADOS_FINALES.has(trabajo.estado)) {
        return rechazar(409, 'La sesión sigue en marcha: finalízala antes de guardar');
      }
      if (trabajo.estado !== ESTADOS_TRABAJO.TERMINADO) {
        return rechazar(409, `La sesión ${trabajo.estado === ESTADOS_TRABAJO.CANCELADO ? 'se canceló' : 'falló'}: `
          + 'sus partidas se descartaron');
      }
      const pendiente = pendientes.get(id);
      if (!pendiente) {
        return rechazar(409, 'La sesión ya se guardó o se descartó');
      }
      if (typeof nombre !== 'string' || nombre.length < 1 || nombre.length > LARGO_NOMBRE || !/\S/.test(nombre)) {
        return rechazar(422, `El nombre debe tener entre 1 y ${LARGO_NOMBRE} caracteres y alguno visible`);
      }
      if (!Array.isArray(partidas) || partidas.length === 0 || !partidas.every(esNatural)) {
        return rechazar(422, 'partidas debe ser una lista no vacía de índices');
      }
      if (new Set(partidas).size !== partidas.length) {
        return rechazar(422, 'Hay partidas repetidas');
      }
      const ajenas = partidas.filter((i) => !pendiente.partidas.some((p) => p.indice === i));
      if (ajenas.length) {
        return rechazar(422, `Partidas que no son de la sesión: ${ajenas.join(', ')}`);
      }
      const elegidas = [...partidas].sort((a, b) => a - b).map((i) => pendiente.partidas.find((p) => p.indice === i));
      const pares = elegidas.reduce((suma, p) => suma + p.pasos, 0);
      const guardado = { id: almacen.nuevoId('demostraciones'), nombre, partidas: elegidas.length, pares };
      pendientes.delete(id);
      almacen.demostraciones.push({
        ...guardado, entorno: pendiente.publicos.entorno, tipo: 'conjunto',
        fuente: pendiente.publicos.modo === MODOS.MANUAL ? 'humano' : 'experto',
        origen: 'dashboard', creado: new Date().toISOString(),
        // Sin splits: se reparten al entrenar. Cada partida, con su índice como id.
        detallePartidas: elegidas.map((p) => ({ id_episodio: p.indice, pasos: p.pasos, retorno: p.retorno,
          split: null, orden_train: null })),
      });
      return Promise.resolve({ ...guardado });
    },

    descartar(id) {
      const trabajo = servidor.obtener(id);
      if (!trabajo || trabajo.tipo !== 'sesion') {
        return rechazar(404, `No existe la sesión ${id}`);
      }
      servidor.cancelar(id);
      pendientes.delete(id);
      return Promise.resolve();
    },
  };
}
