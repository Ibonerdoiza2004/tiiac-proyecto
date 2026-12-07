/**
 * Servidor de trabajos simulado: imita en el navegador el protocolo único de la API
 * (src/app/trabajos.py y rutas_trabajos.py), para usar el dashboard sin el backend
 * (VITE_API=simulado) y en los tests. Mantiene estado, historial de progreso y eventos
 * propios, y la última imagen, y al seguir un trabajo manda lo mismo que el WebSocket
 * real: estado, historial e imagen al conectar, después lo que ocurra en directo y, al
 * terminar, el último estado (con el resultado) y cierre 1000; 4404 si no existe.
 *
 * Como el real: las órdenes de cada tipo de trabajo son las de ORDENES_POR_TIPO
 * (src/app/contrato.py) y las demás reciben un error sin cortar la conexión; finalizar en
 * pausa reanuda; una sesión interactiva se cancela al cerrar la última conexión que la
 * sigue; y con soloUltimoProgreso el historial trae solo el último progreso.
 *
 * No hay cola ni límite de procesos: cada trabajo empieza en cuanto se crea.
 */

import { CIERRE_NO_EXISTE, ESTADOS_FINALES, ESTADOS_TRABAJO } from '../api/trabajos.js';
import { ESTADOS_CONEXION } from '../api/websocket.js';
import { VELOCIDADES } from '../api/comparar.js';

/** Cierre normal de un WebSocket. */
export const CIERRE_NORMAL = 1000;

/** Órdenes propias de cada tipo de trabajo (ORDENES_POR_TIPO en src/app/contrato.py). */
export const ORDENES_POR_TIPO = Object.freeze({
  sesion: Object.freeze(['accion', 'empezar', 'finalizar']),
  entrenamiento: Object.freeze(['vista', 'finalizar']),
  comparacion: Object.freeze(['vista', 'velocidad', 'finalizar']),
});

/**
 * @typedef {object} CanalSimulado Lo que recibe la tarea para hablar con el «servidor».
 * @property {(medidas: object) => void} progreso
 * @property {(imagen: Blob) => void} imagen
 * @property {(tipo: string, datos?: object) => void} evento Evento propio, como
 *   partida_terminada: llega tal cual y se guarda para quien se reconecte.
 * @property {(resultado: object) => void} terminar
 * @property {(mensaje: string) => void} fallar
 */

/**
 * @typedef {object} TareaSimulada
 * @property {() => void} paso Avanza la tarea; se llama cada intervalo mientras corre.
 * @property {(orden: object) => void} [orden] Órdenes propias del tipo (vista, finalizar…).
 */

/**
 * @typedef {object} OpcionesTrabajo
 * @property {boolean} [interactivo] Una sesión: se cancela al cerrar su última conexión.
 * @property {boolean} [soloUltimoProgreso] El historial guarda solo el último progreso.
 * @property {number} [intervalo] Milisegundos entre pasos de esta tarea.
 * @property {() => void} [alCancelar] Se llama si el usuario lo cancela.
 */

/**
 * Crea el servidor simulado.
 *
 * @param {object} [opciones]
 * @param {number} [opciones.intervalo] Milisegundos entre pasos de cada tarea.
 * @param {() => number} [opciones.reloj] Segundos actuales (por defecto, Date.now() / 1000).
 * @returns {{crear: (tipo: string, argumentos: object, crearTarea: (canal: CanalSimulado)
 *   => TareaSimulada, opciones?: OpcionesTrabajo) => object, listar: Function,
 *   obtener: Function, seguir: Function, cancelar: (id: string) => boolean}}
 */
export function crearServidorTrabajosSimulado({ intervalo = 200, reloj = () => Date.now() / 1000 } = {}) {
  const trabajos = new Map();
  let contador = 0;

  const foto = (t) => JSON.parse(JSON.stringify(t.datos));
  const avisar = (t, nombre, ...argumentos) => {
    for (const s of [...t.suscriptores]) {
      s.callbacks[nombre]?.(...argumentos);
    }
  };
  const cerrarSuscriptores = (t) => {
    for (const s of [...t.suscriptores]) {
      s.activa = false;
      s.callbacks.alCambiarEstado?.(ESTADOS_CONEXION.CERRADA, { codigo: CIERRE_NORMAL, error: null });
    }
    t.suscriptores.clear();
  };
  const parar = (t) => {
    clearInterval(t.reloj);
    t.reloj = null;
  };
  const cambiarEstado = (t, estado, extra = {}) => {
    if (ESTADOS_FINALES.has(t.datos.estado)) {
      return;
    }
    Object.assign(t.datos, { estado }, extra);
    if (ESTADOS_FINALES.has(estado)) {
      parar(t);
    }
    avisar(t, 'alEstado', foto(t));
    if (ESTADOS_FINALES.has(estado)) {
      cerrarSuscriptores(t);
    }
  };
  const arrancar = (t) => {
    t.reloj = setInterval(() => t.tarea.paso(), t.intervalo);
  };
  const cancelar = (t) => {
    if (ESTADOS_FINALES.has(t.datos.estado)) {
      return false;
    }
    cambiarEstado(t, ESTADOS_TRABAJO.CANCELADO, { terminado: reloj() });
    t.alCancelar?.();
    return true;
  };

  return {
    crear(tipo, argumentos, crearTarea, { interactivo = false, soloUltimoProgreso = false,
      intervalo: propio, alCancelar } = {}) {
      contador += 1;
      const t = {
        datos: { id: `simulado-${contador}`, tipo, estado: ESTADOS_TRABAJO.EN_MARCHA,
          argumentos: JSON.parse(JSON.stringify(argumentos)), interactivo, creado: reloj(),
          iniciado: reloj(), terminado: null, progresos: 0, resultado: null, error: null },
        progreso: [], eventos: [], imagen: null, suscriptores: new Set(), reloj: null,
        intervalo: propio ?? intervalo, alCancelar,
      };
      t.tarea = crearTarea({
        progreso(medidas) {
          if (ESTADOS_FINALES.has(t.datos.estado)) {
            return;
          }
          t.progreso = soloUltimoProgreso ? [{ ...medidas }] : [...t.progreso, { ...medidas }];
          t.datos.progresos += 1;
          avisar(t, 'alProgreso', { ...medidas });
        },
        imagen(imagen) {
          if (ESTADOS_FINALES.has(t.datos.estado)) {
            return;
          }
          t.imagen = imagen;
          avisar(t, 'alImagen', imagen);
        },
        evento(tipoEvento, datos = {}) {
          if (ESTADOS_FINALES.has(t.datos.estado)) {
            return;
          }
          const evento = JSON.parse(JSON.stringify({ tipo: tipoEvento, ...datos }));
          t.eventos.push(evento);
          avisar(t, 'alEvento', JSON.parse(JSON.stringify(evento)));
        },
        terminar: (resultado) => cambiarEstado(t, ESTADOS_TRABAJO.TERMINADO,
          { resultado: JSON.parse(JSON.stringify(resultado)), terminado: reloj() }),
        fallar: (mensaje) => cambiarEstado(t, ESTADOS_TRABAJO.FALLIDO,
          { error: mensaje, terminado: reloj() }),
      });
      trabajos.set(t.datos.id, t);
      arrancar(t);
      return foto(t);
    },

    listar: ({ tipo } = {}) => [...trabajos.values()]
      .filter((t) => !tipo || t.datos.tipo === tipo).map(foto),

    obtener: (id) => (trabajos.has(id) ? foto(trabajos.get(id)) : null),

    /** Cancela un trabajo desde el servidor (DELETE de una sesión); false si ya terminó. */
    cancelar: (id) => (trabajos.has(id) ? cancelar(trabajos.get(id)) : false),

    seguir(id, callbacks = {}) {
      const t = trabajos.get(id);
      const suscripcion = { callbacks, activa: true };
      // Como el WebSocket real: todo llega después de abrir, nunca dentro de la llamada.
      setTimeout(() => {
        if (!suscripcion.activa) {
          return;
        }
        callbacks.alCambiarEstado?.(ESTADOS_CONEXION.ABIERTA);
        if (!t) {
          const mensaje = `No existe el trabajo ${id}`;
          suscripcion.activa = false;
          callbacks.alError?.(new Error(mensaje));
          callbacks.alCambiarEstado?.(ESTADOS_CONEXION.CERRADA, { codigo: CIERRE_NO_EXISTE, error: mensaje });
          return;
        }
        callbacks.alEstado?.(foto(t));
        callbacks.alHistorial?.(JSON.parse(JSON.stringify({ progreso: t.progreso, eventos: t.eventos })));
        if (t.imagen) {
          callbacks.alImagen?.(t.imagen);
        }
        if (ESTADOS_FINALES.has(t.datos.estado)) {
          suscripcion.activa = false;
          callbacks.alCambiarEstado?.(ESTADOS_CONEXION.CERRADA, { codigo: CIERRE_NORMAL, error: null });
          return;
        }
        t.suscriptores.add(suscripcion);
      }, 0);
      callbacks.alCambiarEstado?.(ESTADOS_CONEXION.CONECTANDO);

      const abierta = () => suscripcion.activa && t?.suscriptores.has(suscripcion);
      const enviar = (accion) => {
        if (!abierta()) {
          return false;
        }
        accion();
        return true;
      };
      return {
        pausar: () => enviar(() => {
          if (t.datos.estado === ESTADOS_TRABAJO.EN_MARCHA) {
            parar(t);
            cambiarEstado(t, ESTADOS_TRABAJO.PAUSADO);
          }
        }),
        reanudar: () => enviar(() => {
          if (t.datos.estado === ESTADOS_TRABAJO.PAUSADO) {
            arrancar(t);
            cambiarEstado(t, ESTADOS_TRABAJO.EN_MARCHA);
          }
        }),
        cancelar: () => enviar(() => cancelar(t)),
        ordenar: (orden) => enviar(() => {
          const validas = ORDENES_POR_TIPO[t.datos.tipo] ?? [];
          if (!validas.includes(orden?.tipo)) {
            callbacks.alError?.(new Error(`Orden «${orden?.tipo}» no válida para un trabajo de tipo `
              + `${t.datos.tipo}; valen: pausar, reanudar, cancelar, ${validas.join(', ')}`));
            return;
          }
          // Como la API real, una velocidad que no es de VELOCIDADES no llega al trabajo.
          if (orden.tipo === 'velocidad' && !VELOCIDADES.includes(orden.factor)) {
            callbacks.alError?.(new Error(`Orden «velocidad» no válida: factor: Value error, tiene `
              + `que ser uno de ${VELOCIDADES.join(', ')}`));
            return;
          }
          // Como la API real: finalizar en pausa reanuda para poder terminar.
          if (orden.tipo === 'finalizar' && t.datos.estado === ESTADOS_TRABAJO.PAUSADO) {
            arrancar(t);
            cambiarEstado(t, ESTADOS_TRABAJO.EN_MARCHA);
          }
          t.tarea.orden?.(orden);
        }),
        cerrar() {
          suscripcion.activa = false;
          if (!t?.suscriptores.delete(suscripcion)) {
            return;
          }
          // Una sesión se cancela al cerrar la última pestaña que la sigue.
          if (t.datos.interactivo && t.suscriptores.size === 0) {
            cancelar(t);
          }
        },
        conectando: () => suscripcion.activa && !t?.suscriptores.has(suscripcion),
      };
    },
  };
}
