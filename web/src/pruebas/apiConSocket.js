import { vi } from 'vitest';

import { crearApiComparar } from '../api/comparar.js';
import { crearApiEntrenamiento } from '../api/entrenamiento.js';
import { crearApiLaboratorio } from '../api/laboratorio.js';
import { crearApiTrabajos } from '../api/trabajos.js';
import { conectarWebSocket } from '../api/websocket.js';

/** Clase WebSocket falsa: guarda lo enviado y deja abrir, recibir y cerrar a mano. */
function claseSocketFalso(sockets) {
  return class SocketFalso {
    static OPEN = 1;

    constructor(url) {
      this.url = url;
      this.readyState = 0;
      this.enviados = [];
      sockets.push(this);
    }

    send(datos) {
      this.enviados.push(JSON.parse(datos));
    }

    close() {
      this.readyState = 3;
    }

    abrir() {
      this.readyState = 1;
      this.onopen?.({});
    }

    recibir(mensaje) {
      this.onmessage?.({ data: mensaje instanceof Blob ? mensaje : JSON.stringify(mensaje) });
    }

    caer(code) {
      this.readyState = 3;
      this.onclose?.(code === undefined ? {} : { code });
    }
  };
}

/** Un TrabajoApi de prueba. */
export const trabajoDePrueba = (id, tipo, argumentos, extra = {}) => ({ id, tipo, estado: 'en_marcha', argumentos,
  interactivo: tipo === 'sesion', creado: 1, iniciado: 1, terminado: null, progresos: 0, resultado: null,
  error: null, ...extra });

/**
 * API real del Laboratorio (cliente de trabajos y WebSocket incluidos) en la que solo son
 * falsos HTTP y el socket, para provocar cierres y silencios que el simulado no tiene.
 * Crear devuelve la sesión «s1» (CartPole a 50 fps).
 *
 * @returns {{api: import('../api/laboratorio.js').ApiLaboratorio, http: object, sockets: object[]}}
 */
export function apiConSocket() {
  const sockets = [];
  const SocketFalso = claseSocketFalso(sockets);
  const http = {
    obtener: vi.fn(async (ruta) => (ruta === '/biblioteca/modelos' ? []
      : { entorno: 'cartpole', fps: 50, jugar_a_mano: true, partidas_experto: 15, partidas_maximas: 1000,
        semilla: 0 })),
    enviar: vi.fn(async (ruta, datos) => (ruta === '/sesiones'
      ? trabajoDePrueba('s1', 'sesion', { modo: 'manual', partidas: null, experto: null, semilla: 0, vista: true,
        fps: 50, ...datos })
      : { id: 'g1', nombre: datos.nombre, partidas: datos.partidas.length, pares: 10 })),
    borrar: vi.fn(async () => null),
  };
  const conectar = (ruta, opciones) => conectarWebSocket(ruta, { ...opciones, WebSocket: SocketFalso });
  return { api: crearApiLaboratorio({ http, trabajos: crearApiTrabajos({ http, conectar }) }), http, sockets };
}

/**
 * Igual que apiConSocket, para la API de entrenamiento. Crear devuelve el entrenamiento
 * «e1» en marcha; las demostraciones son «d1» (3 partidas, sin reparto).
 *
 * @returns {{api: import('../api/entrenamiento.js').ApiEntrenamiento, http: object, sockets: object[]}}
 */
export function apiEntrenamientoConSocket() {
  const sockets = [];
  const SocketFalso = claseSocketFalso(sockets);
  const esquema = { metodo: 'gail', duracion: { unidad: 'iteraciones', total: 20 }, secciones: [
    { clave: 'gail', campos: [{ clave: 'iteraciones', tipo: 'entero', min: 1, valor: 20 }] }] };
  const http = {
    obtener: vi.fn(async (ruta) => {
      if (ruta === '/entrenamientos/cortados' || ruta === '/trabajos') {
        return [];
      }
      if (ruta.endsWith('/partidas')) {
        return [0, 1, 2].map((i) => ({ id_episodio: i, pasos: 10, retorno: i, split: null, orden_train: null }));
      }
      return ruta.startsWith('/biblioteca')
        ? [{ id: 'd1', nombre: 'Demos', tipo: 'conjunto', partidas: 3, pares: 30, fuente: 'humano', valido: true,
          motivo: null }]
        : esquema;
    }),
    enviar: vi.fn(async (_, datos) => trabajoDePrueba('e1', 'entrenamiento', { nombre: 'GAIL · CartPole · 1/1 0:00',
      semilla: 0, cantidad: 3, grupo: null, en_curso: 'c1', ...datos })),
    borrar: vi.fn(async () => null),
  };
  const conectar = (ruta, opciones) => conectarWebSocket(ruta, { ...opciones, WebSocket: SocketFalso });
  return { api: crearApiEntrenamiento({ http, trabajos: crearApiTrabajos({ http, conectar }) }), http, sockets };
}

/** Modelos de la biblioteca de prueba de Comparar: dos válidos y uno roto. */
export const MODELOS_PRUEBA = Object.freeze([
  { id: 'exp', entorno: 'cartpole', tipo: 'experto', nombre: 'Experto congelado', origen: 'congelado',
    creado: null, valido: true, motivo: null, detalles: { pasos: 60000, segundos: 25 } },
  { id: 'g1', entorno: 'cartpole', tipo: 'gail', nombre: 'GAIL 1', origen: 'entrega', creado: null,
    valido: true, motivo: null, detalles: { cantidad: 1, repeticion: 0, iteraciones: 20, segundos: 300 } },
  { id: 'roto', entorno: 'cartpole', tipo: 'bc', nombre: 'BC roto', origen: 'dashboard', creado: null,
    valido: false, motivo: 'falta politica.pt', detalles: {} },
]);

/**
 * API real de Comparar (cliente de trabajos y WebSocket incluidos) con HTTP y socket
 * falsos. Crear devuelve un trabajo «c1» en cola con 2 partidas y semilla 9000.
 *
 * @returns {{api: import('../api/comparar.js').ApiComparar, http: object, sockets: object[]}}
 */
export function apiCompararConSocket() {
  const sockets = [];
  const SocketFalso = claseSocketFalso(sockets);
  const http = {
    obtener: vi.fn(async (ruta) => (ruta === '/trabajos' ? [] : MODELOS_PRUEBA.map((m) => ({ ...m })))),
    enviar: vi.fn(async (_, datos) => ({ id: 'c1', tipo: 'comparacion', estado: 'en_cola', creado: 1,
      argumentos: { ...datos, partidas: datos.partidas ?? 2, semilla: 9000 }, resultado: null, error: null })),
  };
  const conectar = (ruta, opciones) => conectarWebSocket(ruta, { ...opciones, WebSocket: SocketFalso });
  return { api: crearApiComparar({ http, trabajos: crearApiTrabajos({ http, conectar }) }), http, sockets };
}

/** Mensajes del WebSocket de un trabajo, como los manda la API (src/app/contrato.py). */
export const mensajes = Object.freeze({
  /** {tipo: 'estado', trabajo}: estado en_marcha, pausado, en_cola, terminado… */
  estado: (trabajo, estado, extra = {}) => ({ tipo: 'estado', trabajo: { ...trabajo, estado, ...extra } }),
  historial: (progreso = [], eventos = []) => ({ tipo: 'historial', progreso, eventos }),
  progreso: (medidas) => ({ tipo: 'progreso', medidas }),
  partidaTerminada: (partida) => ({ tipo: 'partida_terminada', partida }),
  error: (mensaje) => ({ tipo: 'error', mensaje }),
});
