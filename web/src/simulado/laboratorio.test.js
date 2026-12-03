import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ErrorApi } from '../api/http.js';
import { ENTORNOS } from '../entornos.js';
import { crearAlmacen } from './almacen.js';
import DEMOSTRACIONES from './demostraciones.json';
import { CONFIGURACION_SIMULADA } from './entornos.js';
import { configuracionSimulada, crearApiLaboratorioSimulada } from './laboratorio.js';
import LABORATORIO from './laboratorio.json';

const dibujar = vi.fn(async () => new Blob(['imagen'], { type: 'image/jpeg' }));
const PASO_CARTPOLE = 1000 / CONFIGURACION_SIMULADA.cartpole.fps;
const PASO_MONTANA = 1000 / CONFIGURACION_SIMULADA.mountaincar.fps;

beforeEach(() => {
  vi.useFakeTimers();
  dibujar.mockClear();
});

afterEach(() => {
  vi.useRealTimers();
});

/** Sigue una sesión guardando, en orden, lo que llega. */
function seguir(api, id) {
  const llegado = [];
  const c = {
    alEstado: vi.fn((t) => llegado.push(['estado', t.estado])),
    alHistorial: vi.fn(),
    alProgreso: vi.fn((m) => llegado.push(['progreso', m])),
    alEvento: vi.fn((e) => llegado.push(['evento', e])),
    alImagen: vi.fn(() => llegado.push(['imagen'])),
    alError: vi.fn(),
    alCambiarEstado: vi.fn(),
  };
  const conexion = api.seguir(id, c);
  const progresos = () => c.alProgreso.mock.calls.map(([m]) => m);
  const partidas = () => c.alEvento.mock.calls.map(([e]) => e.partida);
  const final = () => c.alEstado.mock.calls.at(-1)?.[0];
  return { c, conexion, llegado, progresos, partidas, final };
}

async function sesion(opciones = {}) {
  const almacen = crearAlmacen();
  const api = crearApiLaboratorioSimulada({ dibujar, almacen });
  const trabajo = await api.crearSesion({ entorno: 'cartpole', modo: 'manual', ...opciones });
  const seguida = seguir(api, trabajo.id);
  // Como con el WebSocket real, las órdenes solo salen con la conexión abierta.
  expect(seguida.conexion.ordenar({ tipo: 'empezar' })).toBe(false);
  await vi.advanceTimersByTimeAsync(0);
  return { almacen, api, trabajo, ...seguida };
}

describe('configuración', () => {
  it.each(ENTORNOS.map((e) => [e.id]))('%s sale de configs/', async (entorno) => {
    const api = crearApiLaboratorioSimulada({ dibujar });
    const { partidas_train: train, partidas_validacion: validacion, semilla } = DEMOSTRACIONES[entorno];
    expect(await api.configuracion(entorno)).toEqual({ entorno, fps: CONFIGURACION_SIMULADA[entorno].fps,
      jugar_a_mano: LABORATORIO.jugar_a_mano.includes(entorno), partidas_experto: train + validacion,
      partidas_maximas: LABORATORIO.partidas_maximas, semilla });
    expect(configuracionSimulada(entorno)).toEqual(await api.configuracion(entorno));
  });

  it('un entorno desconocido da 422, como FastAPI', async () => {
    await expect(crearApiLaboratorioSimulada().configuracion('pong')).rejects.toMatchObject({ estado: 422 });
  });
});

describe('crearSesion', () => {
  it('devuelve un trabajo de tipo sesion, interactivo, con los argumentos efectivos', async () => {
    const api = crearApiLaboratorioSimulada({ dibujar });
    expect(await api.crearSesion({ entorno: 'acrobot', modo: 'experto' })).toMatchObject({ tipo: 'sesion',
      estado: 'en_marcha', interactivo: true, argumentos: { entorno: 'acrobot', modo: 'experto', partidas: 15,
        experto: 'experto-acrobot', semilla: DEMOSTRACIONES.acrobot.semilla, vista: true, fps: 15 } });
    expect((await api.crearSesion({ entorno: 'cartpole', modo: 'manual' })).argumentos).toEqual({ entorno: 'cartpole',
      modo: 'manual', partidas: null, experto: null, semilla: DEMOSTRACIONES.cartpole.semilla, vista: true, fps: 50 });
    expect((await api.crearSesion({ entorno: 'reacher', modo: 'experto', partidas: 2, semilla: 7, vista: false }))
      .argumentos).toMatchObject({ partidas: 2, semilla: 7, vista: false });
  });

  it.each([
    ['entorno desconocido', { entorno: 'pong', modo: 'manual' }, /Entorno desconocido/],
    ['modo desconocido', { entorno: 'cartpole', modo: 'ver' }, /Modo desconocido/],
    ['a mano con partidas', { entorno: 'cartpole', modo: 'manual', partidas: 3 }, /no se indican partidas/],
    ['a mano con experto', { entorno: 'cartpole', modo: 'manual', experto: 'x' }, /no se indican partidas/],
    ['a mano sin vista', { entorno: 'cartpole', modo: 'manual', vista: false }, /vista debe ser true/],
    ['a mano en Acrobot', { entorno: 'acrobot', modo: 'manual' }, /no se juega a mano/],
    ['0 partidas', { entorno: 'cartpole', modo: 'experto', partidas: 0 }, /entre 1 y 1000/],
    ['1001 partidas', { entorno: 'cartpole', modo: 'experto', partidas: 1001 }, /entre 1 y 1000/],
    ['partidas decimales', { entorno: 'cartpole', modo: 'experto', partidas: 1.5 }, /entre 1 y 1000/],
    ['experto que no existe', { entorno: 'cartpole', modo: 'experto', experto: 'nada' }, /No existe el experto nada/],
    ['semilla negativa', { entorno: 'cartpole', modo: 'experto', semilla: -1 }, /semilla/],
  ])('rechaza con 422: %s', async (_, datos, mensaje) => {
    const error = await crearApiLaboratorioSimulada({ dibujar }).crearSesion(datos).catch((e) => e);
    expect(error).toBeInstanceOf(ErrorApi);
    expect(error.estado).toBe(422);
    expect(error.message).toMatch(mensaje);
  });

  it('admite un experto entrenado en el dashboard', async () => {
    const almacen = crearAlmacen();
    almacen.modelos.push({ id: 'm1', entorno: 'cartpole', metodo: 'experto', nombre: 'Mío', incompleto: false,
      resumen: { unidad: 'pasos', paso: 10 } });
    const api = crearApiLaboratorioSimulada({ dibujar, almacen });
    expect((await api.crearSesion({ entorno: 'cartpole', modo: 'experto', experto: 'm1' })).argumentos.experto).toBe('m1');
  });
});

describe('jugar a mano', () => {
  it('cada partida espera a empezar: una vez esperando con el paso 0, y nada más', async () => {
    const { conexion, progresos, llegado } = await sesion();
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 10);
    expect(progresos()).toEqual([{ partida: 1, paso: 0, retorno: 0, esperando: true }]);
    // La imagen del estado inicial llega al conectar.
    expect(llegado[0]).toEqual(['estado', 'en_marcha']);
    expect(llegado).toContainEqual(['imagen']);
    conexion.ordenar({ tipo: 'empezar' });
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE);
    expect(progresos().at(-1)).toEqual({ partida: 1, paso: 1, retorno: 1, esperando: false });
  });

  it('con vista, la imagen de cada paso llega antes que su progreso', async () => {
    const { conexion, llegado } = await sesion();
    await vi.advanceTimersByTimeAsync(0);
    conexion.ordenar({ tipo: 'accion', accion: 0 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 3);
    const tipos = llegado.map(([t]) => t).filter((t) => t !== 'estado');
    const despues = tipos.slice(tipos.indexOf('progreso') + 1);
    expect(despues.slice(0, 4)).toEqual(['imagen', 'progreso', 'imagen', 'progreso']);
  });

  it('una tecla de control empieza la partida y es su primera acción', async () => {
    const { conexion, progresos } = await sesion();
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE);
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE);
    expect(progresos().at(-1)).toMatchObject({ paso: 1, esperando: false });
  });

  it('sin tecla CartPole se para (una vez esperando) y sigue al pulsar otra', async () => {
    const { conexion, progresos } = await sesion();
    conexion.ordenar({ tipo: 'empezar' });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 5);
    expect(progresos()).toEqual([{ partida: 1, paso: 0, retorno: 0, esperando: true }]);
    conexion.ordenar({ tipo: 'accion', accion: 0 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 2);
    conexion.ordenar({ tipo: 'accion', accion: null });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 5);
    expect(progresos().slice(1)).toEqual([{ partida: 1, paso: 1, retorno: 1, esperando: false },
      { partida: 1, paso: 2, retorno: 2, esperando: false }, { partida: 1, paso: 2, retorno: 2, esperando: true }]);
  });

  it('sin tecla MountainCar juega la acción de configs/ (no acelerar)', async () => {
    const { conexion, progresos } = await sesion({ entorno: 'mountaincar' });
    conexion.ordenar({ tipo: 'empezar' });
    await vi.advanceTimersByTimeAsync(PASO_MONTANA * 4);
    expect(progresos().at(-1)).toMatchObject({ paso: 4, retorno: -4, esperando: false });
    expect(LABORATORIO.accion_sin_tecla.mountaincar).toBe(1);
  });

  it('una acción que no es del entorno se ignora', async () => {
    const { conexion, progresos } = await sesion();
    conexion.ordenar({ tipo: 'accion', accion: 5 });
    conexion.ordenar({ tipo: 'accion', accion: -1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 3);
    expect(progresos()).toEqual([{ partida: 1, paso: 0, retorno: 0, esperando: true }]);
  });

  it('al acabar una partida manda partida_terminada y la siguiente espera, aunque la tecla siga pulsada', async () => {
    const { conexion, progresos, partidas } = await sesion();
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 600);
    expect(partidas()).toHaveLength(1);
    expect(partidas()[0]).toEqual({ indice: 0, pasos: expect.any(Number), retorno: partidas()[0].pasos,
      semilla: DEMOSTRACIONES.cartpole.semilla });
    expect(progresos().at(-1)).toEqual({ partida: 2, paso: 0, retorno: 0, esperando: true });
  });

  it('finalizar descarta la partida en curso y termina con las completas', async () => {
    const { conexion, final, partidas } = await sesion();
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 600);
    conexion.ordenar({ tipo: 'accion', accion: 0 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 3);
    conexion.ordenar({ tipo: 'finalizar' });
    expect(final()).toMatchObject({ estado: 'terminado', resultado: { partidas: partidas() } });
    expect(partidas()).toHaveLength(1);
  });

  it('al reconectar el historial trae solo el último progreso y las partidas en los eventos', async () => {
    const { api, trabajo, conexion } = await sesion();
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 600);
    const otra = seguir(api, trabajo.id);
    await vi.advanceTimersByTimeAsync(0);
    const { progreso, eventos } = otra.c.alHistorial.mock.calls[0][0];
    expect(progreso).toHaveLength(1);
    expect(eventos.map((e) => e.tipo)).toEqual(['partida_terminada']);
  });

  it('cerrar la última conexión sin finalizar la descarta', async () => {
    const { api, trabajo, conexion } = await sesion();
    await vi.advanceTimersByTimeAsync(0);
    conexion.cerrar();
    const error = await api.guardar(trabajo.id, { nombre: 'x', partidas: [0] }).catch((e) => e);
    expect([error.estado, error.message]).toEqual([409, 'La sesión se canceló: sus partidas se descartaron']);
  });
});

describe('ver al experto', () => {
  it('con vista juega paso a paso y termina al llegar a las partidas pedidas', async () => {
    const { progresos, partidas, final } = await sesion({ entorno: 'acrobot', modo: 'experto', partidas: 2 });
    await vi.advanceTimersByTimeAsync((1000 / 15) * 300);
    expect(partidas().map((p) => p.indice)).toEqual([0, 1]);
    expect(final()).toMatchObject({ estado: 'terminado', resultado: { partidas: partidas() } });
    expect(progresos().every((p) => p.esperando === false)).toBe(true);
    expect(dibujar).toHaveBeenCalled();
  });

  it('sin vista no dibuja y manda un progreso por partida', async () => {
    const { progresos, partidas, final, c } = await sesion({ entorno: 'reacher', modo: 'experto', partidas: 3,
      vista: false });
    await vi.advanceTimersByTimeAsync(200);
    expect(final().estado).toBe('terminado');
    expect(progresos()).toHaveLength(3);
    expect(progresos().map((p) => [p.partida, p.paso])).toEqual([[1, 50], [2, 50], [3, 50]]);
    expect(partidas()).toHaveLength(3);
    expect(dibujar).not.toHaveBeenCalled();
    expect(c.alImagen).not.toHaveBeenCalled();
  });

  it('la misma semilla da las mismas partidas', async () => {
    const a = await sesion({ entorno: 'cartpole', modo: 'experto', partidas: 2, vista: false, semilla: 3 });
    const b = await sesion({ entorno: 'cartpole', modo: 'experto', partidas: 2, vista: false, semilla: 3 });
    await vi.advanceTimersByTimeAsync(200);
    expect(b.partidas()).toEqual(a.partidas());
  });
});

describe('guardar y descartar', () => {
  async function terminada(partidas = 3) {
    const datos = await sesion({ entorno: 'reacher', modo: 'experto', partidas, vista: false });
    await vi.advanceTimersByTimeAsync(200);
    return datos;
  }

  it('guarda las partidas elegidas, enteras, como conjunto de la biblioteca', async () => {
    const { api, trabajo, almacen } = await terminada();
    expect(await api.guardar(trabajo.id, { nombre: 'mías', partidas: [2, 0] })).toEqual({ id: expect.any(String),
      nombre: 'mías', partidas: 2, pares: 100 });
    expect(almacen.demostraciones.at(-1)).toMatchObject({ entorno: 'reacher', nombre: 'mías', tipo: 'conjunto',
      fuente: 'experto', origen: 'dashboard', detallePartidas: [{ id_episodio: 0 }, { id_episodio: 2 }] });
    const otra = await api.guardar(trabajo.id, { nombre: 'otra', partidas: [1] }).catch((e) => e);
    expect([otra.estado, otra.message]).toEqual([409, 'La sesión ya se guardó o se descartó']);
  });

  it('lo jugado a mano se guarda como humano', async () => {
    const { api, trabajo, conexion, almacen } = await sesion();
    conexion.ordenar({ tipo: 'accion', accion: 1 });
    await vi.advanceTimersByTimeAsync(PASO_CARTPOLE * 600);
    conexion.ordenar({ tipo: 'finalizar' });
    await api.guardar(trabajo.id, { nombre: 'a mano', partidas: [0] });
    expect(almacen.demostraciones.at(-1).fuente).toBe('humano');
  });

  it.each([
    ['sin nombre', { nombre: '', partidas: [0] }, 422, /nombre/],
    ['nombre en blanco', { nombre: '  ', partidas: [0] }, 422, /nombre/],
    ['nombre largo', { nombre: 'x'.repeat(101), partidas: [0] }, 422, /nombre/],
    ['sin partidas', { nombre: 'x', partidas: [] }, 422, /lista no vacía/],
    ['partida negativa', { nombre: 'x', partidas: [-1] }, 422, /lista no vacía/],
    ['repetidas', { nombre: 'x', partidas: [0, 0] }, 422, /repetidas/],
    ['de fuera', { nombre: 'x', partidas: [0, 7] }, 422, /no son de la sesión: 7/],
  ])('rechaza: %s', async (_, datos, estado, mensaje) => {
    const { api, trabajo } = await terminada();
    const error = await api.guardar(trabajo.id, datos).catch((e) => e);
    expect(error.estado).toBe(estado);
    expect(error.message).toMatch(mensaje);
  });

  it('no guarda una sesión en marcha ni una que no existe', async () => {
    const { api, trabajo } = await sesion();
    expect((await api.guardar(trabajo.id, { nombre: 'x', partidas: [0] }).catch((e) => e)).estado).toBe(409);
    expect((await api.guardar('nada', { nombre: 'x', partidas: [0] }).catch((e) => e)).estado).toBe(404);
  });

  it('descartar cancela una en marcha y borra las de una terminada', async () => {
    const enMarcha = await sesion();
    await enMarcha.api.descartar(enMarcha.trabajo.id);
    expect(enMarcha.final().estado).toBe('cancelado');
    const hecha = await terminada();
    await hecha.api.descartar(hecha.trabajo.id);
    expect((await hecha.api.guardar(hecha.trabajo.id, { nombre: 'x', partidas: [0] }).catch((e) => e)).estado).toBe(409);
    expect((await hecha.api.descartar('nada').catch((e) => e)).estado).toBe(404);
  });
});
