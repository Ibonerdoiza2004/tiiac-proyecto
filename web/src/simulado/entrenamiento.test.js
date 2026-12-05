import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ErrorApi } from '../api/http.js';
import { crearAlmacen } from './almacen.js';
import { ACTUALIZACIONES, INTERVALO_SIMULADO_MS, crearApiEntrenamientoSimulada, nombrePorDefecto }
  from './entrenamiento.js';
import { crearApiBibliotecaSimulada } from './biblioteca.js';

const dibujar = vi.fn(async () => new Blob(['imagen'], { type: 'image/jpeg' }));
const DATOS = ['congelado-cartpole'];

beforeEach(() => {
  vi.useFakeTimers();
  dibujar.mockClear();
});

afterEach(() => {
  vi.useRealTimers();
});

/** Crea y sigue un entrenamiento, con la conexión ya abierta. */
async function entrenar(api, peticion) {
  const trabajo = await api.crear(peticion);
  const c = { alEstado: vi.fn(), alHistorial: vi.fn(), alProgreso: vi.fn(), alImagen: vi.fn(), alError: vi.fn(),
    alCambiarEstado: vi.fn() };
  const conexion = api.seguir(trabajo.id, c);
  await vi.advanceTimersByTimeAsync(0);
  const progresos = () => c.alProgreso.mock.calls.map(([m]) => m);
  const final = () => c.alEstado.mock.calls.at(-1)[0];
  return { trabajo, c, conexion, progresos, final };
}

const hastaElFinal = () => vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * (ACTUALIZACIONES + 5));

describe('ajustes y demostraciones', () => {
  it('ofrece los hiperparámetros del perfil y copias que no se pueden estropear', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const esquema = await api.ajustes('cartpole', 'gail');
    expect(esquema.duracion).toEqual({ unidad: 'iteraciones', total: 20, campo: 'gail.iteraciones' });
    esquema.secciones.length = 0;
    expect((await api.ajustes('cartpole', 'gail')).secciones.length).toBeGreaterThan(0);
    await expect(api.ajustes('pendulum', 'gail')).rejects.toMatchObject({ estado: 422 });
    await expect(api.ajustes('cartpole', 'ppo')).rejects.toMatchObject({ estado: 422 });
  });

  it('las demostraciones y sus partidas son las de la biblioteca simulada', async () => {
    const almacen = crearAlmacen();
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    const biblioteca = crearApiBibliotecaSimulada({ almacen });
    expect(await api.demostraciones('cartpole')).toEqual(await biblioteca.demostraciones('cartpole'));
    expect(await api.partidas('congelado-cartpole')).toEqual(await biblioteca.partidas('congelado-cartpole'));
  });
});

describe('crear', () => {
  it('devuelve un trabajo de tipo entrenamiento con los argumentos efectivos', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const trabajo = await api.crear({ entorno: 'cartpole', metodo: 'gail', datos: DATOS, vista: true, wandb: false });
    expect(trabajo).toMatchObject({ tipo: 'entrenamiento', estado: 'en_marcha', interactivo: false,
      argumentos: { entorno: 'cartpole', metodo: 'gail', ajustes: {}, datos: DATOS, cantidad: 10, semilla: 3000,
        vista: true, wandb: false, grupo: null, en_curso: expect.any(String) } });
    expect(trabajo.argumentos.nombre).toMatch(/^GAIL · CartPole · \d\d\/\d\d \d\d:\d\d$/);
    const otro = await api.crear({ entorno: 'cartpole', metodo: 'bc', datos: DATOS, cantidad: 4, nombre: 'Mío',
      semilla: 7, wandb: true, grupo: 'pruebas' });
    expect(otro.argumentos).toMatchObject({ nombre: 'Mío', cantidad: 4, semilla: 7, wandb: true, grupo: 'pruebas' });
    expect((await api.crear({ entorno: 'acrobot', metodo: 'experto', wandb: true })).argumentos)
      .toMatchObject({ datos: [], cantidad: null, grupo: 'dashboard-acrobot' });
  });

  it('nombrePorDefecto sigue la forma de src/data/biblioteca.py', () => {
    expect(nombrePorDefecto('gail', 'cartpole', new Date(2026, 10, 24, 18, 5))).toBe('GAIL · CartPole · 24/11 18:05');
    expect(nombrePorDefecto('experto', 'halfcheetah', new Date(2026, 0, 2, 3, 4))).toBe('Experto · HalfCheetah · 02/01 03:04');
  });

  it.each([
    ['entorno desconocido', { entorno: 'pong', metodo: 'bc', datos: DATOS }, /Entorno desconocido/],
    ['método desconocido', { entorno: 'cartpole', metodo: 'ppo' }, /Método desconocido/],
    ['vista no booleana', { entorno: 'cartpole', metodo: 'experto', vista: 1 }, /booleanos/],
    ['BC con vista', { entorno: 'cartpole', metodo: 'bc', datos: DATOS, vista: true }, /no admite vista/],
    ['BC sin datos', { entorno: 'cartpole', metodo: 'bc', datos: [] }, /al menos un conjunto/],
    ['datos repetidos', { entorno: 'cartpole', metodo: 'gail', datos: [...DATOS, ...DATOS] }, /repetidos/],
    ['experto con datos', { entorno: 'cartpole', metodo: 'experto', datos: DATOS }, /no usa demostraciones/],
    ['experto con cantidad', { entorno: 'cartpole', metodo: 'experto', cantidad: 2 }, /no usa demostraciones/],
    ['datos de otro entorno', { entorno: 'acrobot', metodo: 'bc', datos: DATOS }, /no son de acrobot/],
    ['cantidad 0', { entorno: 'cartpole', metodo: 'bc', datos: DATOS, cantidad: 0 }, /entero positivo/],
    ['cantidad de más', { entorno: 'cartpole', metodo: 'bc', datos: DATOS, cantidad: 11 }, /tienen 10/],
    ['nombre en blanco', { entorno: 'cartpole', metodo: 'experto', nombre: '  ' }, /nombre/],
    ['grupo sin W&B', { entorno: 'cartpole', metodo: 'experto', grupo: 'g' }, /grupo/],
    ['grupo raro', { entorno: 'cartpole', metodo: 'experto', wandb: true, grupo: 'a b' }, /grupo/],
    ['ajuste desconocido', { entorno: 'cartpole', metodo: 'experto', ajustes: { nada: 1 } }, /Ajuste desconocido/],
    ['ajuste fuera de rango', { entorno: 'cartpole', metodo: 'gail', datos: DATOS, ajustes: { gail: { iteraciones: 0 } } },
      /no válido/],
  ])('rechaza con 422: %s', async (_, peticion, mensaje) => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const error = await api.crear(peticion).catch((e) => e);
    expect(error).toBeInstanceOf(ErrorApi);
    expect(error.estado).toBe(422);
    expect(error.message).toMatch(mensaje);
  });

  it('con un subconjunto, la cantidad se comprueba con el reparto del perfil', async () => {
    const almacen = crearAlmacen();
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    const { id } = await crearApiBibliotecaSimulada({ almacen }).crearSubconjunto({ conjunto: 'congelado-cartpole',
      partidas: [0, 1, 2, 3, 4, 5], nombre: 'seis' });
    // 6 partidas: 2 a validación (1/3) y 4 a train.
    expect((await api.crear({ entorno: 'cartpole', metodo: 'bc', datos: [id] })).argumentos.cantidad).toBe(4);
    expect((await api.crear({ entorno: 'cartpole', metodo: 'bc', datos: [id], cantidad: 5 }).catch((e) => e)).estado)
      .toBe(422);
  });
});

describe('seguir un entrenamiento', () => {
  it('el experto manda pasos, iteraciones y medidas con los nombres reales, y para en el objetivo', async () => {
    const almacen = crearAlmacen();
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    const { progresos, final } = await entrenar(api, { entorno: 'mountaincar', metodo: 'experto' });
    await hastaElFinal();
    const [primero] = progresos();
    expect(Object.keys(primero)).toEqual(expect.arrayContaining(['paso', 'iteracion', 'trpo/retorno_real_medio']));
    expect(progresos().map((p) => p.iteracion)).toEqual([...progresos().keys()].map((i) => progresos()[i].iteracion));
    expect(progresos().some((p) => 'evaluacion/retorno_medio' in p)).toBe(true);
    expect(final()).toMatchObject({ estado: 'terminado', resultado: { modelo: { id: expect.any(String),
      incompleto: false }, semilla: 1000 } });
    expect(progresos().at(-1)['evaluacion/retorno_medio']).toBeGreaterThanOrEqual(-90);
    expect(almacen.modelos).toHaveLength(1);
  });

  it('GAIL va por iteraciones y valida cada evaluar_cada; BC va por épocas con sus pérdidas', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const gail = await entrenar(api, { entorno: 'cartpole', metodo: 'gail', datos: DATOS });
    const bc = await entrenar(api, { entorno: 'cartpole', metodo: 'bc', datos: DATOS });
    await hastaElFinal();
    expect(gail.progresos().map((p) => p.paso)).toEqual(gail.progresos().map((p) => p.iteracion));
    expect(gail.progresos().filter((p) => 'validacion/retorno_medio' in p).map((p) => p.iteracion)).toEqual([10, 20]);
    expect(gail.progresos()[0]).toHaveProperty('discriminador/acierto_experto');
    // Unas 40 actualizaciones: cada una salta varias épocas.
    const [epoca] = bc.progresos();
    expect(epoca).toMatchObject({ paso: epoca.epoca, 'bc/train/perdida': expect.any(Number),
      'bc/val/perdida': expect.any(Number) });
  });

  it('pausar para el progreso, reanudar lo sigue y los estados llegan por el WebSocket', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const { conexion, c, progresos } = await entrenar(api, { entorno: 'cartpole', metodo: 'gail', datos: DATOS });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 2);
    conexion.pausar();
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 5);
    expect(progresos()).toHaveLength(2);
    conexion.reanudar();
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS);
    expect(progresos()).toHaveLength(3);
    expect(c.alEstado.mock.calls.map(([t]) => t.estado)).toEqual(['en_marcha', 'pausado', 'en_marcha']);
  });

  it('finalizar guarda el modelo incompleto y después no llega nada más', async () => {
    const almacen = crearAlmacen();
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    const { conexion, progresos, final } = await entrenar(api, { entorno: 'cartpole', metodo: 'bc', datos: DATOS });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 2);
    conexion.ordenar({ tipo: 'finalizar' });
    expect(final()).toMatchObject({ estado: 'terminado', resultado: { modelo: { incompleto: true } } });
    const hechos = progresos().length;
    await hastaElFinal();
    expect(progresos()).toHaveLength(hechos);
    expect(almacen.modelos).toHaveLength(1);
  });

  it('cancelar no guarda nada', async () => {
    const almacen = crearAlmacen();
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    const { conexion, final } = await entrenar(api, { entorno: 'cartpole', metodo: 'experto' });
    conexion.cancelar();
    expect(final().estado).toBe('cancelado');
    expect(almacen.modelos).toHaveLength(0);
  });

  it('la vista manda imágenes solo mientras está encendida', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const { conexion, c } = await entrenar(api, { entorno: 'cartpole', metodo: 'experto', vista: true });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 2);
    expect(c.alImagen).toHaveBeenCalledTimes(2);
    conexion.ordenar({ tipo: 'vista', activa: false });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 2);
    expect(c.alImagen).toHaveBeenCalledTimes(2);
  });

  it('cerrar la conexión no para el entrenamiento y reconectar trae todo el historial', async () => {
    const api = crearApiEntrenamientoSimulada({ dibujar });
    const { trabajo, conexion, progresos } = await entrenar(api, { entorno: 'cartpole', metodo: 'gail', datos: DATOS });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 3);
    conexion.cerrar();
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 2);
    const c = { alHistorial: vi.fn() };
    api.seguir(trabajo.id, c);
    await vi.advanceTimersByTimeAsync(0);
    expect(c.alHistorial.mock.calls[0][0].progreso).toHaveLength(5);
    expect(c.alHistorial.mock.calls[0][0].progreso.slice(0, 3)).toEqual(progresos());
  });

  it('la misma semilla da las mismas curvas', async () => {
    const a = await entrenar(crearApiEntrenamientoSimulada({ dibujar, semilla: 3 }), { entorno: 'cartpole', metodo: 'bc', datos: DATOS });
    const b = await entrenar(crearApiEntrenamientoSimulada({ dibujar, semilla: 3 }), { entorno: 'cartpole', metodo: 'bc', datos: DATOS });
    await vi.advanceTimersByTimeAsync(INTERVALO_SIMULADO_MS * 4);
    expect(b.progresos()).toEqual(a.progresos());
  });
});

describe('entrenamientos cortados', () => {
  const cortado = (extra = {}) => ({ id: 'cor-1', valido: true, motivo: null, metodo: 'gail', checkpoint: true,
    actualizado: 10, argumentos: { entorno: 'cartpole', metodo: 'gail', nombre: 'Cortado', ajustes: {}, datos: DATOS,
      cantidad: 10, semilla: 0, vista: false, wandb: false, grupo: null, en_curso: 'cor-1' }, ...extra });

  it('se listan por entorno, se reanudan con otra vista y desaparecen de la lista', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado(), cortado({ id: 'roto', valido: false, motivo: 'no se puede leer', metodo: null,
      argumentos: null }));
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    expect((await api.cortados('cartpole')).map((c) => c.id)).toEqual(['cor-1', 'roto']);
    expect((await api.cortados('acrobot')).map((c) => c.id)).toEqual(['roto']);
    const trabajo = await api.reanudar('cor-1', { vista: true });
    expect(trabajo.argumentos).toMatchObject({ nombre: 'Cortado', vista: true, en_curso: 'cor-1' });
    expect((await api.cortados('cartpole')).map((c) => c.id)).toEqual(['roto']);
  });

  it('reanudar o descartar uno que no existe da 404; uno no válido no se reanuda', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado({ id: 'roto', valido: false, motivo: 'dañado' }));
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    expect((await api.reanudar('nada').catch((e) => e)).estado).toBe(404);
    expect((await api.descartarCortado('nada').catch((e) => e)).estado).toBe(404);
    expect((await api.reanudar('roto').catch((e) => e)).estado).toBe(422);
    await api.descartarCortado('roto');
    expect(await api.cortados('cartpole')).toEqual([]);
  });

  it('BC no se reanuda con vista', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado({ metodo: 'bc', argumentos: { ...cortado().argumentos, metodo: 'bc' } }));
    const api = crearApiEntrenamientoSimulada({ almacen, dibujar });
    expect((await api.reanudar('cor-1', { vista: true }).catch((e) => e)).estado).toBe(422);
    expect(await api.cortados('cartpole')).toHaveLength(1);
  });
});
