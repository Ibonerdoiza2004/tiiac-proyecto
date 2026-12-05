import { describe, expect, it, vi } from 'vitest';

import { MODOS, PARTIDA_TERMINADA, crearApiLaboratorio } from './laboratorio.js';

function dobles() {
  const http = { obtener: vi.fn().mockResolvedValue({ fps: 50 }), enviar: vi.fn().mockResolvedValue({ id: 's1' }),
    borrar: vi.fn().mockResolvedValue(null) };
  const trabajos = { seguir: vi.fn().mockReturnValue('conexion') };
  return { http, trabajos, api: crearApiLaboratorio({ http, trabajos }) };
}

describe('constantes', () => {
  it('modos y evento de partida terminada', () => {
    expect(MODOS).toEqual({ MANUAL: 'manual', EXPERTO: 'experto' });
    expect(PARTIDA_TERMINADA).toBe('partida_terminada');
  });
});

describe('crearApiLaboratorio', () => {
  it('pide la configuración de juego del entorno', async () => {
    const { http, api } = dobles();
    expect(await api.configuracion('mountain car')).toEqual({ fps: 50 });
    expect(http.obtener).toHaveBeenCalledWith('/laboratorio/mountain%20car');
  });

  it('crea la sesión con POST /sesiones y la sigue con el protocolo de trabajos', async () => {
    const { http, trabajos, api } = dobles();
    const datos = { entorno: 'cartpole', modo: 'experto', partidas: 3, vista: false };
    expect(await api.crearSesion(datos)).toEqual({ id: 's1' });
    expect(http.enviar).toHaveBeenCalledWith('/sesiones', datos);
    const callbacks = {};
    expect(api.seguir('s1', callbacks)).toBe('conexion');
    expect(trabajos.seguir).toHaveBeenCalledWith('s1', callbacks);
  });

  it('guarda partidas enteras por índice y descarta con DELETE, codificando el id', async () => {
    const { http, api } = dobles();
    await api.guardar('s/1', { nombre: 'mías', partidas: [0, 2] });
    expect(http.enviar).toHaveBeenCalledWith('/sesiones/s%2F1/guardar', { nombre: 'mías', partidas: [0, 2] });
    expect(await api.descartar('s/1')).toBeUndefined();
    expect(http.borrar).toHaveBeenCalledWith('/sesiones/s%2F1');
    await api.descartar('s1', { alSalir: true });
    expect(http.borrar).toHaveBeenLastCalledWith('/sesiones/s1', { alSalir: true });
  });

  it('los expertos salen de los modelos de la biblioteca del entorno', async () => {
    const { http, api } = dobles();
    http.obtener.mockResolvedValueOnce([{ id: 'e', tipo: 'experto' }, { id: 'g', tipo: 'gail' }, { id: 'b', tipo: 'bc' }]);
    expect(await api.expertos('cartpole')).toEqual([{ id: 'e', tipo: 'experto' }]);
    expect(http.obtener).toHaveBeenLastCalledWith('/biblioteca/modelos', { parametros: { entorno: 'cartpole' } });
  });

  it('deja pasar los errores del servidor', async () => {
    const { http, api } = dobles();
    http.enviar.mockRejectedValueOnce(new Error('503'));
    await expect(api.crearSesion({})).rejects.toThrow('503');
  });
});
