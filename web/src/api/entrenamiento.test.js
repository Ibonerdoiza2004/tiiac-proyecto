import { describe, expect, it, vi } from 'vitest';

import { CLAVES_POSICION, METODOS, METODOS_CON_DATOS, METODOS_CON_VISTA, crearApiEntrenamiento } from './entrenamiento.js';

function dobles() {
  const http = { obtener: vi.fn().mockResolvedValue([]), enviar: vi.fn().mockResolvedValue({ id: 'e1' }),
    borrar: vi.fn().mockResolvedValue(null) };
  const trabajos = { seguir: vi.fn().mockReturnValue('conexion') };
  return { http, trabajos, api: crearApiEntrenamiento({ http, trabajos }) };
}

describe('constantes', () => {
  it('métodos, los que admiten vista y los que usan datos', () => {
    expect(Object.values(METODOS)).toEqual(['experto', 'bc', 'gail']);
    expect([...METODOS_CON_VISTA]).toEqual(['experto', 'gail']);
    expect([...METODOS_CON_DATOS]).toEqual(['bc', 'gail']);
    expect([...CLAVES_POSICION]).toEqual(['paso', 'iteracion', 'epoca']);
  });
});

describe('crearApiEntrenamiento', () => {
  it('usa las rutas HTTP de la API y pasa la señal de cancelación', async () => {
    const { http, api } = dobles();
    const senal = new AbortController().signal;
    await api.ajustes('cartpole', 'gail', { senal });
    await api.demostraciones('mountain car');
    await api.partidas('d/1');
    await api.cortados('acrobot');
    expect(http.obtener.mock.calls).toEqual([
      ['/laboratorio/cartpole/ajustes/gail', { senal }],
      ['/biblioteca/demostraciones', { parametros: { entorno: 'mountain car' }, senal: undefined }],
      ['/biblioteca/d%2F1/partidas'],
      ['/entrenamientos/cortados', { parametros: { entorno: 'acrobot' } }],
    ]);
  });

  it('crea con POST /entrenamientos y reanuda un cortado', async () => {
    const { http, api } = dobles();
    const senal = new AbortController().signal;
    expect(await api.crear({ entorno: 'cartpole', metodo: 'bc' }, { senal })).toEqual({ id: 'e1' });
    await api.reanudar('c?1', { vista: true }, { senal });
    await api.reanudar('c2');
    expect(http.enviar.mock.calls).toEqual([
      ['/entrenamientos', { entorno: 'cartpole', metodo: 'bc' }, { senal }],
      ['/entrenamientos/cortados/c%3F1/reanudar', { vista: true }, { senal }],
      ['/entrenamientos/cortados/c2/reanudar', {}, { senal: undefined }],
    ]);
  });

  it('descarta un cortado con DELETE y no devuelve nada', async () => {
    const { http, api } = dobles();
    expect(await api.descartarCortado('c/1')).toBeUndefined();
    expect(http.borrar).toHaveBeenCalledWith('/entrenamientos/cortados/c%2F1');
  });

  it('sigue el entrenamiento con el protocolo único de trabajos', () => {
    const { trabajos, api } = dobles();
    const callbacks = {};
    expect(api.seguir('e1', callbacks)).toBe('conexion');
    expect(trabajos.seguir).toHaveBeenCalledWith('e1', callbacks);
  });

  it('deja pasar los errores del servidor', async () => {
    const { http, api } = dobles();
    http.enviar.mockRejectedValueOnce(new Error('422'));
    await expect(api.crear({})).rejects.toThrow('422');
  });
});
