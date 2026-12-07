import { describe, expect, it } from 'vitest';

import { contar, eleccionInicial, nombreSesionPorDefecto, validarRevision } from './revision.js';

const PARTIDAS = [
  { indice: 0, pasos: 10, retorno: 10, semilla: 1 },
  { indice: 1, pasos: 25, retorno: 25, semilla: 2 },
  { indice: 2, pasos: 5, retorno: 5, semilla: 3 },
];

describe('contar', () => {
  it.each([[0, '0 partidas'], [1, '1 partida'], [2, '2 partidas']])('%i → %s', (n, texto) => {
    expect(contar(n, 'partida', 'partidas')).toBe(texto);
  });
});

describe('eleccionInicial', () => {
  it('elige todas las partidas', () => {
    expect([...eleccionInicial(PARTIDAS)]).toEqual([0, 1, 2]);
  });

  it('sin partidas no elige nada', () => {
    expect(eleccionInicial([]).size).toBe(0);
  });
});

describe('validarRevision', () => {
  // Las 8 elecciones posibles de tres partidas: todas se guardan enteras y en orden.
  it.each([[[]], [[0]], [[1]], [[2]], [[0, 1]], [[0, 2]], [[2, 1]], [[2, 0, 1]]])(
    'elegidas %j', (elegidas) => {
      const revision = validarRevision(PARTIDAS, new Set(elegidas), 'mío');
      const orden = [...elegidas].sort((a, b) => a - b);
      expect(revision.seleccion).toEqual(orden);
      expect(revision.totales).toEqual({ partidas: elegidas.length,
        pares: orden.reduce((suma, i) => suma + PARTIDAS[i].pasos, 0) });
      expect(revision.valida).toBe(elegidas.length > 0);
      expect(revision.errores.general).toBe(elegidas.length ? undefined : 'Elige al menos una partida.');
    },
  );

  it('ignora índices que no son de la sesión', () => {
    expect(validarRevision(PARTIDAS, new Set([7]), 'mío')).toMatchObject({ valida: false, seleccion: [] });
  });

  it.each([['', 'Escribe un nombre para el conjunto.'], ['   ', 'Escribe un nombre para el conjunto.'],
    [undefined, 'Escribe un nombre para el conjunto.'], ['x'.repeat(101), 'Como mucho 100 caracteres.']])(
    'el nombre %j no vale', (nombre, error) => {
      const revision = validarRevision(PARTIDAS, new Set([0]), nombre);
      expect(revision.valida).toBe(false);
      expect(revision.errores.nombre).toBe(error);
    },
  );

  it.each([['a'], [' mío '], ['x'.repeat(100)]])('el nombre %j vale', (nombre) => {
    expect(validarRevision(PARTIDAS, new Set([0]), nombre).valida).toBe(true);
  });
});

describe('nombreSesionPorDefecto', () => {
  const fecha = new Date(2026, 11, 5, 9, 7);
  it.each([
    ['manual', 'CartPole', 'Partidas a mano · CartPole · 05/12 09:07'],
    ['experto', 'MountainCar', 'Partidas del experto · MountainCar · 05/12 09:07'],
  ])('%s en %s', (modo, entorno, esperado) => {
    expect(nombreSesionPorDefecto(modo, entorno, fecha)).toBe(esperado);
  });

  it('cabe en el máximo de un nombre', () => {
    expect(nombreSesionPorDefecto('experto', 'HalfCheetah', fecha).length).toBeLessThanOrEqual(100);
  });
});
