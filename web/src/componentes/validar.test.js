import { describe, expect, it } from 'vitest';

import { LARGO_GRUPO, LARGO_NOMBRE, leerGrupo, leerNombre, leerSemilla } from './validar.js';

describe('leerNombre', () => {
  it.each([['', undefined], ['   ', undefined], [' a ', 'a'], ['x'.repeat(LARGO_NOMBRE), 'x'.repeat(LARGO_NOMBRE)],
    ['x'.repeat(LARGO_NOMBRE + 1), null]])('%j → %j', (texto, esperado) => {
    expect(leerNombre(texto)).toBe(esperado);
  });
});

describe('leerSemilla', () => {
  it.each([['', undefined], [' ', undefined], ['0', 0], [' 42 ', 42], [String(Number.MAX_SAFE_INTEGER), Number.MAX_SAFE_INTEGER],
    [String(Number.MAX_SAFE_INTEGER + 2), null], ['-1', null], ['1.0', null], ['1e3', null], ['abc', null],
    ['0x10', null]])('%j → %j', (texto, esperado) => {
    expect(leerSemilla(texto)).toBe(esperado);
  });
});

describe('leerGrupo', () => {
  it.each([['', undefined], ['dashboard-cartpole', 'dashboard-cartpole'], ['A.b_c-1', 'A.b_c-1'],
    ['g'.repeat(LARGO_GRUPO), 'g'.repeat(LARGO_GRUPO)], ['g'.repeat(LARGO_GRUPO + 1), null], ['a b', null],
    ['ñ', null], ['a/b', null]])('%j → %j', (texto, esperado) => {
    expect(leerGrupo(texto)).toBe(esperado);
  });
});
