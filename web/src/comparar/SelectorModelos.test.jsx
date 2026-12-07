import { render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import SelectorModelos from './SelectorModelos.jsx';

const modelo = (id, tipo, nombre) => ({ id, tipo, nombre, valido: true, motivo: null, origen: 'dashboard' });

function montar(modelos) {
  render(<SelectorModelos modelos={modelos} error={null} elegidos={new Set()} aleatorio={false}
    alCambiar={() => {}} alCambiarAleatorio={() => {}} alActualizar={() => {}} />);
}

const nombres = (titulo) => [...within(screen.getByRole('heading', { name: titulo }).parentElement)
  .getAllByRole('checkbox')].map((c) => c.closest('label').querySelector('strong').textContent);

describe('SelectorModelos', () => {
  it('agrupa por tipo (expertos, GAIL, BC) y ordena por nombre, con los números en su orden', () => {
    const lista = [
      modelo('b10', 'bc', 'BC · 10 partidas · repetición 0'),
      modelo('g2', 'gail', 'gail mío'),
      modelo('e2', 'experto', 'Experto del dashboard'),
      modelo('b4', 'bc', 'BC · 4 partidas · repetición 0'),
      modelo('g1', 'gail', 'GAIL · 1 partida · repetición 0'),
      modelo('e1', 'experto', 'Experto congelado'),
      modelo('b1', 'bc', 'BC · 1 partida · repetición 0'),
    ];
    const copia = [...lista];
    montar(lista);
    expect([...screen.getAllByRole('heading')].map((h) => h.textContent))
      .toEqual(['Expertos', 'GAIL', 'BC', 'Referencia']);
    expect(nombres('Expertos')).toEqual(['Experto congelado', 'Experto del dashboard']);
    expect(nombres('GAIL')).toEqual(['GAIL · 1 partida · repetición 0', 'gail mío']);
    expect(nombres('BC')).toEqual(['BC · 1 partida · repetición 0', 'BC · 4 partidas · repetición 0',
      'BC · 10 partidas · repetición 0']);
    // No cambia el orden de la lista que recibe.
    expect(lista).toEqual(copia);
  });

  it.each([[['z', 'a']], [['a', 'z']]])('con el mismo nombre desempata el id (llegan %j)', (orden) => {
    const origen = { a: 'congelado', z: 'entrega' };
    montar(orden.map((id) => ({ ...modelo(id, 'bc', 'Igual'), origen: origen[id] })));
    expect([...document.querySelectorAll('.eleccion .apagado')].slice(0, 2).map((s) => s.textContent))
      .toEqual(['congelado', 'del experimento']);
  });
});
