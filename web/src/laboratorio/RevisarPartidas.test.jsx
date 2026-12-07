import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

import RevisarPartidas from './RevisarPartidas.jsx';

const PARTIDAS = [{ indice: 0, pasos: 10, retorno: 10, semilla: 1 }, { indice: 1, pasos: 7, retorno: 7, semilla: 2 }];
const FECHA = /\d\d\/\d\d \d\d:\d\d$/;

function montar(modo, entorno) {
  const alGuardar = vi.fn();
  render(<RevisarPartidas partidas={PARTIDAS} alGuardar={alGuardar} alDescartar={() => {}} modo={modo}
    entorno={entorno} />);
  return alGuardar;
}

const nombre = () => screen.getByRole('textbox', { name: 'Nombre del conjunto' });
const guardar = () => fireEvent.click(screen.getByRole('button', { name: 'Guardar en la biblioteca' }));

describe('RevisarPartidas', () => {
  // Regresión: el ejemplo era siempre «cartpole_humano_1», también en MountainCar y con el
  // experto, y vacío daba error aunque pareciera un valor por defecto.
  it.each([
    ['manual', 'CartPole', 'Partidas a mano · CartPole · '],
    ['manual', 'MountainCar', 'Partidas a mano · MountainCar · '],
    ['experto', 'CartPole', 'Partidas del experto · CartPole · '],
    ['experto', 'HalfCheetah', 'Partidas del experto · HalfCheetah · '],
  ])('sin nombre (%s, %s) guarda con el de por defecto, que se ve como ejemplo', (modo, entorno, inicio) => {
    const alGuardar = montar(modo, entorno);
    expect(nombre().getAttribute('placeholder').startsWith(`Por defecto: ${inicio}`)).toBe(true);
    guardar();
    expect(screen.queryByText('Escribe un nombre para el conjunto.')).not.toBeInTheDocument();
    expect(alGuardar).toHaveBeenCalledTimes(1);
    const [usado, indices] = alGuardar.mock.calls[0];
    expect(usado.startsWith(inicio)).toBe(true);
    expect(usado).toMatch(FECHA);
    expect(`Por defecto: ${usado}`).toBe(nombre().getAttribute('placeholder'));
    expect(indices).toEqual([0, 1]);
  });

  it('solo con espacios también usa el de por defecto', () => {
    const alGuardar = montar('manual', 'CartPole');
    fireEvent.change(nombre(), { target: { value: '   ' } });
    guardar();
    expect(alGuardar.mock.calls[0][0]).toMatch(/^Partidas a mano · CartPole · /);
  });

  it('con un nombre escrito usa ese', () => {
    const alGuardar = montar('experto', 'Reacher');
    fireEvent.change(nombre(), { target: { value: 'mis partidas' } });
    guardar();
    expect(alGuardar).toHaveBeenCalledWith('mis partidas', [0, 1]);
  });

  it('un nombre demasiado largo sigue sin valer', () => {
    const alGuardar = montar('manual', 'CartPole');
    fireEvent.change(nombre(), { target: { value: 'x'.repeat(101) } });
    guardar();
    expect(alGuardar).not.toHaveBeenCalled();
    expect(screen.getByText('Como mucho 100 caracteres.')).toBeInTheDocument();
  });

  it('sin partidas elegidas no guarda, aunque el nombre sea el de por defecto', () => {
    const alGuardar = montar('manual', 'CartPole');
    for (const casilla of screen.getAllByRole('checkbox')) {
      fireEvent.click(casilla);
    }
    guardar();
    expect(alGuardar).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent('Elige al menos una partida.');
  });
});
