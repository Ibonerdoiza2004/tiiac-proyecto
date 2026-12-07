import { fireEvent, render, screen, within } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import Curvas from './Curvas.jsx';

const SERIES = {
  'trpo/longitud_media': [[1, 20], [2, 30]],
  'trpo/recompensa_gail_media': [[1, 0.25], [2, 0.5]],
  'validacion/retorno_medio': [[2, 150]],
  'discriminador/acierto_experto': [[1, 0.9], [2, 0.875]],
};

const fichas = () => within(screen.getByRole('group', { name: 'Últimos valores' }));

describe('Curvas', () => {
  it('una ficha por medida principal con su último valor; la primera se dibuja', () => {
    render(<Curvas series={SERIES} unidad="iteraciones" />);
    const botones = fichas().getAllByRole('button');
    expect(botones.map((b) => b.textContent)).toEqual([
      'Recompensa de GAIL0,5', 'Puntuación de validación150', 'Aciertos del discriminador con el experto0,875']);
    expect(botones[0]).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('img', { name: /^Recompensa de GAIL: 2 puntos/ })).toBeInTheDocument();
  });

  it('pulsar una ficha elige su curva, también en el desplegable', () => {
    render(<Curvas series={SERIES} unidad="iteraciones" />);
    fireEvent.click(fichas().getByRole('button', { name: /Puntuación de validación/ }));
    expect(fichas().getByRole('button', { name: /Puntuación de validación/ }))
      .toHaveAttribute('aria-pressed', 'true');
    expect(fichas().getByRole('button', { name: /Recompensa de GAIL/ })).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('combobox', { name: 'Medida' })).toHaveValue('validacion/retorno_medio');
    expect(screen.getByRole('img', { name: /^Puntuación de validación: 1 puntos, último valor 150/ }))
      .toBeInTheDocument();
  });

  it('el desplegable elige también las que no tienen ficha; ninguna ficha queda marcada', () => {
    render(<Curvas series={SERIES} unidad="iteraciones" />);
    fireEvent.change(screen.getByRole('combobox', { name: 'Medida' }), { target: { value: 'trpo/longitud_media' } });
    expect(screen.getByRole('img', { name: /^Duración media de las partidas/ })).toBeInTheDocument();
    for (const boton of fichas().getAllByRole('button')) {
      expect(boton).toHaveAttribute('aria-pressed', 'false');
    }
  });

  it('sin medidas principales no hay fichas', () => {
    render(<Curvas series={{ 'trpo/longitud_media': [[1, 20]] }} unidad="iteraciones" />);
    expect(screen.queryByRole('group', { name: 'Últimos valores' })).not.toBeInTheDocument();
  });

  it('la ficha sigue al último valor que llega', () => {
    const { rerender } = render(<Curvas series={SERIES} unidad="iteraciones" />);
    rerender(<Curvas series={{ ...SERIES, 'validacion/retorno_medio': [[2, 150], [4, 321.5]] }}
      unidad="iteraciones" />);
    expect(fichas().getByRole('button', { name: /Puntuación de validación/ })).toHaveTextContent('322');
  });
});
