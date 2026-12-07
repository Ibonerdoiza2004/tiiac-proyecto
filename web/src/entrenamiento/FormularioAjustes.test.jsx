import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import FormularioAjustes from './FormularioAjustes.jsx';

const ESQUEMA = {
  secciones: [{
    clave: 'gail',
    titulo: 'GAIL',
    campos: [
      { clave: 'iteraciones', etiqueta: 'Iteraciones', ayuda: 'Cuántas iteraciones da.', tipo: 'entero', valor: 20,
        nivel: 'basico' },
      { clave: 'sin_ayuda', etiqueta: 'Sin ayuda', tipo: 'entero', valor: 3, nivel: 'basico' },
      { clave: 'normalizar', etiqueta: 'Normalizar', ayuda: 'Normaliza las observaciones.', tipo: 'booleano',
        valor: false, nivel: 'basico' },
    ],
  }],
};

function montar(errores = {}) {
  render(<FormularioAjustes esquema={ESQUEMA} valores={{}} errores={errores} alCambiar={() => {}} />);
}

describe('FormularioAjustes', () => {
  it('la clave de configs/ solo sale al pasar el ratón por el nombre', () => {
    montar();
    expect(screen.getByText('GAIL')).toHaveAttribute('title', 'gail');
    expect(screen.getByText('Iteraciones')).toHaveAttribute('title', 'iteraciones');
    expect(screen.getByText('Normalizar')).toHaveAttribute('title', 'normalizar');
    expect(screen.queryByText('iteraciones')).toBeNull();
    expect(document.querySelector('code')).toBeNull();
  });

  it('la ayuda describe el campo; sin ayuda no queda un párrafo vacío', () => {
    montar();
    expect(screen.getByLabelText('Iteraciones')).toHaveAccessibleDescription('Cuántas iteraciones da.');
    expect(screen.getByRole('checkbox', { name: 'Normalizar' }))
      .toHaveAccessibleDescription('Normaliza las observaciones.');
    expect(screen.getByLabelText('Sin ayuda')).not.toHaveAttribute('aria-describedby');
    expect(document.querySelectorAll('.ajuste .nota')).toHaveLength(2);
  });

  it('el error se suma a la descripción, también sin ayuda', () => {
    montar({ 'gail.iteraciones': 'Tiene que ser un entero.', 'gail.sin_ayuda': 'Fuera de rango.' });
    expect(screen.getByLabelText('Iteraciones'))
      .toHaveAccessibleDescription('Cuántas iteraciones da. Tiene que ser un entero.');
    expect(screen.getByLabelText('Sin ayuda')).toHaveAccessibleDescription('Fuera de rango.');
  });
});
