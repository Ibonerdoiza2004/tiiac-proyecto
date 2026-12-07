import { fireEvent, render, screen } from '@testing-library/react';
import { describe, expect, it, vi } from 'vitest';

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
    expect(screen.getByRole('switch', { name: 'Normalizar' }))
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

const TODOS = {
  secciones: [{
    clave: 'trpo',
    titulo: 'TRPO',
    campos: [
      { clave: 'normalizar', etiqueta: 'Normalizar', tipo: 'booleano', valor: false, nivel: 'basico' },
      { clave: 'activacion', etiqueta: 'Activación', ayuda: 'Función entre capas.', tipo: 'opcion',
        opciones: ['relu', 'tanh'], valor: 'tanh', nivel: 'basico' },
      { clave: 'gamma', etiqueta: 'Descuento', tipo: 'real', min: 0, max: 1, valor: 0.995, nivel: 'basico' },
      { clave: 'pasos', etiqueta: 'Pasos', tipo: 'entero', min: 1, valor: 20, nivel: 'basico' },
      { clave: 'objetivo', etiqueta: 'Objetivo', tipo: 'real', valor: -90, nivel: 'basico' },
      { clave: 'capas', etiqueta: 'Capas', ayuda: 'Neuronas por capa.', tipo: 'lista_enteros', min: 1,
        valor: [100, 100], nivel: 'basico' },
    ],
  }],
};

function montarTodos(valores = {}, errores = {}) {
  const alCambiar = vi.fn();
  render(<FormularioAjustes esquema={TODOS} valores={valores} errores={errores} alCambiar={alCambiar} />);
  return alCambiar;
}

describe('controles de FormularioAjustes', () => {
  it('los sí/no son un interruptor que dice su estado', () => {
    const alCambiar = montarTodos();
    const interruptor = screen.getByRole('switch', { name: 'Normalizar' });
    expect(interruptor).not.toBeChecked();
    expect(screen.getByText('No')).toBeInTheDocument();
    fireEvent.click(interruptor);
    expect(alCambiar).toHaveBeenCalledExactlyOnceWith('trpo.normalizar', true);
  });

  it('el perfil de un interruptor cambiado se dice con Sí o No', () => {
    const alCambiar = montarTodos({ 'trpo.normalizar': true });
    const interruptor = screen.getByRole('switch', { name: 'Normalizar' });
    expect(interruptor).toBeChecked();
    expect(screen.getByText('Sí')).toBeInTheDocument();
    expect(screen.getByText('Perfil: No')).toBeInTheDocument();
    fireEvent.click(interruptor);
    expect(alCambiar).toHaveBeenCalledExactlyOnceWith('trpo.normalizar', false);
    expect(screen.queryByText(/Perfil: (true|false)/)).toBeNull();
  });

  it('las opciones son botones, con la elegida marcada', () => {
    const alCambiar = montarTodos({ 'trpo.activacion': 'relu' });
    const grupo = screen.getByRole('radiogroup', { name: 'Activación' });
    expect(grupo).toHaveAccessibleDescription('Función entre capas.');
    expect(screen.getByRole('radio', { name: 'relu' })).toBeChecked();
    expect(screen.getByRole('radio', { name: 'tanh' })).not.toBeChecked();
    expect(screen.queryByRole('combobox')).toBeNull();
    fireEvent.click(screen.getByRole('radio', { name: 'tanh' }));
    expect(alCambiar).toHaveBeenCalledExactlyOnceWith('trpo.activacion', 'tanh');
    expect(screen.getByText('Perfil: tanh')).toBeInTheDocument();
  });

  it('un real con mínimo y máximo tiene deslizador y su número, que se sigue escribiendo', () => {
    const alCambiar = montarTodos();
    const deslizador = screen.getByRole('slider', { name: 'Descuento, deslizador' });
    expect(deslizador).toHaveAttribute('min', '0');
    expect(deslizador).toHaveAttribute('max', '1');
    expect(deslizador).toHaveAttribute('step', '0.001');
    expect(deslizador).toHaveValue('0.995');
    expect(screen.getByLabelText('Descuento')).toHaveValue('0,995');
    fireEvent.change(deslizador, { target: { value: '0.9' } });
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.gamma', '0,9');
    fireEvent.change(screen.getByLabelText('Descuento'), { target: { value: '0,99' } });
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.gamma', '0,99');
  });

  it('el deslizador sigue a lo escrito y, si no vale, se queda en el perfil', () => {
    montarTodos({ 'trpo.gamma': '0,5' });
    expect(screen.getByRole('slider', { name: 'Descuento, deslizador' })).toHaveValue('0.5');
  });

  it('el deslizador no se mueve con lo que no vale', () => {
    montarTodos({ 'trpo.gamma': 'abc' }, { 'trpo.gamma': 'Escribe un número.' });
    expect(screen.getByRole('slider', { name: 'Descuento, deslizador' })).toHaveValue('0.995');
    expect(screen.getByLabelText('Descuento')).toHaveAttribute('aria-invalid', 'true');
  });

  it('los números positivos tienen ×½ y ×2', () => {
    const alCambiar = montarTodos();
    fireEvent.click(screen.getByRole('button', { name: 'Doble de Pasos' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.pasos', '40');
    fireEvent.click(screen.getByRole('button', { name: 'Mitad de Pasos' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.pasos', '10');
    expect(screen.getByLabelText('Pasos')).toHaveValue('20');
  });

  it('×½ y ×2 se desactivan si no cambiarían nada o lo escrito no vale', () => {
    montarTodos({ 'trpo.pasos': '1' });
    expect(screen.getByRole('button', { name: 'Mitad de Pasos' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Doble de Pasos' })).toBeEnabled();
  });

  it('con lo escrito que no vale, ×½ y ×2 no están disponibles', () => {
    montarTodos({ 'trpo.pasos': 'x' });
    expect(screen.getByRole('button', { name: 'Mitad de Pasos' })).toBeDisabled();
    expect(screen.getByRole('button', { name: 'Doble de Pasos' })).toBeDisabled();
  });

  it('los que pueden ser negativos se escriben en una caja, sin botones ni deslizador', () => {
    montarTodos();
    expect(screen.getByLabelText('Objetivo')).toHaveValue('-90');
    expect(screen.queryByRole('button', { name: /de Objetivo$/ })).toBeNull();
    expect(screen.queryByRole('slider', { name: /Objetivo/ })).toBeNull();
  });

  it('las capas son fichas que se editan, se quitan y se añaden', () => {
    const alCambiar = montarTodos();
    const grupo = screen.getByRole('group', { name: 'Capas' });
    expect(grupo).toHaveAccessibleDescription('Neuronas por capa.');
    expect(screen.getByLabelText('Capas, capa 1')).toHaveValue('100');
    expect(screen.getByLabelText('Capas, capa 2')).toHaveValue('100');
    fireEvent.change(screen.getByLabelText('Capas, capa 2'), { target: { value: '64' } });
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.capas', '100, 64');
    fireEvent.click(screen.getByRole('button', { name: 'Quitar la capa 1 de Capas' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.capas', '100');
    fireEvent.click(screen.getByRole('button', { name: 'Añadir una capa a Capas' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.capas', '100, 100, 100');
  });

  it('una ficha vacía se marca con el error', () => {
    montarTodos({ 'trpo.capas': '64, ' }, { 'trpo.capas': 'Escribe números enteros.' });
    expect(screen.getByLabelText('Capas, capa 2')).toHaveValue('');
    expect(screen.getByLabelText('Capas, capa 1')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByRole('group', { name: 'Capas' }))
      .toHaveAccessibleDescription('Neuronas por capa. Escribe números enteros.');
    expect(screen.getByText('Perfil: 100, 100')).toBeInTheDocument();
  });

  it('«Quitar» quita esa capa, no otra', () => {
    const alCambiar = montarTodos({ 'trpo.capas': '100, 64, 32' });
    fireEvent.click(screen.getByRole('button', { name: 'Quitar la capa 2 de Capas' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.capas', '100, 32');
    fireEvent.click(screen.getByRole('button', { name: 'Quitar la capa 1 de Capas' }));
    expect(alCambiar).toHaveBeenLastCalledWith('trpo.capas', '64, 32');
  });

  it('una capa sola no tiene «Quitar»', () => {
    montarTodos({ 'trpo.capas': '64' });
    expect(screen.getByRole('button', { name: 'Quitar la capa 1 de Capas' })).toBeDisabled();
  });
});

