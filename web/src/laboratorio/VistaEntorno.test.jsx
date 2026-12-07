import { render, screen } from '@testing-library/react';
import { describe, expect, it } from 'vitest';

import VistaEntorno from './VistaEntorno.jsx';

describe('VistaEntorno', () => {
  it('lleva el rótulo «Vista del entorno» salvo que se quite', () => {
    const { rerender } = render(<VistaEntorno imagen={null} nombre="CartPole" />);
    expect(screen.getByText('Vista del entorno')).toBeInTheDocument();
    rerender(<VistaEntorno imagen={null} nombre="CartPole" etiqueta="Otra" />);
    expect(screen.getByText('Otra')).toBeInTheDocument();
    rerender(<VistaEntorno imagen={null} nombre="CartPole" etiqueta={null} />);
    expect(screen.queryByText('Vista del entorno')).toBeNull();
    expect(screen.getByText('Inicia una sesión para ver el entorno.')).toBeInTheDocument();
  });
});
