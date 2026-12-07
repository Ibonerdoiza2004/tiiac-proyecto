import { act, render, screen, waitFor, within } from '@testing-library/react';
import userEvent from '@testing-library/user-event';
import { describe, expect, it, vi } from 'vitest';

import App from './App.jsx';
import { ENTORNOS } from './entornos.js';
import { crearAlmacen } from './simulado/almacen.js';
import { crearApiBibliotecaSimulada, modelosIniciales } from './simulado/biblioteca.js';
import { crearApiCompararSimulada } from './simulado/comparar.js';
import { crearApiLaboratorioSimulada } from './simulado/laboratorio.js';
import { VISTAS } from './vistas.js';

const navegacion = () => screen.getByRole('navigation', { name: 'Navegación principal' });
const pestana = (nombre) => within(navegacion()).getByRole('button', { name: nombre });
const selector = () => screen.getByRole('combobox', { name: 'Entorno' });
const dibujoFalso = async () => new Blob(['imagen'], { type: 'image/jpeg' });

describe('App', () => {
  it('arranca en el Laboratorio con CartPole', () => {
    render(<App />);
    expect(pestana('Laboratorio')).toHaveAttribute('aria-pressed', 'true');
    expect(pestana('Comparar')).toHaveAttribute('aria-pressed', 'false');
    expect(pestana('Biblioteca')).toHaveAttribute('aria-pressed', 'false');
    expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent('Laboratorio de imitación');
    expect(selector()).toHaveValue('cartpole');
    expect(screen.getByRole('region', { name: 'Laboratorio' })).toBeInTheDocument();
  });

  it.each(VISTAS.map((vista) => [vista.etiqueta, vista]))(
    'la pestaña %s muestra su título y su contenido, y solo ese',
    async (_, vista) => {
      const usuario = userEvent.setup();
      render(<App vistaInicial={VISTAS.find((otra) => otra.id !== vista.id).id} />);
      await usuario.click(pestana(vista.etiqueta));

      expect(screen.getByRole('heading', { level: 1 })).toHaveTextContent(vista.titulo);
      expect(screen.getByText(vista.subtitulo)).toBeInTheDocument();
      for (const otra of VISTAS) {
        expect(pestana(otra.etiqueta)).toHaveAttribute('aria-pressed', String(otra.id === vista.id));
      }
      expect(screen.getAllByRole('region')).toHaveLength(1);
    },
  );

  it('ofrece los cinco entornos en orden', () => {
    render(<App />);
    const opciones = within(selector()).getAllByRole('option');
    expect(opciones.map((opcion) => opcion.value)).toEqual(ENTORNOS.map((entorno) => entorno.id));
    expect(opciones[0]).toHaveTextContent('1 · CartPole');
  });

  it.each(ENTORNOS.map((entorno) => [entorno.nombre, entorno]))(
    'al elegir %s cambia la descripción del entorno',
    async (_, entorno) => {
      const usuario = userEvent.setup();
      render(<App entornoInicial={entorno.id === 'cartpole' ? 'reacher' : 'cartpole'} />);
      await usuario.selectOptions(selector(), entorno.id);

      expect(selector()).toHaveValue(entorno.id);
      const contexto = screen.getByText(entorno.objetivo).closest('#contexto-entorno');
      expect(contexto).toHaveTextContent(`Etapa ${entorno.etapa} de 5`);
      expect(contexto).toHaveTextContent(`${entorno.gymnasium} · acciones ${entorno.acciones}`);
      expect(contexto.textContent.includes('se puede jugar a mano')).toBe(entorno.jugarAMano);
    },
  );

  it('conserva el entorno al cambiar de pestaña', async () => {
    const usuario = userEvent.setup();
    render(<App />);
    await usuario.selectOptions(selector(), 'acrobot');
    for (const vista of ['Comparar', 'Biblioteca', 'Laboratorio']) {
      await usuario.click(pestana(vista));
      expect(selector()).toHaveValue('acrobot');
      expect(screen.getByText(/Acrobot-v1/)).toBeInTheDocument();
    }
  });

  it('volver a pulsar la pestaña activa no cambia nada', async () => {
    const usuario = userEvent.setup();
    render(<App vistaInicial="comparar" />);
    await usuario.click(pestana('Comparar'));
    expect(pestana('Comparar')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByRole('region', { name: 'Comparación de modelos' })).toBeInTheDocument();
  });

  it('se maneja con el teclado', async () => {
    const usuario = userEvent.setup();
    render(<App />);
    await usuario.tab();
    expect(pestana('Laboratorio')).toHaveFocus();
    await usuario.tab();
    await usuario.keyboard('{Enter}');
    expect(pestana('Comparar')).toHaveAttribute('aria-pressed', 'true');
  });

  it.each([
    ['una pestaña', { vistaInicial: 'resultados' }],
    ['un entorno', { entornoInicial: 'pendulum' }],
  ])('no arranca con %s desconocido', (_, props) => {
    // React informa del error por la consola además de lanzarlo.
    const consola = console.error;
    console.error = () => {};
    try {
      expect(() => render(<App {...props} />)).toThrow(RangeError);
    } finally {
      console.error = consola;
    }
  });

  it('el Laboratorio solo deja jugar a mano en CartPole y MountainCar', async () => {
    const usuario = userEvent.setup();
    render(<App apiLaboratorio={crearApiLaboratorioSimulada({ dibujar: dibujoFalso })} />);
    const jugar = () => screen.getByRole('button', { name: 'Jugar tú' });
    expect(jugar()).toBeEnabled();
    await usuario.selectOptions(selector(), 'halfcheetah');
    expect(jugar()).toBeDisabled();
    expect(screen.getByText('HalfCheetah no se puede jugar a mano.'))
      .toBeInTheDocument();
    await usuario.selectOptions(selector(), 'mountaincar');
    expect(jugar()).toBeEnabled();
  });

  it('con una sesión abierta no se cambia de entorno y la sesión sigue al cambiar de pestaña',
    async () => {
      const usuario = userEvent.setup();
      render(<App apiLaboratorio={crearApiLaboratorioSimulada({ dibujar: dibujoFalso })} />);
      expect(selector()).toBeEnabled();
      await usuario.click(screen.getByRole('button', { name: 'Iniciar sesión' }));
      await waitFor(() => expect(selector()).toBeDisabled());
      expect(selector()).toHaveAttribute('title', 'Termina la sesión de juego para cambiarlo');

      await usuario.click(pestana('Comparar'));
      await usuario.click(pestana('Laboratorio'));
      expect(screen.getByRole('button', { name: 'Finalizar' })).toBeEnabled();

      await usuario.click(screen.getByRole('button', { name: 'Finalizar' }));
      // Sin ninguna partida terminada no hay nada que revisar y el entorno se libera.
      await waitFor(() => expect(selector()).toBeEnabled());
      expect(document.querySelector('.aviso')).toHaveTextContent('sin ninguna partida completa');
    });

  it('una comparación en marcha no bloquea el entorno: al cambiarlo sigue en el servidor y se vuelve a ver',
    async () => {
      const usuario = userEvent.setup();
      const trabajo = { id: 'c1', tipo: 'comparacion', estado: 'en_marcha', argumentos: { entorno: 'cartpole',
        modelos: [modelosIniciales('cartpole')[0].id], aleatorio: true, partidas: 50, semilla: 9000, vista: false } };
      const conexiones = [];
      const apiComparar = { modelos: async (entorno) => modelosIniciales(entorno),
        comparaciones: vi.fn(async (entorno) => (entorno === 'cartpole' ? [trabajo] : [])),
        configuracion: async () => ({ partidas_maximas: 1000 }),
        crear: vi.fn(async () => trabajo),
        seguir: vi.fn((id, callbacks) => {
          const conexion = { cerrar: vi.fn(), cancelar: vi.fn(), pausar: vi.fn(), reanudar: vi.fn(), ordenar: vi.fn() };
          conexiones.push(conexion);
          callbacks.alEstado(trabajo);
          return conexion;
        }) };
      render(<App vistaInicial="comparar" apiComparar={apiComparar} />);
      await usuario.click(await screen.findByRole('checkbox', { name: /Experto congelado/ }));
      await usuario.click(screen.getByRole('button', { name: 'Iniciar comparación' }));
      expect(await screen.findByRole('status')).toHaveTextContent('Comparando');
      expect(selector()).toBeEnabled();
      expect(selector()).not.toHaveAttribute('title');

      await usuario.selectOptions(selector(), 'acrobot');
      expect(conexiones[0].cerrar).toHaveBeenCalledOnce();
      expect(conexiones[0].cancelar).not.toHaveBeenCalled();
      expect(screen.queryByRole('status')).toBeNull();

      await usuario.selectOptions(selector(), 'cartpole');
      await usuario.click(await screen.findByRole('button', { name: 'Ver' }));
      expect(apiComparar.seguir).toHaveBeenLastCalledWith('c1', expect.any(Object));
      expect(screen.getByRole('status')).toHaveTextContent('Comparando');
      expect(apiComparar.crear).toHaveBeenCalledOnce();
    });

  it('una comparación que se crea mientras se cambia de entorno no aparece en el nuevo', async () => {
    const usuario = userEvent.setup();
    let responder;
    const trabajo = { id: 'c1', tipo: 'comparacion', estado: 'en_marcha', argumentos: { entorno: 'cartpole',
      modelos: [], aleatorio: true, partidas: 50, semilla: 9000, vista: false } };
    const apiComparar = { modelos: async (entorno) => modelosIniciales(entorno), comparaciones: async () => [],
      configuracion: async () => ({ partidas_maximas: 1000 }),
      crear: vi.fn(() => new Promise((resolver) => { responder = resolver; })), seguir: vi.fn() };
    render(<App vistaInicial="comparar" apiComparar={apiComparar} />);
    await usuario.click(await screen.findByRole('checkbox', { name: /Experto congelado/ }));
    await usuario.click(screen.getByRole('button', { name: 'Iniciar comparación' }));
    expect(screen.getByRole('status')).toHaveTextContent('Preparando…');
    await usuario.selectOptions(selector(), 'acrobot');
    await act(async () => responder(trabajo));
    expect(apiComparar.seguir).not.toHaveBeenCalled();
    expect(screen.queryByRole('status')).toBeNull();
  });

  it('solo bloquea la sesión de juego, no lo que siga en marcha en otra pestaña', async () => {
    const usuario = userEvent.setup();
    // Una comparación que se queda preparando no bloquea.
    const apiComparar = { modelos: async (entorno) => modelosIniciales(entorno), comparaciones: async () => [],
      configuracion: async () => ({ partidas_maximas: 1000 }),
      crear: vi.fn(() => new Promise(() => {})), seguir: vi.fn() };
    render(<App apiLaboratorio={crearApiLaboratorioSimulada({ dibujar: dibujoFalso })} apiComparar={apiComparar} />);
    await usuario.click(pestana('Comparar'));
    await usuario.click(await screen.findByRole('checkbox', { name: /Experto congelado/ }));
    await usuario.click(screen.getByRole('button', { name: 'Iniciar comparación' }));
    expect(apiComparar.crear).toHaveBeenCalledOnce();
    expect(selector()).toBeEnabled();

    await usuario.click(pestana('Laboratorio'));
    await usuario.click(screen.getByRole('button', { name: 'Iniciar sesión' }));
    await waitFor(() => expect(selector()).toBeDisabled());
    await usuario.click(screen.getByRole('button', { name: 'Finalizar' }));
    await waitFor(() => expect(document.querySelector('.aviso')).toHaveTextContent('sin ninguna partida completa'));
    expect(selector()).toBeEnabled();
  });

  it('la pestaña Comparar usa la API que recibe', async () => {
    const usuario = userEvent.setup();
    const apiComparar = { modelos: vi.fn(async () => []), comparaciones: vi.fn(async () => []), crear: vi.fn(),
      configuracion: vi.fn(async () => ({ partidas_maximas: 1000 })),
      seguir: vi.fn() };
    render(<App vistaInicial="comparar" entornoInicial="acrobot" apiComparar={apiComparar} />);
    expect(await screen.findByText(/No hay modelos de este entorno/)).toBeInTheDocument();
    expect(apiComparar.modelos).toHaveBeenCalledWith('acrobot');
    await usuario.selectOptions(selector(), 'reacher');
    await waitFor(() => expect(apiComparar.comparaciones).toHaveBeenLastCalledWith('reacher'));
  });

  it('la pestaña Biblioteca usa la API que recibe', async () => {
    const usuario = userEvent.setup();
    const apiBiblioteca = { modelos: vi.fn(async () => []), demostraciones: vi.fn(async () => []), elemento: vi.fn(),
      partidas: vi.fn(), crearSubconjunto: vi.fn() };
    render(<App vistaInicial="biblioteca" entornoInicial="mountaincar" apiBiblioteca={apiBiblioteca} />);
    expect(await screen.findByText('No hay modelos de MountainCar. Entrénalos en el Laboratorio.')).toBeInTheDocument();
    expect(apiBiblioteca.modelos).toHaveBeenCalledWith('mountaincar');
    await usuario.selectOptions(selector(), 'halfcheetah');
    await waitFor(() => expect(apiBiblioteca.demostraciones).toHaveBeenLastCalledWith('halfcheetah'));
  });

  it('al volver a Comparar y a la Biblioteca se ven los modelos nuevos sin pulsar «Actualizar»', async () => {
    const usuario = userEvent.setup();
    const almacen = crearAlmacen();
    render(<App vistaInicial="comparar" apiComparar={crearApiCompararSimulada({ almacen })}
      apiBiblioteca={crearApiBibliotecaSimulada({ almacen })} />);
    await screen.findByRole('checkbox', { name: /Experto congelado/ });
    await usuario.click(pestana('Biblioteca'));
    await screen.findByRole('button', { name: 'BC · 10 partidas' });
    await usuario.click(pestana('Laboratorio'));
    // Como si acabara un entrenamiento en el Laboratorio.
    almacen.modelos.push({ id: 'nuevo', nombre: 'Recién entrenado', entorno: 'cartpole', metodo: 'gail',
      incompleto: false, resumen: { unidad: 'iteraciones', paso: 20 } });
    await usuario.click(pestana('Comparar'));
    expect(await screen.findByRole('checkbox', { name: /Recién entrenado/ })).toBeInTheDocument();
    await usuario.click(pestana('Biblioteca'));
    expect(await screen.findByRole('button', { name: 'Recién entrenado' })).toBeInTheDocument();
  });
});
