import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ErrorApi } from '../api/http.js';
import { apiConSocket, mensajes, trabajoDePrueba } from '../pruebas/apiConSocket.js';
import { crearApiLaboratorioSimulada } from '../simulado/laboratorio.js';
import ExplorarGenerar from './ExplorarGenerar.jsx';
import { ESPERA_FIN_MS } from './useSesionJuego.js';

const dibujar = async () => new Blob(['imagen'], { type: 'image/jpeg' });

/** API simulada que además apunta las órdenes que manda la interfaz. */
function apiEspia(base = crearApiLaboratorioSimulada({ dibujar })) {
  const acciones = [];
  const ordenes = [];
  const api = {
    ...base,
    crearSesion: vi.fn(base.crearSesion),
    guardar: vi.fn(base.guardar),
    descartar: vi.fn(base.descartar),
    seguir(id, callbacks) {
      const conexion = base.seguir(id, callbacks);
      return { ...conexion, ordenar: (orden) => {
        ordenes.push(orden.tipo);
        if (orden.tipo === 'accion') {
          acciones.push(orden.accion);
        }
        return conexion.ordenar(orden);
      } };
    },
  };
  return { api, acciones, ordenes };
}

const avanzar = (ms) => act(() => vi.advanceTimersByTimeAsync(ms));
const boton = (nombre) => screen.getByRole('button', { name: nombre });
const contador = (nombre) => Number(screen.getByText(nombre).nextElementSibling.textContent.split(' ')[0]);

// Con los relojes falsos de Vitest, userEvent se queda esperando un temporizador que
// nunca avanza; fireEvent es síncrono y no tiene ese problema.
const usuario = {
  click: async (elemento) => {
    fireEvent.click(elemento);
    await avanzar(0);
  },
  clear: async (campo) => fireEvent.change(campo, { target: { value: '' } }),
  type: async (campo, texto) => fireEvent.change(campo, { target: { value: `${campo.value}${texto}` } }),
};

async function montar(entorno, api, alCambiarOcupado) {
  render(<ExplorarGenerar entorno={entorno} api={api} alCambiarOcupado={alCambiarOcupado} />);
  await avanzar(0);
}

/** Juega una partida de CartPole empujando a la derecha hasta que cae. */
async function jugarPartida() {
  fireEvent.keyDown(window, { key: 'ArrowRight' });
  await avanzar(2000);
  fireEvent.keyUp(window, { key: 'ArrowRight' });
  await avanzar(40);
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('Jugar tú', () => {
  it('la repetición de una tecla que sigue pulsada no da por empezada la partida siguiente', async () => {
    // Regresión: la marcaba como empezada sin mandar nada y el servidor seguía esperando.
    const { api, ordenes } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await avanzar(2100);
    expect(contador('Partida')).toBe(2);
    const antes = ordenes.length;
    fireEvent.keyDown(window, { key: 'ArrowRight', repeat: true });
    await avanzar(500);
    expect(ordenes.slice(antes)).toEqual([]);
    expect(screen.getByRole('status')).toHaveTextContent('Esperando para empezar');
    expect(boton('Empezar partida')).toBeInTheDocument();
    // Cualquier otra tecla la sigue empezando, con la flecha aún pulsada.
    fireEvent.keyDown(window, { key: 'x' });
    await avanzar(100);
    expect(ordenes.slice(antes)).toEqual(['empezar']);
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
  });

  it('soltar una de dos teclas pulsadas manda la otra y empieza la partida que espera', async () => {
    const { api, ordenes, acciones } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    fireEvent.keyDown(window, { key: 'ArrowRight' });
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    await avanzar(2100);
    expect(contador('Partida')).toBe(2);
    expect(screen.getByRole('status')).toHaveTextContent('Esperando para empezar');
    const antes = ordenes.length;
    fireEvent.keyUp(window, { key: 'ArrowLeft' });
    await avanzar(100);
    expect(ordenes.slice(antes)).toEqual(['accion']);
    expect(acciones.at(-1)).toBe(1);
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
  });

  it('juega a CartPole con el teclado, revisa y guarda partidas enteras', async () => {
    const { api, acciones } = apiEspia();
    const ocupado = vi.fn();
    await montar('cartpole', api, ocupado);
    expect(boton('Jugar tú')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('Inicia una sesión para ver el entorno.')).toBeInTheDocument();

    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    expect(ocupado).toHaveBeenLastCalledWith(true);
    expect(screen.getByRole('status')).toHaveTextContent('Esperando para empezar');
    expect(screen.getByText('Pulsa cualquier tecla para empezar la partida.')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: 'CartPole: última imagen de la partida' }))
      .toHaveAttribute('src', expect.stringMatching(/^blob:/));
    expect(boton('Jugar tú')).toBeDisabled();

    fireEvent.keyDown(window, { key: 'ArrowRight' });
    await avanzar(100);
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
    expect(screen.getByText(/Mantén ← o →/)).toBeInTheDocument();
    await avanzar(2000);
    // La siguiente partida espera a empezar aunque la tecla siga pulsada.
    expect(contador('Partidas terminadas')).toBe(1);
    expect(contador('Partida')).toBe(2);
    expect(screen.getByRole('status')).toHaveTextContent('Esperando para empezar');
    fireEvent.keyUp(window, { key: 'ArrowRight' });
    await avanzar(40);
    await jugarPartida();
    expect(contador('Partidas terminadas')).toBe(2);
    expect(contador('Pares recogidos')).toBeGreaterThan(2);
    expect(acciones).toEqual([1, null, 1, null]);

    await usuario.click(boton('Finalizar'));
    await avanzar(0);
    const revision = screen.getByRole('form', { name: 'Revisar partidas' });
    const casillas = within(revision).getAllByRole('checkbox');
    expect(casillas).toHaveLength(2);
    expect(within(revision).queryAllByRole('spinbutton')).toHaveLength(0);

    // Sin nombre, el de por defecto (antes salía un ejemplo fijo, «cartpole_humano_1», y vacío
    // daba error).
    const nombreConjunto = within(revision).getByRole('textbox', { name: 'Nombre del conjunto' });
    expect(nombreConjunto).toHaveAttribute('placeholder',
      expect.stringMatching(/^Por defecto: Partidas a mano · CartPole · \d\d\/\d\d \d\d:\d\d$/));

    await usuario.click(casillas[0]);
    await usuario.type(within(revision).getByRole('textbox', { name: 'Nombre del conjunto' }), 'mis partidas');
    await usuario.click(within(revision).getByRole('button', { name: 'Guardar en la biblioteca' }));
    await avanzar(0);
    expect(api.guardar.mock.calls[0][1]).toEqual({ nombre: 'mis partidas', partidas: [1] });
    expect(screen.getByText(/Guardado «mis partidas»: 1 partida y \d+ pares/)).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(false);
    expect(boton('Iniciar sesión')).toBeEnabled();
    // Regresión: los contadores y la imagen se quedaban con los de la sesión guardada.
    expect(screen.getByText('Partida').nextElementSibling).toHaveTextContent(/^1$/);
    expect(screen.getByText('Puntuación').nextElementSibling).toHaveTextContent(/^0$/);
    expect(contador('Pares recogidos')).toBe(0);
    expect(contador('Partidas terminadas')).toBe(0);
    expect(screen.queryByRole('img', { name: /última imagen/ })).toBeNull();
  });

  it('cualquier tecla empieza la partida; en CartPole, sin tecla de control sigue parada', async () => {
    const { api, ordenes } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    fireEvent.keyDown(window, { key: 'Enter' });
    fireEvent.keyDown(window, { key: 'Enter', repeat: true });
    await avanzar(100);
    expect(ordenes).toEqual(['empezar']);
    // Ya empezada: espera una tecla de control, no otra cualquiera.
    expect(screen.getByRole('status')).toHaveTextContent('Esperando tecla');
    fireEvent.keyDown(window, { key: 'Enter' });
    expect(ordenes).toEqual(['empezar']);
  });

  it('en MountainCar, al empezar con el botón sigue sin tecla (no acelerar)', async () => {
    const { api, ordenes } = apiEspia();
    await montar('mountaincar', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    await usuario.click(boton('Empezar partida'));
    await avanzar(200);
    expect(ordenes).toEqual(['empezar']);
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
    expect(screen.queryByRole('button', { name: 'Empezar partida' })).toBeNull();
  });

  it('manda la última flecha pulsada, no repite y suelta al perder el foco', async () => {
    const { api, acciones } = apiEspia();
    await montar('mountaincar', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(50);
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    fireEvent.keyDown(window, { key: 'ArrowLeft', repeat: true });
    fireEvent.keyDown(window, { key: 'd' });
    fireEvent.keyUp(window, { key: 'd' });
    fireEvent.blur(window);
    fireEvent.blur(window);
    expect(acciones).toEqual([0, 2, 0, null]);
  });

  it('las teclas no hacen nada al escribir en un campo', async () => {
    const { api, ordenes } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(50);
    const campo = document.createElement('input');
    document.body.append(campo);
    fireEvent.keyDown(campo, { key: 'ArrowRight' });
    fireEvent.keyDown(campo, { key: 'a' });
    campo.remove();
    expect(ordenes).toEqual([]);
  });

  it('los botones en pantalla empujan mientras se mantienen y empiezan la partida', async () => {
    const { api, acciones } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(50);
    fireEvent.pointerDown(boton('Derecha'));
    await avanzar(0);
    expect(screen.queryByRole('button', { name: 'Empezar partida' })).toBeNull();
    fireEvent.pointerUp(boton('Derecha'));
    fireEvent.pointerDown(boton('Izquierda'));
    fireEvent.pointerLeave(boton('Izquierda'));
    expect(acciones).toEqual([1, null, 0, null]);
  });

  it('finalizar sin partidas terminadas avisa de que no hay nada que guardar', async () => {
    const { api } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(50);
    await usuario.click(boton('Finalizar'));
    await avanzar(0);
    expect(document.querySelector('.aviso')).toHaveTextContent('sin ninguna partida completa');
    expect(screen.queryByRole('form')).not.toBeInTheDocument();
    expect(boton('Iniciar sesión')).toBeEnabled();
  });

  it('las teclas dejan de mandar acciones al terminar la sesión', async () => {
    const { api, acciones } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(50);
    // Mientras se juega, las flechas no desplazan la página (fireEvent da false)…
    expect(fireEvent.keyDown(window, { key: 'ArrowLeft' })).toBe(false);
    fireEvent.keyUp(window, { key: 'ArrowLeft' });
    await usuario.click(boton('Finalizar'));
    await avanzar(0);
    // …y al terminar vuelven a funcionar con normalidad.
    expect(fireEvent.keyDown(window, { key: 'ArrowRight' })).toBe(true);
    expect(acciones).toEqual([0, null]);
  });
});

describe('salir con partidas por revisar', () => {
  async function enRevision(api) {
    const vista = render(<ExplorarGenerar entorno="cartpole" api={api} />);
    await avanzar(0);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    await jugarPartida();
    await usuario.click(boton('Finalizar'));
    await avanzar(500);
    expect(boton('Descartar sesión')).toBeInTheDocument();
    return vista;
  }
  const salir = (tipo) => {
    const evento = new Event(tipo, { cancelable: true });
    window.dispatchEvent(evento);
    return evento;
  };

  it('pide confirmación y, si se sale, descarta la sesión aunque se cierre la página', async () => {
    const { api } = apiEspia();
    await enRevision(api);
    expect(salir('beforeunload').defaultPrevented).toBe(true);
    salir('pagehide');
    const { id } = await api.crearSesion.mock.results[0].value;
    expect(api.descartar).toHaveBeenCalledExactlyOnceWith(id, { alSalir: true });
  });

  it('sin partidas por revisar no pide nada', async () => {
    const { api } = apiEspia();
    await montar('cartpole', api);
    expect(salir('beforeunload').defaultPrevented).toBe(false);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(100);
    // Jugando, cerrar la página cierra el WebSocket y el servidor ya la descarta.
    expect(salir('beforeunload').defaultPrevented).toBe(false);
    salir('pagehide');
    expect(api.descartar).not.toHaveBeenCalled();
  });

  it('tras guardar o descartar ya no pide nada', async () => {
    const { api } = apiEspia();
    await enRevision(api);
    await usuario.click(boton('Descartar sesión'));
    expect(api.descartar).toHaveBeenCalledOnce();
    expect(salir('beforeunload').defaultPrevented).toBe(false);
    salir('pagehide');
    expect(api.descartar).toHaveBeenCalledOnce();
  });

  it('desmontar el panel en la revisión descarta la sesión', async () => {
    const { api } = apiEspia();
    const vista = await enRevision(api);
    vista.unmount();
    expect(api.descartar).toHaveBeenCalledExactlyOnceWith(expect.any(String), { alSalir: true });
  });
});

describe('Ver agente', () => {
  it('deja elegir el experto y la semilla, y sin elegir usa los de por defecto', async () => {
    const { api } = apiEspia();
    await montar('reacher', api);
    const selector = screen.getByRole('combobox', { name: 'Experto' });
    expect([...selector.options].map((o) => o.textContent))
      .toEqual(['Por defecto (el congelado)', 'Experto congelado · Reacher']);
    expect(screen.getByRole('textbox', { name: 'Semilla' })).toHaveAttribute('placeholder', expect.stringMatching(/^\d+ \(del perfil\)$/));
    await usuario.click(boton('Ver al experto'));
    expect(api.crearSesion).toHaveBeenLastCalledWith({ entorno: 'reacher', modo: 'experto', partidas: 30, vista: true });
    await usuario.click(boton('Finalizar'));
    await avanzar(500);
    fireEvent.change(selector, { target: { value: 'experto-reacher' } });
    fireEvent.change(screen.getByRole('textbox', { name: 'Semilla' }), { target: { value: '7' } });
    await usuario.click(boton('Ver al experto'));
    expect(api.crearSesion).toHaveBeenLastCalledWith({ entorno: 'reacher', modo: 'experto', partidas: 30,
      experto: 'experto-reacher', semilla: 7, vista: true });
  });

  it('un experto no válido sale desactivado con su motivo', async () => {
    const { api } = apiEspia();
    api.expertos = async () => [{ id: 'roto', nombre: 'Roto', tipo: 'experto', valido: false, motivo: 'falta modelo.zip' }];
    await montar('reacher', api);
    const opcion = screen.getByRole('option', { name: 'Roto (no válido: falta modelo.zip)' });
    expect(opcion).toBeDisabled();
  });

  it('si no carga la lista de expertos lo dice y deja ver el de por defecto', async () => {
    const { api } = apiEspia();
    api.expertos = async () => {
      throw new Error('sin red');
    };
    await montar('reacher', api);
    expect(screen.getByText(/No se pudo cargar la lista de expertos \(sin red\)/)).toBeInTheDocument();
    await usuario.click(boton('Ver al experto'));
    expect(api.crearSesion).toHaveBeenCalledOnce();
  });

  it.each(['-1', '1.5', 'siete', '9007199254740993'])('una semilla «%s» no deja empezar', async (texto) => {
    const { api } = apiEspia();
    await montar('reacher', api);
    fireEvent.change(screen.getByRole('textbox', { name: 'Semilla' }), { target: { value: texto } });
    await usuario.click(boton('Ver al experto'));
    expect(api.crearSesion).not.toHaveBeenCalled();
    expect(screen.getByText('Escribe un número entero, 0 o más, o déjalo vacío.')).toBeInTheDocument();
  });

  it('a mano también se puede pedir la semilla', async () => {
    const { api } = apiEspia();
    await montar('cartpole', api);
    expect(screen.queryByRole('combobox', { name: 'Experto' })).not.toBeInTheDocument();
    fireEvent.change(screen.getByRole('textbox', { name: 'Semilla' }), { target: { value: '0' } });
    await usuario.click(boton('Iniciar sesión'));
    expect(api.crearSesion).toHaveBeenLastCalledWith({ entorno: 'cartpole', modo: 'manual', semilla: 0 });
  });

  it('en Reacher solo se puede ver al experto, con las partidas del perfil', async () => {
    const { api } = apiEspia();
    await montar('reacher', api);
    expect(boton('Jugar tú')).toBeDisabled();
    expect(boton('Ver agente')).toHaveAttribute('aria-pressed', 'true');
    expect(screen.getByText('Reacher no se puede jugar a mano.'))
      .toBeInTheDocument();
    expect(screen.getByRole('spinbutton', { name: 'Partidas del experto' })).toHaveValue(30);
    expect(screen.getByRole('checkbox', { name: /Ver las partidas/ })).toBeChecked();
  });

  it('el experto juega las partidas pedidas, se revisan y se descartan', async () => {
    const { api } = apiEspia();
    await montar('acrobot', api);
    const campo = screen.getByRole('spinbutton', { name: 'Partidas del experto' });
    await usuario.clear(campo);
    await usuario.type(campo, '2');
    await usuario.click(boton('Ver al experto'));
    await avanzar(100);
    expect(api.crearSesion).toHaveBeenCalledWith({ entorno: 'acrobot', modo: 'experto', partidas: 2, vista: true });
    expect(screen.getByText('1 / 2')).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
    expect(campo).toBeDisabled();
    await avanzar(20_000);
    const revision = screen.getByRole('form', { name: 'Revisar partidas' });
    expect(within(revision).getAllByRole('checkbox')).toHaveLength(2);
    expect(within(revision).getByText('Se guardarán 2 partidas y 240 pares.')).toBeInTheDocument();
    await usuario.click(within(revision).getAllByRole('checkbox')[0]);
    expect(within(revision).getByText('Se guardarán 1 partida y 120 pares.')).toBeInTheDocument();
    await usuario.click(boton('Descartar sesión'));
    await avanzar(0);
    expect(api.descartar).toHaveBeenCalledOnce();
    expect(boton('Ver al experto')).toBeEnabled();
    // Regresión: se quedaban «2 / 2», la puntuación y las partidas de la sesión descartada.
    expect(screen.getByText('Partida').nextElementSibling).toHaveTextContent(/^1$/);
    expect(screen.getByText('Puntuación').nextElementSibling).toHaveTextContent(/^0$/);
    expect(contador('Pares recogidos')).toBe(0);
    expect(contador('Partidas terminadas')).toBe(0);
    expect(screen.queryByRole('img', { name: /última imagen/ })).toBeNull();
  });

  it('sin vista juega a toda velocidad, sin imágenes', async () => {
    const { api } = apiEspia();
    await montar('reacher', api);
    const campo = screen.getByRole('spinbutton', { name: 'Partidas del experto' });
    await usuario.clear(campo);
    await usuario.type(campo, '3');
    fireEvent.click(screen.getByRole('checkbox', { name: /Ver las partidas/ }));
    await usuario.click(boton('Ver al experto'));
    expect(api.crearSesion.mock.calls[0][0]).toMatchObject({ vista: false });
    expect(screen.getByText('Sin vista: el experto juega a toda velocidad.')).toBeInTheDocument();
    await avanzar(200);
    expect(screen.getByRole('form', { name: 'Revisar partidas' })).toBeInTheDocument();
    expect(screen.queryByRole('img')).toBeNull();
  });

  it.each(['0', '1001', '2.5', ''])('no empieza con %j partidas', async (valor) => {
    const { api } = apiEspia();
    await montar('cartpole', api);
    await usuario.click(boton('Ver agente'));
    const campo = screen.getByRole('spinbutton', { name: 'Partidas del experto' });
    await usuario.clear(campo);
    if (valor) {
      await usuario.type(campo, valor);
    }
    await usuario.click(boton('Ver al experto'));
    expect(screen.getByText('Escribe un número entero de partidas entre 1 y 1000.')).toBeInTheDocument();
    expect(campo).toHaveAttribute('aria-invalid', 'true');
    expect(api.crearSesion).not.toHaveBeenCalled();
    await usuario.type(campo, '1');
    expect(screen.queryByText(/Escribe un número entero/)).not.toBeInTheDocument();
  });
});

describe('errores del backend', () => {
  it('si no se puede crear la sesión lo dice y deja empezar otra vez', async () => {
    const { api } = apiEspia();
    api.crearSesion.mockRejectedValueOnce(new Error('Entorno desconocido'));
    const ocupado = vi.fn();
    await montar('cartpole', api, ocupado);
    await usuario.click(boton('Iniciar sesión'));
    await avanzar(0);
    expect(screen.getByRole('alert')).toHaveTextContent('Entorno desconocido');
    expect(boton('Iniciar sesión')).toBeEnabled();
    expect(ocupado).toHaveBeenLastCalledWith(false);
  });

  it('el aviso de una sesión no se queda al pasar a «Entrenar experto»', async () => {
    const { api } = apiEspia();
    api.crearSesion.mockRejectedValueOnce(new ErrorApi('No hay un experto congelado', { estado: 422 }));
    render(<ExplorarGenerar entorno="cartpole" api={api}
      apiEntrenamiento={{ ajustes: () => new Promise(() => {}), cortados: async () => [], enMarcha: async () => [] }} />);
    await avanzar(0);
    await usuario.click(boton('Ver agente'));
    await usuario.click(boton('Ver al experto'));
    expect(screen.getByRole('alert')).toHaveTextContent('No hay un experto congelado');
    await usuario.click(boton('Entrenar experto'));
    expect(screen.queryByText('No hay un experto congelado')).toBeNull();
  });

  it('sin hueco libre (503) dice que el servidor está ocupado', async () => {
    const { api } = apiEspia();
    api.crearSesion.mockRejectedValueOnce(new ErrorApi('No hay hueco', { estado: 503 }));
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    expect(screen.getByRole('alert')).toHaveTextContent('El servidor está ocupado con otros trabajos: prueba en un rato.');
  });

  it('si falla el guardado sigue en la revisión con el error', async () => {
    const { api } = apiEspia();
    api.guardar.mockRejectedValueOnce(new ErrorApi('La sesión se está guardando a la vez', { estado: 409 }));
    await montar('reacher', api);
    const campo = screen.getByRole('spinbutton', { name: 'Partidas del experto' });
    await usuario.clear(campo);
    await usuario.type(campo, '1');
    await usuario.click(boton('Ver al experto'));
    await avanzar(5000);
    await usuario.type(screen.getByRole('textbox', { name: 'Nombre del conjunto' }), 'repetido');
    await usuario.click(boton('Guardar en la biblioteca'));
    await avanzar(0);
    expect(screen.getByRole('alert')).toHaveTextContent('La sesión se está guardando a la vez');
    expect(screen.getByRole('form', { name: 'Revisar partidas' })).toBeInTheDocument();
    await usuario.click(boton('Guardar en la biblioteca'));
    await avanzar(0);
    expect(screen.getByText(/Guardado «repetido»: 1 partida y 50 pares/)).toBeInTheDocument();
  });
});

describe('protocolo de trabajos', () => {
  const PERDIDA = 'Se perdió la conexión con el servidor';
  const SIN_RESPUESTA = 'El servidor no respondió al finalizar';
  const PARTIDA = { indice: 0, pasos: 10, retorno: 10, semilla: 1 };
  const SESION = trabajoDePrueba('s1', 'sesion', { entorno: 'cartpole', modo: 'manual', partidas: null, vista: true,
    fps: 50 });
  const MODOS_INICIO = [['manual', 'cartpole', 'Iniciar sesión'], ['experto', 'reacher', 'Ver al experto']];
  const terminada = (partidas = [PARTIDA]) => mensajes.estado(SESION, 'terminado', { resultado: { partidas } });

  async function enSesion(entorno = 'cartpole', inicio = 'Iniciar sesión', abrir = true) {
    const doble = apiConSocket();
    const ocupado = vi.fn();
    await montar(entorno, doble.api, ocupado);
    await usuario.click(boton(inicio));
    const socket = doble.sockets[0];
    if (abrir) {
      act(() => {
        socket.abrir();
        socket.recibir(mensajes.estado(SESION, 'en_marcha'));
        socket.recibir(mensajes.historial());
      });
    }
    return { ...doble, socket, ocupado };
  }

  function esperarLiberado(ocupado, texto, inicio = 'Iniciar sesión') {
    expect(screen.getByText(texto, { exact: false })).toBeInTheDocument();
    expect(screen.getByRole('status')).toHaveTextContent('Preparado');
    expect(boton(inicio)).toBeEnabled();
    expect(boton('Ver agente')).toBeEnabled();
    expect(screen.queryByRole('button', { name: 'Finalizar' })).not.toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(false);
  }

  it('crea con POST /sesiones y sigue por /api/trabajos/{id}', async () => {
    const { http, socket } = await enSesion();
    expect(http.enviar).toHaveBeenCalledWith('/sesiones', { entorno: 'cartpole', modo: 'manual' });
    expect(socket.url).toMatch(/\/api\/trabajos\/s1$/);
  });

  it('las órdenes son accion, empezar y finalizar', async () => {
    const { socket } = await enSesion();
    act(() => socket.recibir(mensajes.progreso({ partida: 1, paso: 0, retorno: 0, esperando: true })));
    fireEvent.keyDown(window, { key: 'x' });
    fireEvent.keyDown(window, { key: 'ArrowLeft' });
    fireEvent.keyUp(window, { key: 'ArrowLeft' });
    await usuario.click(boton('Finalizar'));
    expect(socket.enviados).toEqual([{ tipo: 'empezar' }, { tipo: 'accion', accion: 0 },
      { tipo: 'accion', accion: null }, { tipo: 'finalizar' }]);
  });

  it('al reconectar, el historial trae el último progreso y las partidas terminadas', async () => {
    const doble = apiConSocket();
    await montar('cartpole', doble.api);
    await usuario.click(boton('Iniciar sesión'));
    act(() => {
      doble.sockets[0].abrir();
      doble.sockets[0].recibir(mensajes.estado(SESION, 'en_marcha', { progresos: 300 }));
      doble.sockets[0].recibir(mensajes.historial([{ partida: 3, paso: 12, retorno: 12, esperando: false }], [
        mensajes.partidaTerminada({ indice: 0, pasos: 20, retorno: 20, semilla: 0 }),
        mensajes.partidaTerminada({ indice: 1, pasos: 30, retorno: 30, semilla: 1 })]));
    });
    expect(contador('Partida')).toBe(3);
    expect(contador('Partidas terminadas')).toBe(2);
    expect(contador('Pares recogidos')).toBe(50);
    // Un evento repetido en directo no cuenta dos veces.
    act(() => doble.sockets[0].recibir(mensajes.partidaTerminada({ indice: 1, pasos: 30, retorno: 30, semilla: 1 })));
    expect(contador('Partidas terminadas')).toBe(2);
  });

  // Los dos modos por los tres momentos en que se puede cerrar el socket.
  describe.each(MODOS_INICIO)('en modo %s', (_, entorno, inicio) => {
    it('si se cierra antes de abrirse, libera la sesión', async () => {
      const { socket, ocupado } = await enSesion(entorno, inicio, false);
      act(() => socket.caer());
      esperarLiberado(ocupado, PERDIDA, inicio);
    });

    it('si se cierra jugando, libera la sesión', async () => {
      const { socket, ocupado } = await enSesion(entorno, inicio);
      act(() => socket.recibir(mensajes.partidaTerminada(PARTIDA)));
      act(() => socket.caer());
      esperarLiberado(ocupado, PERDIDA, inicio);
      expect(screen.queryByRole('form')).not.toBeInTheDocument();
    });

    it('si se cierra terminando, libera la sesión', async () => {
      const { socket, ocupado } = await enSesion(entorno, inicio);
      await usuario.click(boton('Finalizar'));
      expect(screen.getByRole('status')).toHaveTextContent('Terminando…');
      act(() => socket.caer());
      esperarLiberado(ocupado, PERDIDA, inicio);
    });

    it('si el servidor no responde al finalizar, espera el plazo justo y libera', async () => {
      const { socket, ocupado } = await enSesion(entorno, inicio);
      await usuario.click(boton('Finalizar'));
      expect(socket.enviados).toEqual([{ tipo: 'finalizar' }]);
      await avanzar(ESPERA_FIN_MS - 1);
      expect(screen.getByRole('status')).toHaveTextContent('Terminando…');
      expect(screen.queryByRole('alert')).not.toBeInTheDocument();
      await avanzar(1);
      esperarLiberado(ocupado, SIN_RESPUESTA, inicio);
      expect(socket.readyState).toBe(3);
    });
  });

  // Cancelar lo pidió el usuario: es un aviso, no un error.
  it.each([['cancelado', 'La sesión se canceló. Las partidas de esta sesión no se han guardado.', 'aviso'],
    ['fallido', 'El entorno falló. Las partidas de esta sesión no se han guardado.', 'error']])(
    'si termina %s lo dice', async (estado, texto, clase) => {
      const { socket, ocupado } = await enSesion();
      act(() => {
        socket.recibir(mensajes.estado(SESION, estado, { error: 'El entorno falló.' }));
        socket.caer(1000);
      });
      esperarLiberado(ocupado, texto);
      expect(screen.getByText(texto)).toHaveClass(clase);
    },
  );

  it.each([2, 3])('finalizar con el socket en readyState %i libera la sesión', async (estado) => {
    const { socket, ocupado } = await enSesion();
    socket.readyState = estado;
    await usuario.click(boton('Finalizar'));
    esperarLiberado(ocupado, PERDIDA);
  });

  it('finalizar mientras el socket aún conecta avisa sin perder la sesión', async () => {
    // Regresión: con readyState 0 la orden no sale y se daba la sesión por perdida.
    const { socket, ocupado } = await enSesion();
    socket.readyState = 0;
    await usuario.click(boton('Finalizar'));
    expect(document.querySelector('.aviso')).toHaveTextContent('Todavía se está conectando');
    expect(ocupado).toHaveBeenLastCalledWith(true);
    expect(socket.enviados).toEqual([]);
    socket.readyState = 1;
    await usuario.click(boton('Finalizar'));
    expect(socket.enviados).toEqual([{ tipo: 'finalizar' }]);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('si el servidor avisa de un error y cierra, se ve su motivo', async () => {
    // Regresión: «Se perdió la conexión» sustituía al mensaje del servidor.
    const { socket, ocupado } = await enSesion();
    act(() => {
      socket.recibir(mensajes.error('El entorno falló.'));
      socket.caer();
    });
    esperarLiberado(ocupado, 'El entorno falló. Las partidas de esta sesión no se han guardado.');
  });

  it('el error del socket deja paso al de conexión perdida', async () => {
    const { socket, ocupado } = await enSesion();
    act(() => {
      socket.onerror({});
      socket.caer();
    });
    esperarLiberado(ocupado, PERDIDA);
  });

  it('un mensaje de error con la conexión abierta no termina la sesión', async () => {
    const { socket } = await enSesion();
    act(() => socket.recibir(mensajes.error('Aviso del servidor')));
    expect(screen.getByRole('alert')).toHaveTextContent('Aviso del servidor');
    expect(boton('Finalizar')).toBeEnabled();
  });

  it('el cierre normal tras el estado final no es una conexión perdida', async () => {
    const { socket } = await enSesion();
    act(() => {
      socket.recibir(terminada());
      socket.caer(1000);
    });
    expect(screen.getByRole('form', { name: 'Revisar partidas' })).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('una respuesta dentro del plazo anula la espera', async () => {
    const { socket } = await enSesion();
    await usuario.click(boton('Finalizar'));
    await avanzar(ESPERA_FIN_MS - 1);
    act(() => socket.recibir(terminada()));
    await avanzar(ESPERA_FIN_MS);
    expect(screen.getByRole('form', { name: 'Revisar partidas' })).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('una respuesta fuera de plazo se ignora', async () => {
    const { socket, ocupado } = await enSesion();
    await usuario.click(boton('Finalizar'));
    await avanzar(ESPERA_FIN_MS);
    act(() => socket.recibir(terminada()));
    esperarLiberado(ocupado, SIN_RESPUESTA);
    expect(screen.queryByRole('form')).not.toBeInTheDocument();
  });

  it('se puede empezar otra y ni el socket ni la espera de la anterior la afectan', async () => {
    const { socket, sockets } = await enSesion();
    await usuario.click(boton('Finalizar'));
    act(() => socket.caer());
    await usuario.click(boton('Iniciar sesión'));
    act(() => {
      sockets[1].abrir();
      sockets[1].recibir(mensajes.estado(SESION, 'en_marcha'));
    });
    act(() => socket.recibir(terminada()));
    await avanzar(ESPERA_FIN_MS * 2);
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(boton('Finalizar')).toBeEnabled();
  });

  it('descartar tras revisar borra con DELETE', async () => {
    const { socket, http } = await enSesion();
    act(() => {
      socket.recibir(terminada());
      socket.caer(1000);
    });
    await usuario.click(boton('Descartar sesión'));
    expect(http.borrar).toHaveBeenCalledWith('/sesiones/s1');
    expect(boton('Iniciar sesión')).toBeEnabled();
  });

  it('las flechas dejan de bloquearse al perder la conexión', async () => {
    const { socket } = await enSesion();
    act(() => socket.caer());
    expect(fireEvent.keyDown(window, { key: 'ArrowRight' })).toBe(true);
  });

  it('desmontar cierra la conexión y cancela la espera', async () => {
    const { socket } = await enSesion();
    await usuario.click(boton('Finalizar'));
    expect(vi.getTimerCount()).toBeGreaterThan(0);
    cleanup();
    expect(vi.getTimerCount()).toBe(0);
    expect(socket.readyState).toBe(3);
  });
});

describe('configuración que falla', () => {
  it('lo dice al ver al agente y deja escribir las partidas', async () => {
    const { api, http } = apiConSocket();
    http.obtener.mockRejectedValueOnce(new Error('Perfil ilegible'));
    await montar('cartpole', api);
    // Jugar a mano no necesita ese número.
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    await usuario.click(boton('Ver agente'));
    const campo = screen.getByRole('spinbutton', { name: 'Partidas del experto' });
    expect(campo).toHaveValue(null);
    expect(screen.getByRole('alert')).toHaveTextContent(
      'No se pudieron cargar las partidas por defecto (Perfil ilegible). Escribe cuántas quieres.');
    await usuario.type(campo, '3');
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    await usuario.click(boton('Ver al experto'));
    expect(http.enviar).toHaveBeenCalledWith('/sesiones', { entorno: 'cartpole', modo: 'experto', partidas: 3,
      vista: true });
  });

  it('sin máximo conocido deja pedir más de 1000 y el servidor lo comprueba', async () => {
    const { api, http } = apiConSocket();
    http.obtener.mockRejectedValueOnce(new Error('Perfil ilegible'));
    await montar('cartpole', api);
    await usuario.click(boton('Ver agente'));
    await usuario.type(screen.getByRole('spinbutton', { name: 'Partidas del experto' }), '2000');
    await usuario.click(boton('Ver al experto'));
    expect(http.enviar.mock.calls[0][1]).toMatchObject({ partidas: 2000 });
  });
});

describe('configuración que llega tarde', () => {
  it('no pisa la del entorno que se muestra', async () => {
    const { api, http } = apiConSocket();
    let responder;
    http.obtener.mockReturnValueOnce(new Promise((resolver) => {
      responder = resolver;
    }));
    http.obtener.mockResolvedValueOnce({ fps: 50, partidas_experto: 30, partidas_maximas: 1000 });
    const vista = render(<ExplorarGenerar entorno="cartpole" api={api} />);
    vista.rerender(<ExplorarGenerar entorno="reacher" api={api} />);
    await avanzar(0);
    await act(async () => responder({ fps: 50, partidas_experto: 15, partidas_maximas: 10 }));
    expect(screen.getByRole('spinbutton')).toHaveValue(30);
    expect(screen.getByRole('spinbutton')).toHaveAttribute('max', '1000');
  });
});

describe('pares recogidos', () => {
  it('suman solo las partidas terminadas, no la que está en curso', async () => {
    const { api, sockets } = apiConSocket();
    await montar('cartpole', api);
    await usuario.click(boton('Iniciar sesión'));
    act(() => sockets[0].abrir());
    const progreso = (partida, paso) => act(() => sockets[0].recibir(
      mensajes.progreso({ partida, paso, retorno: paso, esperando: false })));
    const terminar = (indice, pasos) => act(() => sockets[0].recibir(
      mensajes.partidaTerminada({ indice, pasos, retorno: pasos, semilla: indice })));

    progreso(1, 7);
    expect(contador('Pares recogidos')).toBe(0);
    terminar(0, 10);
    progreso(2, 3);
    expect(contador('Pares recogidos')).toBe(10);
    terminar(1, 5);
    expect(contador('Pares recogidos')).toBe(15);
  });
});
