import { act, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { ENTORNOS } from '../entornos.js';
import { apiConSocket, mensajes, trabajoDePrueba } from '../pruebas/apiConSocket.js';
import { crearAlmacen } from '../simulado/almacen.js';
import { INTERVALO_SIMULADO_MS, crearApiEntrenamientoSimulada } from '../simulado/entrenamiento.js';
import Laboratorio from './Laboratorio.jsx';

const IDS = ENTORNOS.map(({ id }) => id);
// Dominio finito: los 20 cambios posibles entre los cinco entornos.
const CAMBIOS = IDS.flatMap((origen) => IDS.filter((d) => d !== origen).map((destino) => [origen, destino]));
const PARTIDA = { indice: 0, pasos: 10, retorno: 10, semilla: 1 };
const ENTRENAMIENTO = crearApiEntrenamientoSimulada({ dibujar: async () => new Blob(['x']) });

const valor = (nombre) => screen.getByText(nombre).nextElementSibling;
const pulsar = (nombre) => act(async () => {
  fireEvent.click(screen.getByText(nombre, { selector: 'button' }));
});

async function jugarUnaPartida(origen, apiEntrenamiento = ENTRENAMIENTO) {
  const doble = apiConSocket();
  const vista = render(<Laboratorio entorno={origen} api={doble.api} apiEntrenamiento={apiEntrenamiento} />);
  await act(async () => {});
  await pulsar('Ver agente');
  await pulsar('Ver al experto');
  const socket = doble.sockets[0];
  const trabajo = trabajoDePrueba('s1', 'sesion', { entorno: origen, modo: 'experto', partidas: 15 });
  act(() => {
    socket.abrir();
    socket.recibir(mensajes.estado(trabajo, 'en_marcha'));
    socket.recibir(mensajes.historial());
    socket.recibir(new Blob(['imagen']));
    socket.recibir(mensajes.progreso({ partida: 2, paso: 4, retorno: 4, esperando: false }));
    socket.recibir(mensajes.partidaTerminada(PARTIDA));
  });
  return { ...doble, socket, vista, trabajo };
}

function esperarPanelLimpio() {
  expect(screen.queryByAltText(/última imagen/)).not.toBeInTheDocument();
  expect(screen.getByText('Preparado')).toBeInTheDocument();
  expect(valor('Partida')).toHaveTextContent(/^1$/);
  for (const nombre of ['Puntuación', 'Pares recogidos', 'Partidas terminadas']) {
    expect(valor(nombre)).toHaveTextContent(/^0$/);
  }
}

describe('vista al empezar', () => {
  it('mientras llega la primera imagen dice que la espera', async () => {
    // Regresión: con la sesión ya en marcha decía «Inicia una sesión para ver el entorno».
    const doble = apiConSocket();
    render(<Laboratorio entorno="cartpole" api={doble.api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    expect(screen.getByText('Inicia una sesión para ver el entorno.')).toBeInTheDocument();
    await pulsar('Ver agente');
    await pulsar('Ver al experto');
    expect(screen.getByText('Esperando la primera imagen…')).toBeInTheDocument();
    const socket = doble.sockets[0];
    const trabajo = trabajoDePrueba('s1', 'sesion', { entorno: 'cartpole', modo: 'experto', partidas: 15 });
    act(() => {
      socket.abrir();
      socket.recibir(mensajes.estado(trabajo, 'en_marcha'));
      socket.recibir(mensajes.historial());
    });
    expect(screen.getByRole('status')).toHaveTextContent('En marcha');
    expect(screen.getByText('Esperando la primera imagen…')).toBeInTheDocument();
    expect(screen.queryByText('Inicia una sesión para ver el entorno.')).not.toBeInTheDocument();
    act(() => socket.recibir(new Blob(['imagen'])));
    expect(screen.queryByText('Esperando la primera imagen…')).not.toBeInTheDocument();
    expect(screen.getByAltText(/última imagen/)).toBeInTheDocument();
  });
});

describe('bloqueo del entorno', () => {
  it('avisa mientras la sesión de juego está abierta, también en la revisión', async () => {
    const doble = apiConSocket();
    const ocupado = vi.fn();
    render(<Laboratorio entorno="cartpole" api={doble.api} apiEntrenamiento={ENTRENAMIENTO}
      alCambiarOcupado={ocupado} />);
    await act(async () => {});
    expect(ocupado).toHaveBeenLastCalledWith(false);
    await pulsar('Ver agente');
    await pulsar('Ver al experto');
    expect(ocupado).toHaveBeenLastCalledWith(true);
    const socket = doble.sockets[0];
    const trabajo = trabajoDePrueba('s1', 'sesion', { entorno: 'cartpole', modo: 'experto', partidas: 15 });
    act(() => {
      socket.abrir();
      socket.recibir(mensajes.estado(trabajo, 'en_marcha'));
      socket.recibir(mensajes.historial());
      socket.recibir(mensajes.partidaTerminada(PARTIDA));
      socket.recibir(mensajes.estado(trabajo, 'terminado', { resultado: { partidas: [PARTIDA] } }));
    });
    expect(screen.getByLabelText('Nombre del conjunto')).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(true);
  });
});

describe('guardar partidas', () => {
  it('vuelve a pedir la lista de demostraciones del panel de entrenar', async () => {
    // Regresión: lo guardado no salía para entrenar hasta pulsar «Actualizar lista».
    const entrenamiento = { ...ENTRENAMIENTO, demostraciones: vi.fn(ENTRENAMIENTO.demostraciones) };
    const { socket, trabajo } = await jugarUnaPartida('cartpole', entrenamiento);
    act(() => {
      socket.recibir(mensajes.estado(trabajo, 'terminado', { resultado: { partidas: [PARTIDA] } }));
      socket.caer(1000);
    });
    const antes = entrenamiento.demostraciones.mock.calls.length;
    expect(antes).toBeGreaterThan(0);
    fireEvent.change(screen.getByLabelText('Nombre del conjunto'), { target: { value: 'mio' } });
    await pulsar('Guardar en la biblioteca');
    expect(screen.getByText(/Guardado «mio»/)).toBeInTheDocument();
    expect(entrenamiento.demostraciones.mock.calls.length).toBe(antes + 1);
    expect(entrenamiento.demostraciones).toHaveBeenLastCalledWith('cartpole');
  });

  it('descartar no vuelve a pedir la lista', async () => {
    const entrenamiento = { ...ENTRENAMIENTO, demostraciones: vi.fn(ENTRENAMIENTO.demostraciones) };
    const { socket, trabajo } = await jugarUnaPartida('cartpole', entrenamiento);
    act(() => {
      socket.recibir(mensajes.estado(trabajo, 'terminado', { resultado: { partidas: [PARTIDA] } }));
      socket.caer(1000);
    });
    const antes = entrenamiento.demostraciones.mock.calls.length;
    await pulsar('Descartar sesión');
    expect(entrenamiento.demostraciones.mock.calls.length).toBe(antes);
  });
});

describe('cambio de entorno', () => {
  it.each(CAMBIOS)('tras guardar, de %s a %s no queda nada del anterior', async (origen, destino) => {
    const { api, socket, vista, trabajo } = await jugarUnaPartida(origen);
    act(() => {
      socket.recibir(mensajes.estado(trabajo, 'terminado', { resultado: { partidas: [PARTIDA] } }));
      socket.caer(1000);
    });
    fireEvent.change(screen.getByLabelText('Nombre del conjunto'), { target: { value: 'mio' } });
    await pulsar('Guardar en la biblioteca');
    expect(screen.getByText(/Guardado «mio»/)).toBeInTheDocument();
    // Al guardar, la imagen de la sesión ya se quita (contadores y vista a cero).
    expect(screen.queryByAltText(/última imagen/)).toBeNull();

    vista.rerender(<Laboratorio entorno={destino} api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    esperarPanelLimpio();
    expect(screen.queryByText(/Guardado «mio»/)).not.toBeInTheDocument();
  });

  it('tras perder la conexión tampoco queda el error del anterior', async () => {
    const { api, socket, vista } = await jugarUnaPartida('cartpole');
    act(() => socket.caer());
    expect(screen.getByRole('alert')).toHaveTextContent('Se perdió la conexión');

    vista.rerender(<Laboratorio entorno="reacher" api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    esperarPanelLimpio();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
  });

  it('si falla la configuración del nuevo, no hereda las partidas del anterior', async () => {
    const { api, http } = apiConSocket();
    const vista = render(<Laboratorio entorno="cartpole" api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    await pulsar('Ver agente');
    expect(screen.getByRole('spinbutton')).toHaveValue(15);

    http.obtener.mockRejectedValueOnce(new Error('Perfil ilegible'));
    vista.rerender(<Laboratorio entorno="reacher" api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    expect(screen.getByRole('spinbutton')).toHaveValue(null);
    expect(screen.getByRole('alert')).toHaveTextContent('Perfil ilegible');
  });

  it('una configuración que llega tarde no pisa la del entorno nuevo', async () => {
    const { api, http } = apiConSocket();
    let responder;
    http.obtener.mockReturnValueOnce(new Promise((resolver) => {
      responder = resolver;
    }));
    http.obtener.mockResolvedValueOnce({ fps: 50, partidas_experto: 30, partidas_maximas: 1000 });
    const vista = render(<Laboratorio entorno="cartpole" api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    vista.rerender(<Laboratorio entorno="reacher" api={api} apiEntrenamiento={ENTRENAMIENTO} />);
    await act(async () => {});
    await act(async () => responder({ fps: 50, partidas_experto: 15, partidas_maximas: 1000 }));
    expect(screen.getByRole('spinbutton')).toHaveValue(30);
  });
});

describe('entrenar en los dos paneles', () => {
  beforeEach(() => {
    vi.useFakeTimers();
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  const avanzar = (ms) => act(() => vi.advanceTimersByTimeAsync(ms));
  const clic = async (elemento) => {
    fireEvent.click(elemento);
    await avanzar(0);
  };
  const panel = (titulo) => screen.getByRole('heading', { name: titulo }).closest('article');

  it('entrenar en cualquiera de los dos paneles no bloquea el entorno', async () => {
    const almacen = crearAlmacen();
    const entrenamiento = crearApiEntrenamientoSimulada({ almacen, dibujar: async () => new Blob(['x']) });
    const ocupado = vi.fn();
    render(<Laboratorio entorno="cartpole" api={apiConSocket().api} apiEntrenamiento={entrenamiento}
      alCambiarOcupado={ocupado} />);
    await avanzar(0);
    const explorar = panel('Explorar y generar');
    const imitar = panel('Entrenar e imitar');

    await clic(within(explorar).getByRole('button', { name: 'Entrenar experto' }));
    expect(within(explorar).getByRole('form', { name: 'Entrenar Experto (TRPO)' })).toBeInTheDocument();
    await clic(within(explorar).getByRole('button', { name: 'Entrenar Experto (TRPO)' }));
    // Dentro del panel no se cambia de modo mientras entrena, pero el entorno sí se puede cambiar.
    expect(within(explorar).getByRole('button', { name: 'Finalizar' })).toBeEnabled();
    for (const pestana of ['Jugar tú', 'Entrenar experto', 'Ver agente']) {
      expect(within(explorar).getByRole('button', { name: pestana })).toBeDisabled();
    }

    // GAIL más corto que el experto: dos iteraciones.
    fireEvent.click(within(imitar).getByRole('checkbox', { name: /experto congelado/ }));
    await avanzar(0);
    fireEvent.change(within(imitar).getByLabelText('Iteraciones'), { target: { value: '2' } });
    await clic(within(imitar).getByRole('button', { name: 'Entrenar GAIL' }));
    await avanzar(INTERVALO_SIMULADO_MS * 3);
    expect(within(imitar).getByText(/Modelo guardado en la biblioteca: «GAIL · CartPole/)).toBeInTheDocument();
    expect(within(explorar).getByRole('button', { name: 'Finalizar' })).toBeEnabled();

    await clic(within(explorar).getByRole('button', { name: 'Finalizar' }));
    expect(within(explorar).getByText(/Modelo guardado en la biblioteca: «Experto · CartPole/)).toBeInTheDocument();
    expect(ocupado).not.toHaveBeenCalledWith(true);
    expect(almacen.modelos.map((m) => m.metodo).sort()).toEqual(['experto', 'gail']);
  });
});
