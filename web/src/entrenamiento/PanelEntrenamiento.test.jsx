import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';

import { apiEntrenamientoConSocket, mensajes, trabajoDePrueba } from '../pruebas/apiConSocket.js';
import { crearAlmacen } from '../simulado/almacen.js';
import { crearApiBibliotecaSimulada } from '../simulado/biblioteca.js';
import { INTERVALO_SIMULADO_MS, crearApiEntrenamientoSimulada } from '../simulado/entrenamiento.js';
import PanelEntrenamiento from './PanelEntrenamiento.jsx';
import { ESPERA_CREAR_MS, ESPERA_FIN_ENTRENO_MS } from './useEntrenamiento.js';

const dibujar = async () => new Blob(['imagen'], { type: 'image/jpeg' });
const avanzar = (ms) => act(() => vi.advanceTimersByTimeAsync(ms));
// Con los relojes falsos de Vitest, userEvent se queda esperando; fireEvent es síncrono.
const pulsar = async (elemento) => {
  fireEvent.click(elemento);
  await avanzar(0);
};
const escribir = (campo, texto) => fireEvent.change(campo, { target: { value: texto } });
const boton = (nombre, dentro = screen) => dentro.getByRole('button', { name: nombre });
const formulario = (metodo) => screen.getByRole('form', { name: `Entrenar ${metodo}` });

function simulada(opciones) {
  const api = crearApiEntrenamientoSimulada({ dibujar, almacen: crearAlmacen(), ...opciones });
  for (const metodo of ['ajustes', 'demostraciones', 'crear']) {
    api[metodo] = vi.fn(api[metodo]);
  }
  return api;
}

async function montar(api, metodos = ['gail', 'bc'], entorno = 'cartpole') {
  const ocupado = vi.fn();
  render(<PanelEntrenamiento entorno={entorno} api={api} metodos={metodos} alCambiarOcupado={ocupado} />);
  await avanzar(0);
  return ocupado;
}

async function empezarGail(api, { vista = false } = {}) {
  const ocupado = await montar(api);
  fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
  if (vista) {
    fireEvent.click(screen.getByRole('checkbox', { name: /Ver las partidas mientras entrena/ }));
  }
  await pulsar(boton('Entrenar GAIL'));
  return ocupado;
}

beforeEach(() => {
  vi.useFakeTimers();
});

afterEach(() => {
  vi.useRealTimers();
});

describe('formulario', () => {
  it('muestra los hiperparámetros del perfil, por secciones, y los datos', async () => {
    const api = simulada();
    await montar(api);
    expect(api.ajustes).toHaveBeenCalledWith('cartpole', 'gail');
    const form = formulario('GAIL');
    expect(within(form).getByText('Dura 20 iteraciones.', { exact: false })).toBeInTheDocument();
    // Sin los avanzados, la sección de demostraciones (solo frecuencia_pares) no sale.
    expect([...form.querySelectorAll('summary [title]')].map((c) => c.title))
      .toEqual(['gail', 'gail.discriminador', 'trpo']);
    expect(within(form).getByText('GAIL', { selector: 'summary span' })).toBeInTheDocument();
    expect(within(form).getByText('Algoritmo del agente (TRPO)', { exact: false })).toBeInTheDocument();
    fireEvent.click(within(form).getByRole('checkbox', { name: /Mostrar los avanzados/ }));
    expect([...form.querySelectorAll('summary [title]')].map((c) => c.title))
      .toEqual(['gail', 'gail.discriminador', 'trpo', 'demostraciones']);
    expect(within(form).getByLabelText('Iteraciones')).toHaveValue('20');
    expect(within(form).getByLabelText('Descuento')).toHaveValue('0,995');
    expect(within(form).getByLabelText('Descuento')).toHaveAccessibleDescription('Cuánto pesan las recompensas futuras (cerca de 1, mucho).');
    // La clave de configs/ ya no se lee junto a cada nombre: sale al pasar el ratón.
    expect(within(form).getByText('Descuento')).toHaveAttribute('title', 'gamma');
    expect(within(form).getByText('GAIL', { selector: 'summary span' })).toHaveAttribute('title', 'gail');
    expect(form.querySelector('code')).toBeNull();
    expect(within(form).getByRole('checkbox', { name: /experto congelado/ })).not.toBeChecked();
    expect(within(form).getByText('Sin cambios respecto al perfil')).toBeInTheDocument();
    expect(within(form).getByRole('checkbox', { name: /Ver las partidas/ })).not.toBeChecked();
    expect(within(form).getByRole('checkbox', { name: /W&B/ })).not.toBeChecked();
  });

  it('«Dura» sigue a lo que se escribe en el campo de la duración', async () => {
    // Regresión: decía siempre la duración del perfil.
    const api = simulada();
    await montar(api);
    const form = formulario('GAIL');
    escribir(within(form).getByLabelText('Iteraciones'), '7');
    expect(within(form).getByText('Dura 7 iteraciones.', { exact: false })).toBeInTheDocument();
    escribir(within(form).getByLabelText('Iteraciones'), 'muchas');
    expect(within(form).queryByText(/Dura/)).toBeNull();
    escribir(within(form).getByLabelText('Iteraciones'), '20');
    expect(within(form).getByText('Dura 20 iteraciones.', { exact: false })).toBeInTheDocument();
  });

  it('en el experto «Dura» redondea a bloques completos de pasos', async () => {
    const api = simulada();
    await montar(api, ['experto']);
    const form = formulario('Experto (TRPO)');
    escribir(within(form).getByLabelText('Pasos de entrenamiento'), '12001');
    escribir(within(form).getByLabelText('Pasos por iteración'), '1000');
    expect(within(form).getByText(/Dura 13.?000 pasos\./)).toBeInTheDocument();
  });

  it.each([
    ['20480', '2048', 'Dura 20.480 pasos.'],
    ['25000000', '2048', 'Dura 25.001.984 pasos.'],
    ['123457', '1', 'Dura 123.457 pasos.'],
  ])('«Dura» da los pasos exactos (%s pasos, bloques de %s)', async (pasos, bloque, texto) => {
    // Regresión: salía con tres cifras significativas (20 480 → «20.500»).
    const api = simulada();
    await montar(api, ['experto']);
    const form = formulario('Experto (TRPO)');
    escribir(within(form).getByLabelText('Pasos por iteración'), bloque);
    escribir(within(form).getByLabelText('Pasos de entrenamiento'), pasos);
    expect(within(form).getByText(texto, { exact: false })).toBeInTheDocument();
  });

  it('BC no tiene vista y el experto no tiene datos', async () => {
    const api = simulada();
    await montar(api);
    await pulsar(boton('BC'));
    expect(api.ajustes).toHaveBeenLastCalledWith('cartpole', 'bc');
    expect(within(formulario('BC')).queryByRole('checkbox', { name: /Ver las partidas/ })).toBeNull();
    expect(within(formulario('BC')).getByLabelText('Épocas como máximo')).toHaveValue('500');
    cleanup();
    await montar(api, ['experto']);
    expect(screen.queryByRole('group', { name: 'Método de entrenamiento' })).toBeNull();
    expect(screen.queryByText('Demostraciones')).toBeNull();
    expect(within(formulario('Experto (TRPO)')).getByRole('checkbox', { name: /Ver las partidas/ }))
      .toBeInTheDocument();
  });

  it('envía solo lo que cambia, con los datos, la vista y W&B elegidos', async () => {
    const api = simulada();
    await montar(api);
    const form = formulario('GAIL');
    fireEvent.click(within(form).getByRole('checkbox', { name: /experto congelado/ }));
    escribir(within(form).getByLabelText('Aprendizaje del discriminador'), '0,02');
    // Regresión: con uno decía «1 cambiados».
    expect(within(form).getByText('1 valor cambiado respecto al perfil')).toBeInTheDocument();
    expect(within(form).getByText(/(^| · )1 cambiado$/, { selector: 'summary span' })).toBeInTheDocument();
    fireEvent.click(within(form).getByRole('checkbox', { name: /Mostrar los avanzados/ }));
    // Las capas, con sus fichas: la primera a 64, fuera la segunda y una nueva, copia de la última.
    escribir(within(form).getByLabelText('Capas del discriminador, capa 1'), '64');
    fireEvent.click(within(form).getByRole('button', { name: 'Quitar la capa 2 de Capas del discriminador' }));
    fireEvent.click(within(form).getByRole('button', { name: 'Añadir una capa a Capas del discriminador' }));
    fireEvent.click(within(form).getByLabelText('Normalizar observaciones'));
    expect(within(form).getByText('3 valores cambiados respecto al perfil')).toBeInTheDocument();
    expect(within(form).getByText('Perfil: 0,01')).toBeInTheDocument();
    fireEvent.click(within(form).getByRole('checkbox', { name: /Ver las partidas/ }));
    fireEvent.click(within(form).getByRole('checkbox', { name: /W&B/ }));
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear).toHaveBeenCalledExactlyOnceWith({
      entorno: 'cartpole', metodo: 'gail', datos: ['congelado-cartpole'], vista: true, wandb: true,
      ajustes: { gail: { discriminador: { learning_rate: 0.02, capas_ocultas: [64, 64] } },
        trpo: { normalizar_observaciones: true } },
    }, expect.objectContaining({ senal: expect.any(AbortSignal) }));
  });

  it('envía el nombre, la semilla y el grupo de W&B escritos', async () => {
    const api = simulada();
    await montar(api, ['experto']);
    const form = formulario('Experto (TRPO)');
    expect(within(form).getByLabelText('Semilla')).toHaveAttribute('placeholder', expect.stringMatching(/^\d+ \(del perfil\)$/));
    expect(within(form).queryByLabelText('Grupo de W&B')).not.toBeInTheDocument();
    escribir(within(form).getByLabelText('Nombre del modelo'), '  Mi experto ');
    escribir(within(form).getByLabelText('Semilla'), '42');
    fireEvent.click(within(form).getByRole('checkbox', { name: /W&B/ }));
    escribir(within(form).getByLabelText('Grupo de W&B'), 'pruebas-1.a_b');
    await pulsar(boton('Entrenar Experto (TRPO)'));
    expect(api.crear).toHaveBeenCalledExactlyOnceWith({
      entorno: 'cartpole', metodo: 'experto', ajustes: {}, nombre: 'Mi experto', semilla: 42,
      vista: false, wandb: true, grupo: 'pruebas-1.a_b',
    }, expect.anything());
  });

  it('vacíos no se envían, y el grupo solo con W&B', async () => {
    const api = simulada();
    await montar(api, ['experto']);
    const form = formulario('Experto (TRPO)');
    escribir(within(form).getByLabelText('Nombre del modelo'), '   ');
    fireEvent.click(within(form).getByRole('checkbox', { name: /W&B/ }));
    escribir(within(form).getByLabelText('Grupo de W&B'), 'grupo');
    fireEvent.click(within(form).getByRole('checkbox', { name: /W&B/ }));
    await pulsar(boton('Entrenar Experto (TRPO)'));
    expect(api.crear).toHaveBeenCalledExactlyOnceWith(
      { entorno: 'cartpole', metodo: 'experto', ajustes: {}, vista: false, wandb: false }, expect.anything());
  });

  it.each([
    ['Nombre del modelo', 'x'.repeat(101), /Como mucho 100 caracteres/],
    ['Semilla', '-1', /número entero, 0 o más/],
    ['Semilla', '1.5', /número entero, 0 o más/],
    ['Semilla', '9007199254740993', /número entero, 0 o más/],
    ['Grupo de W&B', 'con espacio', /Solo letras, números/],
    ['Grupo de W&B', 'g'.repeat(129), /Solo letras, números/],
  ])('%s «%s» no deja empezar', async (campo, texto, error) => {
    const api = simulada();
    await montar(api, ['experto']);
    const form = formulario('Experto (TRPO)');
    fireEvent.click(within(form).getByRole('checkbox', { name: /W&B/ }));
    escribir(within(form).getByLabelText(campo), texto);
    await pulsar(boton('Entrenar Experto (TRPO)'));
    expect(api.crear).not.toHaveBeenCalled();
    expect(within(form).getByText(error)).toBeInTheDocument();
  });

  it('los avanzados se ocultan salvo los cambiados o con error', async () => {
    const api = simulada();
    await montar(api);
    const form = formulario('GAIL');
    const avanzados = within(form).getByRole('checkbox', { name: /Mostrar los avanzados \(\d+\)/ });
    expect(within(form).queryByRole('radiogroup', { name: 'Recompensa' })).not.toBeInTheDocument();
    expect(within(form).getAllByText(/\d+ avanzados? ocultos?/, { selector: 'summary span' }).length).toBeGreaterThan(0);
    fireEvent.click(avanzados);
    expect(within(form).getByRole('radiogroup', { name: 'Recompensa' })).toBeInTheDocument();
    fireEvent.click(within(form).getByRole('radio', { name: 'log_d' }));
    escribir(within(form).getByLabelText('Pasadas del crítico'), 'x');
    fireEvent.click(avanzados);
    // Al ocultarlos siguen a la vista el cambiado y el que no vale.
    expect(within(form).getByRole('radio', { name: 'log_d' })).toBeChecked();
    expect(within(form).getByLabelText('Pasadas del crítico')).toHaveValue('x');
    expect(within(form).queryByLabelText('Lote del crítico')).not.toBeInTheDocument();
    escribir(within(form).getByLabelText('Pasadas del crítico'), '');
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear).not.toHaveBeenCalled();
    expect(within(form).getByLabelText('Pasadas del crítico')).toHaveAttribute('aria-invalid', 'true');
  });

  it('cada campo dice su nombre, su ayuda y su clave de configs/', async () => {
    const api = simulada();
    await montar(api, ['experto']);
    const campo = within(formulario('Experto (TRPO)')).getByLabelText('Puntuación objetivo');
    expect(campo).toHaveValue('500');
    expect(campo).toHaveAccessibleDescription('Para antes si llega a esta puntuación media.');
  });

  it('la primera sección empieza abierta y las demás se abren a mano', async () => {
    const api = simulada();
    await montar(api);
    const secciones = () => [...formulario('GAIL').querySelectorAll('details')];
    expect(secciones().map((d) => d.open)).toEqual([true, false, false]);
    const trpo = secciones()[2];
    trpo.open = true;
    fireEvent(trpo, new Event('toggle'));
    // Cambiar un valor y deshacerlo no la cierra.
    escribir(within(trpo).getByLabelText('Descuento'), '0.9');
    escribir(within(trpo).getByLabelText('Descuento'), '0.995');
    expect(trpo.open).toBe(true);
    secciones()[0].open = false;
    fireEvent(secciones()[0], new Event('toggle'));
    escribir(screen.getByLabelText('Iteraciones'), '30');
    expect(secciones()[0].open).toBe(false);
  });

  it('una sección con errores se abre sola al intentar empezar', async () => {
    const api = simulada();
    await montar(api);
    const discriminador = formulario('GAIL').querySelectorAll('details')[1];
    escribir(within(discriminador).getByLabelText('Aprendizaje del discriminador'), 'x');
    expect(discriminador.open).toBe(false);
    await pulsar(boton('Entrenar GAIL'));
    expect(discriminador.open).toBe(true);
    expect(within(discriminador).getByText('Escribe un número, como 0,01 o 1e-3.')).toBeVisible();
  });

  it('al cambiar de método el formulario empieza con la primera sección del nuevo', async () => {
    const api = simulada();
    await montar(api);
    const trpo = formulario('GAIL').querySelectorAll('details')[2];
    trpo.open = true;
    fireEvent(trpo, new Event('toggle'));
    await pulsar(boton('BC'));
    fireEvent.click(within(formulario('BC')).getByRole('checkbox', { name: /Mostrar los avanzados/ }));
    expect([...formulario('BC').querySelectorAll('details')].map((d) => d.open)).toEqual([true, false]);
  });

  it('restablecer vuelve a los valores del perfil', async () => {
    const api = simulada();
    await montar(api);
    const campo = screen.getByLabelText('Iteraciones');
    escribir(campo, '7');
    fireEvent.click(boton('Restablecer valores del perfil'));
    expect(campo).toHaveValue('20');
    expect(boton('Restablecer valores del perfil')).toBeDisabled();
  });

  it('sin datos o con valores que no valen no empieza y dice por qué', async () => {
    const api = simulada();
    await montar(api);
    escribir(screen.getByLabelText('Iteraciones'), '0');
    escribir(screen.getByLabelText('Descuento'), 'mucho');
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear).not.toHaveBeenCalled();
    expect(screen.getByText('Elige al menos un conjunto de demostraciones.')).toBeInTheDocument();
    expect(screen.getByText('Tiene que ser como mínimo 1.')).toBeInTheDocument();
    expect(screen.getByText('Escribe un número, como 0,01 o 1e-3.')).toBeInTheDocument();
    expect(screen.getByLabelText('Descuento')).toHaveAttribute('aria-invalid', 'true');
    expect(screen.getByRole('alert')).toHaveTextContent('Hay valores que no son válidos');
  });

  it('con datos elegidos, un valor que no vale sigue sin dejar empezar', async () => {
    const api = simulada();
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    escribir(screen.getByLabelText('Iteraciones'), '-3');
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear).not.toHaveBeenCalled();
    expect(screen.queryByText(/Elige al menos un conjunto/)).toBeNull();
  });

  it('pedir la vista en GAIL y pasar a BC no la envía', async () => {
    const api = simulada();
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /Ver las partidas mientras entrena/ }));
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    await pulsar(boton('BC'));
    await pulsar(boton('Entrenar BC'));
    expect(api.crear.mock.calls[0][0]).toMatchObject({ metodo: 'bc', vista: false });
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('los errores solo se muestran tras intentar empezar', async () => {
    const api = simulada();
    await montar(api);
    escribir(screen.getByLabelText('Iteraciones'), '0');
    expect(screen.queryByText('Tiene que ser como mínimo 1.')).toBeNull();
    expect(screen.queryByText(/Elige al menos un conjunto/)).toBeNull();
  });

  it('si no carga el perfil lo dice y deja reintentar', async () => {
    const api = simulada();
    api.ajustes.mockRejectedValueOnce(new Error('Perfil ilegible'));
    await montar(api);
    expect(screen.getByRole('alert')).toHaveTextContent('No se pudieron cargar los valores del perfil (Perfil ilegible)');
    expect(boton('Entrenar GAIL')).toBeDisabled();
    await pulsar(boton('Reintentar'));
    expect(screen.getByLabelText('Iteraciones')).toHaveValue('20');
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('la lista de datos avisa si falla o está vacía y se puede actualizar', async () => {
    const api = simulada();
    api.demostraciones.mockRejectedValueOnce(new Error('Sin biblioteca')).mockResolvedValueOnce([]);
    await montar(api);
    expect(screen.getByText('No se pudo cargar la lista (Sin biblioteca).')).toBeInTheDocument();
    await pulsar(boton('Actualizar lista'));
    expect(screen.getByText(/No hay demostraciones de este entorno/)).toBeInTheDocument();
    await pulsar(boton('Actualizar lista'));
    expect(screen.getByRole('checkbox', { name: /experto congelado/ })).toBeInTheDocument();
    expect(api.demostraciones).toHaveBeenCalledTimes(3);
  });
});

describe('cantidad de partidas de train', () => {
  it('con un conjunto con reparto enseña sus partidas de train y envía la cantidad', async () => {
    const api = simulada();
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    await avanzar(0);
    expect(screen.getByText(/Este conjunto tiene 10 de train/)).toBeInTheDocument();
    const lista = screen.getByText('Partidas de train en su orden, con su puntuación').closest('details');
    expect(within(lista).getAllByRole('listitem')).toHaveLength(10);
    expect(within(lista).getAllByText(/se usa/)).toHaveLength(10);
    escribir(screen.getByLabelText('Partidas de train'), '3');
    expect(within(lista).getAllByText(/se usa/)).toHaveLength(3);
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear.mock.calls[0][0]).toMatchObject({ datos: ['congelado-cartpole'], cantidad: 3 });
  });

  it.each(['0', '11', '2.5'])('no deja empezar con %j partidas de un conjunto de 10 de train', async (texto) => {
    const api = simulada();
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    await avanzar(0);
    escribir(screen.getByLabelText('Partidas de train'), texto);
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear).not.toHaveBeenCalled();
    expect(screen.getByRole('alert')).toHaveTextContent('entre 1 y 10');
  });

  it('con un conjunto y un subconjunto no limita la cantidad con las partidas del primero', async () => {
    const almacen = crearAlmacen();
    const api = simulada({ almacen });
    await crearApiBibliotecaSimulada({ almacen }).crearSubconjunto({ conjunto: 'congelado-cartpole',
      partidas: [0, 1, 2], nombre: 'tres' });
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    fireEvent.click(screen.getByRole('checkbox', { name: /tres/ }));
    await avanzar(0);
    expect(screen.queryByText(/Este conjunto tiene/)).toBeNull();
    expect(screen.getByText(/Se reparten en train y validación al entrenar/)).toBeInTheDocument();
    escribir(screen.getByLabelText('Partidas de train'), '11');
    await pulsar(boton('Entrenar GAIL'));
    // No hay máximo en la interfaz: lo comprueba el servidor (aquí, 10 de train).
    expect(api.crear.mock.calls[0][0]).toMatchObject({ cantidad: 11 });
  });

  it('vacía no se envía: se usan todas', async () => {
    const api = simulada();
    await montar(api);
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    await pulsar(boton('Entrenar GAIL'));
    expect(api.crear.mock.calls[0][0]).not.toHaveProperty('cantidad');
  });

  it('con datos sin reparto avisa de que lo comprueba el servidor', async () => {
    const doble = apiEntrenamientoConSocket();
    await montar(doble.api);
    fireEvent.click(screen.getByRole('checkbox', { name: /Demos/ }));
    await avanzar(0);
    expect(screen.getByText(/Se reparten en train y validación al entrenar/)).toBeInTheDocument();
    escribir(screen.getByLabelText('Partidas de train'), '50');
    await pulsar(boton('Entrenar GAIL'));
    expect(doble.http.enviar.mock.calls[0][1]).toMatchObject({ cantidad: 50 });
  });

  it('no se puede elegir un conjunto no válido', async () => {
    const doble = apiEntrenamientoConSocket();
    doble.http.obtener.mockImplementation(async (ruta) => (ruta === '/biblioteca/demostraciones'
      ? [{ id: 'r', nombre: 'Rotas', tipo: 'conjunto', partidas: null, pares: null, fuente: null, valido: false,
        motivo: 'falta el NPZ' }]
      : ruta === '/entrenamientos/cortados' ? [] : { metodo: 'gail', duracion: { unidad: 'iteraciones', total: 20 },
        secciones: [] }));
    await montar(doble.api);
    expect(screen.getByRole('checkbox', { name: /Rotas/ })).toBeDisabled();
    expect(screen.getByText('no válido: falta el NPZ')).toBeInTheDocument();
  });
});

describe('en marcha', () => {
  it('tras cerrar la página, «Entrenamientos en marcha» lo vuelve a seguir con su historial', async () => {
    const api = simulada();
    await empezarGail(api);
    await avanzar(INTERVALO_SIMULADO_MS * 5);
    // Cerrar la página no lo para: sigue en el servidor.
    cleanup();
    await montar(api, ['experto']);
    expect(screen.queryByRole('heading', { name: 'Entrenamientos en marcha' })).not.toBeInTheDocument();
    cleanup();
    await montar(api);
    const lista = screen.getByRole('heading', { name: 'Entrenamientos en marcha' }).parentElement;
    expect(within(lista).getByText(/GAIL · en marcha/)).toBeInTheDocument();
    await pulsar(within(lista).getByRole('button', { name: 'Ver' }));
    expect(screen.getByRole('status')).toHaveTextContent('Entrenando');
    // El historial rehace la curva y la duración sale de sus ajustes.
    expect(screen.getByRole('img', { name: /Recompensa de GAIL/ })).toBeInTheDocument();
    expect(screen.getByText(/ \/ 20 iteraciones · /)).toBeInTheDocument();
    await avanzar(INTERVALO_SIMULADO_MS * 20);
    expect(screen.getByText(/Modelo guardado en la biblioteca/)).toBeInTheDocument();
    await pulsar(boton('Nuevo entrenamiento'));
    expect(screen.queryByRole('heading', { name: 'Entrenamientos en marcha' })).not.toBeInTheDocument();
  });

  it('con uno abierto no deja ver otro de la lista', async () => {
    const api = simulada();
    await empezarGail(api);
    cleanup();
    await empezarGail(api);
    // El abierto ocupa el panel: la lista solo sale sin ninguno abierto.
    expect(screen.queryByRole('button', { name: 'Ver' })).not.toBeInTheDocument();
    await pulsar(boton('Cancelar'));
    await pulsar(boton('Sí, cancelar'));
    await pulsar(boton('Nuevo entrenamiento'));
    expect(screen.getByRole('button', { name: 'Ver' })).toBeEnabled();
  });

  it('muestra el progreso y la curva, se pausa, se reanuda y termina solo', async () => {
    const api = simulada();
    const ocupado = await empezarGail(api);
    expect(ocupado).toHaveBeenLastCalledWith(true);
    await avanzar(INTERVALO_SIMULADO_MS * 5);
    expect(screen.getByRole('status')).toHaveTextContent('Entrenando');
    expect(screen.getByText('5 / 20 iteraciones · 25 %')).toBeInTheDocument();
    expect(screen.getByRole('progressbar')).toHaveAttribute('aria-valuenow', '25');
    expect(screen.getByRole('img', { name: /Recompensa de GAIL: 5 puntos/ })).toBeInTheDocument();
    expect(boton('BC')).toBeDisabled();

    await pulsar(boton('Pausar'));
    expect(screen.getByRole('status')).toHaveTextContent('Pausado');
    await avanzar(INTERVALO_SIMULADO_MS * 10);
    expect(screen.getByText('5 / 20 iteraciones · 25 %')).toBeInTheDocument();
    await pulsar(boton('Reanudar'));
    expect(screen.getByRole('status')).toHaveTextContent('Entrenando');

    await avanzar(INTERVALO_SIMULADO_MS * 20);
    expect(screen.getByText(/Modelo guardado en la biblioteca: «GAIL · CartPole · [\d/: ]+»\./)).toBeInTheDocument();
    expect(screen.getByText('20 / 20 iteraciones · 100 %')).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(false);
    expect(boton('BC')).toBeDisabled();

    await pulsar(boton('Nuevo entrenamiento'));
    expect(formulario('GAIL')).toBeInTheDocument();
    expect(boton('BC')).toBeEnabled();
  });

  it('el tiempo transcurrido corre también en pausa y se para al terminar', async () => {
    const api = simulada();
    const transcurrido = () => screen.getByTitle('Desde que empezó, con las pausas');
    await empezarGail(api);
    await avanzar(INTERVALO_SIMULADO_MS * 5);
    expect(transcurrido()).toHaveTextContent('· 1 s');
    await pulsar(boton('Pausar'));
    await avanzar(64_000);
    expect(transcurrido()).toHaveTextContent('· 1 min 5 s');
    await pulsar(boton('Reanudar'));
    await avanzar(INTERVALO_SIMULADO_MS * 20);
    expect(screen.getByText(/Modelo guardado en la biblioteca/)).toBeInTheDocument();
    const final = transcurrido().textContent;
    expect(final).toMatch(/^ · 1 min [89] s$/);
    await avanzar(3_600_000);
    expect(transcurrido().textContent).toBe(final);
  });

  it('finalizar guarda el modelo marcado como incompleto', async () => {
    const api = simulada();
    await empezarGail(api);
    await avanzar(INTERVALO_SIMULADO_MS * 2);
    await pulsar(boton('Finalizar'));
    expect(screen.getByText(/» \(incompleto: se finalizó antes de tiempo\)/)).toBeInTheDocument();
    expect(screen.queryByRole('alert')).toBeNull();
    // Regresión: el final llegaba durante el envío y aun así se esperaba la confirmación.
    await avanzar(ESPERA_FIN_ENTRENO_MS);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('cancelar pide confirmación, avisa de que se pierde y no guarda nada', async () => {
    const almacen = crearAlmacen();
    const api = simulada({ almacen });
    const ocupado = await empezarGail(api);
    await avanzar(INTERVALO_SIMULADO_MS);
    await pulsar(boton('Cancelar'));
    expect(screen.getByText(/Cancelar descarta lo entrenado y no se puede deshacer/)).toBeInTheDocument();
    await pulsar(boton('No'));
    expect(boton('Cancelar')).toBeInTheDocument();
    await pulsar(boton('Cancelar'));
    await pulsar(boton('Sí, cancelar'));
    expect(screen.getByRole('status')).toHaveTextContent('Cancelado');
    expect(document.querySelector('.aviso')).toHaveTextContent('Entrenamiento cancelado: no se ha guardado nada.');
    expect(ocupado).toHaveBeenLastCalledWith(false);
    expect(almacen.modelos).toEqual([]);
  });

  it('la vista se enciende y se apaga en marcha', async () => {
    const api = simulada();
    await empezarGail(api, { vista: true });
    await avanzar(INTERVALO_SIMULADO_MS);
    expect(screen.getByRole('img', { name: /CartPole: última imagen/ })).toBeInTheDocument();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Ver las partidas del entrenamiento' }));
    await avanzar(INTERVALO_SIMULADO_MS * 2);
    expect(screen.queryByRole('img', { name: /CartPole: última imagen/ })).toBeNull();
    fireEvent.click(screen.getByRole('checkbox', { name: 'Ver las partidas del entrenamiento' }));
    await avanzar(INTERVALO_SIMULADO_MS);
    expect(screen.getByRole('img', { name: /CartPole: última imagen/ })).toBeInTheDocument();
  });

  it('BC entrena sin vista y muestra sus pérdidas', async () => {
    const api = simulada();
    await montar(api);
    await pulsar(boton('BC'));
    fireEvent.click(screen.getByRole('checkbox', { name: /experto congelado/ }));
    await pulsar(boton('Entrenar BC'));
    await avanzar(INTERVALO_SIMULADO_MS * 2);
    expect(screen.queryByRole('checkbox', { name: /Ver las partidas/ })).toBeNull();
    const medida = screen.getByRole('combobox', { name: 'Medida' });
    // Ni paso ni epoca son medidas.
    expect(within(medida).getAllByRole('option').map((o) => o.textContent))
      .toEqual(['Pérdida en train', 'Pérdida en validación']);
    fireEvent.change(medida, { target: { value: 'bc/val/perdida' } });
    expect(screen.getByRole('img', { name: /Pérdida en validación/ })).toBeInTheDocument();
  });

  it('un 422 al crear se muestra y deja corregir', async () => {
    const api = simulada();
    api.crear.mockRejectedValueOnce(new Error('Ajuste gail.iteraciones no válido'));
    const ocupado = await empezarGail(api);
    expect(screen.getByRole('alert')).toHaveTextContent('Ajuste gail.iteraciones no válido');
    expect(formulario('GAIL')).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(false);
  });
});

describe('entrenamientos cortados', () => {
  const cortado = (extra = {}) => ({ id: 'cor-1', valido: true, motivo: null, metodo: 'gail', checkpoint: true,
    actualizado: 1_764_000_000, argumentos: { entorno: 'cartpole', metodo: 'gail', nombre: 'GAIL de ayer', ajustes: {},
      datos: ['congelado-cartpole'], cantidad: 10, semilla: 0, vista: false, wandb: false, grupo: null,
      en_curso: 'cor-1' }, ...extra });

  it('salen en su panel, se reanudan y siguen como un entrenamiento', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado(), cortado({ id: 'exp', metodo: 'experto',
      argumentos: { ...cortado().argumentos, metodo: 'experto', nombre: 'Experto de ayer' } }));
    const api = simulada({ almacen });
    const ocupado = await montar(api);
    expect(screen.getByText('GAIL de ayer')).toBeInTheDocument();
    expect(screen.queryByText('Experto de ayer')).toBeNull();
    expect(screen.getByText(/GAIL · desde su último checkpoint/)).toBeInTheDocument();
    await pulsar(boton('Reanudar'));
    expect(ocupado).toHaveBeenLastCalledWith(true);
    await avanzar(INTERVALO_SIMULADO_MS * 2);
    expect(screen.getByText('GAIL de ayer')).toBeInTheDocument();
    expect(screen.getByText('2 / 20 iteraciones · 10 %')).toBeInTheDocument();
  });

  it('al reanudar uno con ajustes cambiados, el total sale de sus ajustes', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado({ argumentos: { ...cortado().argumentos, ajustes: { gail: { iteraciones: 40 } } } }));
    const api = simulada({ almacen });
    await montar(api);
    await pulsar(boton('Reanudar'));
    await avanzar(INTERVALO_SIMULADO_MS * 2);
    expect(screen.getByText('2 / 40 iteraciones · 5 %')).toBeInTheDocument();
  });

  it('descartar pide confirmación y lo quita de la lista', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado({ checkpoint: false }));
    const api = simulada({ almacen });
    await montar(api);
    expect(screen.getByText(/desde el principio/)).toBeInTheDocument();
    await pulsar(boton('Descartar'));
    expect(screen.getByText('Se borra lo entrenado y no se puede deshacer.')).toBeInTheDocument();
    await pulsar(boton('Sí, descartar'));
    expect(screen.queryByText('GAIL de ayer')).toBeNull();
    expect(almacen.cortados).toEqual([]);
  });

  it('uno que no se puede leer se puede descartar pero no reanudar', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado({ valido: false, motivo: 'argumentos.json dañado', metodo: null, argumentos: null }));
    const api = simulada({ almacen });
    await montar(api);
    expect(screen.getByText(/no se puede reanudar: argumentos.json dañado/)).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Reanudar' })).toBeNull();
    expect(boton('Descartar')).toBeEnabled();
  });

  describe('plegados', () => {
    const varios = (n) => Array.from({ length: n }, (_, i) => cortado({ id: `cor-${i}`, actualizado: 1_764_000_000 + i,
      argumentos: { ...cortado().argumentos, nombre: `GAIL ${i}`, en_curso: `cor-${i}` } }));
    const nombres = () => [...document.querySelectorAll('.cortados-lista strong')].map((s) => s.textContent);

    it('se ven los tres últimos y «Ver todos» despliega el resto', async () => {
      const almacen = crearAlmacen();
      almacen.cortados.push(...varios(5));
      await montar(simulada({ almacen }));
      expect(nombres()).toEqual(['GAIL 4', 'GAIL 3', 'GAIL 2']);
      const desplegar = boton('Ver todos (5)');
      expect(desplegar).toHaveAttribute('aria-expanded', 'false');
      await pulsar(desplegar);
      expect(nombres()).toEqual(['GAIL 4', 'GAIL 3', 'GAIL 2', 'GAIL 1', 'GAIL 0']);
      expect(boton('Ver solo los últimos')).toHaveAttribute('aria-expanded', 'true');
      // Descartar uno con la lista desplegada la deja desplegada y con la cuenta al día.
      await pulsar(within(screen.getByText('GAIL 0').closest('li')).getByRole('button', { name: 'Descartar' }));
      await pulsar(boton('Sí, descartar'));
      expect(nombres()).toEqual(['GAIL 4', 'GAIL 3', 'GAIL 2', 'GAIL 1']);
      await pulsar(boton('Ver solo los últimos'));
      expect(nombres()).toEqual(['GAIL 4', 'GAIL 3', 'GAIL 2']);
      expect(boton('Ver todos (4)')).toBeInTheDocument();
    });

    it('con tres o menos no hay botón', async () => {
      const almacen = crearAlmacen();
      almacen.cortados.push(...varios(3));
      await montar(simulada({ almacen }));
      expect(nombres()).toEqual(['GAIL 2', 'GAIL 1', 'GAIL 0']);
      expect(screen.queryByRole('button', { name: /Ver todos|Ver solo/ })).toBeNull();
    });
  });

  it('un error al descartar se muestra', async () => {
    const almacen = crearAlmacen();
    almacen.cortados.push(cortado());
    const api = simulada({ almacen });
    api.descartarCortado = vi.fn().mockRejectedValue(new Error('Está en uso'));
    await montar(api);
    await pulsar(boton('Descartar'));
    await pulsar(boton('Sí, descartar'));
    expect(screen.getByRole('alert')).toHaveTextContent('Está en uso');
  });
});

describe('protocolo de trabajos', () => {
  const PERDIDA = 'Se perdió la conexión con el servidor';
  const TRABAJO = trabajoDePrueba('e1', 'entrenamiento', { entorno: 'cartpole', metodo: 'gail', nombre: 'GAIL 1',
    vista: false });

  async function enMarcha(trabajo = TRABAJO) {
    const doble = apiEntrenamientoConSocket();
    const ocupado = await montar(doble.api);
    if (trabajo.argumentos.metodo === 'bc') {
      await pulsar(boton('BC'));
    }
    fireEvent.click(screen.getByRole('checkbox', { name: /Demos/ }));
    await pulsar(boton(trabajo.argumentos.metodo === 'bc' ? 'Entrenar BC' : 'Entrenar GAIL'));
    const socket = doble.sockets[0];
    act(() => {
      socket.abrir();
      socket.recibir(mensajes.estado(trabajo, 'en_marcha'));
      socket.recibir(mensajes.historial());
    });
    return { ...doble, socket, ocupado };
  }

  function desconectado(ocupado, texto) {
    expect(screen.getByRole('alert')).toHaveTextContent(texto);
    expect(screen.getByRole('status')).toHaveTextContent('Sin conexión');
    expect(boton('Reconectar')).toBeEnabled();
    expect(screen.queryByRole('button', { name: 'Finalizar' })).toBeNull();
    expect(ocupado).toHaveBeenLastCalledWith(false);
  }

  it('sigue el trabajo por /api/trabajos/{id}', async () => {
    const { socket, http } = await enMarcha();
    expect(socket.url).toMatch(/\/api\/trabajos\/e1$/);
    expect(http.enviar.mock.calls[0][0]).toBe('/entrenamientos');
  });

  it('el progreso es {paso, iteracion, medidas por sección} y paso e iteración no son curvas', async () => {
    const { socket } = await enMarcha();
    act(() => socket.recibir(mensajes.progreso({ paso: 3, iteracion: 3, 'trpo/recompensa_gail_media': 0.4,
      'evaluacion/iteracion': 3 })));
    expect(screen.getByText('3 / 20 iteraciones · 15 %')).toBeInTheDocument();
    expect(screen.getByRole('img', { name: /Recompensa de GAIL: 1 puntos/ })).toBeInTheDocument();
    expect(screen.queryByRole('combobox', { name: 'Medida' })).toBeNull();
  });

  it('el tiempo cuenta desde que arrancó en el servidor y no sale en cola', async () => {
    vi.setSystemTime(66_000);
    const { socket } = await enMarcha();
    // trabajoDePrueba arrancó en el segundo 1.
    expect(screen.getByTitle('Desde que empezó, con las pausas')).toHaveTextContent('· 1 min 5 s');
    act(() => socket.recibir(mensajes.estado(TRABAJO, 'en_cola', { iniciado: null })));
    expect(screen.queryByTitle('Desde que empezó, con las pausas')).toBeNull();
  });

  it('en cola lo dice y no deja pausar ni finalizar', async () => {
    const { socket } = await enMarcha();
    act(() => socket.recibir(mensajes.estado(TRABAJO, 'en_cola')));
    expect(screen.getByRole('status')).toHaveTextContent('En cola: esperando un hueco libre');
    expect(boton('Pausar')).toBeDisabled();
    expect(boton('Finalizar')).toBeDisabled();
    expect(boton('Cancelar')).toBeEnabled();
  });

  it('las órdenes van por el socket y el estado lo confirma el servidor', async () => {
    const { socket } = await enMarcha();
    await pulsar(boton('Pausar'));
    expect(screen.getByRole('status')).toHaveTextContent('Pausando…');
    act(() => socket.recibir(mensajes.estado(TRABAJO, 'pausado')));
    expect(screen.getByRole('status')).toHaveTextContent('Pausado');
    await pulsar(boton('Reanudar'));
    act(() => socket.recibir(mensajes.estado(TRABAJO, 'en_marcha')));
    await pulsar(screen.getByRole('checkbox', { name: 'Ver las partidas del entrenamiento' }));
    await pulsar(boton('Cancelar'));
    await pulsar(boton('Sí, cancelar'));
    expect(socket.enviados).toEqual([{ tipo: 'pausar' }, { tipo: 'reanudar' }, { tipo: 'vista', activa: true },
      { tipo: 'cancelar' }]);
  });

  describe('BC que para por paciencia', () => {
    // El doble da la misma duración a todos los métodos: 20.
    const TOTAL_DOBLE = 20;
    const BC = trabajoDePrueba('e1', 'entrenamiento', { entorno: 'cartpole', metodo: 'bc', nombre: 'BC 1',
      vista: false });
    const terminar = (socket, incompleto, resumen) => act(() => {
      socket.recibir(mensajes.estado(BC, 'terminado', { resultado: { modelo: { id: 'm1', nombre: 'BC 1', incompleto },
        semilla: 0, resumen } }));
      socket.caer(1000);
    });

    it('dice en qué época paró y cuál se queda', async () => {
      // Regresión: la barra se quedaba en «53 / 500 épocas · 11 %» sin decir por qué.
      const { socket } = await enMarcha(BC);
      terminar(socket, false, { epocas: 2, mejor_epoca: 1 });
      expect(screen.getByText(/Paró en la época 2 de 20 porque la validación dejó de mejorar; se queda la mejor, la 1\./))
        .toBeInTheDocument();
    });

    it.each([
      ['al acabar todas las épocas', false, (total) => ({ epocas: total, mejor_epoca: total })],
      ['al finalizar a mano', true, () => ({ epocas: 2, mejor_epoca: 1 })],
    ])('no lo dice %s', async (_caso, incompleto, resumen) => {
      const { socket } = await enMarcha(BC);
      terminar(socket, incompleto, resumen(TOTAL_DOBLE));
      expect(screen.getByText(/Modelo guardado en la biblioteca/)).toBeInTheDocument();
      expect(screen.queryByText(/Paró en la época/)).toBeNull();
    });
  });

  it('el resultado llega en el último estado y el cierre normal no es una desconexión', async () => {
    const { socket, ocupado } = await enMarcha();
    act(() => {
      socket.recibir(mensajes.estado(TRABAJO, 'terminado', { resultado: { modelo: { id: 'm1', nombre: 'GAIL 1',
        incompleto: false }, semilla: 0, resumen: {} } }));
      socket.caer(1000);
    });
    expect(screen.getByText('Modelo guardado en la biblioteca: «GAIL 1».')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).toBeNull();
    expect(ocupado).toHaveBeenLastCalledWith(false);
  });

  it('si falla, lo dice y remite a los cortados', async () => {
    const { socket } = await enMarcha();
    act(() => {
      socket.recibir(mensajes.estado(TRABAJO, 'fallido', { error: 'Sin memoria.' }));
      socket.caer(1000);
    });
    expect(screen.getByRole('status')).toHaveTextContent('Falló');
    expect(screen.getByRole('alert')).toHaveTextContent('Sin memoria. El entrenamiento falló. Lo entrenado hasta el último checkpoint aparece en «Entrenamientos cortados».');
  });

  it.each([['entrenando', false], ['terminando', true]])('si se cierra %s, queda desconectado y conserva la curva',
    async (_, terminando) => {
      const { socket, ocupado } = await enMarcha();
      act(() => socket.recibir(mensajes.progreso({ paso: 3, iteracion: 3, m: 1 })));
      if (terminando) {
        await pulsar(boton('Finalizar'));
      }
      act(() => socket.caer());
      desconectado(ocupado, PERDIDA);
      expect(screen.getByRole('img', { name: /M: 1 puntos/ })).toBeInTheDocument();
    });

  it('reconectar trae el historial sin repetir puntos', async () => {
    const { socket, sockets, ocupado } = await enMarcha();
    act(() => {
      socket.recibir(mensajes.progreso({ paso: 1, iteracion: 1, m: 1 }));
      socket.caer();
    });
    await pulsar(boton('Reconectar'));
    const nuevo = sockets.at(-1);
    expect(nuevo).not.toBe(socket);
    act(() => {
      nuevo.abrir();
      nuevo.recibir(mensajes.estado(TRABAJO, 'en_marcha'));
      nuevo.recibir(mensajes.historial([{ paso: 1, iteracion: 1, m: 1 }, { paso: 2, iteracion: 2, m: 2 }]));
    });
    expect(screen.getByRole('img', { name: /M: 2 puntos/ })).toBeInTheDocument();
    expect(screen.getByText('2 / 20 iteraciones · 10 %')).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(true);
    expect(screen.queryByRole('alert')).toBeNull();
  });

  it('si el trabajo ya no existe (4404) lo dice sin ofrecer reconectar', async () => {
    const { socket } = await enMarcha();
    act(() => {
      socket.recibir(mensajes.error('No existe el trabajo e1'));
      socket.caer(4404);
    });
    expect(screen.getByRole('alert')).toHaveTextContent('El servidor ya no tiene este entrenamiento');
    expect(screen.queryByRole('button', { name: 'Reconectar' })).toBeNull();
  });

  it('si el servidor avisa de un error y cierra, se ve su motivo', async () => {
    const { socket, ocupado } = await enMarcha();
    act(() => {
      socket.recibir(mensajes.error('El trabajador falló: sin memoria'));
      socket.caer();
    });
    desconectado(ocupado, 'El trabajador falló: sin memoria');
  });

  it.each([['Pausar'], ['Finalizar']])(
    'la orden %s mientras el socket aún conecta avisa sin liberar el panel', async (orden) => {
      // Regresión: con readyState 0 la orden no sale y se daba la conexión por perdida.
      const doble = apiEntrenamientoConSocket();
      const ocupado = await montar(doble.api);
      fireEvent.click(screen.getByRole('checkbox', { name: /Demos/ }));
      await pulsar(boton('Entrenar GAIL'));
      const socket = doble.sockets[0];
      act(() => socket.recibir(mensajes.estado(TRABAJO, 'en_marcha')));
      await pulsar(boton(orden));
      expect(document.querySelector('.aviso')).toHaveTextContent('Todavía se está conectando');
      expect(ocupado).toHaveBeenLastCalledWith(true);
      expect(socket.enviados).toEqual([]);
    });

  it.each([['Pausar'], ['Finalizar']])('si la orden %s no se puede enviar, queda desconectado', async (orden) => {
    const { socket, ocupado } = await enMarcha();
    socket.readyState = 3;
    await pulsar(boton(orden));
    desconectado(ocupado, PERDIDA);
  });

  it('si no confirma el final, espera el plazo justo y queda desconectado', async () => {
    const { socket, ocupado } = await enMarcha();
    await pulsar(boton('Finalizar'));
    expect(socket.enviados).toEqual([{ tipo: 'finalizar' }]);
    await avanzar(ESPERA_FIN_ENTRENO_MS - 1);
    expect(screen.getByRole('status')).toHaveTextContent('Terminando…');
    await avanzar(1);
    desconectado(ocupado, 'El servidor no confirmó el final del entrenamiento.');
  });

  it('un mensaje de error no termina el entrenamiento', async () => {
    const { socket } = await enMarcha();
    act(() => socket.recibir(mensajes.error('Aviso del servidor')));
    expect(screen.getByRole('alert')).toHaveTextContent('Aviso del servidor');
    expect(boton('Finalizar')).toBeEnabled();
  });

  it('una imagen que llega con la vista apagada no se muestra, ni queda al volver a encenderla', async () => {
    const { socket } = await enMarcha();
    const vista = () => screen.getByRole('checkbox', { name: 'Ver las partidas del entrenamiento' });
    await pulsar(vista());
    act(() => socket.recibir(new Blob(['1'])));
    expect(screen.getByRole('img', { name: /última imagen/ })).toBeInTheDocument();
    await pulsar(vista());
    act(() => socket.recibir(new Blob(['tarde'])));
    expect(screen.queryByRole('img', { name: /última imagen/ })).toBeNull();
    await pulsar(vista());
    expect(screen.queryByRole('img', { name: /última imagen/ })).toBeNull();
    expect(screen.getByText('Esperando la primera imagen…')).toBeInTheDocument();
  });

  it('si crear no responde, vuelve al formulario con un error', async () => {
    const doble = apiEntrenamientoConSocket();
    let senal;
    doble.http.enviar.mockImplementationOnce((_, __, opciones) => new Promise((___, rechazar) => {
      senal = opciones.senal;
      senal.addEventListener('abort', () => rechazar(new DOMException('cancelada', 'AbortError')));
    }));
    const ocupado = await montar(doble.api);
    fireEvent.click(screen.getByRole('checkbox', { name: /Demos/ }));
    await pulsar(boton('Entrenar GAIL'));
    expect(screen.getByRole('status')).toHaveTextContent('Preparando…');
    await avanzar(ESPERA_CREAR_MS - 1);
    expect(senal.aborted).toBe(false);
    await avanzar(1);
    expect(senal.aborted).toBe(true);
    expect(screen.getByRole('alert')).toHaveTextContent('El servidor no respondió al crear el entrenamiento.');
    expect(formulario('GAIL')).toBeInTheDocument();
    expect(ocupado).toHaveBeenLastCalledWith(false);
    expect(doble.sockets).toHaveLength(0);
  });

  it('desmontar a mitad de crear no se conecta ni deja temporizadores', async () => {
    const doble = apiEntrenamientoConSocket();
    let responder;
    doble.http.enviar.mockImplementationOnce(() => new Promise((resolver) => {
      responder = resolver;
    }));
    await montar(doble.api);
    fireEvent.click(screen.getByRole('checkbox', { name: /Demos/ }));
    await pulsar(boton('Entrenar GAIL'));
    cleanup();
    await act(async () => responder(TRABAJO));
    expect(doble.sockets).toHaveLength(0);
    expect(vi.getTimerCount()).toBe(0);
  });

  it('desmontar con un entrenamiento en marcha cierra la conexión sin cancelarlo', async () => {
    const { socket } = await enMarcha();
    cleanup();
    expect(socket.readyState).toBe(3);
    expect(socket.enviados).toEqual([]);
  });
});
