import { describe, expect, it } from 'vitest';

import {
  aFormulario, camposPorRuta, capasDe, controlDe, desdeDeslizador, deslizador, duracionDeAjustes, duracionEditada,
  escalar, hojasDeAjustes, idCampo, leerCampo, unirCapas, validarAjustes, valoresIniciales,
} from './ajustes.js';

const ENTERO = { clave: 'n', tipo: 'entero', min: 1, valor: 20 };
const ENTERO_LIBRE = { clave: 'r', tipo: 'entero', valor: -90 };
const REAL = { clave: 'lr', tipo: 'real', valor: 0.01 };
const REAL_MIN = { clave: 'g', tipo: 'real', min: 0, valor: 0.5 };
const BOOLEANO = { clave: 'b', tipo: 'booleano', valor: true };
const OPCION = { clave: 'activacion', tipo: 'opcion', opciones: ['relu', 'tanh'], valor: 'tanh' };
const LISTA = { clave: 'capas', tipo: 'lista_enteros', min: 1, valor: [100, 100] };
// Con máximo, como gamma (0 < gamma <= 1) o pasos_adam.
const REAL_MAX = { clave: 'gamma', tipo: 'real', min: 0, max: 1, valor: 0.995 };
const ENTERO_MAX = { clave: 'k', tipo: 'entero', min: 1, max: 10, valor: 3 };
const LISTA_MAX = { clave: 'c', tipo: 'lista_enteros', min: 1, max: 512, valor: [64] };
// El backend omite los límites que no hay; null también cuenta como «sin límite».
const REAL_NULOS = { clave: 'objetivo', tipo: 'real', min: null, max: null, valor: -90 };

const ESQUEMA = { metodo: 'gail', duracion: { unidad: 'iteraciones', total: 20 }, secciones: [
  { clave: 'gail', campos: [ENTERO, BOOLEANO] },
  { clave: 'gail.discriminador', campos: [REAL, OPCION, LISTA] },
  { clave: 'experto.trpo', campos: [ENTERO_LIBRE] },
] };

describe('leerCampo', () => {
  it.each([
    [ENTERO, '20', 20], [ENTERO, ' 7 ', 7], [ENTERO, '+3', 3], [ENTERO, '1', 1],
    [ENTERO_LIBRE, '-90', -90], [ENTERO_LIBRE, '0', 0],
    [REAL, '0.02', 0.02], [REAL, '0,02', 0.02], [REAL, '1e-3', 0.001], [REAL, '1E3', 1000],
    [REAL, '.5', 0.5], [REAL, '5.', 5], [REAL, '-3.5', -3.5], [REAL, '7', 7], [REAL_MIN, '0', 0],
    [BOOLEANO, false, false], [BOOLEANO, true, true],
    [OPCION, 'relu', 'relu'],
    [LISTA, '64, 64', [64, 64]], [LISTA, '256', [256]], [LISTA, '32 64;128', [32, 64, 128]],
    [REAL_MAX, '1', 1], [REAL_MAX, '0', 0], [ENTERO_MAX, '10', 10], [LISTA_MAX, '512, 1', [512, 1]],
    [REAL_NULOS, '-90', -90], [REAL_NULOS, '1e20', 1e20],
  ])('%j acepta %j', (campo, entrada, valor) => {
    expect(leerCampo(campo, entrada)).toEqual({ valor });
  });

  it.each([
    [ENTERO, '', 'entero'], [ENTERO, '2.5', 'entero'], [ENTERO, 'diez', 'entero'], [ENTERO, '1e3', 'entero'],
    [ENTERO, '0', 'mínimo 1'], [ENTERO, '-1', 'mínimo 1'], [ENTERO, '9007199254740993', 'entero'],
    [REAL, '', 'número'], [REAL, 'abc', 'número'], [REAL, '1e999', 'número'], [REAL, 'NaN', 'número'],
    [REAL, 'Infinity', 'número'], [REAL, '0,0,1', 'número'], [REAL, '1.2.3', 'número'],
    [REAL_MIN, '-0.1', 'mínimo 0'],
    [REAL_MAX, '1.1', 'como mucho 1'], [REAL_MAX, '1,01', 'como mucho 1'],
    [ENTERO_MAX, '11', 'como mucho 10'], [LISTA_MAX, '64, 513', 'Cada número tiene que ser como mucho 512'],
    [BOOLEANO, 'true', 'sí o no'],
    [OPCION, 'sigmoid', 'relu, tanh'], [OPCION, '', 'relu, tanh'],
    [LISTA, '', 'separados por comas'], [LISTA, '64, x', 'separados por comas'], [LISTA, '1.5', 'separados'],
    [LISTA, '64, 0', 'mínimo 1'],
    // Una capa vacía (una ficha sin número) no se salta.
    [LISTA, '100, ', 'separados por comas'], [LISTA, '100,,100', 'separados por comas'],
    [LISTA, ', 100', 'separados por comas'], [LISTA, '100; ;100', 'separados por comas'],
    [{ clave: 'x', tipo: 'fecha', valor: 1 }, '1', 'desconocido'],
  ])('%j rechaza %j', (campo, entrada, mensaje) => {
    const leido = leerCampo(campo, entrada);
    expect(leido).toHaveProperty('error');
    expect(leido.error).toContain(mensaje);
  });
});

describe('formulario', () => {
  it('parte de los valores del perfil, como texto salvo las casillas', () => {
    expect(valoresIniciales(ESQUEMA)).toEqual({
      'gail.n': '20', 'gail.b': true, 'gail.discriminador.lr': '0,01',
      'gail.discriminador.activacion': 'tanh', 'gail.discriminador.capas': '100, 100',
      'experto.trpo.r': '-90',
    });
    expect(aFormulario(REAL, 1e-6)).toBe('0,000001');
    expect(aFormulario(REAL, 1e-7)).toBe('1e-7');
    expect(idCampo({ clave: 'a.b' }, { clave: 'c' })).toBe('a.b.c');
  });

  it('sin cambios no envía ajustes', () => {
    expect(validarAjustes(ESQUEMA, valoresIniciales(ESQUEMA)))
      .toEqual({ valido: true, errores: {}, ajustes: {}, cambiados: 0 });
    // Escribir lo mismo de otra forma tampoco es un cambio.
    const otraForma = { ...valoresIniciales(ESQUEMA), 'gail.discriminador.lr': '1e-2',
      'gail.discriminador.capas': '100,100', 'gail.n': ' 20 ' };
    expect(validarAjustes(ESQUEMA, otraForma).cambiados).toBe(0);
  });

  it('envía solo lo cambiado, anidado como en configs/', () => {
    const valores = { ...valoresIniciales(ESQUEMA), 'gail.n': '50', 'gail.b': false,
      'gail.discriminador.capas': '64, 64', 'experto.trpo.r': '-80' };
    expect(validarAjustes(ESQUEMA, valores)).toEqual({ valido: true, errores: {}, cambiados: 4,
      ajustes: { gail: { n: 50, b: false, discriminador: { capas: [64, 64] } }, experto: { trpo: { r: -80 } } } });
  });

  it('marca cada campo que no vale y no envía nada de él', () => {
    const valores = { ...valoresIniciales(ESQUEMA), 'gail.n': '0', 'gail.discriminador.lr': 'x',
      'gail.discriminador.activacion': 'tanh' };
    const resultado = validarAjustes(ESQUEMA, valores);
    expect(resultado.valido).toBe(false);
    expect(Object.keys(resultado.errores).sort()).toEqual(['gail.discriminador.lr', 'gail.n']);
    expect(resultado.ajustes).toEqual({});
    // Regresión: decía «Sin cambios respecto al perfil» con dos valores cambiados (no válidos).
    expect(resultado.cambiados).toBe(2);
  });

  it('cuenta juntos los cambios válidos y los que no valen', () => {
    const valores = { ...valoresIniciales(ESQUEMA), 'gail.n': '0', 'experto.trpo.r': '-80' };
    expect(validarAjustes(ESQUEMA, valores)).toMatchObject({ valido: false, cambiados: 2,
      ajustes: { experto: { trpo: { r: -80 } } } });
  });

  it('un campo que falta en el formulario vale lo del perfil', () => {
    expect(validarAjustes(ESQUEMA, {})).toMatchObject({ valido: true, cambiados: 0 });
  });
});

describe('ajustes ya construidos', () => {
  it('se recorren por ruta', () => {
    expect(hojasDeAjustes({ gail: { n: 5, discriminador: { capas: [1, 2] } }, bc: {} }))
      .toEqual([['gail.n', 5], ['gail.discriminador.capas', [1, 2]]]);
    expect(hojasDeAjustes({})).toEqual([]);
  });

  it.each([null, [], 'texto', 3])('rechazan %j como ajustes', (ajustes) => {
    expect(() => hojasDeAjustes(ajustes)).toThrow(TypeError);
  });

  it('cada ruta tiene su campo', () => {
    const campos = camposPorRuta(ESQUEMA);
    expect([...campos.keys()]).toEqual(['gail.n', 'gail.b', 'gail.discriminador.lr',
      'gail.discriminador.activacion', 'gail.discriminador.capas', 'experto.trpo.r']);
    expect(campos.get('gail.discriminador.lr')).toBe(REAL);
  });
});

describe('duracionEditada', () => {
  const esquema = (duracion) => ({ metodo: 'experto', duracion, secciones: [
    { clave: 'experto', campos: [{ clave: 'pasos_totales', tipo: 'entero', valor: 100, min: 1 }] },
    { clave: 'experto.trpo', campos: [{ clave: 'pasos_por_iteracion', tipo: 'entero', valor: 30, min: 1 }] },
  ] });
  const CON_BLOQUE = { unidad: 'pasos', total: 120, campo: 'experto.pasos_totales',
    bloque: 'experto.trpo.pasos_por_iteracion' };

  it('sin cambios da la del perfil', () => {
    expect(duracionEditada(esquema(CON_BLOQUE), {})).toBe(120);
  });

  it.each([['90', '30', 90], ['91', '30', 120], ['1', '30', 30], ['100', '1', 100], ['7', '8', 8]])(
    '%s pasos en bloques de %s dan %i', (pasos, bloque, esperado) => {
      expect(duracionEditada(esquema(CON_BLOQUE), { 'experto.pasos_totales': pasos,
        'experto.trpo.pasos_por_iteracion': bloque })).toBe(esperado);
    });

  it('sin bloque es el valor del campo', () => {
    const duracion = { unidad: 'pasos', total: 100, campo: 'experto.pasos_totales' };
    expect(duracionEditada(esquema(duracion), { 'experto.pasos_totales': '91' })).toBe(91);
  });

  it.each([['abc', '30'], ['0', '30'], ['91', ''], ['91', '0'], ['-5', '30']])(
    'con %j y %j no se puede calcular', (pasos, bloque) => {
      expect(duracionEditada(esquema(CON_BLOQUE), { 'experto.pasos_totales': pasos,
        'experto.trpo.pasos_por_iteracion': bloque })).toBeNull();
    });

  it('si cita un campo que no está en el formulario no la inventa', () => {
    expect(duracionEditada(esquema({ ...CON_BLOQUE, campo: 'experto.no_existe' }), {})).toBeNull();
    expect(duracionEditada(esquema({ ...CON_BLOQUE, bloque: 'trpo.no_existe' }), {})).toBeNull();
  });

  it('un esquema sin campo (backend anterior) da la del perfil', () => {
    expect(duracionEditada(esquema({ unidad: 'pasos', total: 120 }), { 'experto.pasos_totales': '7' })).toBe(120);
  });
});

describe('duracionDeAjustes', () => {
  const GAIL = { duracion: { unidad: 'iteraciones', total: 20, campo: 'gail.iteraciones' }, secciones: [
    { clave: 'gail', campos: [{ clave: 'iteraciones', tipo: 'entero', valor: 20 }] }] };
  const EXPERTO = { duracion: { unidad: 'pasos', total: 100_000, campo: 'experto.pasos_totales',
    bloque: 'experto.trpo.pasos_por_iteracion' }, secciones: [
    { clave: 'experto', campos: [{ clave: 'pasos_totales', tipo: 'entero', valor: 100_000 }] },
    { clave: 'experto.trpo', campos: [{ clave: 'pasos_por_iteracion', tipo: 'entero', valor: 5000 }] }] };

  it.each([
    [GAIL, {}, 20], [GAIL, null, 20], [GAIL, { gail: { iteraciones: 200 } }, 200],
    [GAIL, { gail: { iteraciones: 0 } }, null], [GAIL, { gail: { iteraciones: 'x' } }, null],
    [EXPERTO, {}, 100_000], [EXPERTO, { experto: { pasos_totales: 12_000 } }, 15_000],
    [EXPERTO, { experto: { trpo: { pasos_por_iteracion: 2048 }, pasos_totales: 25_000_000 } }, 25_001_984],
    [{ duracion: { unidad: 'epocas', total: 7 }, secciones: [] }, { bc: { epocas_maximas: 3 } }, 7],
  ])('%#: con %j da %j', (esquema, ajustes, total) => {
    expect(duracionDeAjustes(esquema, ajustes)).toBe(total);
  });
});

describe('controles', () => {
  it.each([
    [BOOLEANO, 'interruptor'], [OPCION, 'opciones'], [LISTA, 'capas'], [LISTA_MAX, 'capas'],
    [REAL_MAX, 'deslizador'], [ENTERO, 'escala'], [ENTERO_MAX, 'escala'], [REAL_MIN, 'escala'],
    [{ ...REAL, min: 0.5 }, 'escala'],
    // Sin mínimo o con un mínimo negativo (pueden ser negativos), una caja de texto.
    [REAL, 'texto'], [ENTERO_LIBRE, 'texto'], [REAL_NULOS, 'texto'], [{ ...REAL, min: -1 }, 'texto'],
    // Un entero con mínimo y máximo no tiene deslizador: ×½ y ×2 dentro de sus límites.
    [{ ...ENTERO_MAX, min: 0 }, 'escala'],
    [{ ...REAL, max: 1 }, 'texto'],
    // Un tipo que no conoce, aunque tenga mínimo, se escribe (y leerCampo dice el error).
    [{ clave: 'x', tipo: 'fecha', min: 0, valor: 1 }, 'texto'],
  ])('%j se edita con %s', (campo, control) => {
    expect(controlDe(campo)).toBe(control);
  });

  it.each([
    [ENTERO, '20', 0.5, '10'], [ENTERO, '20', 2, '40'], [ENTERO, '3', 0.5, '2'], [ENTERO, '5', 0.5, '3'],
    [ENTERO, ' 7 ', 2, '14'],
    // No baja del mínimo ni pasa del máximo, y si no cambia, nada.
    [ENTERO, '1', 0.5, null], [ENTERO, '2', 0.5, '1'], [ENTERO_MAX, '6', 2, '10'], [ENTERO_MAX, '10', 2, null],
    [REAL_MIN, '0', 2, null], [REAL_MIN, '0', 0.5, null], [REAL_MAX, '0,8', 2, '1'],
    // Los reales, con coma decimal y sin restos de la coma flotante.
    [REAL_MIN, '0,001', 2, '0,002'], [REAL_MIN, '0,001', 0.5, '0,0005'], [REAL_MIN, '1e-3', 0.5, '0,0005'],
    [REAL_MIN, '3', 0.5, '1,5'], [{ ...REAL_MIN, min: 0.5 }, '0,6', 0.5, '0,5'],
    // Lo que no vale, nada.
    [ENTERO, 'x', 2, null], [ENTERO, '0', 2, null], [REAL_MIN, '', 2, null],
    [ENTERO, String(Number.MAX_SAFE_INTEGER), 2, null], [REAL_MIN, '1e308', 2, null],
  ])('%j: «%s» × %d da %j', (campo, entrada, factor, esperado) => {
    expect(escalar(campo, entrada, factor)).toBe(esperado);
  });

  it('el deslizador va de milésima en milésima y parte de lo escrito o, si no vale, del perfil', () => {
    expect(deslizador(REAL_MAX, '0,9')).toEqual({ paso: 0.001, valor: 0.9 });
    expect(deslizador(REAL_MAX, 'x')).toEqual({ paso: 0.001, valor: 0.995 });
    expect(deslizador(REAL_MAX, '2')).toEqual({ paso: 0.001, valor: 0.995 });
    expect(deslizador({ ...REAL_MAX, min: 0, max: 10 }, '3')).toEqual({ paso: 0.01, valor: 3 });
  });

  it.each([
    [REAL_MAX, 0.30000000000000004, '0,3'], [REAL_MAX, 0.995, '0,995'], [REAL_MAX, 1, '1'], [REAL_MAX, 0, '0'],
    [REAL_MAX, 0.12345, '0,123'], [{ ...REAL_MAX, max: 10 }, 3.14159, '3,14'],
    [{ ...REAL_MAX, max: 1000 }, 512.4, '512'],
  ])('%j: la posición %d del deslizador es «%s»', (campo, numero, texto) => {
    expect(desdeDeslizador(campo, numero)).toBe(texto);
  });

  it('las capas son los trozos entre comas, también los vacíos', () => {
    expect(capasDe('100, 100')).toEqual(['100', '100']);
    expect(capasDe('64;128')).toEqual(['64', '128']);
    expect(capasDe('100, ')).toEqual(['100', '']);
    expect(capasDe('')).toEqual(['']);
    expect(capasDe(undefined)).toEqual(['']);
    expect(unirCapas(['64', '', '32'])).toBe('64, , 32');
    // Un separador dentro de una capa no la parte en dos.
    expect(unirCapas(['6 4', '1,2', 'x;'])).toBe('64, 12, x');
    for (const texto of ['100, 100', '64', '100, , 3']) {
      expect(unirCapas(capasDe(texto))).toBe(texto);
    }
    expect(leerCampo(LISTA, unirCapas(['64', 'x']))).toHaveProperty('error');
  });
});
