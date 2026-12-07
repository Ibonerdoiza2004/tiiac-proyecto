import { describe, expect, it } from 'vitest';

import { agregarProgreso, formatearDuracion, formatearNumero, medidasPrincipales, nombreMedida, ordenarMedidas,
  segundosTranscurridos, trazo } from './curvas.js';
import { medidasDe } from './useEntrenamiento.js';

describe('agregarProgreso', () => {
  it('añade un punto por medida sin tocar las series que recibe', () => {
    const antes = { perdida: [[1, 0.5]] };
    const despues = agregarProgreso(antes, { paso: 2, medidas: { perdida: 0.4, otra: 3 } });
    expect(despues).toEqual({ perdida: [[1, 0.5], [2, 0.4]], otra: [[2, 3]] });
    expect(antes).toEqual({ perdida: [[1, 0.5]] });
  });

  it.each([NaN, Infinity, null, '1', undefined, {}])('ignora el valor %j', (valor) => {
    expect(agregarProgreso({}, { paso: 1, medidas: { m: valor } })).toEqual({});
  });

  it.each([NaN, undefined, '3'])('ignora un paso %j', (paso) => {
    const series = { m: [[1, 1]] };
    expect(agregarProgreso(series, { paso, medidas: { m: 2 } })).toBe(series);
  });

  it('sin medidas no cambia nada', () => {
    expect(agregarProgreso({ m: [[1, 1]] }, { paso: 2 })).toEqual({ m: [[1, 1]] });
  });

  it('al pasar del máximo se queda con uno de cada dos y siempre con el último', () => {
    let series = {};
    for (let paso = 1; paso <= 9; paso += 1) {
      series = agregarProgreso(series, { paso, medidas: { m: paso } }, 4);
      expect(series.m.length).toBeLessThanOrEqual(4);
      expect(series.m.at(-1)).toEqual([paso, paso]);
    }
  });
});

describe('trazo', () => {
  const tamano = { ancho: 100, alto: 50 };

  it('escala los puntos al rectángulo, con el máximo arriba', () => {
    expect(trazo([[0, 0], [5, 10], [10, 5]], tamano)).toEqual({
      d: 'M0.0 50.0 L50.0 0.0 L100.0 25.0', minimo: 0, maximo: 10, desde: 0, hasta: 10 });
  });

  it('un punto o un valor constante quedan en el centro', () => {
    expect(trazo([[3, 7]], tamano).d).toBe('M50.0 25.0');
    expect(trazo([[1, 2], [3, 2]], tamano).d).toBe('M0.0 25.0 L100.0 25.0');
  });

  it('sin puntos no hay trazo', () => {
    expect(trazo([], tamano)).toBeNull();
  });
});

describe('textos', () => {
  it.each([
    ['evaluacion/retorno_medio', 'Puntuación de evaluación'], ['bc/val/perdida', 'Pérdida en validación'],
    ['trpo/retorno_real_medio', 'Puntuación media al entrenar'],
    ['discriminador/aciertos', 'Discriminador · aciertos'], ['kl_media', 'Kl media'],
    ['constructor', 'Constructor'],
  ])('%s se llama «%s»', (medida, nombre) => {
    expect(nombreMedida(medida)).toBe(nombre);
  });

  it.each([[0.123456, '0,123'], [12345, '12.300'], [-3.5, '-3,5'], [NaN, '—'], [Infinity, '—']])(
    '%f se escribe %s', (valor, texto) => {
      expect(formatearNumero(valor)).toBe(texto);
    });
});

describe('medidas de un progreso real', () => {
  // Último progreso de un experto de CartPole de la API real (src/training/trabajadores.py).
  const REAL = { paso: 30000, iteracion: 6, 'trpo/pasos': 30000, 'trpo/partidas': 34,
    'trpo/retorno_real_medio': 132.9, 'trpo/longitud_media': 132.9, 'evaluacion/retorno_medio': 229.2,
    'evaluacion/retorno_desviacion': 99.3, 'evaluacion/longitud_media': 229.2, 'evaluacion/iteracion': 6,
    'evaluacion/pasos': 30000 };

  it('medidasDe quita las que solo dicen en qué punto va', () => {
    expect(Object.keys(medidasDe(REAL))).toEqual(['trpo/partidas', 'trpo/retorno_real_medio', 'trpo/longitud_media',
      'evaluacion/retorno_medio', 'evaluacion/retorno_desviacion', 'evaluacion/longitud_media']);
    expect(medidasDe({ paso: 3, epoca: 3, 'bc/train/perdida': 0.5 })).toEqual({ 'bc/train/perdida': 0.5 });
    expect(medidasDe(undefined)).toEqual({});
  });

  it('ordenarMedidas pone primero las conocidas, en su orden, y deja las demás como llegaron', () => {
    expect(ordenarMedidas(Object.keys(medidasDe(REAL)))).toEqual(['trpo/retorno_real_medio', 'trpo/longitud_media',
      'evaluacion/retorno_medio', 'trpo/partidas', 'evaluacion/retorno_desviacion', 'evaluacion/longitud_media']);
    expect(ordenarMedidas(['z', 'bc/val/perdida', 'a', 'bc/train/perdida'])).toEqual(['bc/train/perdida',
      'bc/val/perdida', 'z', 'a']);
  });
});

describe('tiempo transcurrido', () => {
  it.each([
    [0, '0 s'], [0.9, '0 s'], [45, '45 s'], [59.99, '59 s'], [60, '1 min'], [65, '1 min 5 s'],
    [3599, '59 min 59 s'], [3600, '1 h'], [3660, '1 h 1 min'], [3661, '1 h 1 min'], [7325, '2 h 2 min'],
    [90000, '25 h'],
  ])('%s s se escriben «%s»', (segundos, texto) => {
    expect(formatearDuracion(segundos)).toBe(texto);
  });

  it.each([-1, NaN, Infinity, null, undefined, '5'])('%s no es una duración', (valor) => {
    expect(formatearDuracion(valor)).toBe('—');
  });

  it('cuenta desde que arrancó hasta ahora o hasta que terminó', () => {
    expect(segundosTranscurridos({ iniciado: 100, terminado: null }, 165)).toBe(65);
    expect(segundosTranscurridos({ iniciado: 100, terminado: 130 }, 999)).toBe(30);
    // Si el reloj del navegador va por detrás del servidor, no da negativo.
    expect(segundosTranscurridos({ iniciado: 100, terminado: null }, 90)).toBe(0);
  });

  it.each([null, undefined, {}, { iniciado: null }, { iniciado: null, terminado: 5 }])(
    'sin arrancar (%j) no hay tiempo', (trabajo) => {
      expect(segundosTranscurridos(trabajo, 100)).toBeNull();
    });
});

describe('medidas principales', () => {
  it('solo las principales que han llegado, en su orden', () => {
    expect(medidasPrincipales(['discriminador/acierto_agente', 'trpo/longitud_media',
      'validacion/retorno_medio', 'trpo/recompensa_gail_media', 'otra/medida']))
      .toEqual(['trpo/recompensa_gail_media', 'validacion/retorno_medio', 'discriminador/acierto_agente']);
    expect(medidasPrincipales(['bc/val/acierto', 'bc/train/perdida', 'bc/val/perdida']))
      .toEqual(['bc/train/perdida', 'bc/val/perdida', 'bc/val/acierto']);
    expect(medidasPrincipales(['trpo/longitud_media', 'nueva'])).toEqual([]);
    expect(medidasPrincipales([])).toEqual([]);
  });

  it('todas las principales tienen nombre legible', () => {
    const todas = ['trpo/retorno_real_medio', 'trpo/recompensa_gail_media', 'evaluacion/retorno_medio',
      'validacion/retorno_medio', 'discriminador/acierto_experto', 'discriminador/acierto_agente',
      'bc/train/perdida', 'bc/val/perdida', 'bc/val/acierto'];
    expect(medidasPrincipales([...todas].reverse())).toEqual(todas);
    for (const medida of todas) {
      expect(nombreMedida(medida)).not.toContain('/');
    }
  });
});
