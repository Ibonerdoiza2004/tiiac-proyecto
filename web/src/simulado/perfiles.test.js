import { readFileSync } from 'node:fs';
import { dirname, join } from 'node:path';
import { fileURLToPath } from 'node:url';

import { describe, expect, it } from 'vitest';

import { OPCIONES, generarDemostraciones, generarEvaluacion, generarLaboratorio, generarPerfiles,
  textoPerfiles } from '../../scripts/perfiles.mjs';
import { VELOCIDAD_INICIAL, VELOCIDADES } from '../api/comparar.js';
import { ENTORNOS } from '../entornos.js';
import DEMOSTRACIONES from './demostraciones.json';
import EVALUACION from './evaluacion.json';
import LABORATORIO from './laboratorio.json';
import PERFILES from './perfiles.json';

const RAIZ = join(dirname(fileURLToPath(import.meta.url)), '..', '..', '..');
const leer = (ruta) => readFileSync(join(RAIZ, ruta), 'utf-8');
const campo = (entorno, metodo, seccion, clave) => PERFILES[entorno][metodo].secciones
  .find((s) => s.clave === seccion).campos.find((c) => c.clave === clave);

describe('perfiles.json', () => {
  it('está al día con configs/ (si falla: npm run perfiles)', () => {
    expect(JSON.stringify(PERFILES, null, 2) + '\n').toBe(textoPerfiles(generarPerfiles()));
  });

  it('tiene los tres métodos de cada entorno', () => {
    expect(Object.keys(PERFILES).sort()).toEqual(ENTORNOS.map((e) => e.id).sort());
    for (const entorno of Object.values(PERFILES)) {
      expect(Object.keys(entorno).sort()).toEqual(['bc', 'experto', 'gail']);
    }
  });

  // Valores leídos con src/utils/configuracion.py el 2026-11-23 (resolver_configuracion).
  it.each([
    ['cartpole', 'gail', 'gail', 'iteraciones', 20, 'entero'],
    ['halfcheetah', 'gail', 'gail', 'iteraciones', 500, 'entero'],
    ['cartpole', 'gail', 'trpo', 'pasos_por_iteracion', 5000, 'entero'],
    ['halfcheetah', 'gail', 'trpo', 'pasos_por_iteracion', 50000, 'entero'],
    ['halfcheetah', 'experto', 'experto.trpo', 'capas_ocultas', [64, 64], 'lista_enteros'],
    ['halfcheetah', 'experto', 'experto.trpo', 'pasos_por_iteracion', 2048, 'entero'],
    ['cartpole', 'experto', 'experto.trpo', 'pasos_por_iteracion', 5000, 'entero'],
    ['reacher', 'experto', 'experto', 'retorno_objetivo', -3.5, 'real'],
    ['cartpole', 'experto', 'experto', 'retorno_objetivo', 500, 'real'],
    ['halfcheetah', 'experto', 'experto', 'pasos_totales', 25000000, 'entero'],
    ['cartpole', 'bc', 'demostraciones', 'frecuencia_pares', 10, 'entero'],
    ['halfcheetah', 'bc', 'demostraciones', 'frecuencia_pares', 20, 'entero'],
    ['cartpole', 'bc', 'bc', 'log_std_inicial', 0, 'real'],
    ['cartpole', 'gail', 'trpo', 'limite_normalizacion', 10, 'real'],
    ['cartpole', 'gail', 'gail', 'recompensa', 'menos_log_uno_menos_d', 'opcion'],
    ['cartpole', 'gail', 'gail.discriminador', 'learning_rate', 0.01, 'real'],
  ])('%s %s: %s.%s vale %j (%s)', (entorno, metodo, seccion, clave, valor, tipo) => {
    expect(campo(entorno, metodo, seccion, clave)).toMatchObject({ valor, tipo });
  });

  it('no ofrece semillas ni secciones anidadas como campos', () => {
    for (const metodos of Object.values(PERFILES)) {
      for (const { secciones } of Object.values(metodos)) {
        for (const s of secciones) {
          expect(s.campos.map((c) => c.clave)).not.toContain('semilla');
          expect(s.campos.every((c) => c.valor !== null && typeof c.valor !== 'object'
            || Array.isArray(c.valor))).toBe(true);
        }
      }
    }
  });

  it('la duración es la del perfil', () => {
    expect(PERFILES.cartpole.experto.duracion).toEqual({ unidad: 'pasos', total: 100000,
      campo: 'experto.pasos_totales', bloque: 'experto.trpo.pasos_por_iteracion' });
    expect(PERFILES.cartpole.bc.duracion).toEqual({ unidad: 'epocas', total: 500, campo: 'bc.epocas_maximas' });
    expect(PERFILES.cartpole.gail.duracion).toEqual({ unidad: 'iteraciones', total: 20, campo: 'gail.iteraciones' });
  });

  it('la duración del experto son bloques completos, como pasos_reales_experto', () => {
    // Reacher y HalfCheetah: 25 000 000 de presupuesto con bloques de 2048.
    for (const entorno of ['reacher', 'halfcheetah']) {
      expect(PERFILES[entorno].experto.duracion.total).toBe(25_001_984);
    }
  });

  it('lleva los textos, el nivel y los rangos de configs/dashboard.yaml, como la API', () => {
    // tests/test_ajustes.py comprueba además que todo perfiles.json es igual al esquema real.
    expect(campo('cartpole', 'gail', 'trpo', 'gamma')).toEqual({ clave: 'gamma', tipo: 'real', valor: 0.995,
      etiqueta: 'Descuento', ayuda: 'Cuánto pesan las recompensas futuras (cerca de 1, mucho).',
      nivel: 'basico', min: 0, max: 1, paso: 0.001 });
    // experto.trpo usa las descripciones de trpo; sin límites no se mandan.
    expect(campo('cartpole', 'experto', 'experto.trpo', 'activacion')).toEqual({ clave: 'activacion',
      tipo: 'opcion', valor: 'tanh', etiqueta: 'Activación', ayuda: 'Función entre las capas de la red.',
      nivel: 'avanzado', opciones: ['relu', 'tanh'] });
    expect(PERFILES.cartpole.gail.secciones.map((s) => s.titulo)).toEqual(['GAIL', 'Discriminador',
      'Algoritmo del agente (TRPO)', 'Demostraciones']);
  });

  it('da la semilla por defecto de cada método, como semilla_por_defecto', () => {
    // configs/default.yaml: experto.semilla y experimento.semilla_repeticiones.
    expect(PERFILES.cartpole.experto.semilla).toBe(1000);
    expect(PERFILES.cartpole.bc.semilla).toBe(3000);
    expect(PERFILES.cartpole.gail.semilla).toBe(3000);
  });

  it('las opciones coinciden con las del código de Python', () => {
    const claves = (texto, nombre) => [...texto.slice(texto.indexOf(`${nombre} = `)).split('\n\n')[0]
      .matchAll(/"([a-z_]+)"/g)].map((m) => m[1]).sort();
    expect(OPCIONES.activacion).toEqual(claves(leer('src/models/factory.py'), 'ACTIVACIONES'));
    expect(OPCIONES['bc.optimizador']).toEqual(claves(leer('src/training/bc.py'), 'OPTIMIZADORES'));
    expect(OPCIONES.recompensa).toEqual(claves(leer('src/utils/reglas_config.py'), 'MODOS_RECOMPENSA'));
    expect(leer('src/utils/reglas_config.py')).toContain('OPTIMIZADORES_DISCRIMINADOR = ("adam",)');
    expect(OPCIONES['gail.discriminador.optimizador']).toEqual(['adam']);
    expect(campo('cartpole', 'bc', 'bc', 'optimizador').opciones).toEqual(['adam', 'rmsprop', 'sgd']);
    expect(campo('cartpole', 'gail', 'gail.discriminador', 'optimizador').opciones).toEqual(['adam']);
  });
});

describe('velocidades de Comparar', () => {
  it('son las de src/utils/reglas_config.py', () => {
    const python = leer('src/utils/reglas_config.py');
    expect(python).toContain(`VELOCIDADES = (${VELOCIDADES.map((v) => v.toFixed(1)).join(', ')})`);
    expect(python).toContain(`VELOCIDAD_INICIAL = ${VELOCIDAD_INICIAL.toFixed(1)}`);
  });
});

describe('evaluacion.json', () => {
  it('está al día con configs/ (si falla: npm run perfiles)', () => {
    expect(JSON.stringify(EVALUACION, null, 2) + '\n').toBe(textoPerfiles(generarEvaluacion()));
  });

  it('es la evaluación de la E1 en todos los entornos', () => {
    // configs/default.yaml, sección evaluacion (ningún perfil la cambia).
    expect(Object.keys(EVALUACION).sort()).toEqual(ENTORNOS.map((e) => e.id).sort());
    for (const evaluacion of Object.values(EVALUACION)) {
      expect(evaluacion).toEqual({ episodios: 50, semilla: 9000, determinista: true });
    }
  });
});

describe('demostraciones.json', () => {
  it('está al día con configs/ (si falla: npm run perfiles)', () => {
    expect(JSON.stringify(DEMOSTRACIONES, null, 2) + '\n').toBe(textoPerfiles(generarDemostraciones()));
  });

  it('da el reparto de las demostraciones congeladas de cada entorno', () => {
    // configs/entornos/*.yaml, sección demostraciones.
    expect(Object.fromEntries(Object.entries(DEMOSTRACIONES).map(([e, d]) => [e, [d.partidas_train,
      d.partidas_validacion]]))).toEqual({ acrobot: [10, 5], cartpole: [10, 5], halfcheetah: [25, 5],
      mountaincar: [10, 5], reacher: [25, 5] });
    for (const { semilla } of Object.values(DEMOSTRACIONES)) {
      expect(Number.isInteger(semilla) && semilla >= 0).toBe(true);
    }
  });
});

describe('laboratorio.json', () => {
  it('está al día con configs/dashboard.yaml (si falla: npm run perfiles)', () => {
    expect(JSON.stringify(LABORATORIO, null, 2) + '\n').toBe(textoPerfiles(generarLaboratorio()));
  });

  it('juega a mano los mismos entornos que el selector y MountainCar no acelera sin tecla', () => {
    expect([...LABORATORIO.jugar_a_mano].sort()).toEqual(ENTORNOS.filter((e) => e.jugarAMano).map((e) => e.id).sort());
    expect(LABORATORIO.partidas_maximas).toBe(1000);
    expect(LABORATORIO.accion_sin_tecla).toEqual({ mountaincar: 1 });
  });
});
