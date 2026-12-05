/**
 * Cliente de «Entrenar experto» y «Entrenar e imitar» (src/app/rutas_laboratorio.py; los
 * modelos, en src/app/contrato.py y en /docs).
 *
 * - GET  /api/laboratorio/{entorno}/ajustes/{metodo}   esquema del formulario
 *   (EsquemaAjustesApi): valores del perfil, duración y semilla por defecto.
 * - GET  /api/biblioteca/demostraciones?entorno=   conjuntos y subconjuntos para entrenar.
 * - GET  /api/biblioteca/{id}/partidas   retorno y orden de train de cada partida, para
 *   ayudar a elegir cuántas usar (cantidad).
 * - POST /api/entrenamientos {entorno, metodo, nombre?, ajustes, datos, cantidad?, semilla?,
 *   vista, wandb, grupo?} → TrabajoApi (en_cola si no hay hueco). ajustes solo lleva lo
 *   que cambia el usuario, anidado como en configs/.
 * - GET  /api/trabajos?tipo=entrenamiento   los entrenamientos (para volver a seguir los que
 *   siguen en marcha en el servidor, tras perder la conexión o recargar la página).
 * - GET  /api/entrenamientos/cortados?entorno=, POST …/cortados/{id}/reanudar {vista?,
 *   wandb?, grupo?} → TrabajoApi y DELETE …/cortados/{id}: entrenamientos que se cortaron
 *   (servidor apagado o fallo) y se pueden retomar desde su último checkpoint.
 *
 * El entrenamiento se sigue con el protocolo único de trabajos (./trabajos.js): progreso
 * {paso, iteracion o epoca, medidas por sección}, imágenes con la vista, y el último
 * estado con el resultado {modelo: {id, nombre, incompleto}, semilla, resumen}. Órdenes:
 * pausar, reanudar, cancelar (borra el checkpoint), vista y finalizar (guarda lo entrenado).
 */

import { crearClienteHttp } from './http.js';
import { ESTADOS_FINALES, crearApiTrabajos } from './trabajos.js';

/** Métodos que se pueden entrenar. */
export const METODOS = Object.freeze({ EXPERTO: 'experto', BC: 'bc', GAIL: 'gail' });

/** Métodos que juegan partidas mientras entrenan y por eso admiten la vista. */
export const METODOS_CON_VISTA = Object.freeze(new Set([METODOS.EXPERTO, METODOS.GAIL]));

/** Métodos que imitan demostraciones y por eso necesitan datos. */
export const METODOS_CON_DATOS = Object.freeze(new Set([METODOS.BC, METODOS.GAIL]));

/** Claves del progreso que no son medidas: dicen en qué punto va. */
export const CLAVES_POSICION = Object.freeze(new Set(['paso', 'iteracion', 'epoca']));

/**
 * @typedef {object} CampoAjuste CampoAjusteApi de src/app/contrato.py.
 * @property {string} clave Nombre de la clave en configs/, como learning_rate.
 * @property {'entero' | 'real' | 'booleano' | 'opcion' | 'lista_enteros'} tipo
 * @property {number | boolean | string | number[]} valor Valor del perfil.
 * @property {string} [etiqueta] Nombre corto para el usuario.
 * @property {string} [ayuda] Una frase para el usuario.
 * @property {'basico' | 'avanzado'} [nivel]
 * @property {number} [min] Mínimo admitido; falta si no hay.
 * @property {number} [max] Máximo admitido; falta si no hay.
 * @property {string[]} [opciones] Valores admitidos (tipo opcion).
 */

/**
 * @typedef {object} SeccionAjustes
 * @property {string} clave Ruta de la sección en configs/, como gail.discriminador.
 * @property {string} [titulo]
 * @property {CampoAjuste[]} campos
 */

/**
 * @typedef {object} EsquemaAjustes EsquemaAjustesApi de src/app/contrato.py.
 * @property {string} metodo
 * @property {{unidad: string, total: number, campo?: string, bloque?: string}} duracion
 *   Cuánto dura con los valores del perfil y de qué campos sale: el valor de campo o, con
 *   bloque, ese valor redondeado hacia arriba a un múltiplo del de bloque.
 * @property {number} [semilla] Semilla por defecto.
 * @property {SeccionAjustes[]} secciones
 */

/**
 * @typedef {object} Demostracion DemostracionApi de src/app/contrato.py.
 * @property {string} id
 * @property {string} nombre
 * @property {'conjunto' | 'subconjunto'} tipo
 * @property {number | null} partidas
 * @property {number | null} pares
 * @property {string | null} fuente 'experto', 'humano' o 'combinado'.
 * @property {boolean} [valido]
 * @property {string | null} [motivo]
 */

/**
 * @typedef {object} Cortado EntrenamientoCortadoApi de src/app/contrato.py.
 * @property {string} id
 * @property {boolean} valido
 * @property {string | null} motivo
 * @property {string | null} metodo
 * @property {object | null} argumentos Con los que empezó: entorno, metodo, nombre, ajustes,
 *   datos, cantidad, semilla, vista, wandb, grupo, en_curso.
 * @property {boolean} checkpoint False si se cortó antes del primero: empieza de cero.
 * @property {number} actualizado Segundos desde 1970.
 */

/**
 * @typedef {object} ApiEntrenamiento
 * @property {(entorno: string, metodo: string, opciones?: {senal?: AbortSignal})
 *   => Promise<EsquemaAjustes>} ajustes
 * @property {(entorno: string, opciones?: {senal?: AbortSignal}) => Promise<Demostracion[]>}
 *   demostraciones
 * @property {(id: string) => Promise<import('./biblioteca.js').Partida[]>} partidas
 * @property {(datos: object, opciones?: {senal?: AbortSignal})
 *   => Promise<import('./trabajos.js').Trabajo>} crear
 * @property {(id: string, callbacks: import('./trabajos.js').CallbacksTrabajo)
 *   => import('./trabajos.js').ConexionTrabajo} seguir
 * @property {(entorno: string) => Promise<import('./trabajos.js').Trabajo[]>} enMarcha
 *   Entrenamientos de este entorno que no han terminado, del más reciente al más antiguo.
 * @property {(entorno: string) => Promise<Cortado[]>} cortados
 * @property {(id: string, datos?: {vista?: boolean, wandb?: boolean, grupo?: string},
 *   opciones?: {senal?: AbortSignal}) => Promise<import('./trabajos.js').Trabajo>} reanudar
 * @property {(id: string) => Promise<void>} descartarCortado
 */

/**
 * Entrenamientos de un entorno que siguen en el servidor (en cola, en marcha o en pausa),
 * del más reciente al más antiguo.
 *
 * @param {import('./trabajos.js').Trabajo[]} trabajos
 * @param {string} entorno
 * @returns {import('./trabajos.js').Trabajo[]}
 */
export function entrenamientosEnMarcha(trabajos, entorno) {
  return trabajos
    .filter((t) => t.tipo === 'entrenamiento' && t.argumentos?.entorno === entorno && !ESTADOS_FINALES.has(t.estado))
    .sort((a, b) => b.creado - a.creado);
}

/**
 * Crea la API de entrenamiento sobre el backend real.
 *
 * @param {object} [opciones]
 * @param {import('./http.js').ClienteHttp} [opciones.http] Cliente HTTP.
 * @param {import('./trabajos.js').ApiTrabajos} [opciones.trabajos] Cliente de trabajos (los
 *   tests pasan uno con un WebSocket simulado).
 * @returns {ApiEntrenamiento}
 */
export function crearApiEntrenamiento({ http = crearClienteHttp(), trabajos = crearApiTrabajos({ http }) } = {}) {
  const codificar = encodeURIComponent;
  const cortado = (id) => `/entrenamientos/cortados/${codificar(id)}`;
  return {
    ajustes: (entorno, metodo, { senal } = {}) =>
      http.obtener(`/laboratorio/${codificar(entorno)}/ajustes/${codificar(metodo)}`, { senal }),
    demostraciones: (entorno, { senal } = {}) =>
      http.obtener('/biblioteca/demostraciones', { parametros: { entorno }, senal }),
    partidas: (id) => http.obtener(`/biblioteca/${codificar(id)}/partidas`),
    crear: (datos, { senal } = {}) => http.enviar('/entrenamientos', datos, { senal }),
    seguir: (id, callbacks) => trabajos.seguir(id, callbacks),
    enMarcha: async (entorno) => entrenamientosEnMarcha(await trabajos.listar({ tipo: 'entrenamiento' }), entorno),
    cortados: (entorno) => http.obtener('/entrenamientos/cortados', { parametros: { entorno } }),
    reanudar: (id, datos = {}, { senal } = {}) => http.enviar(`${cortado(id)}/reanudar`, datos, { senal }),
    descartarCortado: async (id) => {
      await http.borrar(cortado(id));
    },
  };
}
