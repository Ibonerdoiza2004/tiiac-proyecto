/**
 * Series de las curvas de entrenamiento: se acumulan con cada mensaje de progreso y se
 * convierten en trazos SVG.
 */

/** Puntos que se guardan como mucho por serie; al pasar, se queda uno de cada dos. */
export const MAXIMO_PUNTOS = 1000;

const NOMBRES = Object.freeze({
  'trpo/retorno_real_medio': 'Puntuación media al entrenar',
  'trpo/recompensa_gail_media': 'Recompensa de GAIL',
  'trpo/longitud_media': 'Duración media de las partidas',
  'evaluacion/retorno_medio': 'Puntuación de evaluación',
  'validacion/retorno_medio': 'Puntuación de validación',
  'validacion/retorno_desviacion': 'Desviación de la puntuación de validación',
  'discriminador/acierto_experto': 'Aciertos del discriminador con el experto',
  'discriminador/acierto_agente': 'Aciertos del discriminador con el agente',
  'discriminador/perdida': 'Pérdida del discriminador',
  'bc/train/perdida': 'Pérdida en train',
  'bc/val/perdida': 'Pérdida en validación',
  'bc/val/acierto': 'Acierto en validación',
});

/**
 * Medidas que tienen ficha con su último valor encima de la curva: las que mejor resumen
 * cómo va cada método (puntuaciones, recompensa y aciertos del discriminador de GAIL,
 * pérdidas y acierto de BC).
 */
const PRINCIPALES = new Set(['trpo/retorno_real_medio', 'trpo/recompensa_gail_media',
  'evaluacion/retorno_medio', 'validacion/retorno_medio', 'discriminador/acierto_experto',
  'discriminador/acierto_agente', 'bc/train/perdida', 'bc/val/perdida', 'bc/val/acierto']);

/**
 * Las medidas principales que han llegado, en el orden de ordenarMedidas (el mismo que el
 * desplegable, así que la curva que se dibuja al empezar suele ser la de la primera ficha).
 *
 * @param {string[]} medidas
 * @returns {string[]}
 */
export function medidasPrincipales(medidas) {
  return ordenarMedidas(medidas).filter((m) => PRINCIPALES.has(m));
}

/**
 * Medidas en el orden en que se ofrecen: primero las conocidas (en el orden de NOMBRES,
 * que pone delante las que más dicen) y después las demás, como llegaron.
 *
 * @param {string[]} medidas
 * @returns {string[]}
 */
export function ordenarMedidas(medidas) {
  const conocidas = Object.keys(NOMBRES);
  const posicion = (m) => (conocidas.includes(m) ? conocidas.indexOf(m) : conocidas.length);
  return [...medidas].sort((a, b) => posicion(a) - posicion(b));
}

/**
 * Nombre legible de una medida; las desconocidas se muestran con espacios.
 *
 * @param {string} medida Clave que envía el servidor.
 * @returns {string}
 */
export function nombreMedida(medida) {
  if (Object.hasOwn(NOMBRES, medida)) {
    return NOMBRES[medida];
  }
  const texto = String(medida).replaceAll('_', ' ').replaceAll('/', ' · ');
  return texto.charAt(0).toUpperCase() + texto.slice(1);
}

/**
 * Añade un mensaje de progreso a las series, sin modificar las que recibe.
 *
 * Solo se guardan medidas numéricas finitas. Si una serie supera maximo puntos se queda
 * con uno de cada dos, conservando siempre el último.
 *
 * @param {Record<string, [number, number][]>} series Puntos [paso, valor] por medida.
 * @param {{paso: number, medidas: Record<string, unknown>}} progreso
 * @param {number} [maximo]
 * @returns {Record<string, [number, number][]>}
 */
export function agregarProgreso(series, { paso, medidas }, maximo = MAXIMO_PUNTOS) {
  if (!Number.isFinite(paso)) {
    return series;
  }
  const nuevas = { ...series };
  for (const [medida, valor] of Object.entries(medidas ?? {})) {
    if (typeof valor !== 'number' || !Number.isFinite(valor)) {
      continue;
    }
    let puntos = [...(series[medida] ?? []), [paso, valor]];
    if (puntos.length > maximo) {
      puntos = puntos.filter((_, i) => i % 2 === 1 || i === puntos.length - 1);
    }
    nuevas[medida] = puntos;
  }
  return nuevas;
}

/**
 * Trazo SVG de una serie dentro de un rectángulo.
 *
 * @param {[number, number][]} puntos
 * @param {{ancho: number, alto: number}} tamano
 * @returns {{d: string, minimo: number, maximo: number, desde: number, hasta: number} | null}
 *   null si no hay puntos.
 */
export function trazo(puntos, { ancho, alto }) {
  if (!puntos.length) {
    return null;
  }
  const xs = puntos.map(([x]) => x);
  const ys = puntos.map(([, y]) => y);
  const desde = Math.min(...xs);
  const hasta = Math.max(...xs);
  const minimo = Math.min(...ys);
  const maximo = Math.max(...ys);
  // Con un solo paso o un valor constante, la línea queda en el centro.
  const x = (v) => (hasta === desde ? ancho / 2 : ((v - desde) / (hasta - desde)) * ancho);
  const y = (v) => (maximo === minimo ? alto / 2 : alto - ((v - minimo) / (maximo - minimo)) * alto);
  const d = puntos.map(([px, py], i) => `${i ? 'L' : 'M'}${x(px).toFixed(1)} ${y(py).toFixed(1)}`).join(' ');
  return { d, minimo, maximo, desde, hasta };
}

/**
 * Número con como mucho tres cifras significativas, en español.
 *
 * @param {number} valor
 * @returns {string}
 */
export function formatearNumero(valor) {
  if (!Number.isFinite(valor)) {
    return '—';
  }
  return valor.toLocaleString('es-ES', { maximumSignificantDigits: 3 });
}

/**
 * Número en español: los enteros, exactos y con separador de miles (pasos, partidas); los
 * demás, con tres cifras significativas.
 *
 * @param {number} valor
 * @returns {string}
 */
export function formatearCifra(valor) {
  if (typeof valor !== 'number' || !Number.isFinite(valor)) {
    return '—';
  }
  return Number.isInteger(valor) ? valor.toLocaleString('es-ES') : formatearNumero(valor);
}

/**
 * Duración legible en español: «45 s», «1 min 5 s», «2 h 3 min».
 *
 * @param {number} segundos
 * @returns {string} «—» si no es un número finito no negativo.
 */
export function formatearDuracion(segundos) {
  if (typeof segundos !== 'number' || !Number.isFinite(segundos) || segundos < 0) {
    return '—';
  }
  const total = Math.floor(segundos);
  const horas = Math.floor(total / 3600);
  const minutos = Math.floor((total % 3600) / 60);
  const resto = total % 60;
  if (horas) {
    return minutos ? `${horas} h ${minutos} min` : `${horas} h`;
  }
  if (minutos) {
    return resto ? `${minutos} min ${resto} s` : `${minutos} min`;
  }
  return `${resto} s`;
}

/**
 * Segundos que lleva o llevó un trabajo desde que arrancó (incluye el tiempo en pausa).
 *
 * @param {{iniciado?: number | null, terminado?: number | null} | null} trabajo Horas del
 *   servidor, en segundos desde 1970.
 * @param {number} ahora Hora actual, en segundos desde 1970.
 * @returns {number | null} null si todavía no ha arrancado (en cola).
 */
export function segundosTranscurridos(trabajo, ahora) {
  if (typeof trabajo?.iniciado !== 'number') {
    return null;
  }
  const fin = typeof trabajo.terminado === 'number' ? trabajo.terminado : ahora;
  return Math.max(0, fin - trabajo.iniciado);
}
