/**
 * Entrenar simulado: la misma ApiEntrenamiento que src/api/entrenamiento.js, en el
 * navegador (VITE_API=simulado y tests), con el protocolo único de trabajos del servidor
 * simulado (./trabajos.js).
 *
 * No entrena nada: las curvas son inventadas (se acercan al objetivo con ruido, a unas
 * 40 actualizaciones por entrenamiento) con los nombres de las medidas reales (trpo/…,
 * evaluacion/…, discriminador/…, validacion/…, bc/…). Los hiperparámetros sí son los de
 * configs/ (perfiles.json) y se validan como en el backend real. Los modelos se guardan
 * en la biblioteca simulada y las demostraciones salen de ella.
 */

import { ErrorApi } from '../api/http.js';
import { METODOS, METODOS_CON_DATOS, METODOS_CON_VISTA, entrenamientosEnMarcha } from '../api/entrenamiento.js';
import { buscarEntorno, ENTORNOS } from '../entornos.js';
import { camposPorRuta, hojasDeAjustes, leerCampo } from '../entrenamiento/ajustes.js';
import { crearAlmacen } from './almacen.js';
import { crearApiBibliotecaSimulada } from './biblioteca.js';
import DEMOSTRACIONES from './demostraciones.json';
import { crearAleatorio, crearSimulacion } from './entornos.js';
import PERFILES from './perfiles.json';
import { crearServidorTrabajosSimulado } from './trabajos.js';

/** Milisegundos entre dos actualizaciones simuladas. */
export const INTERVALO_SIMULADO_MS = 200;
/** Actualizaciones que dura, más o menos, un entrenamiento simulado completo. */
export const ACTUALIZACIONES = 40;

const NOMBRES_METODO = { [METODOS.EXPERTO]: 'Experto', [METODOS.GAIL]: 'GAIL', [METODOS.BC]: 'BC' };
const LARGO_NOMBRE = 100;
const GRUPO_VALIDO = /^[A-Za-z0-9_.-]{1,128}$/;

function rechazar(estado, mensaje) {
  return Promise.reject(new ErrorApi(mensaje, { estado, detalle: { detail: mensaje } }));
}

const copia = (valor) => JSON.parse(JSON.stringify(valor));
const dosCifras = (n) => String(n).padStart(2, '0');

/** Nombre por defecto, como nombre_por_defecto de src/data/biblioteca.py. */
export function nombrePorDefecto(metodo, entorno, fecha = new Date()) {
  return `${NOMBRES_METODO[metodo]} · ${buscarEntorno(entorno).nombre} · ${dosCifras(fecha.getDate())}/`
    + `${dosCifras(fecha.getMonth() + 1)} ${dosCifras(fecha.getHours())}:${dosCifras(fecha.getMinutes())}`;
}

/** Comprueba los ajustes contra el esquema y devuelve los valores efectivos por ruta. */
function efectivos(esquema, ajustes) {
  const campos = camposPorRuta(esquema);
  const valores = new Map([...campos].map(([ruta, campo]) => [ruta, campo.valor]));
  for (const [ruta, valor] of hojasDeAjustes(ajustes)) {
    const campo = campos.get(ruta);
    if (!campo) {
      throw new Error(`Ajuste desconocido para este método: ${ruta}`);
    }
    // El valor llega ya convertido: se comprueba con el mismo criterio que el formulario.
    const entrada = campo.tipo === 'booleano' ? valor : Array.isArray(valor) ? valor.join(',') : valor;
    const leido = typeof valor === 'string' && campo.tipo !== 'opcion'
      ? { error: 'debe ser un número, no un texto' } : leerCampo(campo, entrada);
    if ('error' in leido) {
      throw new Error(`Ajuste ${ruta} no válido: ${leido.error}`);
    }
    valores.set(ruta, leido.valor);
  }
  return valores;
}

/** Curvas inventadas, con las claves de las medidas reales, según la fracción hecha. */
function medidasSimuladas(metodo, fraccion, valores, aleatorio, evaluar) {
  const ruido = (escala) => (aleatorio() - 0.5) * escala;
  const acercar = (inicio, fin, rapidez) => inicio + (fin - inicio) * (1 - Math.exp(-rapidez * fraccion));
  if (metodo === METODOS.EXPERTO) {
    const objetivo = valores.get('experto.retorno_objetivo');
    const inicio = objetivo > 0 ? objetivo * 0.04 : objetivo * 3;
    // Más allá del objetivo, también si es negativo (MountainCar, Acrobot, Reacher), para que
    // lo alcance hacia el 60 % del presupuesto, como el experto congelado de CartPole.
    const final = objetivo + Math.abs(objetivo) * 0.1;
    const retorno = acercar(inicio, final, 4);
    return { 'trpo/retorno_real_medio': retorno + ruido(Math.abs(objetivo) * 0.08),
      ...(evaluar ? { 'evaluacion/retorno_medio': retorno + ruido(Math.abs(objetivo) * 0.05) } : {}) };
  }
  if (metodo === METODOS.BC) {
    return { 'bc/train/perdida': acercar(0.7, 0.05, 5) + ruido(0.02),
      'bc/val/perdida': acercar(0.75, 0.12, 4) + ruido(0.03) };
  }
  return {
    'trpo/recompensa_gail_media': acercar(0.2, 0.69, 3) + ruido(0.05),
    'discriminador/acierto_experto': acercar(0.95, 0.55, 3) + ruido(0.04),
    'discriminador/acierto_agente': acercar(0.95, 0.55, 3) + ruido(0.04),
    ...(evaluar ? { 'validacion/retorno_medio': acercar(20, 480, 3) + ruido(30) } : {}),
  };
}

/**
 * Crea la API de entrenamiento simulada.
 *
 * @param {object} [opciones]
 * @param {import('./almacen.js').Almacen} [opciones.almacen] Biblioteca simulada, la misma
 *   que la de las demás APIs simuladas.
 * @param {ReturnType<typeof crearServidorTrabajosSimulado>} [opciones.servidor]
 * @param {(entorno: string, foto: object) => Promise<Blob>} [opciones.dibujar] Dibuja la
 *   vista (por defecto, dibujarFotograma de ./dibujo.js, que necesita un navegador).
 * @param {number} [opciones.semilla] Semilla de las curvas inventadas.
 * @returns {import('../api/entrenamiento.js').ApiEntrenamiento}
 */
export function crearApiEntrenamientoSimulada({ almacen = crearAlmacen(), dibujar, semilla = 5000,
  servidor = crearServidorTrabajosSimulado({ intervalo: INTERVALO_SIMULADO_MS }) } = {}) {
  const biblioteca = crearApiBibliotecaSimulada({ almacen });
  const pintar = dibujar
    ?? ((entorno, foto) => import('./dibujo.js').then((m) => m.dibujarFotograma(entorno, foto)));
  const esquema = (entorno, metodo) => PERFILES[entorno]?.[metodo];
  let creados = 0;

  /** Partidas de train que darían estos datos (para comprobar cantidad, como la ruta real). */
  const partidasTrain = (entorno, ids) => {
    const elegidos = ids.map((id) => almacen.demostraciones.find((d) => d.id === id));
    const [unico] = elegidos;
    if (elegidos.length === 1 && unico.tipo === 'conjunto' && unico.detallePartidas?.some((p) => p.split)) {
      return unico.detallePartidas.filter((p) => p.split === 'train').length;
    }
    // Si no, se reparte con la proporción del perfil, como repartir_combinado.
    const partidas = new Set(elegidos.flatMap((d) => (d.tipo === 'subconjunto'
      ? d.ids.map((i) => `${d.conjunto}:${i}`)
      : d.detallePartidas.map((p) => `${d.id}:${p.id_episodio}`))));
    const { partidas_train: train, partidas_validacion: validacion } = DEMOSTRACIONES[entorno];
    return partidas.size - Math.max(1, Math.round(partidas.size * (validacion / (train + validacion))));
  };

  const lanzar = (publicos, valores) => {
    const { entorno, metodo } = publicos;
    creados += 1;
    const aleatorio = crearAleatorio(semilla + creados);
    const simulacion = METODOS_CON_VISTA.has(metodo) ? crearSimulacion(entorno, crearAleatorio(semilla + creados + 1)) : null;
    const { unidad, campo, bloque } = esquema(entorno, metodo).duracion;
    // Como el real: el valor del campo de la duración, redondeado al bloque en el experto.
    const total = bloque ? Math.ceil(valores.get(campo) / valores.get(bloque)) * valores.get(bloque) : valores.get(campo);
    const porIteracion = metodo === METODOS.EXPERTO ? valores.get('experto.trpo.pasos_por_iteracion') : 1;
    const iteraciones = Math.ceil(total / porIteracion);
    const salto = Math.max(1, Math.ceil(iteraciones / ACTUALIZACIONES));
    const evaluarCada = { [METODOS.EXPERTO]: valores.get('experto.evaluar_cada'),
      [METODOS.GAIL]: valores.get('gail.evaluar_cada'), [METODOS.BC]: 1 }[metodo];

    return servidor.crear('entrenamiento', publicos, (canal) => {
      let iteracion = 0;
      let vista = publicos.vista;
      let terminado = false;
      let mejor = { valor: Infinity, iteracion: 0 };
      const terminar = (incompleto) => {
        terminado = true;
        const modelo = { id: almacen.nuevoId('modelo'), nombre: publicos.nombre, incompleto };
        almacen.modelos.push({ ...modelo, entorno, metodo,
          resumen: { unidad, paso: iteracion * porIteracion }, creado: new Date().toISOString() });
        canal.terminar({ modelo, semilla: publicos.semilla,
          resumen: { [metodo === METODOS.BC ? 'epocas' : 'iteraciones']: iteracion, incompleto } });
      };
      return {
        paso() {
          if (terminado) {
            return;
          }
          const anterior = iteracion;
          iteracion = Math.min(iteraciones, iteracion + salto);
          const evaluar = Math.floor(iteracion / evaluarCada) > Math.floor(anterior / evaluarCada)
            || iteracion === iteraciones;
          const medidas = medidasSimuladas(metodo, iteracion / iteraciones, valores, aleatorio, evaluar);
          canal.progreso({ paso: unidad === 'pasos' ? iteracion * porIteracion : iteracion,
            [metodo === METODOS.BC ? 'epoca' : 'iteracion']: iteracion, ...medidas });
          if (vista && simulacion) {
            for (let i = 0; i < 5; i += 1) {
              const fin = simulacion.paso(simulacion.accionExperto(aleatorio));
              if (fin.terminado || fin.truncado) {
                simulacion.reiniciar();
              }
            }
            pintar(entorno, simulacion.foto()).then(canal.imagen).catch(() => {});
          }
          if (metodo === METODOS.EXPERTO && medidas['evaluacion/retorno_medio'] >= valores.get('experto.retorno_objetivo')) {
            terminar(false);
          } else if (metodo === METODOS.BC && medidas['bc/val/perdida'] < mejor.valor) {
            mejor = { valor: medidas['bc/val/perdida'], iteracion };
          } else if (metodo === METODOS.BC && iteracion - mejor.iteracion >= valores.get('bc.paciencia')) {
            terminar(false);
          }
          if (!terminado && iteracion >= iteraciones) {
            terminar(false);
          }
        },
        orden(orden) {
          if (orden.tipo === 'vista') {
            vista = Boolean(orden.activa) && simulacion !== null;
          } else if (orden.tipo === 'finalizar' && !terminado) {
            terminar(iteracion < iteraciones);
          }
        },
      };
    }, { intervalo: INTERVALO_SIMULADO_MS });
  };

  return {
    ajustes(entorno, metodo) {
      if (!PERFILES[entorno]) {
        return rechazar(422, `Entorno desconocido: ${entorno}`);
      }
      return esquema(entorno, metodo) ? Promise.resolve(copia(esquema(entorno, metodo)))
        : rechazar(422, `Método desconocido: ${metodo}`);
    },

    demostraciones: (entorno) => biblioteca.demostraciones(entorno),
    partidas: (id) => biblioteca.partidas(id),

    crear({ entorno, metodo, nombre, ajustes = {}, datos = [], cantidad, semilla: pedida, vista = false,
      wandb = false, grupo } = {}) {
      if (!ENTORNOS.some((e) => e.id === entorno)) {
        return rechazar(422, `Entorno desconocido: ${entorno}`);
      }
      if (!esquema(entorno, metodo)) {
        return rechazar(422, `Método desconocido: ${metodo}`);
      }
      if (typeof vista !== 'boolean' || typeof wandb !== 'boolean') {
        return rechazar(422, 'vista y wandb deben ser booleanos');
      }
      if (nombre !== undefined && (typeof nombre !== 'string' || !/\S/.test(nombre) || nombre.length > LARGO_NOMBRE)) {
        return rechazar(422, `El nombre debe tener entre 1 y ${LARGO_NOMBRE} caracteres y alguno visible`);
      }
      if (grupo !== undefined && (!wandb || !GRUPO_VALIDO.test(grupo))) {
        return rechazar(422, 'El grupo de W&B solo tiene sentido con wandb: true (letras, números, «.», «_» y «-»)');
      }
      if (vista && !METODOS_CON_VISTA.has(metodo)) {
        return rechazar(422, 'BC no juega partidas mientras entrena: no admite vista');
      }
      if (!Array.isArray(datos) || new Set(datos).size !== datos.length) {
        return rechazar(422, 'Hay conjuntos repetidos en datos');
      }
      if (METODOS_CON_DATOS.has(metodo) && datos.length === 0) {
        return rechazar(422, `${metodo.toUpperCase()} necesita al menos un conjunto en datos`);
      }
      if (!METODOS_CON_DATOS.has(metodo) && (datos.length > 0 || cantidad !== undefined)) {
        return rechazar(422, 'El experto no usa demostraciones');
      }
      if (cantidad !== undefined && (!Number.isInteger(cantidad) || cantidad < 1)) {
        return rechazar(422, 'cantidad debe ser un entero positivo');
      }
      if (pedida !== undefined && (!Number.isInteger(pedida) || pedida < 0)) {
        return rechazar(422, 'semilla debe ser un entero no negativo');
      }
      const ajenos = datos.filter((id) => !almacen.demostraciones.some((d) => d.id === id && d.entorno === entorno));
      if (ajenos.length) {
        return rechazar(422, `Demostraciones que no son de ${entorno}: ${ajenos.join(', ')}`);
      }
      let valores;
      try {
        valores = efectivos(esquema(entorno, metodo), ajustes);
      } catch (error) {
        return rechazar(422, error.message);
      }
      let efectiva = null;
      if (METODOS_CON_DATOS.has(metodo)) {
        const train = partidasTrain(entorno, datos);
        if (cantidad !== undefined && cantidad > train) {
          return rechazar(422, `Se piden ${cantidad} partidas de train y estos datos tienen ${train}`);
        }
        efectiva = cantidad ?? train;
      }
      const publicos = { entorno, metodo, nombre: nombre ?? nombrePorDefecto(metodo, entorno), ajustes: copia(ajustes),
        datos: [...datos], cantidad: efectiva, semilla: pedida ?? esquema(entorno, metodo).semilla, vista, wandb,
        grupo: wandb ? grupo ?? `dashboard-${entorno}` : null, en_curso: almacen.nuevoId('en-curso') };
      return Promise.resolve(lanzar(publicos, valores));
    },

    seguir: (id, callbacks) => servidor.seguir(id, callbacks),
    enMarcha: (entorno) => Promise.resolve(copia(entrenamientosEnMarcha(servidor.listar({ tipo: 'entrenamiento' }),
      entorno))),

    cortados(entorno) {
      // Como el real: el último que se actualizó, primero.
      return Promise.resolve(copia((almacen.cortados ?? []).filter((c) => !c.argumentos
        || c.argumentos.entorno === entorno || !entorno).sort((a, b) => b.actualizado - a.actualizado)));
    },

    reanudar(id, { vista, wandb, grupo } = {}) {
      const cortados = almacen.cortados ?? [];
      const cortado = cortados.find((c) => c.id === id);
      if (!cortado) {
        return rechazar(404, `No existe el entrenamiento cortado ${id}`);
      }
      if (!cortado.valido) {
        return rechazar(422, `No se puede reanudar: ${cortado.motivo}`);
      }
      const { entorno, metodo } = cortado.argumentos;
      const publicos = { ...copia(cortado.argumentos), ...(vista === undefined ? {} : { vista }),
        ...(wandb === undefined ? {} : { wandb }) };
      if (publicos.vista && !METODOS_CON_VISTA.has(metodo)) {
        return rechazar(422, 'BC no juega partidas mientras entrena: no admite vista');
      }
      publicos.grupo = publicos.wandb ? grupo ?? publicos.grupo ?? `dashboard-${entorno}` : null;
      almacen.cortados = cortados.filter((c) => c.id !== id);
      return Promise.resolve(lanzar(publicos, efectivos(esquema(entorno, metodo), publicos.ajustes)));
    },

    descartarCortado(id) {
      const cortados = almacen.cortados ?? [];
      if (!cortados.some((c) => c.id === id)) {
        return rechazar(404, `No existe el entrenamiento cortado ${id}`);
      }
      almacen.cortados = cortados.filter((c) => c.id !== id);
      return Promise.resolve();
    },
  };
}
