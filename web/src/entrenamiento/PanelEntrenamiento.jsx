import { useEffect, useId, useState } from 'react';

import { METODOS, METODOS_CON_DATOS, METODOS_CON_VISTA } from '../api/entrenamiento.js';
import { ESTADOS_TRABAJO } from '../api/trabajos.js';
import useAlVolver from '../componentes/useAlVolver.js';
import useCarga from '../componentes/useCarga.js';
import useReloj from '../componentes/useReloj.js';
import { LARGO_GRUPO, LARGO_NOMBRE, leerGrupo, leerNombre, leerSemilla } from '../componentes/validar.js';
import { buscarEntorno } from '../entornos.js';
import VistaEntorno from '../laboratorio/VistaEntorno.jsx';
import { contar } from '../laboratorio/revision.js';
import { duracionDeAjustes, duracionEditada, valoresIniciales, validarAjustes } from './ajustes.js';
import Curvas from './Curvas.jsx';
import { formatearCifra, formatearDuracion, segundosTranscurridos } from './curvas.js';
import ElegirCantidad, { leerCantidad } from './ElegirCantidad.jsx';
import EntrenamientosCortados from './EntrenamientosCortados.jsx';
import EntrenamientosEnMarcha from './EntrenamientosEnMarcha.jsx';
import FormularioAjustes from './FormularioAjustes.jsx';
import SelectorDatos from './SelectorDatos.jsx';
import useEntrenamiento, { FASES_ENTRENO, FASES_ENTRENO_OCUPADAS } from './useEntrenamiento.js';

const NOMBRES = { [METODOS.EXPERTO]: 'Experto (TRPO)', [METODOS.GAIL]: 'GAIL', [METODOS.BC]: 'BC' };
// Como nombre_por_defecto de src/data/biblioteca.py: «MÉTODO · Entorno · dd/mm hh:mm».
const NOMBRES_CORTOS = { [METODOS.EXPERTO]: 'Experto', [METODOS.GAIL]: 'GAIL', [METODOS.BC]: 'BC' };
const UNIDADES = { pasos: 'pasos', epocas: 'épocas', iteraciones: 'iteraciones' };

/**
 * Formulario, progreso y controles de un entrenamiento. Se usa con ['experto'] en
 * «Explorar y generar» y con ['gail', 'bc'] en «Entrenar e imitar».
 *
 * @param {object} props
 * @param {string} props.entorno Clave del entorno.
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} props.api
 * @param {string[]} props.metodos Métodos que se pueden elegir (el primero, por defecto).
 * @param {(ocupado: boolean) => void} [props.alCambiarOcupado] Avisa si hay uno en marcha.
 * @param {number} [props.visita] Al cambiar (se vuelve a la pestaña), refresca las listas.
 * @returns {JSX.Element}
 */
export default function PanelEntrenamiento({ entorno, api, metodos, alCambiarOcupado, visita = 0 }) {
  const id = useId();
  const { nombre } = buscarEntorno(entorno);
  const entreno = useEntrenamiento(api);
  const { fase, trabajo } = entreno;
  const ocupado = FASES_ENTRENO_OCUPADAS.has(fase);
  const [metodo, setMetodo] = useState(metodos[0]);
  const conDatos = METODOS_CON_DATOS.has(metodo);

  const esquema = useCarga(() => api.ajustes(entorno, metodo), `${entorno}:${metodo}`);
  const lista = useCarga(conDatos ? () => api.demostraciones(entorno) : null, `${entorno}:${conDatos}`);
  useAlVolver(visita, lista.recargar);
  const [valores, setValores] = useState({});
  const [elegidos, setElegidos] = useState(new Set());
  const [cantidad, setCantidad] = useState('');
  const [maximoCantidad, setMaximoCantidad] = useState(null);
  const [vistaInicial, setVistaInicial] = useState(false);
  const [wandb, setWandb] = useState(false);
  const [nombreModelo, setNombreModelo] = useState('');
  const [semilla, setSemilla] = useState('');
  const [grupo, setGrupo] = useState('');
  const [intentado, setIntentado] = useState(false);
  const [confirmarCancelar, setConfirmarCancelar] = useState(false);

  useEffect(() => {
    setValores(esquema.datos ? valoresIniciales(esquema.datos) : {});
    setIntentado(false);
  }, [esquema.datos]);

  useEffect(() => {
    setElegidos(new Set());
    setCantidad('');
    setMaximoCantidad(null);
  }, [entorno]);

  useEffect(() => {
    alCambiarOcupado?.(ocupado);
  }, [alCambiarOcupado, ocupado]);

  useEffect(() => {
    setConfirmarCancelar(false);
  }, [fase]);

  // El método del que se ve el progreso: el del trabajo (puede ser un cortado de otro).
  const metodoTrabajo = trabajo?.argumentos?.metodo ?? metodo;
  const conVista = METODOS_CON_VISTA.has(metodoTrabajo);
  const revision = esquema.datos ? validarAjustes(esquema.datos, valores) : null;
  const elegidosLista = (lista.datos ?? []).filter((d) => elegidos.has(d.id));
  const avisoDatos = conDatos && elegidos.size === 0 ? 'Elige al menos un conjunto de demostraciones.' : null;
  const errorCantidad = (maximo) => (intentado && conDatos && leerCantidad(cantidad, maximo) === null
    ? `Escribe un número entero de partidas entre 1 y ${maximo ?? 'las de train'}, o déjalo vacío.` : null);
  const totalFormulario = esquema.datos ? duracionEditada(esquema.datos, valores) : null;
  const valorNombre = leerNombre(nombreModelo);
  const valorSemilla = leerSemilla(semilla);
  const valorGrupo = wandb ? leerGrupo(grupo) : undefined;
  const errorNombre = intentado && valorNombre === null ? `Como mucho ${LARGO_NOMBRE} caracteres.` : null;
  const errorSemilla = intentado && valorSemilla === null ? 'Escribe un número entero, 0 o más, o déjalo vacío.' : null;
  const errorGrupo = intentado && valorGrupo === null
    ? `Solo letras, números, «.», «_» y «-», hasta ${LARGO_GRUPO} caracteres.` : null;
  const unidadFormulario = UNIDADES[esquema.datos?.duracion.unidad] ?? '';

  const iniciar = () => {
    setIntentado(true);
    const valorCantidad = leerCantidad(cantidad, maximoCantidad);
    if (!revision?.valido || avisoDatos || (conDatos && valorCantidad === null)
      || valorNombre === null || valorSemilla === null || valorGrupo === null) {
      return;
    }
    entreno.iniciar({
      entorno, metodo, ajustes: revision.ajustes,
      ...(conDatos ? { datos: [...elegidos], ...(valorCantidad ? { cantidad: valorCantidad } : {}) } : {}),
      ...(valorNombre === undefined ? {} : { nombre: valorNombre }),
      ...(valorSemilla === undefined ? {} : { semilla: valorSemilla }),
      vista: METODOS_CON_VISTA.has(metodo) && vistaInicial, wandb,
      ...(valorGrupo === undefined ? {} : { grupo: valorGrupo }),
    }, { duracion: totalFormulario ? { total: totalFormulario, unidad: esquema.datos.duracion.unidad } : null });
  };

  // La duración sale del esquema cargado: solo se sabe si es del método del formulario.
  const duracionDe = (metodoDe, ajustes) => {
    const total = metodoDe === metodo && esquema.datos ? duracionDeAjustes(esquema.datos, ajustes) : null;
    return total ? { total, unidad: esquema.datos.duracion.unidad } : null;
  };

  const reanudar = (cortado) => {
    entreno.reanudarCortado(cortado.id, {}, { duracion: duracionDe(cortado.metodo, cortado.argumentos?.ajustes) });
  };

  const ver = (activo) => {
    entreno.ver(activo, { duracion: duracionDe(activo.argumentos?.metodo, activo.argumentos?.ajustes) });
  };

  const duracion = entreno.duracion;
  const total = duracion?.total ?? null;
  // BC para antes de sus épocas máximas si la validación deja de mejorar (paciencia), sin
  // que se haya finalizado: se dice, porque la barra se queda a medias.
  const resumen = entreno.resultado?.resumen;
  const paroPorPaciencia = metodoTrabajo === METODOS.BC && entreno.resultado
    && !entreno.resultado.modelo.incompleto && Number.isInteger(resumen?.epocas) && total
    && resumen.epocas < total;
  const unidad = UNIDADES[duracion?.unidad ?? (metodoTrabajo === metodo ? esquema.datos?.duracion.unidad : null)] ?? '';
  const porcentaje = total ? Math.min(100, Math.round((entreno.paso / total) * 100)) : 0;
  const etiqueta = { [FASES_ENTRENO.PREPARANDO]: 'Preparando…', [FASES_ENTRENO.TERMINANDO]: 'Terminando…',
    [FASES_ENTRENO.DESCONECTADO]: 'Sin conexión' }[fase]
    ?? (fase === FASES_ENTRENO.TERMINADO
      ? { [ESTADOS_TRABAJO.CANCELADO]: 'Cancelado', [ESTADOS_TRABAJO.FALLIDO]: 'Falló' }[entreno.estado] ?? 'Terminado'
      : null)
    ?? (entreno.pendiente === 'pausar' ? 'Pausando…' : entreno.pendiente === 'reanudar' ? 'Reanudando…'
      : entreno.estado === ESTADOS_TRABAJO.EN_COLA ? 'En cola: esperando un hueco libre'
        : entreno.pausado ? 'Pausado' : 'Entrenando');
  const enMarcha = fase === FASES_ENTRENO.ENTRENANDO && entreno.estado !== ESTADOS_TRABAJO.EN_COLA;
  // Tiempo desde que arrancó en el servidor (con las pausas); se actualiza cada segundo
  // mientras sigue.
  const ahora = useReloj(fase === FASES_ENTRENO.ENTRENANDO && typeof trabajo?.terminado !== 'number');
  const transcurrido = segundosTranscurridos(trabajo, ahora);
  const cerrado = fase === FASES_ENTRENO.TERMINADO || fase === FASES_ENTRENO.DESCONECTADO;

  return (
    <div className="entrenamiento">
      {metodos.length > 1 ? (
        <div className="pestanas" role="group" aria-label="Método de entrenamiento">
          {metodos.map((m) => (
            <button key={m} type="button" aria-pressed={m === metodo}
              disabled={fase !== FASES_ENTRENO.INACTIVO} onClick={() => setMetodo(m)}>{NOMBRES[m]}</button>
          ))}
        </div>
      ) : null}

      {fase === FASES_ENTRENO.INACTIVO ? (
        <>
          <EntrenamientosEnMarcha api={api} entorno={entorno} metodos={metodos} version={`${fase}:${visita}`}
            bloqueado={ocupado} alVer={ver} />
          <EntrenamientosCortados api={api} entorno={entorno} metodos={metodos} version={`${fase}:${visita}`}
            bloqueado={ocupado} alReanudar={reanudar} />
          <form aria-label={`Entrenar ${NOMBRES[metodo]}`} noValidate onSubmit={(e) => {
            e.preventDefault();
            iniciar();
          }}>
            {conDatos ? (
              <>
                <SelectorDatos lista={lista.datos} error={lista.error} elegidos={elegidos}
                  aviso={intentado ? avisoDatos : null} alActualizar={lista.recargar}
                  alCambiar={(clave, elegido) => setElegidos((anteriores) => {
                    const nuevos = new Set(anteriores);
                    if (elegido) {
                      nuevos.add(clave);
                    } else {
                      nuevos.delete(clave);
                    }
                    return nuevos;
                  })} />
                {elegidosLista.length ? (
                  <ElegirCantidad api={api} elegidos={elegidosLista} valor={cantidad} alCambiar={setCantidad}
                    error={errorCantidad} alCambiarMaximo={setMaximoCantidad} />
                ) : null}
              </>
            ) : null}

            <h3 className="ajustes-titulo">Hiperparámetros de {nombre}</h3>
            {esquema.error ? (
              <div className="error" role="alert">
                No se pudieron cargar los valores del perfil ({esquema.error}).{' '}
                <button type="button" onClick={esquema.recargar}>Reintentar</button>
              </div>
            ) : null}
            {!esquema.datos && !esquema.error ? <p className="nota">Cargando los valores del perfil…</p> : null}
            {esquema.datos ? (
              <>
                {totalFormulario ? (
                  <p className="nota">Dura {formatearCifra(totalFormulario)} {unidadFormulario}.</p>
                ) : null}
                <FormularioAjustes key={esquema.datos.metodo} esquema={esquema.datos} valores={valores}
                  errores={intentado ? revision.errores : {}}
                  alCambiar={(clave, valor) => setValores((anteriores) => ({ ...anteriores, [clave]: valor }))} />
                <div className="ajustes-pie">
                  <span className="apagado">
                    {revision.cambiados ? `${contar(revision.cambiados, 'valor cambiado', 'valores cambiados')} respecto al perfil` : 'Sin cambios respecto al perfil'}
                  </span>
                  <button type="button" disabled={!revision.cambiados && revision.valido}
                    onClick={() => setValores(valoresIniciales(esquema.datos))}>Restablecer valores del perfil</button>
                </div>
                {intentado && !revision.valido ? (
                  <p className="error" role="alert">Hay valores que no son válidos: revisa los marcados.</p>
                ) : null}
              </>
            ) : null}

            <div className="campos-fila">
              <label className="campo" htmlFor={`${id}-nombre`}>
                <span>Nombre del modelo</span>
                <input id={`${id}-nombre`} type="text" value={nombreModelo} maxLength={LARGO_NOMBRE + 20}
                  placeholder={`Por defecto: ${NOMBRES_CORTOS[metodo]} · ${nombre} · fecha`}
                  aria-invalid={Boolean(errorNombre)} onChange={(e) => setNombreModelo(e.target.value)} />
                {errorNombre ? <span className="error">{errorNombre}</span> : null}
              </label>
              <label className="campo campo-corto" htmlFor={`${id}-semilla`}>
                <span>Semilla</span>
                <input id={`${id}-semilla`} type="text" inputMode="numeric" value={semilla}
                  placeholder={esquema.datos ? `${esquema.datos.semilla} (del perfil)` : ''}
                  aria-invalid={Boolean(errorSemilla)} onChange={(e) => setSemilla(e.target.value)} />
                {errorSemilla ? <span className="error">{errorSemilla}</span> : null}
              </label>
            </div>
            {METODOS_CON_VISTA.has(metodo) ? (
              <label className="casilla" htmlFor={`${id}-vista`}>
                <input id={`${id}-vista`} type="checkbox" checked={vistaInicial}
                  onChange={(e) => setVistaInicial(e.target.checked)} />
                Ver las partidas mientras entrena (más lento; se puede cambiar en marcha)
              </label>
            ) : null}
            <label className="casilla" htmlFor={`${id}-wandb`}>
              <input id={`${id}-wandb`} type="checkbox" checked={wandb} onChange={(e) => setWandb(e.target.checked)} />
              Registrar en W&amp;B
            </label>
            {wandb ? (
              <label className="campo campo-corto" htmlFor={`${id}-grupo`}>
                <span>Grupo de W&amp;B</span>
                <input id={`${id}-grupo`} type="text" value={grupo} placeholder={`dashboard-${entorno}`}
                  aria-invalid={Boolean(errorGrupo)} onChange={(e) => setGrupo(e.target.value)} />
                {errorGrupo ? <span className="error">{errorGrupo}</span> : null}
              </label>
            ) : null}
            <div className="controles">
              <button type="submit" className="primario" disabled={!esquema.datos}>
                Entrenar {NOMBRES[metodo]}
              </button>
            </div>
          </form>
        </>
      ) : (
        <>
          <div className="progreso-cabecera">
            <span>{trabajo?.argumentos?.nombre ?? NOMBRES[metodoTrabajo]}</span>
            <span role="status">{etiqueta}</span>
          </div>
          <div className="barra" role="progressbar" aria-label="Progreso del entrenamiento"
            aria-valuemin={0} aria-valuemax={100} aria-valuenow={porcentaje}>
            <div style={{ width: `${porcentaje}%` }} />
          </div>
          <p className="nota">
            <span>
              {formatearCifra(entreno.paso)}{total ? ` / ${formatearCifra(total)}` : ''} {unidad}
              {total ? ` · ${porcentaje} %` : ''}
            </span>
            {transcurrido !== null ? (
              <span className="transcurrido" title="Desde que empezó, con las pausas">
                {' · '}{formatearDuracion(transcurrido)}
              </span>
            ) : null}
          </p>

          {conVista && !cerrado && fase !== FASES_ENTRENO.PREPARANDO ? (
            <label className="casilla" htmlFor={`${id}-vista-viva`}>
              <input id={`${id}-vista-viva`} type="checkbox" checked={entreno.vista}
                disabled={!enMarcha} onChange={(e) => entreno.cambiarVista(e.target.checked)} />
              Ver las partidas del entrenamiento
            </label>
          ) : null}
          {entreno.vista && fase === FASES_ENTRENO.ENTRENANDO ? (
            <VistaEntorno imagen={entreno.imagen} nombre={nombre} vacia="Esperando la primera imagen…" />
          ) : null}

          <Curvas series={entreno.series} unidad={unidad} />

          {cerrado ? (
            <>
              {entreno.resultado ? (
                <p className="aviso-exito" role="status">
                  Modelo guardado en la biblioteca: «{entreno.resultado.modelo.nombre}»
                  {entreno.resultado.modelo.incompleto ? ' (incompleto: se finalizó antes de tiempo)' : ''}.
                  {paroPorPaciencia ? ` Paró en la época ${resumen.epocas} de ${total} porque la validación dejó de mejorar`
                    + `${Number.isInteger(resumen.mejor_epoca) ? `; se queda la mejor, la ${resumen.mejor_epoca}` : ''}.` : ''}
                </p>
              ) : null}
              <div className="controles">
                {fase === FASES_ENTRENO.DESCONECTADO ? (
                  <button type="button" onClick={entreno.reconectar}>Reconectar</button>
                ) : null}
                <button type="button" className="primario" onClick={entreno.nuevo}>Nuevo entrenamiento</button>
              </div>
            </>
          ) : (
            <>
              <div className="controles">
                {entreno.pausado ? (
                  <button type="button" onClick={entreno.reanudar}
                    disabled={fase !== FASES_ENTRENO.ENTRENANDO || Boolean(entreno.pendiente)}>Reanudar</button>
                ) : (
                  <button type="button" onClick={entreno.pausar}
                    disabled={!enMarcha || Boolean(entreno.pendiente)}>Pausar</button>
                )}
                {confirmarCancelar ? (
                  <>
                    <button type="button" onClick={entreno.cancelar}>Sí, cancelar</button>
                    <button type="button" onClick={() => setConfirmarCancelar(false)}>No</button>
                  </>
                ) : (
                  <button type="button" disabled={fase !== FASES_ENTRENO.ENTRENANDO}
                    onClick={() => setConfirmarCancelar(true)}>Cancelar</button>
                )}
                <button type="button" className="primario" onClick={entreno.finalizar}
                  disabled={!enMarcha && !entreno.pausado}>Finalizar</button>
              </div>
              <p className="nota">
                {confirmarCancelar
                  ? '¿Seguro? Cancelar descarta lo entrenado y no se puede deshacer.'
                  : 'Finalizar guarda lo entrenado hasta ahora (incompleto); cancelar lo descarta.'}
              </p>
            </>
          )}
        </>
      )}
      {entreno.error ? <p className="error" role="alert">{entreno.error}</p> : null}
      {entreno.aviso ? <p className="nota aviso" aria-live="polite">{entreno.aviso}</p> : null}
    </div>
  );
}
