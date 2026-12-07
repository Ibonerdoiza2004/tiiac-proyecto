import { useEffect, useRef, useState } from 'react';

import { MODOS } from '../api/laboratorio.js';
import { METODOS } from '../api/entrenamiento.js';
import useCarga from '../componentes/useCarga.js';
import { leerSemilla } from '../componentes/validar.js';
import { buscarEntorno } from '../entornos.js';
import PanelEntrenamiento from '../entrenamiento/PanelEntrenamiento.jsx';
import { contar } from './revision.js';
import RevisarPartidas from './RevisarPartidas.jsx';
import { accionDeTeclas, accionesBotones, ayudaTeclado, esTeclaDeJuego,
  normalizarTecla } from './teclado.js';
import useSesionJuego, { FASES, FASES_OCUPADAS } from './useSesionJuego.js';
import VistaEntorno from './VistaEntorno.jsx';

// Tercera pestaña del panel, junto a los modos de una sesión de juego.
const ENTRENAR = 'entrenar';
const ETIQUETAS = {
  [FASES.INACTIVA]: 'Preparado', [FASES.PREPARANDO]: 'Preparando…', [FASES.TERMINANDO]: 'Terminando…',
  [FASES.REVISION]: 'Terminada', [FASES.GUARDANDO]: 'Guardando…', [FASES.GUARDADA]: 'Guardada',
};
const EDITABLES = new Set(['INPUT', 'SELECT', 'TEXTAREA']);
const decimales = (valor) => valor.toLocaleString('es-ES', { maximumFractionDigits: 1 });

/** Partidas escritas, o null si no valen (sin máximo conocido, el servidor lo comprueba). */
function partidasValidas(texto, maximo) {
  const valor = /^\d+$/.test(String(texto).trim()) ? Number(texto) : NaN;
  return Number.isInteger(valor) && valor >= 1 && (maximo === null || valor <= maximo) ? valor : null;
}

/**
 * Si la partida está parada esperando a empezar. Con el paso 0 puede ser eso o, en CartPole,
 * que ya se empezó y espera una tecla de control: se distingue por la partida empezada.
 */
const esperaEmpezar = (estado, empezada) => estado.esperando && estado.paso === 0 && empezada !== estado.partida;

/**
 * Panel «Explorar y generar» del Laboratorio: jugar a mano (CartPole y MountainCar), entrenar
 * un experto o verlo jugar, contar partidas y pares, y revisar y guardar las partidas.
 *
 * @param {object} props
 * @param {string} props.entorno Clave del entorno elegido.
 * @param {import('../api/laboratorio.js').ApiLaboratorio} props.api Backend real o simulado.
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} props.apiEntrenamiento Backend
 *   de «Entrenar experto».
 * @param {(ocupado: boolean) => void} [props.alCambiarOcupado] Avisa de si hay una sesión
 *   abierta, para no cambiar de entorno a mitad.
 * @param {() => void} [props.alGuardar] Avisa de que se guardó un conjunto en la biblioteca,
 *   para que las listas de demostraciones lo muestren.
 * @returns {JSX.Element}
 */
export default function ExplorarGenerar({ entorno, api, apiEntrenamiento, alCambiarOcupado, alGuardar }) {
  const { nombre, jugarAMano } = buscarEntorno(entorno);
  const juego = useSesionJuego(api);
  const { fase, estado, sesion } = juego;
  const [modo, setModo] = useState(jugarAMano ? MODOS.MANUAL : MODOS.EXPERTO);
  const [partidas, setPartidas] = useState('');
  const [maximo, setMaximo] = useState(null);
  const [vista, setVista] = useState(true);
  // Experto que se ve ('' es el de por defecto del servidor, el congelado) y semilla escrita.
  const [experto, setExperto] = useState('');
  const [semilla, setSemilla] = useState('');
  const [semillaPerfil, setSemillaPerfil] = useState(null);
  const [errorSemilla, setErrorSemilla] = useState(null);
  // Última partida que el jugador empezó (con cualquier tecla o con el botón).
  const [empezada, setEmpezada] = useState(null);
  const [errorPartidas, setErrorPartidas] = useState(null);
  const [errorConfiguracion, setErrorConfiguracion] = useState(null);
  const [entrenando, setEntrenando] = useState(false);
  const ocupado = FASES_OCUPADAS.has(fase) || entrenando;
  const manual = modo === MODOS.MANUAL;
  const entrenar = modo === ENTRENAR;
  const jugando = fase === FASES.JUGANDO;

  const avisarGuardado = useRef(alGuardar);
  avisarGuardado.current = alGuardar;
  useEffect(() => {
    if (juego.guardado) {
      avisarGuardado.current?.();
    }
  }, [juego.guardado]);

  useEffect(() => {
    setModo(jugarAMano ? MODOS.MANUAL : MODOS.EXPERTO);
    setErrorPartidas(null);
    setErrorConfiguracion(null);
    let vigente = true;
    setMaximo(null);
    setSemillaPerfil(null);
    setExperto('');
    api.configuracion(entorno).then((configuracion) => {
      if (vigente) {
        setPartidas(String(configuracion.partidas_experto));
        setMaximo(configuracion.partidas_maximas ?? null);
        setSemillaPerfil(configuracion.semilla ?? null);
      }
    }).catch((error) => {
      if (vigente) {
        setPartidas('');
        setErrorConfiguracion(error instanceof Error ? error.message : String(error));
      }
    });
    return () => {
      vigente = false;
    };
  }, [api, entorno, jugarAMano]);

  // Después de pedir la configuración, que es lo primero que necesita el panel.
  const expertos = useCarga(modo === MODOS.EXPERTO ? () => api.expertos(entorno) : null, `${entorno}:${modo}`);

  // Fuera solo avisa la sesión: cerrar su conexión la descarta. El experto que entrena sigue
  // en el servidor aunque se cambie de entorno.
  const sesionAbierta = FASES_OCUPADAS.has(fase);
  useEffect(() => {
    alCambiarOcupado?.(sesionAbierta);
  }, [alCambiarOcupado, sesionAbierta]);

  const { enviarAccion, empezar: ordenEmpezar } = juego;
  // El estado cambia en cada paso: los manejadores del teclado lo leen de aquí.
  const ultimoEstado = useRef(estado);
  ultimoEstado.current = estado;
  const ultimaEmpezada = useRef(empezada);
  ultimaEmpezada.current = empezada;
  /** Marca como empezada la partida que espera, si la orden que la empieza salió. */
  const marcarEmpezada = (enviada) => {
    if (enviada && esperaEmpezar(ultimoEstado.current, ultimaEmpezada.current)) {
      setEmpezada(ultimoEstado.current.partida);
    }
  };
  const empezar = () => marcarEmpezada(ordenEmpezar());
  useEffect(() => {
    if (!jugando || sesion?.argumentos?.modo !== MODOS.MANUAL) {
      return undefined;
    }
    const pulsadas = [];
    // Solo una acción de control que sale empieza la partida que espera: la repetición
    // automática de una tecla que sigue pulsada no manda nada, y el servidor sigue esperando.
    const actualizar = () => {
      const accion = accionDeTeclas(entorno, pulsadas);
      const enviada = enviarAccion(accion);
      if (accion !== null) {
        marcarEmpezada(enviada);
      }
    };
    const abajo = (evento) => {
      if (EDITABLES.has(evento.target?.tagName)) {
        return;
      }
      const porEmpezar = esperaEmpezar(ultimoEstado.current, ultimaEmpezada.current);
      if (!esTeclaDeJuego(entorno, evento.key)) {
        // Cualquier otra tecla empieza la partida que espera; una de control ya la empieza.
        if (porEmpezar) {
          evento.preventDefault();
          marcarEmpezada(ordenEmpezar());
        }
        return;
      }
      evento.preventDefault();
      const tecla = normalizarTecla(evento.key);
      if (!pulsadas.includes(tecla)) {
        pulsadas.push(tecla);
        actualizar();
      }
    };
    const arriba = (evento) => {
      const posicion = pulsadas.indexOf(normalizarTecla(evento.key));
      if (posicion >= 0) {
        pulsadas.splice(posicion, 1);
        actualizar();
      }
    };
    const soltarTodo = () => {
      if (pulsadas.length) {
        pulsadas.length = 0;
        actualizar();
      }
    };
    window.addEventListener('keydown', abajo);
    window.addEventListener('keyup', arriba);
    window.addEventListener('blur', soltarTodo);
    return () => {
      window.removeEventListener('keydown', abajo);
      window.removeEventListener('keyup', arriba);
      window.removeEventListener('blur', soltarTodo);
    };
  }, [entorno, enviarAccion, jugando, ordenEmpezar, sesion]);

  const iniciar = () => {
    setEmpezada(null);
    const valorSemilla = leerSemilla(semilla);
    setErrorSemilla(valorSemilla === null ? 'Escribe un número entero, 0 o más, o déjalo vacío.' : null);
    if (manual) {
      if (valorSemilla !== null) {
        juego.iniciar({ entorno, modo, semilla: valorSemilla });
      }
      return;
    }
    const cantidad = partidasValidas(partidas, maximo);
    setErrorPartidas(cantidad !== null ? null : maximo === null ? 'Escribe un número entero de partidas, 1 o más.'
      : `Escribe un número entero de partidas entre 1 y ${maximo}.`);
    if (cantidad === null || valorSemilla === null) {
      return;
    }
    juego.iniciar({ entorno, modo, partidas: cantidad, vista, experto: experto || undefined, semilla: valorSemilla });
  };

  const botones = accionesBotones(entorno);
  const aMano = jugando && sesion?.argumentos?.modo === MODOS.MANUAL;
  const etiqueta = jugando
    ? (esperaEmpezar(estado, empezada) ? 'Esperando para empezar' : estado.esperando ? 'Esperando tecla' : 'En marcha')
    : ETIQUETAS[fase];
  const aviso = aMano
    ? (esperaEmpezar(estado, empezada) ? 'Pulsa cualquier tecla para empezar la partida.' : ayudaTeclado(entorno))
    : undefined;
  const objetivo = sesion?.argumentos?.partidas;
  const sinVista = jugando && sesion?.argumentos?.vista === false;
  // Sin imagen todavía: sin vista, lo dice; con una sesión en marcha (el proceso tarda unos
  // segundos en cargar el entorno), que espera la primera, como al entrenar y al comparar;
  // si no, que hay que iniciar una.
  const textoVacia = sinVista ? 'Sin vista: el experto juega a toda velocidad.'
    : FASES_OCUPADAS.has(fase) ? 'Esperando la primera imagen…' : undefined;
  // Solo las terminadas: la partida en curso no se guarda si no termina.
  const paresRecogidos = juego.terminadas.reduce((total, partida) => total + partida.pasos, 0);

  return (
    <article className="panel" aria-labelledby="panel-explorar">
      <h2 id="panel-explorar">Explorar y generar</h2>
      <div className="pestanas" role="group" aria-label="Modo de interacción">
        <button type="button" aria-pressed={manual} disabled={!jugarAMano || ocupado}
          onClick={() => setModo(MODOS.MANUAL)}>Jugar tú</button>
        <button type="button" aria-pressed={entrenar} disabled={ocupado}
          onClick={() => setModo(ENTRENAR)}>Entrenar experto</button>
        <button type="button" aria-pressed={modo === MODOS.EXPERTO} disabled={ocupado}
          onClick={() => setModo(MODOS.EXPERTO)}>Ver agente</button>
      </div>
      {entrenar ? (
        <PanelEntrenamiento entorno={entorno} api={apiEntrenamiento} metodos={[METODOS.EXPERTO]}
          alCambiarOcupado={setEntrenando} />
      ) : (
      <>
      {jugarAMano ? null : (
        <p className="nota">{nombre} no se puede jugar a mano.</p>
      )}
      {manual ? (
        <p className="nota">Al finalizar, la partida en curso no se guarda.</p>
      ) : (
        <>
          <label className="campo campo-corto">Experto
            <select value={experto} disabled={ocupado} onChange={(e) => setExperto(e.target.value)}>
              <option value="">Por defecto (el congelado)</option>
              {(expertos.datos ?? []).map((m) => (
                <option key={m.id} value={m.id} disabled={!m.valido}>
                  {m.nombre}{m.valido ? '' : ` (no válido: ${m.motivo ?? 'sin motivo'})`}
                </option>
              ))}
            </select>
          </label>
          {expertos.error ? (
            <p className="nota">No se pudo cargar la lista de expertos ({expertos.error}); se usará el de por defecto.</p>
          ) : null}
          <label className="campo campo-corto">Partidas del experto
            <input type="number" inputMode="numeric" min="1" max={maximo ?? undefined} value={partidas}
              disabled={ocupado} aria-invalid={Boolean(errorPartidas)}
              aria-describedby={errorPartidas ? 'error-partidas' : undefined}
              onChange={(e) => {
                setPartidas(e.target.value);
                setErrorPartidas(null);
                setErrorConfiguracion(null);
              }} />
          </label>
          {errorConfiguracion ? (
            <p className="error" role="alert">
              No se pudieron cargar las partidas por defecto ({errorConfiguracion}). Escribe cuántas quieres.
            </p>
          ) : null}
          {errorPartidas ? <p className="error" id="error-partidas">{errorPartidas}</p> : null}
          <label className="casilla">
            <input type="checkbox" checked={vista} disabled={ocupado} onChange={(e) => setVista(e.target.checked)} />
            Ver las partidas (sin vista, juega a toda velocidad y solo se ven los contadores)
          </label>
        </>
      )}
      <label className="campo campo-corto">Semilla
        <input type="text" inputMode="numeric" value={semilla} disabled={ocupado}
          placeholder={semillaPerfil === null ? '' : `${semillaPerfil} (del perfil)`}
          aria-invalid={Boolean(errorSemilla)} aria-describedby={errorSemilla ? 'error-semilla' : undefined}
          onChange={(e) => {
            setSemilla(e.target.value);
            setErrorSemilla(null);
          }} />
      </label>
      {errorSemilla ? <p className="error" id="error-semilla">{errorSemilla}</p> : null}
      <p className="nota">La misma semilla da los mismos estados iniciales; la del perfil, los de las demostraciones del experimento.</p>

      {fase === FASES.REVISION || fase === FASES.GUARDANDO ? (
        <RevisarPartidas partidas={juego.partidas} guardando={fase === FASES.GUARDANDO}
          alGuardar={juego.guardar} alDescartar={juego.descartar}
          modo={sesion?.argumentos?.modo ?? modo} entorno={nombre} />
      ) : (
        <>
          <VistaEntorno imagen={juego.imagen} nombre={nombre} estado={etiqueta} aviso={aviso}
            vacia={textoVacia} />
          <dl className="contadores">
            <div><dt>Partida</dt><dd>{estado.partida}{objetivo ? ` / ${objetivo}` : ''}</dd></div>
            <div><dt>Puntuación</dt><dd>{decimales(estado.retorno)}</dd></div>
            <div><dt>Pares recogidos</dt><dd>{paresRecogidos}</dd></div>
            <div><dt>Partidas terminadas</dt><dd>{juego.terminadas.length}</dd></div>
          </dl>
          <div className="controles">
            {ocupado ? (
              <button type="button" className="primario" onClick={juego.finalizar} disabled={!jugando}>
                Finalizar
              </button>
            ) : (
              <button type="button" className="primario" onClick={iniciar}>
                {manual ? 'Iniciar sesión' : 'Ver al experto'}
              </button>
            )}
            {aMano && esperaEmpezar(estado, empezada) ? (
              <button type="button" onClick={empezar}>Empezar partida</button>
            ) : null}
            {aMano && botones ? (
              <>
                {[['izquierda', '←', 'Izquierda'], ['derecha', '→', 'Derecha']].map(([lado, flecha, texto]) => (
                  <button key={lado} type="button" aria-label={texto}
                    onPointerDown={() => marcarEmpezada(enviarAccion(botones[lado]))}
                    onPointerUp={() => enviarAccion(null)} onPointerLeave={() => enviarAccion(null)}
                    onPointerCancel={() => enviarAccion(null)}>{flecha}</button>
                ))}
              </>
            ) : null}
          </div>
        </>
      )}

      {fase === FASES.GUARDADA && juego.guardado ? (
        <p className="aviso-exito" role="status">
          Guardado «{juego.guardado.nombre}»: {contar(juego.guardado.partidas, 'partida', 'partidas')} y {contar(juego.guardado.pares, 'par', 'pares')}.
        </p>
      ) : null}
      </>
      )}
      {juego.error && !entrenar ? <p className="error" role="alert">{juego.error}</p> : null}
      {juego.aviso && !entrenar ? <p className="nota aviso" aria-live="polite">{juego.aviso}</p> : null}
    </article>
  );
}
