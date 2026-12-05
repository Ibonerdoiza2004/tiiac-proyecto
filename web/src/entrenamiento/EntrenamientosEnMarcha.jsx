import useCarga from '../componentes/useCarga.js';
import { ESTADOS_TRABAJO } from '../api/trabajos.js';

const NOMBRES = { experto: 'Experto (TRPO)', gail: 'GAIL', bc: 'BC' };
const ESTADOS = { [ESTADOS_TRABAJO.EN_COLA]: 'en cola', [ESTADOS_TRABAJO.EN_MARCHA]: 'en marcha',
  [ESTADOS_TRABAJO.PAUSADO]: 'en pausa' };

/**
 * Entrenamientos de estos métodos y entorno que siguen en el servidor (en cola, en marcha o
 * en pausa): tras perder la conexión, cambiar de entorno o recargar la página, «Ver» vuelve
 * a seguirlos con todo su historial.
 *
 * @param {object} props
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} props.api
 * @param {string} props.entorno
 * @param {string[]} props.metodos Solo los de estos métodos.
 * @param {string | number} props.version Al cambiar, se vuelve a pedir la lista.
 * @param {boolean} props.bloqueado Con un entrenamiento abierto no se sigue otro.
 * @param {(trabajo: import('../api/trabajos.js').Trabajo) => void} props.alVer
 * @returns {JSX.Element | null} Nada si no hay ninguno.
 */
export default function EntrenamientosEnMarcha({ api, entorno, metodos, version, bloqueado, alVer }) {
  const lista = useCarga(() => api.enMarcha(entorno), `${entorno}:${version}`);
  const activos = (lista.datos ?? []).filter((t) => metodos.includes(t.argumentos?.metodo));

  if (lista.error) {
    return <p className="nota">No se pudo consultar si hay entrenamientos en marcha ({lista.error}).</p>;
  }
  if (!activos.length) {
    return null;
  }
  return (
    <div className="cortados">
      <h3>Entrenamientos en marcha</h3>
      <p className="nota">Siguen en el servidor aunque se perdiera la conexión o se cerrara la página.</p>
      <ul className="cortados-lista">
        {activos.map((t) => (
          <li key={t.id}>
            <span>
              <strong>{t.argumentos?.nombre ?? t.id}</strong>
              <span className="apagado"> {NOMBRES[t.argumentos?.metodo] ?? t.argumentos?.metodo} · {ESTADOS[t.estado] ?? t.estado}</span>
            </span>
            <span className="controles controles-compactos">
              <button type="button" disabled={bloqueado} onClick={() => alVer(t)}>Ver</button>
            </span>
          </li>
        ))}
      </ul>
      <button type="button" onClick={lista.recargar}>Actualizar la lista</button>
    </div>
  );
}
