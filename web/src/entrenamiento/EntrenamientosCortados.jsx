import { useState } from 'react';

import useCarga from '../componentes/useCarga.js';
import { formatearFecha } from '../biblioteca/textos.js';

/** Cortados que se ven sin desplegar la lista (el servidor manda primero los últimos). */
export const CORTADOS_VISIBLES = 3;

const NOMBRES = { experto: 'Experto (TRPO)', gail: 'GAIL', bc: 'BC' };
const mensajeDe = (error) => (error instanceof Error ? error.message : String(error));
const fechaDe = (segundos) => (typeof segundos === 'number' ? formatearFecha(new Date(segundos * 1000).toISOString()) : '—');

/**
 * Entrenamientos cortados (servidor apagado, proceso caído o fallo) de estos métodos y
 * entorno, que se pueden retomar desde su último checkpoint o descartar. Se ven los
 * CORTADOS_VISIBLES más recientes y un botón despliega los demás.
 *
 * @param {object} props
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} props.api
 * @param {string} props.entorno
 * @param {string[]} props.metodos Solo los de estos métodos.
 * @param {string | number} props.version Al cambiar, se vuelve a pedir la lista.
 * @param {boolean} props.bloqueado Con un entrenamiento en marcha no se reanuda otro.
 * @param {(cortado: import('../api/entrenamiento.js').Cortado) => void} props.alReanudar
 * @returns {JSX.Element | null} Nada si no hay ninguno.
 */
export default function EntrenamientosCortados({ api, entorno, metodos, version, bloqueado, alReanudar }) {
  const lista = useCarga(() => api.cortados(entorno), `${entorno}:${version}`);
  const [borrando, setBorrando] = useState(null);
  const [confirmar, setConfirmar] = useState(null);
  const [error, setError] = useState(null);
  const [todos, setTodos] = useState(false);
  // Los que no se pueden leer no dicen su método: salen en todos los paneles.
  const cortados = (lista.datos ?? []).filter((c) => !c.metodo || metodos.includes(c.metodo));

  if (lista.error) {
    return <p className="nota">No se pudo consultar si hay entrenamientos cortados ({lista.error}).</p>;
  }
  if (!cortados.length) {
    return null;
  }

  const visibles = todos ? cortados : cortados.slice(0, CORTADOS_VISIBLES);

  const descartar = async (id) => {
    setConfirmar(null);
    setBorrando(id);
    setError(null);
    try {
      await api.descartarCortado(id);
      lista.recargar();
    } catch (e) {
      setError(mensajeDe(e));
    } finally {
      setBorrando(null);
    }
  };

  return (
    <div className="cortados">
      <h3>Entrenamientos cortados</h3>
      <p className="nota">Se cortaron antes de terminar (servidor apagado o fallo).</p>
      <ul className="cortados-lista">
        {visibles.map((c) => (
          <li key={c.id}>
            <span>
              <strong>{c.argumentos?.nombre ?? c.id}</strong>
              <span className="apagado">
                {c.valido
                  ? ` ${NOMBRES[c.metodo] ?? c.metodo} · ${c.checkpoint ? 'desde su último checkpoint' : 'desde el principio (no llegó a guardar ninguno)'} · ${fechaDe(c.actualizado)}`
                  : ` no se puede reanudar: ${c.motivo ?? 'sin motivo'}`}
              </span>
            </span>
            <span className="controles controles-compactos">
              {c.valido ? (
                <button type="button" disabled={bloqueado || borrando !== null} onClick={() => alReanudar(c)}>Reanudar</button>
              ) : null}
              {confirmar === c.id ? (
                <>
                  <button type="button" onClick={() => descartar(c.id)}>Sí, descartar</button>
                  <button type="button" onClick={() => setConfirmar(null)}>No</button>
                </>
              ) : (
                <button type="button" disabled={borrando !== null} onClick={() => setConfirmar(c.id)}>
                  {borrando === c.id ? 'Descartando…' : 'Descartar'}
                </button>
              )}
            </span>
            {confirmar === c.id ? <span className="nota">Se borra lo entrenado y no se puede deshacer.</span> : null}
          </li>
        ))}
      </ul>
      {cortados.length > CORTADOS_VISIBLES ? (
        <button type="button" className="enlace" aria-expanded={todos} onClick={() => setTodos(!todos)}>
          {todos ? 'Ver solo los últimos' : `Ver todos (${cortados.length})`}
        </button>
      ) : null}
      {error ? <p className="error" role="alert">{error}</p> : null}
    </div>
  );
}
