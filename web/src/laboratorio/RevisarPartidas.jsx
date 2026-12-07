import { useMemo, useState } from 'react';

import { LARGO_NOMBRE } from '../api/biblioteca.js';
import { contar, eleccionInicial, nombreSesionPorDefecto, validarRevision } from './revision.js';

const decimales = (valor) => valor.toLocaleString('es-ES', { maximumFractionDigits: 1 });

/**
 * Pantalla para revisar las partidas de una sesión y elegir cuáles se guardan en la
 * biblioteca, enteras.
 *
 * @param {object} props
 * @param {import('../api/laboratorio.js').Partida[]} props.partidas Partidas completas.
 * @param {(nombre: string, indices: number[]) => void} props.alGuardar
 * @param {() => void} props.alDescartar
 * @param {string} props.modo 'manual' o 'experto': quién jugó, para el nombre por defecto.
 * @param {string} props.entorno Nombre del entorno para mostrar, para el nombre por defecto.
 * @param {boolean} [props.guardando] Mientras se guarda, los botones no repiten la orden.
 * @returns {JSX.Element}
 */
export default function RevisarPartidas({ partidas, alGuardar, alDescartar, modo, entorno, guardando = false }) {
  // Sin nombre escrito se guarda con este, con la hora en que se abrió la revisión.
  const [nombrePorDefecto] = useState(() => nombreSesionPorDefecto(modo, entorno));
  const [elegidas, setElegidas] = useState(() => eleccionInicial(partidas));
  const [nombre, setNombre] = useState('');
  const [intentado, setIntentado] = useState(false);
  // Vacío (o solo espacios), el de por defecto; si no, el escrito, que se comprueba.
  const efectivo = nombre.trim() ? nombre : nombrePorDefecto;
  const revision = useMemo(() => validarRevision(partidas, elegidas, efectivo), [partidas, elegidas, efectivo]);
  const mostrar = (error) => (intentado ? error : undefined);

  const cambiar = (indice, incluir) => setElegidas((anteriores) => {
    const nuevas = new Set(anteriores);
    if (incluir) {
      nuevas.add(indice);
    } else {
      nuevas.delete(indice);
    }
    return nuevas;
  });

  const enviar = (evento) => {
    evento.preventDefault();
    setIntentado(true);
    if (revision.valida && !guardando) {
      alGuardar(efectivo, revision.seleccion);
    }
  };

  return (
    <form className="revision" onSubmit={enviar} aria-label="Revisar partidas" noValidate>
      <h3>Revisa las partidas</h3>
      <p className="nota">Elige qué partidas guardar; se guardan enteras.</p>
      <ul className="revision-lista">
        {partidas.map((partida) => (
          <li key={partida.indice}>
            <label className="revision-partida">
              <input type="checkbox" checked={elegidas.has(partida.indice)} disabled={guardando}
                onChange={(e) => cambiar(partida.indice, e.target.checked)} />
              <span>Partida {partida.indice + 1}</span>
              <span className="apagado">{contar(partida.pasos, 'par', 'pares')} · puntuación {decimales(partida.retorno)} · semilla {partida.semilla}</span>
            </label>
          </li>
        ))}
      </ul>
      <label className="campo">Nombre del conjunto
        <input type="text" value={nombre} maxLength={LARGO_NOMBRE} placeholder={`Por defecto: ${nombrePorDefecto}`}
          onChange={(e) => setNombre(e.target.value)} aria-invalid={Boolean(mostrar(revision.errores.nombre))} />
      </label>
      {mostrar(revision.errores.nombre) ? <p className="error">{revision.errores.nombre}</p> : null}
      {mostrar(revision.errores.general) ? <p className="error" role="alert">{revision.errores.general}</p> : null}
      <p className="revision-total" aria-live="polite">
        Se guardarán {contar(revision.totales.partidas, 'partida', 'partidas')} y {contar(revision.totales.pares, 'par', 'pares')}.
      </p>
      <div className="controles">
        <button type="submit" className="primario" disabled={guardando}>
          {guardando ? 'Guardando…' : 'Guardar en la biblioteca'}
        </button>
        <button type="button" onClick={alDescartar} disabled={guardando}>Descartar sesión</button>
      </div>
    </form>
  );
}
