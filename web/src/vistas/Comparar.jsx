import PanelComparar from '../comparar/PanelComparar.jsx';
import { buscarEntorno } from '../entornos.js';

/**
 * Pestaña Comparar: evaluar varios modelos de la biblioteca con las mismas partidas.
 *
 * @param {object} props
 * @param {string} props.entorno Clave del entorno elegido.
 * @param {import('../api/comparar.js').ApiComparar} props.apiComparar
 * @param {number} [props.visita] Cambia al volver a la pestaña: se refrescan las listas.
 * @returns {JSX.Element} Contenido de la pestaña.
 */
export default function Comparar({ entorno, apiComparar, visita = 0 }) {
  const { nombre } = buscarEntorno(entorno);
  return (
    <section aria-label="Comparación de modelos" className="seccion">
      <h2>Una misma prueba. Todos tus modelos.</h2>
      <p className="nota">Mismas partidas y semillas para todos los modelos de {nombre}.</p>
      {/* Con key, cada entorno empieza de cero; una comparación en marcha sigue en el servidor y
          se vuelve a abrir desde la lista de anteriores. */}
      <PanelComparar key={entorno} entorno={entorno} api={apiComparar} visita={visita} />
    </section>
  );
}
