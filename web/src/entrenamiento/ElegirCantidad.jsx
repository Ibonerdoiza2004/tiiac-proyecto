import { useEffect, useId } from 'react';

import useCarga from '../componentes/useCarga.js';
import { formatearCifra } from '../biblioteca/textos.js';

/**
 * Partidas de train escritas: undefined si se deja vacío (todas), null si no valen.
 *
 * @param {string} texto
 * @param {number | null} [maximo] Partidas de train que hay, si se saben.
 * @returns {number | null | undefined}
 */
export function leerCantidad(texto, maximo = null) {
  const limpio = String(texto).trim();
  if (!limpio) {
    return undefined;
  }
  const valor = /^\d+$/.test(limpio) ? Number(limpio) : NaN;
  return Number.isInteger(valor) && valor >= 1 && (maximo === null || valor <= maximo) ? valor : null;
}

/**
 * Cuántas partidas de train usa BC o GAIL (cantidad): las N primeras del split de train.
 *
 * Con un solo conjunto con reparto se sabe cuáles son: se piden sus partidas
 * (GET /api/biblioteca/{id}/partidas) y se muestran en el orden de train con su retorno,
 * para ayudar a elegir. Con varios o con un subconjunto, el servidor reparte al entrenar y
 * avisa si se piden más de las que salen.
 *
 * @param {object} props
 * @param {import('../api/entrenamiento.js').ApiEntrenamiento} props.api
 * @param {import('../api/entrenamiento.js').Demostracion[]} props.elegidos Los conjuntos elegidos.
 * @param {string} props.valor Lo escrito.
 * @param {(valor: string) => void} props.alCambiar
 * @param {(maximo: number | null) => string | null} props.error Error de lo escrito con ese máximo.
 * @param {(maximo: number | null) => void} [props.alCambiarMaximo] Avisa de las partidas de train
 *   que hay, si se saben, para no dejar empezar con más.
 * @returns {JSX.Element}
 */
export default function ElegirCantidad({ api, elegidos, valor, alCambiar, error, alCambiarMaximo }) {
  const id = useId();
  const unico = elegidos.length === 1 && elegidos[0].tipo === 'conjunto' ? elegidos[0] : null;
  const partidas = useCarga(unico ? () => api.partidas(unico.id) : null, unico?.id ?? '');
  const datos = unico && Array.isArray(partidas.datos) ? partidas.datos : null;
  const deTrain = (datos ?? []).filter((p) => p.split === 'train')
    .sort((a, b) => a.orden_train - b.orden_train);
  // Sin reparto (unas demostraciones guardadas al jugar) se reparten al entrenar.
  const maximo = deTrain.length ? deTrain.length : null;
  const aviso = error(maximo);
  useEffect(() => {
    alCambiarMaximo?.(maximo);
  }, [alCambiarMaximo, maximo]);
  const usadas = leerCantidad(valor, maximo) ?? deTrain.length;

  return (
    <div className="cantidad">
      <label className="campo campo-corto" htmlFor={`${id}-cantidad`}>
        <span>Partidas de train</span>
        <input id={`${id}-cantidad`} type="number" inputMode="numeric" min="1" max={maximo ?? undefined}
          value={valor} placeholder="Todas" aria-invalid={Boolean(aviso)}
          aria-describedby={`${id}-ayuda`} onChange={(e) => alCambiar(e.target.value)} />
      </label>
      <p className="nota" id={`${id}-ayuda`}>
        Vacío: todas. Con N se entrena con las N primeras partidas de train, como en la E1.
        {unico && maximo ? ` Este conjunto tiene ${maximo} de train.` : ''}
        {elegidos.length > 1 || (elegidos.length === 1 && !unico) || (unico && datos && !maximo)
          ? ' Estas demostraciones se reparten en train y validación al entrenar; si pides más de las que salen, el servidor lo avisa.'
          : ''}
      </p>
      {aviso ? <p className="error" role="alert">{aviso}</p> : null}
      {unico && partidas.error ? (
        <p className="nota">No se pudieron cargar sus partidas ({partidas.error}).</p>
      ) : null}
      {deTrain.length ? (
        <details className="cantidad-partidas">
          <summary>Partidas de train en su orden, con su retorno</summary>
          <ol>
            {deTrain.map((p) => (
              <li key={p.id_episodio} className={p.orden_train < usadas ? 'usada' : undefined}>
                Partida {p.id_episodio}: {formatearCifra(p.retorno)}
                {p.orden_train < usadas ? ' · se usa' : ''}
              </li>
            ))}
          </ol>
        </details>
      ) : null}
    </div>
  );
}
