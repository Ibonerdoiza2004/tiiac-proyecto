import { useEffect, useId, useState } from 'react';

import { contar } from '../laboratorio/revision.js';
import { aFormulario, idCampo, leerCampo } from './ajustes.js';

const cambiado = (campo, entrada) => {
  const leido = leerCampo(campo, entrada);
  return 'error' in leido || JSON.stringify(leido.valor) !== JSON.stringify(campo.valor);
};

const AVANZADO = 'avanzado';

/**
 * Hiperparámetros generados a partir del esquema que manda el backend: una sección
 * plegable por sección de configs/, con su título, y cada campo con su nombre corto, su
 * ayuda y el valor del perfil (textos de configs/dashboard.yaml); la clave de configs/ de
 * cada sección y campo sale solo al pasar el ratón por su nombre (title). La
 * primera sección empieza abierta, las demás se abren a mano y una con errores se abre
 * sola. Los campos avanzados se ocultan hasta pedirlos, salvo los cambiados o con error;
 * una sección sin ningún campo a la vista no se muestra.
 *
 * @param {object} props
 * @param {import('../api/entrenamiento.js').EsquemaAjustes} props.esquema
 * @param {Record<string, string | boolean>} props.valores Valores por idCampo.
 * @param {Record<string, string>} props.errores Errores por idCampo (solo se muestran).
 * @param {(id: string, valor: string | boolean) => void} props.alCambiar
 * @returns {JSX.Element}
 */
export default function FormularioAjustes({ esquema, valores, errores, alCambiar }) {
  const prefijo = useId();
  const [abiertas, setAbiertas] = useState(() => new Set(esquema.secciones.slice(0, 1).map((s) => s.clave)));
  const [avanzados, setAvanzados] = useState(false);
  const totalAvanzados = esquema.secciones.reduce(
    (total, s) => total + s.campos.filter((campo) => campo.nivel === AVANZADO).length, 0);
  const visible = (seccion, campo) => avanzados || campo.nivel !== AVANZADO
    || Boolean(errores[idCampo(seccion, campo)]) || cambiado(campo, valores[idCampo(seccion, campo)]);
  const conErrores = esquema.secciones
    .filter((s) => s.campos.some((campo) => errores[idCampo(s, campo)]))
    .map((s) => s.clave).join('|');
  useEffect(() => {
    if (conErrores) {
      setAbiertas((anteriores) => new Set([...anteriores, ...conErrores.split('|')]));
    }
  }, [conErrores]);
  const alternar = (clave, abierta) => setAbiertas((anteriores) => {
    if (anteriores.has(clave) === abierta) {
      return anteriores;
    }
    const nuevas = new Set(anteriores);
    if (abierta) {
      nuevas.add(clave);
    } else {
      nuevas.delete(clave);
    }
    return nuevas;
  });
  return (
    <div className="ajustes">
      {totalAvanzados ? (
        <label className="casilla" htmlFor={`${prefijo}-avanzados`}>
          <input id={`${prefijo}-avanzados`} type="checkbox" checked={avanzados}
            onChange={(e) => setAvanzados(e.target.checked)} />
          Mostrar los avanzados ({totalAvanzados})
        </label>
      ) : null}
      {esquema.secciones.map((seccion) => {
        const campos = seccion.campos.filter((campo) => visible(seccion, campo));
        if (!campos.length) {
          return null;
        }
        const cambios = seccion.campos.filter((campo) => cambiado(campo, valores[idCampo(seccion, campo)])).length;
        const ocultos = seccion.campos.length - campos.length;
        return (
          <details key={seccion.clave} className="ajustes-seccion" open={abiertas.has(seccion.clave)}
            onToggle={(e) => alternar(seccion.clave, e.currentTarget.open)}>
            <summary>
              <span title={seccion.clave}>{seccion.titulo ?? seccion.clave}</span>
              <span className="apagado">
                {[ocultos ? `${contar(ocultos, 'avanzado oculto', 'avanzados ocultos')}` : '', cambios ? contar(cambios, 'cambiado', 'cambiados') : ''].filter(Boolean).join(' · ')}
              </span>
            </summary>
            {campos.map((campo) => {
              const id = idCampo(seccion, campo);
              const dom = `${prefijo}-${id}`;
              // Hasta que el panel copia los valores del perfil, se muestra el del perfil.
              const valor = valores[id] ?? aFormulario(campo, campo.valor);
              const error = errores[id];
              const distinto = cambiado(campo, valor);
              const describe = [campo.ayuda ? `${dom}-ayuda` : null, error ? `${dom}-error` : null]
                .filter(Boolean).join(' ');
              const comun = { id: dom, 'aria-invalid': Boolean(error), 'aria-describedby': describe || undefined };
              return (
                <div key={id} className={`ajuste${distinto ? ' ajuste-cambiado' : ''}`}>
                  {campo.tipo === 'booleano' ? (
                    <label className="ajuste-casilla" htmlFor={dom} title={campo.clave}>
                      <input type="checkbox" {...comun} checked={Boolean(valor)}
                        onChange={(e) => alCambiar(id, e.target.checked)} />
                      {campo.etiqueta ?? campo.clave}
                    </label>
                  ) : (
                    <>
                      <label htmlFor={dom} title={campo.clave}>{campo.etiqueta ?? campo.clave}</label>
                      {campo.tipo === 'opcion' ? (
                        <select {...comun} value={valor} onChange={(e) => alCambiar(id, e.target.value)}>
                          {campo.opciones.map((opcion) => <option key={opcion} value={opcion}>{opcion}</option>)}
                        </select>
                      ) : (
                        <input type="text" {...comun} value={valor} spellCheck={false}
                          inputMode={campo.tipo === 'lista_enteros' ? 'text' : 'decimal'}
                          onChange={(e) => alCambiar(id, e.target.value)} />
                      )}
                    </>
                  )}
                  {distinto ? (
                    <span className="ajuste-perfil">Perfil: {String(aFormulario(campo, campo.valor))}</span>
                  ) : null}
                  {campo.ayuda ? <p className="nota" id={`${dom}-ayuda`}>{campo.ayuda}</p> : null}
                  {error ? <p className="error" id={`${dom}-error`}>{error}</p> : null}
                </div>
              );
            })}
          </details>
        );
      })}
    </div>
  );
}
