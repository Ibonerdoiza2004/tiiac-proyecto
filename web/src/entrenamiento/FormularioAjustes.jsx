import { useEffect, useId, useState } from 'react';

import { contar } from '../laboratorio/revision.js';
import {
  aFormulario, capasDe, controlDe, desdeDeslizador, deslizador, escalar, idCampo, leerCampo, unirCapas,
} from './ajustes.js';

const cambiado = (campo, entrada) => {
  const leido = leerCampo(campo, entrada);
  return 'error' in leido || JSON.stringify(leido.valor) !== JSON.stringify(campo.valor);
};

const AVANZADO = 'avanzado';

// Valor del perfil, como lo enseña su control: Sí o No en los interruptores.
const textoPerfil = (campo) => {
  const valor = aFormulario(campo, campo.valor);
  if (typeof valor === 'boolean') {
    return valor ? 'Sí' : 'No';
  }
  return valor;
};

/**
 * Hiperparámetros generados a partir del esquema que manda el backend: una sección
 * plegable por sección de configs/, con su título, y cada campo con su nombre corto, su
 * ayuda, el valor del perfil (textos de configs/dashboard.yaml) y el control de su tipo
 * (controlDe en ajustes.js: interruptor, botones de opción, fichas de capas, deslizador,
 * ×½ y ×2, o una caja de texto); la clave de configs/ de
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
              const nombre = campo.etiqueta ?? campo.clave;
              // Los grupos (opciones y capas) se nombran con aria-labelledby; los demás, con
              // su label.
              const agrupado = ['opciones', 'capas'].includes(controlDe(campo));
              return (
                <div key={id} className={`ajuste${distinto ? ' ajuste-cambiado' : ''}`}>
                  {agrupado ? (
                    <span id={`${dom}-nombre`} className="ajuste-nombre" title={campo.clave}>{nombre}</span>
                  ) : (
                    <label htmlFor={dom} title={campo.clave}>{nombre}</label>
                  )}
                  <Control campo={campo} nombre={nombre} dom={dom} valor={valor} comun={comun}
                    alCambiar={(nuevo) => alCambiar(id, nuevo)} />
                  {distinto ? (
                    <span className="ajuste-perfil">Perfil: {textoPerfil(campo)}</span>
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

/**
 * El control de un campo según controlDe; todos guardan en el formulario lo mismo que la
 * caja de texto de antes (texto, o booleano en el interruptor).
 *
 * @param {object} props
 * @param {import('../api/entrenamiento.js').CampoAjuste} props.campo
 * @param {string} props.nombre Nombre visible del campo.
 * @param {string} props.dom Id del elemento principal.
 * @param {string | boolean} props.valor Valor del formulario.
 * @param {object} props.comun id, aria-invalid y aria-describedby.
 * @param {(valor: string | boolean) => void} props.alCambiar
 * @returns {JSX.Element}
 */
function Control({ campo, nombre, dom, valor, comun, alCambiar }) {
  const control = controlDe(campo);
  const texto = (
    <input type="text" {...comun} value={valor} spellCheck={false} inputMode="decimal"
      onChange={(e) => alCambiar(e.target.value)} />
  );
  if (control === 'interruptor') {
    return (
      <span className="interruptor">
        <input type="checkbox" role="switch" {...comun} checked={Boolean(valor)}
          onChange={(e) => alCambiar(e.target.checked)} />
        <span aria-hidden="true">{valor ? 'Sí' : 'No'}</span>
      </span>
    );
  }
  if (control === 'opciones') {
    const { id, ...resto } = comun;
    return (
      <div role="radiogroup" id={id} aria-labelledby={`${dom}-nombre`} className="opciones" {...resto}>
        {(campo.opciones ?? []).map((opcion) => (
          <label key={opcion} className="opcion">
            <input type="radio" name={dom} value={opcion} checked={valor === opcion}
              onChange={() => alCambiar(opcion)} />
            <span>{opcion}</span>
          </label>
        ))}
      </div>
    );
  }
  if (control === 'capas') {
    const capas = capasDe(valor);
    const cambiar = (nuevas) => alCambiar(unirCapas(nuevas));
    const { id, 'aria-invalid': invalido, ...resto } = comun;
    return (
      <div role="group" id={id} aria-labelledby={`${dom}-nombre`} className="capas" {...resto}>
        {capas.map((capa, i) => (
          // Las capas no tienen identidad propia: se distinguen por su posición.
          <span key={i} className="capa">
            <input type="text" inputMode="numeric" spellCheck={false} value={capa}
              aria-label={`${nombre}, capa ${i + 1}`} aria-invalid={invalido}
              onChange={(e) => cambiar(capas.map((c, j) => (j === i ? e.target.value : c)))} />
            <button type="button" aria-label={`Quitar la capa ${i + 1} de ${nombre}`}
              disabled={capas.length === 1} onClick={() => cambiar(capas.filter((_, j) => j !== i))}>
              ×
            </button>
          </span>
        ))}
        <button type="button" className="capa-nueva" aria-label={`Añadir una capa a ${nombre}`}
          onClick={() => cambiar([...capas, capas.at(-1)])}>
          + capa
        </button>
      </div>
    );
  }
  if (control === 'deslizador') {
    const { paso, valor: posicion } = deslizador(campo, valor);
    return (
      <span className="ajuste-control">
        <input type="range" min={campo.min} max={campo.max} step={paso} value={posicion}
          aria-label={`${nombre}, deslizador`} aria-describedby={comun['aria-describedby']}
          onChange={(e) => alCambiar(desdeDeslizador(campo, Number(e.target.value)))} />
        {texto}
      </span>
    );
  }
  if (control === 'escala') {
    const mitad = escalar(campo, valor, 0.5);
    const doble = escalar(campo, valor, 2);
    return (
      <span className="ajuste-control">
        <button type="button" aria-label={`Mitad de ${nombre}`} disabled={mitad === null}
          onClick={() => alCambiar(mitad)}>
          ×½
        </button>
        {texto}
        <button type="button" aria-label={`Doble de ${nombre}`} disabled={doble === null}
          onClick={() => alCambiar(doble)}>
          ×2
        </button>
      </span>
    );
  }
  return texto;
}
