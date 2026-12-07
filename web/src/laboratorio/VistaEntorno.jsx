import { useEffect, useState } from 'react';

/**
 * Muestra la última imagen del entorno que ha llegado por el WebSocket.
 *
 * @param {object} props
 * @param {Blob | null} props.imagen Última imagen (JPEG), o null si todavía no hay.
 * @param {string} props.nombre Nombre del entorno, para el texto alternativo.
 * @param {string} [props.estado] Etiqueta del estado (por ejemplo «En marcha»). Sin ella no se
 *   muestra: el entrenamiento ya la anuncia en su propia barra de progreso.
 * @param {string} [props.aviso] Texto sobre la imagen, como la ayuda del teclado.
 * @param {string} [props.vacia] Texto mientras no hay imagen.
 * @param {string | null} [props.etiqueta] Rótulo de la esquina; null lo quita (el mosaico de
 *   Comparar ya rotula cada casilla con su modelo, y taparía el de la primera).
 * @returns {JSX.Element}
 */
export default function VistaEntorno({ imagen, nombre, estado, aviso,
  vacia = 'Inicia una sesión para ver el entorno.', etiqueta = 'Vista del entorno' }) {
  const [url, setUrl] = useState(null);

  useEffect(() => {
    if (!imagen) {
      setUrl(null);
      return undefined;
    }
    const nueva = URL.createObjectURL(imagen);
    setUrl(nueva);
    return () => URL.revokeObjectURL(nueva);
  }, [imagen]);

  return (
    <div className="escena">
      {etiqueta ? <span className="escena-etiqueta">{etiqueta}</span> : null}
      {estado ? <span className="escena-estado" role="status">{estado}</span> : null}
      {url ? <img src={url} alt={`${nombre}: última imagen de la partida`} />
        : <p className="escena-vacia">{vacia}</p>}
      {aviso ? <p className="escena-aviso">{aviso}</p> : null}
    </div>
  );
}
