import { useEffect, useRef } from 'react';

/**
 * Llama a alVolver cada vez que cambia visita, salvo la primera (al montar, las listas ya
 * se piden). Con él, una pestaña refresca sus listas al volver a ella.
 *
 * @param {number} visita Contador de visitas de la pestaña (App).
 * @param {() => void} alVolver
 */
export default function useAlVolver(visita, alVolver) {
  const ultima = useRef(visita);
  const llamar = useRef(alVolver);
  llamar.current = alVolver;
  useEffect(() => {
    if (visita !== ultima.current) {
      ultima.current = visita;
      llamar.current();
    }
  }, [visita]);
}
