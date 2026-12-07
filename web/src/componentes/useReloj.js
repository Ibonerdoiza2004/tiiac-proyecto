import { useEffect, useState } from 'react';

/**
 * Hora actual en segundos desde 1970, que se actualiza cada segundo mientras está activo
 * (para el tiempo que lleva un trabajo en marcha).
 *
 * @param {boolean} activo Si es false, no se actualiza.
 * @param {number} [intervaloMs] Cada cuánto se actualiza.
 * @returns {number}
 */
export default function useReloj(activo, intervaloMs = 1000) {
  const [ahora, setAhora] = useState(() => Date.now() / 1000);
  useEffect(() => {
    if (!activo) {
      return undefined;
    }
    setAhora(Date.now() / 1000);
    const temporizador = setInterval(() => setAhora(Date.now() / 1000), intervaloMs);
    return () => clearInterval(temporizador);
  }, [activo, intervaloMs]);
  return ahora;
}
