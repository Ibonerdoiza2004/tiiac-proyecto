#!/bin/sh
# Arranque del contenedor (Dockerfile): precarga la biblioteca y sirve el dashboard.
#
# Con WANDB_API_KEY (de .env, ver compose.yaml), llena la biblioteca desde W&B con
# scripts/preparar_biblioteca.py: los congelados y los BC y GAIL de entrega. Lo que ya
# está no se vuelve a descargar, así que a partir de la segunda vez solo comprueba. Sin
# clave, o si la precarga falla, lo avisa y arranca con lo que haya en la biblioteca.
# Los argumentos se pasan a python -m src.app.
set -eu

if [ -n "${WANDB_API_KEY:-}" ]; then
    echo "Precargando la biblioteca desde W&B..."
    if ! python scripts/preparar_biblioteca.py; then
        echo "aviso: la precarga de la biblioteca no terminó bien; el dashboard arranca" \
             "con lo que haya" >&2
    fi
else
    echo "aviso: sin WANDB_API_KEY no se precarga la biblioteca desde W&B; el dashboard" \
         "arranca con lo que haya (ver .env en el README)" >&2
fi

exec python -m src.app --host 0.0.0.0 "$@"
