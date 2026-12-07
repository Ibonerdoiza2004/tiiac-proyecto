# syntax=docker/dockerfile:1
# Imagen del dashboard: compila el frontend con Node y lo sirve la API de Python.
#
#   docker compose build      # con el commit para la procedencia, ver compose.yaml
#   docker compose up
#
# La biblioteca vive en un volumen (compose.yaml) y la clave de W&B llega como variable
# de entorno desde .env; ninguna de las dos entra en la imagen (.dockerignore).
#
# /web y /app son rutas dentro del contenedor, no de ningún equipo: Docker exige rutas
# absolutas en WORKDIR. El proyecto sigue usando rutas relativas a /app (configs/,
# biblioteca/...), como en local.

# ---- 1. Frontend: web/dist ----
FROM node:26.13.0-trixie-slim AS frontend
WORKDIR /web
COPY web/package.json web/package-lock.json ./
RUN npm ci
COPY web/ ./
RUN npm run build

# ---- 2. API y trabajadores ----
FROM python:3.12.16-slim-trixie

# Sin pantalla: MuJoCo dibuja con EGL (Reacher y HalfCheetah), como en el CI, y pygame
# (los entornos clásicos) con el controlador de vídeo vacío de SDL, que no busca una
# pantalla. Un hilo por proceso, para que cada trabajo tenga su núcleo
# (experimento.procesos).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MUJOCO_GL=egl \
    PYOPENGL_PLATFORM=egl \
    SDL_VIDEODRIVER=dummy \
    OMP_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1

# EGL de Mesa para MuJoCo, como en el CI; libopengl0 es la biblioteca de OpenGL que
# PyOpenGL carga junto a EGL (el runner del CI ya la trae instalada). DejaVu Sans, para
# los nombres con tildes del mosaico de Comparar (la letra de Pillow solo tiene ASCII).
RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        libegl1 libegl-mesa0 libgl1-mesa-dri libopengl0 fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# PyTorch para CPU, de la misma versión que requirements.txt: el modelo no usa la GPU y
# el paquete de PyPI trae CUDA (varios GB). torch==X de requirements.txt lo acepta,
# porque la etiqueta local +cpu no cuenta al comparar versiones.
COPY requirements.txt ./
RUN version=$(sed -n 's/^torch==\([^ ]*\)$/\1/p' requirements.txt) \
    && test -n "$version" \
    && pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cpu \
        "torch==${version}+cpu" \
    && pip install --no-cache-dir -r requirements.txt

# Usuario sin privilegios, dueño de /app (W&B escribe ahí su carpeta wandb/) y de la
# biblioteca: el volumen nuevo hereda el dueño de la carpeta en la que se monta. El uid
# 1000 es el del primer usuario normal en Linux, así que lo que se copie del volumen al
# equipo suele quedar a nombre de quien lo usa y no de root.
RUN useradd --create-home --uid 1000 tiiac \
    && chown tiiac:tiiac /app \
    && install -d -o tiiac -g tiiac biblioteca

COPY --chown=tiiac:tiiac . .
COPY --from=frontend --chown=tiiac:tiiac /web/dist web/dist

# Procedencia: la imagen no lleva .git, así que estado_git (src/utils/procedencia.py)
# lee el commit y si había cambios de estas variables. Van al final para no rehacer
# las capas anteriores en cada commit.
ARG TIIAC_COMMIT=""
ARG TIIAC_CAMBIOS_SIN_COMMIT=""
ENV TIIAC_COMMIT=${TIIAC_COMMIT} \
    TIIAC_CAMBIOS_SIN_COMMIT=${TIIAC_CAMBIOS_SIN_COMMIT}

USER tiiac
EXPOSE 8000
ENTRYPOINT ["sh", "scripts/arrancar_docker.sh"]
