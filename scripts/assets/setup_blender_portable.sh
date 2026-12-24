#!/usr/bin/env bash
# Idempotently installs portable Blender 4.2.23 LTS strictly inside workspace `.tools/`
# (zero system pollution) and verifies headless CUDA GPU support for Cycles rendering.
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BLENDER_VER="4.2.23"
BLENDER_DIR="${ROOT_DIR}/.tools/blender-${BLENDER_VER}-linux-x64"
BLENDER_BIN="${BLENDER_DIR}/blender"
TAR_DIR="${ROOT_DIR}/.cache/downloads"
TAR_PATH="${TAR_DIR}/blender-${BLENDER_VER}-linux-x64.tar.xz"
URL="https://download.blender.org/release/Blender4.2/blender-${BLENDER_VER}-linux-x64.tar.xz"

mkdir -p "${ROOT_DIR}/.tools" "${TAR_DIR}"

if [[ ! -x "${BLENDER_BIN}" ]]; then
  if [[ ! -f "${TAR_PATH}" ]]; then
    echo "[setup_blender] Downloading Blender ${BLENDER_VER} LTS (${URL})..."
    curl -fL --retry 3 --retry-delay 2 -C - -o "${TAR_PATH}.part" "${URL}"
    mv "${TAR_PATH}.part" "${TAR_PATH}"
  else
    echo "[setup_blender] Using cached archive: ${TAR_PATH}"
  fi
  echo "[setup_blender] Extracting to ${ROOT_DIR}/.tools/ ..."
  tar -xf "${TAR_PATH}" -C "${ROOT_DIR}/.tools/"
fi

# Create convenient stable symlink `.tools/blender`
ln -sfn "${BLENDER_DIR}" "${ROOT_DIR}/.tools/blender"

echo "[setup_blender] Installed version:"
"${BLENDER_BIN}" --version | head -n 3

echo "[setup_blender] Checking Cycles CUDA/OptiX devices:"
"${BLENDER_BIN}" --background --python-expr "
import bpy
prefs = bpy.context.preferences.addons['cycles'].preferences
for backend in ('OPTIX', 'CUDA'):
    try:
        prefs.compute_device_type = backend
        prefs.get_devices()
        devs = [(d.name, d.type) for d in prefs.devices]
        print(f'  {backend}: {devs}')
    except Exception as exc:
        print(f'  {backend}: unavailable ({exc})')
"
