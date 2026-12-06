#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${VOICE_MODELS_DIR:-${PROJECT_DIR}/models}"
WITH_PREVIEW="${SETUP_WITH_PREVIEW:-0}"

ASR_DIR="sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25"
ASR_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${ASR_DIR}.tar.bz2"

PREVIEW_DIR="sherpa-onnx-streaming-paraformer-bilingual-zh-en"
PREVIEW_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${PREVIEW_DIR}.tar.bz2"

VAD_FILE="silero_vad.onnx"
VAD_URL="https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/${VAD_FILE}"

echo "==> Setting up Deckvox in ${PROJECT_DIR}"
mkdir -p "${MODELS_DIR}"

if command -v uv >/dev/null 2>&1; then
  echo "==> Creating Python 3.12 virtualenv via uv"
  uv venv --python 3.12 "${PROJECT_DIR}/.venv"
  uv pip install --python "${PROJECT_DIR}/.venv/bin/python" -e "${PROJECT_DIR}"
else
  echo "==> Creating virtualenv via python3 -m venv (install 'uv' for faster setup)"
  python3 -m venv "${PROJECT_DIR}/.venv"
  "${PROJECT_DIR}/.venv/bin/pip" install --upgrade pip
  "${PROJECT_DIR}/.venv/bin/pip" install -e "${PROJECT_DIR}"
fi

download_and_extract() {
  local name="$1"
  local url="$2"
  local target="${MODELS_DIR}/${name}"
  if [[ -d "${target}" ]]; then
    echo "==> Model already present: ${target}"
    return
  fi
  local archive="${MODELS_DIR}/${name}.tar.bz2"
  echo "==> Downloading ${name}..."
  curl -fSL -C - -o "${archive}" "${url}"
  echo "==> Extracting ${name}..."
  tar xf "${archive}" -C "${MODELS_DIR}"
  rm -f "${archive}"
}

download_and_extract "${ASR_DIR}" "${ASR_URL}"

if [[ "${WITH_PREVIEW}" == "1" ]]; then
  download_and_extract "${PREVIEW_DIR}" "${PREVIEW_URL}"
  # Keep only compact INT8 ONNX weights (~220 MB) and drop FP32 duplicates
  rm -f "${MODELS_DIR}/${PREVIEW_DIR}/encoder.onnx" "${MODELS_DIR}/${PREVIEW_DIR}/decoder.onnx"
else
  echo "==> Skipping optional Stage-1 live preview model (set SETUP_WITH_PREVIEW=1 to download)"
fi

if [[ ! -f "${MODELS_DIR}/${VAD_FILE}" ]]; then
  echo "==> Downloading ${VAD_FILE}..."
  curl -fSL -o "${MODELS_DIR}/${VAD_FILE}" "${VAD_URL}"
else
  echo "==> Silero VAD already present: ${MODELS_DIR}/${VAD_FILE}"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  bash \"${PROJECT_DIR}/scripts/install-user-service.sh\""
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now deckvox-server.service deckvox-daemon.service"
