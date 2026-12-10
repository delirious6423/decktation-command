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

if [[ -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  echo "==> Reusing existing virtualenv: ${PROJECT_DIR}/.venv"
elif command -v uv >/dev/null 2>&1; then
  echo "==> Creating Python 3.12 virtualenv via uv"
  uv venv --python 3.12 "${PROJECT_DIR}/.venv"
else
  echo "==> Creating virtualenv via python3 -m venv (install 'uv' for faster setup)"
  python3 -m venv "${PROJECT_DIR}/.venv"
  "${PROJECT_DIR}/.venv/bin/pip" install --upgrade pip
fi

# (Re)installing into an existing venv is idempotent and makes reruns recover cleanly.
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "${PROJECT_DIR}/.venv/bin/python" -e "${PROJECT_DIR}"
else
  "${PROJECT_DIR}/.venv/bin/pip" install -e "${PROJECT_DIR}"
fi

# Pinned SHA-256 for the default downloads (preview archive predates GitHub asset digests).
ASR_SHA256="393f8a14e2f5fb96746aaab342997a40641001fbd5bf9592a080a8329178ee96"
VAD_SHA256="9e2449e1087496d8d4caba907f23e0bd3f78d91fa552479bb9c23ac09cbb1fd6"

verify_sha256() {
  local file="$1"
  local expected="$2"
  if [[ -z "${expected}" ]]; then
    return 0
  fi
  local actual
  actual="$(sha256sum "${file}" | awk '{print $1}')"
  if [[ "${actual}" != "${expected}" ]]; then
    echo "ERROR: SHA-256 mismatch for ${file}" >&2
    echo "  expected: ${expected}" >&2
    echo "  actual  : ${actual}" >&2
    return 1
  fi
  echo "==> SHA-256 verified: ${file}"
}

download_and_extract() {
  local name="$1"
  local url="$2"
  local marker="$3"
  local expected_sha="${4:-}"
  local target="${MODELS_DIR}/${name}"
  # Presence is judged by an expected marker file, not the directory: an interrupted
  # extraction leaves a partial directory that must be re-downloaded/re-extracted.
  if [[ -f "${target}/${marker}" ]]; then
    echo "==> Model already present: ${target}"
    return
  fi
  local archive="${MODELS_DIR}/${name}.tar.bz2"
  local part="${archive}.part"
  echo "==> Downloading ${name}..."
  curl -fSL -C - -o "${part}" "${url}"
  verify_sha256 "${part}" "${expected_sha}"
  mv -f "${part}" "${archive}"
  echo "==> Extracting ${name}..."
  local staging="${MODELS_DIR}/.staging-${name}"
  rm -rf "${staging}"
  mkdir -p "${staging}"
  tar xf "${archive}" -C "${staging}"
  rm -rf "${target}"
  mv "${staging}/${name}" "${target}"
  rm -rf "${staging}"
  rm -f "${archive}"
  if [[ ! -f "${target}/${marker}" ]]; then
    echo "ERROR: extracted ${name} is missing expected marker ${marker}" >&2
    return 1
  fi
}

download_and_extract "${ASR_DIR}" "${ASR_URL}" "conv_frontend.onnx" "${ASR_SHA256}"

if [[ "${WITH_PREVIEW}" == "1" ]]; then
  download_and_extract "${PREVIEW_DIR}" "${PREVIEW_URL}" "tokens.txt" ""
  # Keep only compact INT8 ONNX weights (~220 MB) and drop FP32 duplicates
  rm -f "${MODELS_DIR}/${PREVIEW_DIR}/encoder.onnx" "${MODELS_DIR}/${PREVIEW_DIR}/decoder.onnx"
else
  echo "==> Skipping optional Stage-1 live preview model (set SETUP_WITH_PREVIEW=1 to download)"
fi

if [[ ! -f "${MODELS_DIR}/${VAD_FILE}" ]]; then
  echo "==> Downloading ${VAD_FILE}..."
  # Download to a temp name and rename atomically: an interrupted curl must not leave a
  # truncated silero_vad.onnx that later runs mistake for a complete download.
  curl -fSL -C - -o "${MODELS_DIR}/${VAD_FILE}.part" "${VAD_URL}"
  verify_sha256 "${MODELS_DIR}/${VAD_FILE}.part" "${VAD_SHA256}"
  mv -f "${MODELS_DIR}/${VAD_FILE}.part" "${MODELS_DIR}/${VAD_FILE}"
else
  echo "==> Silero VAD already present: ${MODELS_DIR}/${VAD_FILE}"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  bash \"${PROJECT_DIR}/scripts/install-user-service.sh\""
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now deckvox-server.service deckvox-daemon.service"
