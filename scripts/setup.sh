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

if [[ -d "${MODELS_DIR}/${VAD_FILE}" ]]; then
  echo "ERROR: ${MODELS_DIR}/${VAD_FILE} is a directory; refusing to overwrite it (remove it and rerun)" >&2
  exit 1
fi

STAGING_DIR=""
cleanup_staging() {
  if [[ -n "${STAGING_DIR}" && -d "${STAGING_DIR}" ]]; then
    rm -rf "${STAGING_DIR}"
  fi
}
trap cleanup_staging EXIT

if [[ -d "${PROJECT_DIR}/.venv" && ! -x "${PROJECT_DIR}/.venv/bin/python" ]]; then
  echo "==> Removing broken virtualenv (missing interpreter): ${PROJECT_DIR}/.venv"
  rm -rf "${PROJECT_DIR}/.venv"
fi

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
  # uv-created venvs contain no pip; bootstrap it when uv is unavailable on a rerun.
  if [[ ! -x "${PROJECT_DIR}/.venv/bin/pip" ]]; then
    "${PROJECT_DIR}/.venv/bin/python" -m ensurepip --upgrade --default-pip
  fi
  "${PROJECT_DIR}/.venv/bin/pip" install -e "${PROJECT_DIR}"
fi

# Pinned SHA-256 for the default downloads (preview archive predates GitHub asset digests).
# NOTE: the optional preview archive has no upstream-published digest (verified via the
# GitHub API: only the ASR and VAD assets carry sha256 digests). It is therefore fetched
# over HTTPS without a checksum pin; the full marker-set presence check above still guards
# against truncated extractions. Pin a hash here once upstream publishes one.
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
    # Delete the corrupt download: a resumed (curl -C -) rerun would otherwise keep
    # resuming from the corrupt prefix and mismatch forever.
    rm -f "${file}"
    echo "  Removed corrupt download; rerun setup.sh to fetch a fresh copy." >&2
    return 1
  fi
  echo "==> SHA-256 verified: ${file}"
}

download_and_extract() {
  local name="$1"
  local url="$2"
  local markers="$3"
  local expected_sha="${4:-}"
  local target="${MODELS_DIR}/${name}"
  # Presence means the FULL file set the loaders need is present (checked with -e so the
  # tokenizer directory counts): a partial or damaged extraction must be re-fetched.
  local missing=0
  local marker
  for marker in ${markers}; do
    if [[ ! -e "${target}/${marker}" ]]; then
      missing=1
      break
    fi
  done
  if [[ "${missing}" == "0" ]]; then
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
  STAGING_DIR="$(mktemp -d "${MODELS_DIR}/.staging-XXXXXX")"
  tar xf "${archive}" -C "${STAGING_DIR}"
  # Verify the FULL marker set in staging before touching the existing target or
  # deleting the archive: a partial/wrong-layout archive must lose nothing.
  for marker in ${markers}; do
    if [[ ! -e "${STAGING_DIR}/${name}/${marker}" ]]; then
      echo "ERROR: archive ${archive} is missing ${name}/${marker}; keeping existing target untouched" >&2
      return 1
    fi
  done
  rm -rf "${target}"
  mv "${STAGING_DIR}/${name}" "${target}"
  cleanup_staging
  STAGING_DIR=""
  rm -f "${archive}"
}
download_and_extract "${ASR_DIR}" "${ASR_URL}" "conv_frontend.onnx encoder.int8.onnx decoder.int8.onnx tokenizer" "${ASR_SHA256}"

if [[ "${WITH_PREVIEW}" == "1" ]]; then
  download_and_extract "${PREVIEW_DIR}" "${PREVIEW_URL}" "tokens.txt encoder.int8.onnx decoder.int8.onnx" ""
  # Keep only compact INT8 ONNX weights (~220 MB) and drop FP32 duplicates
  rm -f "${MODELS_DIR}/${PREVIEW_DIR}/encoder.onnx" "${MODELS_DIR}/${PREVIEW_DIR}/decoder.onnx"
else
  echo "==> Skipping optional Stage-1 live preview model (set SETUP_WITH_PREVIEW=1 to download)"
fi

if [[ -f "${MODELS_DIR}/${VAD_FILE}" ]] && ! verify_sha256 "${MODELS_DIR}/${VAD_FILE}" "${VAD_SHA256}" 2>/dev/null; then
  echo "==> Existing ${VAD_FILE} failed SHA-256 verification; re-downloading"
  rm -f "${MODELS_DIR}/${VAD_FILE}"
fi

if [[ ! -f "${MODELS_DIR}/${VAD_FILE}" ]]; then
  echo "==> Downloading ${VAD_FILE}..."
  # Download to a temp name and rename atomically: an interrupted curl must not leave a
  # truncated silero_vad.onnx that later runs mistake for a complete download.
  curl -fSL -C - -o "${MODELS_DIR}/${VAD_FILE}.part" "${VAD_URL}"
  verify_sha256 "${MODELS_DIR}/${VAD_FILE}.part" "${VAD_SHA256}"
  if [[ -d "${MODELS_DIR}/${VAD_FILE}" ]]; then
    echo "ERROR: ${MODELS_DIR}/${VAD_FILE} is a directory; refusing to overwrite" >&2
    exit 1
  fi
  mv -f "${MODELS_DIR}/${VAD_FILE}.part" "${MODELS_DIR}/${VAD_FILE}"
else
  echo "==> Silero VAD already present: ${MODELS_DIR}/${VAD_FILE}"
fi

echo ""
echo "Setup complete! Next steps:"
echo "  bash \"${PROJECT_DIR}/scripts/install-user-service.sh\""
echo "  systemctl --user daemon-reload"
echo "  systemctl --user enable --now deckvox-server.service deckvox-daemon.service"
