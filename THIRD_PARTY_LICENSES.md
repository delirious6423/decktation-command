# Deckvox — Third-Party Models & Runtime Licenses

This project downloads third-party open-weight models and uses open-source runtime libraries.
Model weights are **not** bundled in this repository and remain subject to their respective upstream licenses:

| Component | Upstream Project | License |
| :--- | :--- | :--- |
| **sherpa-onnx** | [k2-fsa/sherpa-onnx](https://github.com/k2-fsa/sherpa-onnx) | Apache-2.0 |
| **Qwen3-ASR-0.6B (INT8 ONNX)** | [Qwen / k2-fsa sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | Apache-2.0 |
| **Silero VAD (ONNX)** | [snakers4/silero-vad](https://github.com/snakers4/silero-vad) | MIT |
| **Streaming Paraformer Bilingual zh-en (INT8 ONNX, optional)** | [FunASR / k2-fsa sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | Apache-2.0 |
| **Streaming Zipformer Bilingual zh-en (INT8 ONNX, optional)** | [k2-fsa / Icefall sherpa-onnx release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models) | Apache-2.0 |
| **opencc-python-reimplemented** | [yichen0831/opencc-python](https://github.com/yichen0831/opencc-python) | Apache-2.0 |
| **FastAPI / Uvicorn / Pydantic / python-multipart / httpx / NumPy / SoundFile** | PyPI runtime dependencies | MIT / BSD-3-Clause / Apache-2.0 |
