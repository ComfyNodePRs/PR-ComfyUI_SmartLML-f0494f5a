# ComfyUI_SmartLML

Smart Language Model Loader v2 for ComfyUI — unified vision-language AI with QwenVL, Mistral, Florence-2 via Transformers, Docker (vLLM/SGLang/Ollama/llama.cpp), and GGUF backends.

## Features

- **Multi-backend support:** Transformers, vLLM (Docker & Native), SGLang, Ollama, llama.cpp, GGUF
- **Vision-language models:** QwenVL (Qwen2.5-VL, Qwen3-VL), Mistral, Florence-2
- **Template system:** JSON-based model configurations with auto-discovery
- **Docker integration:** Automatic container lifecycle management for inference servers
- **Advanced options:** Quantization (4-bit, 8-bit), context size, sampling parameters

## Documentation

- **[Smart Language Model Loader v2 Guide](Readme/Smart_Language_Model_Loader_v2_Guide.md)** - Complete guide for the unified vision-language and LLM loader
- **[Docker Installation Guide](Readme/Docker_Installation_Guide.md)** - WSL2 and Docker setup for Windows, including NVIDIA GPU configuration
- **[Model Repository Reference](Readme/Model_Repos_Reference.md)** - HuggingFace repository URLs for all supported models

## Nodes

| Node | Description |
|------|-------------|
| **Smart Language Model Loader v2** | Main node for loading and running vision-language and LLM models |
| **Pipe Out LM Advanced Options** | Configure advanced parameters (temperature, top_p, sampling) |

## Backends

| Backend | Type | Best For |
|---------|------|----------|
| **Transformers** | Local | Quick setup, moderate performance |
| **vLLM (Docker)** | Docker | High-performance inference |
| **SGLang (Docker)** | Docker | RadixAttention optimization |
| **Ollama (Docker)** | Docker | Easy GGUF/Mistral3 support |
| **llama.cpp (Docker)** | Docker | Lightweight GGUF inference |
| **GGUF** | Local | Quantized models via llama-cpp-python |

## Installation

Install via ComfyUI Manager or clone directly:

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/r-vage/ComfyUI_SmartLML.git
cd ComfyUI_SmartLML
pip install -r requirements.txt
```

## Backward Compatibility

This project was split from ComfyUI_Eclipse. Workflows using `[Eclipse]` node names will continue to work — both `[SmartLML]` and `[Eclipse]` suffixes are registered.

## License

Apache License 2.0 — see [LICENSE](LICENSE) for details.
