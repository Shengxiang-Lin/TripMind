# Installation & Configuration

[← Project overview](../README.md)

## Installation and configuration

The verified runtime uses Linux, Python 3.11, and PyTorch 2.9.1 with CUDA 12.8. A project-local `.venv` holds the runtime dependencies; existing installations may inherit packages from their parent environment. Executable entry points also select this runtime automatically when it is present.

For a new installation, activate a suitable Python environment and run:

```bash
bash scripts/setup.sh
```

The default setup uses the CUDA 12.8 PyTorch build and checks GPU index 0. Set `TRIPMIND_GPU_INDEX` to choose another GPU. For CPU-only systems use `TRIPMIND_TORCH_VARIANT=cpu bash scripts/setup.sh`. Existing project virtual environments are retained. Choose the appropriate variant; changing it can replace the installed PyTorch build.

Default settings are in `configs/config.yaml`. Credentials and machine-specific settings belong in the ignored `configs/config.local.yaml`; use `configs/config.local.yaml.example` as a template for a new installation. Preserve an existing local configuration.

Configuration precedence is process environment / `.env`, then local YAML, then default YAML. In particular, `DASHSCOPE_API_KEY` and `ORS_API_KEY` override YAML credentials when set. Unsetting an obsolete variable allows the YAML value to take effect. Optional provider and device overrides include `TRIPMIND_ROUTE_PROVIDER`, `TRIPMIND_REALTIME_PROVIDER`, and `TRIPMIND_PREFERENCE_DEVICE`.

## Bundled demo

The bundled Hangzhou catalog and local knowledge file support attraction-only planning without downloading data or training a model. After installing dependencies:

```bash
TRIPMIND_USE_PROCESSED=false \
TRIPMIND_PREFERENCE_PROVIDER=heuristic \
TRIPMIND_ROUTE_PROVIDER=local \
TRIPMIND_REALTIME_PROVIDER=local \
.venv/bin/python -m scripts.run --device cpu --port 7861
```

Choose Hangzhou and disable the full-trip food/lodging/transport option in the UI. Routes are estimates. For complete trips prepare the production bundle using [Data](DATA.md).
