# rocinante-lm

LLM de juguete diseñado desde cero usando literatura del Siglo de Oro español como corpus.

## Estructura del repositorio

El proyecto separa explícitamente la **exploración para ganar intuición** de la **implementación seria**:

```text
rocinante-lm/
├── lab/                      # Intuición y prototipos (scripts .py + visualizaciones HTML)
│   └── 01_tokenizer/         # BPE minimalista, exploración UTF-8, regex y visor HTML de tokens
│
├── crates/                   # Implementación seria en Rust
│   └── rocinante-bpe/        # Motor BPE + bindings PyO3/maturin
│
├── rocinante/                # Implementación seria en Python + PyTorch
│   ├── data/                 # Limpieza de corpus y datasets binarios (uint16 memmap)
│   └── model/                # Arquitectura del transformer y loop de entrenamiento
│
├── data/
│   ├── samples/              # Muestras chicas versionadas para lab y tests
│   ├── raw/                  # Obras completas descargadas (ignorado en git)
│   └── processed/            # Corpus limpio y tokenizado (ignorado en git)
│
└── tests/                    # Tests unitarios y de equivalencia (lab vs Rust)
```

## Entorno

Todo el tooling de Python es de [Astral](https://astral.sh): **uv** gestiona el
entorno y las dependencias, **Ruff** formatea y analiza el código, y **ty** es
el comprobador de tipos y servidor de lenguaje.

```bash
uv sync
uv run ruff check .
uv run ruff format .
uv run ty check
```

### VS Code Remote

Abre la carpeta del proyecto en la ventana remota e instala las dos extensiones
recomendadas por el workspace:

- `charliermarsh.ruff`
- `astral-sh.ty`

Deben aparecer como instaladas en el host remoto, no únicamente en `Local`.
Después ejecuta `Developer: Reload Window`. No instales la extensión Python de
Microsoft: Ruff y ty funcionan sin ella. Si Pylance, Pyright u otro servidor de
Python ya estaba instalado, deshabilítalo para este workspace o desinstálalo.
La configuración del repositorio desactiva explícitamente el servidor de
lenguaje de Microsoft por si ya existe en el host.

Al guardar un archivo Python, Ruff aplica las correcciones seguras, ordena los
imports y formatea el archivo. ty proporciona los diagnósticos de tipos y los
servicios de lenguaje. Ambos usan el entorno `.venv` creado por `uv sync`.
