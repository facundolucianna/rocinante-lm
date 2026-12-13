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

```bash
uv sync
```
