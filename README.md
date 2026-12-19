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

## Fuentes y atribuciones

El corpus (`data/sources.toml`) reúne obras del Siglo de Oro español. **Las obras son
de dominio público**, pero varias de las **ediciones digitales** de donde salen tienen
licencias propias. En España, por ejemplo, el art. 129 de la Ley de Propiedad Intelectual
protege ciertas ediciones de obras de dominio público, y existe además un derecho propio
sobre las bases de datos. Cada fuente declara su licencia en los campos `license` y
`restrictions` del manifiesto.

> Esto es un relevamiento, no asesoramiento legal. Antes de publicar el corpus o un modelo
> entrenado con él, revisá las condiciones de cada fuente.

| Fuente | % corpus | Licencia | Implica |
|---|---|---|---|
| [CalDraCor](https://github.com/dracor-org/caldracor) | 16% | CC0 1.0 | Nada (citar por cortesía) |
| [estilometria](https://github.com/Jero2760/estilometria) | 42% | CC BY 3.0 | Atribución |
| [DISCO](https://github.com/pruizf/disco) | 0,4% | CC BY | Atribución |
| [Project Gutenberg](https://www.gutenberg.org) | 26% | Dominio público en EE. UU. | Quitar la marca y la licencia de Gutenberg (`clean.py` lo hace) |
| [Wikisource](https://es.wikisource.org/wiki/La_Celestina_(1913)) | 0,4% | Texto de dominio público; transcripción CC BY-SA 4.0 | Atribución (por precaución) |
| [ADSO: sonetos](https://github.com/bncolorado/CorpusSonetosSigloDeOro) y [lírica](https://github.com/bncolorado/CorpusGeneralPoesiaLiricaCastellanaDelSigloDeOro) | 4,4% | Anotación CC BY-NC 4.0; los textos, según el [marco legal de Cervantes Virtual](https://www.cervantesvirtual.com/marco-legal/) | **Solo uso no comercial** |
| [NovelaBarroca](https://github.com/7PartidasDigital/NovelaBarroca) | 10% | **Sin licencia declarada** | **No redistribuir sin permiso** |

Para un uso de investigación no comercial, todas las fuentes son utilizables. Para
**publicar** el corpus o un modelo, hay que citar las fuentes CC BY y decidir qué hacer
con ADSO (solo no comercial) y con NovelaBarroca (pedir permiso o excluirla).

### Citas

- **CalDraCor** — *Calderón Drama Corpus*. Universidad de Tübingen (dir. Hanno Ehrlicher,
  coord. Jörg Lehmann) y Universidad de Viena (Simon Kroll); curaduría de Antonio Rojas
  Castro. Parte de [DraCor](https://dracor.org). <https://github.com/dracor-org/caldracor>.
  Nota: el README del proyecto indica que los textos provienen en gran parte de Cervantes
  Virtual y de ediciones modernas (Biblioteca Castro, Biblioteca Áurea Hispánica), aunque
  el TEI se publica como CC0.
- **estilometria** — *An open collection of Spanish literature*, subcarpeta
  `Siglo_de_Oro`. <https://github.com/Jero2760/estilometria>. CC BY 3.0.
- **DISCO** — Ruiz Fabo, Pablo; Bermúdez Sabel, Helena; Martínez Cantón, Clara; Calvo
  Tello, José (2017). *Diachronic Spanish Sonnet Corpus (DISCO)*. Madrid: UNED.
  <https://github.com/pruizf/disco>. CC BY.
- **ADSO** — Navarro-Colorado, Borja; Ribes Lafoz, María; Sánchez, Noelia (2016).
  "Metrical annotation of a large corpus of Spanish sonnets: representation, scansion and
  evaluation". *LREC 2016*, Portorož. Proyecto ADSO, Universidad de Alicante. Textos de la
  [Biblioteca Virtual Miguel de Cervantes](https://www.cervantesvirtual.com/).
- **NovelaBarroca** — 7PartidasDigital (Universidad de Valladolid).
  <https://github.com/7PartidasDigital/NovelaBarroca>. Textos de Alejandro García-Reydi
  (USAL), Cervantes Virtual y Javier Blasco Pascual (UVa).
- **Project Gutenberg** — 51 obras; la lista completa con números de libro está en
  `data/sources.toml`. *Las paredes oyen* (#77445) es una edición de 1924, de dominio
  público en EE. UU. desde 2020.
- **Wikisource** — Rojas, Fernando de. *La Celestina*. Edición y notas de Julio Cejador
  y Frauca. Madrid: La Lectura, 1913. Transcripción de
  [Wikisource](https://es.wikisource.org/wiki/La_Celestina_(1913)), CC BY-SA 4.0. Se
  usa solo el texto de Rojas: el índice de refranes del editor se descarta.

**Fuente excluida:** Gutenberg #1619 (*La Celestina*, edición de R. S. Rudder, 1998). La
introducción y el glosario del editor tienen copyright, y la transcripción está en ASCII,
sin ñ. La reemplaza la edición de Cejador de Wikisource.
