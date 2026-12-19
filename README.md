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
| [estilometria](https://github.com/Jero2760/estilometria) | 49% | CC BY 3.0 | Atribución (ver nota abajo) |
| [Project Gutenberg](https://www.gutenberg.org) | 29% | Dominio público en EE. UU. | Quitar la marca y la licencia de Gutenberg (`clean.py` lo hace) |
| [CalDraCor](https://github.com/dracor-org/caldracor) | 18% | CC0 1.0 | Nada (citar por cortesía) |
| [Wikisource](https://es.wikisource.org) | 3% | Textos de dominio público; transcripción CC BY-SA 4.0 | Atribución (por precaución) |
| [DISCO](https://github.com/pruizf/disco) | 0,6% | CC BY | Atribución |
| [Internet Archive](https://archive.org/details/AMont13230) | 0,04% | Public Domain Mark 1.0 | Nada |

Todas las fuentes permiten redistribuir el corpus y usarlo con fines comerciales,
citando las que son CC BY y CC BY-SA.

**Nota sobre estilometria:** varias de sus novelas cortas coinciden con las de
NovelaBarroca, un repositorio sin licencia declarada, y estilometria no indica de dónde
las tomó. Se las usa con la licencia CC BY que declara estilometria. Además, algunos de
sus archivos tienen el título o el autor equivocados: `Tirso_desdetoledoamadrid` y
`averiguelovargas` contienen *Todo es dar en una cosa*, y `Moreto_confusion` empieza con
el *Valdovinos* de Cáncer. El deduplicador los descarta porque ya están en otras fuentes.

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
- **Project Gutenberg** — 51 obras; la lista completa con números de libro está en
  `data/sources.toml`. *Las paredes oyen* (#77445) es una edición de 1924, de dominio
  público en EE. UU. desde 2020.
- **Wikisource** — Transcripciones de [Wikisource en español](https://es.wikisource.org),
  CC BY-SA 4.0:
  - Rojas, Fernando de. *La Celestina*. Edición y notas de Julio Cejador y Frauca.
    Madrid: La Lectura, 1913. Se usa solo el texto de Rojas: el índice de refranes del
    editor se descarta.
  - Poesía de 27 autores de los siglos XVI y XVII, entre ellos Garcilaso, Boscán, Fray Luis
    de León, San Juan de la Cruz, Herrera, Ercilla (*La Araucana*), Góngora, Lope,
    Quevedo, los Argensola, Calderón y Sor Juana. Son unos 1.400 poemas, uno por
    documento; la lista de autores está en `data/sources.toml`. Se descartan las páginas
    que la ficha de un autor enlaza pero que son de otro autor. Las traducciones en verso
    de los propios poetas sí entran, como el Virgilio de Fray Luis.
- **Internet Archive** — *Diálogo entre Cilenia y Selanio sobre la vida del campo*
  (anónimo, s. XVI). En Castro, Adolfo de (ed.), *Varias obras inéditas de Cervantes*.
  Madrid, 1874. Ejemplar de la Biblioteca de la Universidad de Sevilla, digitalizado
  en <https://archive.org/details/AMont13230> (Public Domain Mark 1.0). El texto sale del
  OCR del libro, limpiado por `clean.ocr_to_text`, y conserva la ortografía de 1874.

**Fuentes excluidas:**

- Gutenberg #1619 (*La Celestina*, edición de R. S. Rudder, 1998). La introducción y el
  glosario del editor tienen copyright, y la transcripción está en ASCII, sin ñ. La
  reemplaza la edición de Cejador de Wikisource.
- [NovelaBarroca](https://github.com/7PartidasDigital/NovelaBarroca), por no tener
  licencia declarada. De sus 55 obras, 54 ya estaban en estilometria o en Gutenberg. La
  única que faltaba, *Cilenia y Selanio*, se tomó de Internet Archive.
- ADSO ([sonetos](https://github.com/bncolorado/CorpusSonetosSigloDeOro) y
  [lírica](https://github.com/bncolorado/CorpusGeneralPoesiaLiricaCastellanaDelSigloDeOro)).
  Sus textos vienen de Cervantes Virtual, cuyo
  [marco legal](https://www.cervantesvirtual.com/marco-legal/) solo permite el uso
  personal no comercial. La poesía de Wikisource la reemplaza.
