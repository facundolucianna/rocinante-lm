//! Núcleo BPE Byte-Level con pre-tokenización regex e índice invertido incremental.
//!
//! Implementación pura en Rust (sin dependencia de Python) pensada para entrenar
//! sobre corpus de cientos de MB en segundos y tokenizar en paralelo con Rayon.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap, HashMap, HashSet};
use std::fmt;
use std::fs::File;
use std::io::{BufRead, BufReader, BufWriter};
use std::path::Path;

use rayon::prelude::*;
use regex::Regex;
use rustc_hash::{FxHashMap, FxHashSet};
use serde::{Deserialize, Serialize};

/// Patrón de pre-tokenización por defecto (adaptado al español, sin lookahead).
/// Coincide carácter por carácter con `lab/01_tokenizer/tokenizer.py`.
pub const DEFAULT_PATTERN: &str = r" ?\p{L}+| ?\p{N}{1,3}| ?[^\s\p{L}\p{N}]+|\s*[\r\n]+|\s+";

#[derive(Debug)]
pub enum BpeError {
    InvalidVocabSize(usize),
    InvalidRegex(regex::Error),
    InvalidTokenId(u32),
    InvalidMerge(String),
    InvalidSpecialToken(String),
    InvalidJsonl { line: usize, msg: String },
    Io(std::io::Error),
    Json(serde_json::Error),
}

impl fmt::Display for BpeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            BpeError::InvalidVocabSize(v) => {
                write!(f, "vocab_size debe ser >= 256 (recibido: {v})")
            }
            BpeError::InvalidRegex(e) => write!(f, "patrón regex inválido: {e}"),
            BpeError::InvalidTokenId(id) => write!(f, "invalid token id: {id}"),
            BpeError::InvalidMerge(msg) => write!(f, "merge inválido: {msg}"),
            BpeError::InvalidSpecialToken(msg) => write!(f, "token especial inválido: {msg}"),
            BpeError::InvalidJsonl { line, msg } => {
                write!(f, "JSONL inválido en línea {line}: {msg}")
            }
            BpeError::Io(e) => write!(f, "error de I/O: {e}"),
            BpeError::Json(e) => write!(f, "error de JSON: {e}"),
        }
    }
}

impl std::error::Error for BpeError {}

impl From<regex::Error> for BpeError {
    fn from(e: regex::Error) -> Self {
        BpeError::InvalidRegex(e)
    }
}

impl From<std::io::Error> for BpeError {
    fn from(e: std::io::Error) -> Self {
        BpeError::Io(e)
    }
}

impl From<serde_json::Error> for BpeError {
    fn from(e: serde_json::Error) -> Self {
        BpeError::Json(e)
    }
}

/// Representación serializada compatible 1:1 con `lab/01_tokenizer/tokenizer.py`.
#[derive(Serialize, Deserialize)]
struct SerializedTokenizer {
    pattern: String,
    special_tokens: BTreeMap<String, u32>,
    merges: Vec<[u32; 3]>,
}

/// Candidato en la cola de prioridad (max-heap con desempate determinista).
#[derive(Copy, Clone, Eq, PartialEq)]
struct MergeCandidate {
    count: i64,
    pair: (u32, u32),
}

impl Ord for MergeCandidate {
    fn cmp(&self, other: &Self) -> Ordering {
        self.count
            .cmp(&other.count)
            // Desempate determinista: a igual frecuencia gana el par lexicográficamente menor
            .then_with(|| other.pair.cmp(&self.pair))
    }
}

impl PartialOrd for MergeCandidate {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

struct WeightedWord {
    ids: Vec<u32>,
    count: i64,
}

/// Aplica un merge no solapado de izquierda a derecha `(a, b) -> new_id`
/// escribiendo el resultado en `out` (reutilizando su capacidad).
#[inline]
fn merge_into(ids: &[u32], a: u32, b: u32, new_id: u32, out: &mut Vec<u32>) {
    out.clear();
    let len = ids.len();
    if len == 0 {
        return;
    }
    let last = len - 1;
    let mut i = 0;
    while i < last {
        let x = ids[i];
        if x == a && ids[i + 1] == b {
            out.push(new_id);
            i += 2;
        } else {
            out.push(x);
            i += 1;
        }
    }
    if i == last {
        out.push(ids[i]);
    }
}

#[inline]
fn contains_pair(ids: &[u32], a: u32, b: u32) -> bool {
    ids.windows(2).any(|w| w[0] == a && w[1] == b)
}

/// Tokenizador Regex Byte-Level BPE.
pub struct BpeTokenizer {
    pub pattern: String,
    compiled_pattern: Regex,
    /// Mapa `(p0, p1) -> new_id` para lookup O(1) en `encode`.
    pub merges: FxHashMap<(u32, u32), u32>,
    /// Lista ordenada de merges `(p0, p1, new_id)` en orden de creación.
    pub merges_ordered: Vec<(u32, u32, u32)>,
    /// Vocabulario `id -> bytes` (0..255 + merges).
    pub vocab: Vec<Vec<u8>>,
    /// Tokens especiales `texto -> id`.
    pub special_tokens: HashMap<String, u32>,
    /// Inverso `id -> texto` para `decode`.
    pub inverse_special_tokens: HashMap<u32, String>,
    /// Fracción `final_tokens / orig_bytes` del último entrenamiento (0.0 si no entrenó).
    pub compression_ratio: f64,
}

impl BpeTokenizer {
    pub fn new(pattern: Option<&str>) -> Result<Self, BpeError> {
        let pat = pattern.unwrap_or(DEFAULT_PATTERN).to_string();
        let compiled_pattern = Regex::new(&pat)?;
        let vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();

        Ok(Self {
            pattern: pat,
            compiled_pattern,
            merges: FxHashMap::default(),
            merges_ordered: Vec::new(),
            vocab,
            special_tokens: HashMap::new(),
            inverse_special_tokens: HashMap::new(),
            compression_ratio: 0.0,
        })
    }

    /// Tamaño necesario de la tabla de embeddings: `max_id + 1` entre vocab BPE y especiales.
    ///
    /// Si el entrenamiento cortó antes de tiempo (corpus sin más pares), puede haber un hueco
    /// entre el último merge y los especiales; contarlos con `len()` subestimaría el tamaño.
    pub fn vocab_size(&self) -> usize {
        let max_special = self
            .special_tokens
            .values()
            .map(|&id| id as usize + 1)
            .max()
            .unwrap_or(0);
        self.vocab.len().max(max_special)
    }

    /// Registra tokens especiales. Sus IDs deben ser únicos y no pisar el vocabulario BPE.
    pub fn register_special_tokens(
        &mut self,
        special_tokens: HashMap<String, u32>,
    ) -> Result<(), BpeError> {
        let mut inverse: HashMap<u32, String> = HashMap::with_capacity(special_tokens.len());
        for (tok, &idx) in &special_tokens {
            if tok.is_empty() {
                return Err(BpeError::InvalidSpecialToken(
                    "el texto del token no puede ser vacío".to_string(),
                ));
            }
            if (idx as usize) < self.vocab.len() {
                return Err(BpeError::InvalidSpecialToken(format!(
                    "{tok:?} usa el ID {idx}, que ya pertenece al vocabulario BPE (0..{})",
                    self.vocab.len()
                )));
            }
            if let Some(prev) = inverse.insert(idx, tok.clone()) {
                return Err(BpeError::InvalidSpecialToken(format!(
                    "{prev:?} y {tok:?} comparten el ID {idx}"
                )));
            }
        }
        self.inverse_special_tokens = inverse;
        self.special_tokens = special_tokens;
        Ok(())
    }

    /// Valida `vocab_size` antes de entrenar, incluyendo choques con especiales ya registrados.
    fn check_train_vocab_size(&self, vocab_size: usize) -> Result<(), BpeError> {
        if vocab_size < 256 {
            return Err(BpeError::InvalidVocabSize(vocab_size));
        }
        if let Some((tok, &idx)) = self
            .special_tokens
            .iter()
            .find(|(_, &idx)| (idx as usize) < vocab_size)
        {
            return Err(BpeError::InvalidSpecialToken(format!(
                "{tok:?} (ID {idx}) quedaría dentro del vocabulario BPE de tamaño {vocab_size}"
            )));
        }
        Ok(())
    }

    /// Entrena BPE sobre un único texto.
    pub fn train(&mut self, text: &str, vocab_size: usize) -> Result<(), BpeError> {
        self.check_train_vocab_size(vocab_size)?;
        let mut word_counts: FxHashMap<Vec<u8>, i64> = FxHashMap::default();
        for m in self.compiled_pattern.find_iter(text) {
            *word_counts
                .entry(m.as_str().as_bytes().to_vec())
                .or_insert(0) += 1;
        }
        self.train_from_word_counts(word_counts, vocab_size)
    }

    /// Entrena BPE sobre una colección de documentos pre-tokenizando en paralelo con Rayon.
    pub fn train_from_texts<S: AsRef<str> + Sync>(
        &mut self,
        texts: &[S],
        vocab_size: usize,
    ) -> Result<(), BpeError> {
        self.check_train_vocab_size(vocab_size)?;
        let pat = &self.compiled_pattern;
        let word_counts: FxHashMap<Vec<u8>, i64> = texts
            .par_iter()
            .fold(FxHashMap::default, |mut acc, doc| {
                for m in pat.find_iter(doc.as_ref()) {
                    *acc.entry(m.as_str().as_bytes().to_vec()).or_insert(0) += 1;
                }
                acc
            })
            .reduce(FxHashMap::default, |mut a, mut b| {
                if a.len() < b.len() {
                    std::mem::swap(&mut a, &mut b);
                }
                for (k, v) in b {
                    *a.entry(k).or_insert(0) += v;
                }
                a
            });
        self.train_from_word_counts(word_counts, vocab_size)
    }

    /// Entrena BPE leyendo directamente un archivo `.jsonl` (1 JSON por línea) en paralelo.
    pub fn train_from_jsonl(
        &mut self,
        path: &Path,
        vocab_size: usize,
        text_field: &str,
    ) -> Result<(), BpeError> {
        self.check_train_vocab_size(vocab_size)?;

        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let mut word_counts: FxHashMap<Vec<u8>, i64> = FxHashMap::default();
        // (número de línea 1-based, contenido) para poder reportar errores con contexto
        let mut batch: Vec<(usize, String)> = Vec::with_capacity(512);
        let pat = &self.compiled_pattern;

        let flush_batch = |batch: &mut Vec<(usize, String)>,
                           global_counts: &mut FxHashMap<Vec<u8>, i64>|
         -> Result<(), BpeError> {
            let local: Result<FxHashMap<Vec<u8>, i64>, BpeError> = batch
                .par_iter()
                .try_fold(
                    FxHashMap::default,
                    |mut acc: FxHashMap<Vec<u8>, i64>, (line_no, line)| -> Result<_, BpeError> {
                        if line.trim().is_empty() {
                            return Ok(acc);
                        }
                        let val: serde_json::Value =
                            serde_json::from_str(line).map_err(|e| BpeError::InvalidJsonl {
                                line: *line_no,
                                msg: e.to_string(),
                            })?;
                        // Un documento sin el campo de texto es casi siempre un bug del
                        // pipeline de datos: fallar fuerte en vez de entrenar con menos corpus.
                        let txt =
                            val.get(text_field)
                                .and_then(|v| v.as_str())
                                .ok_or_else(|| BpeError::InvalidJsonl {
                                    line: *line_no,
                                    msg: format!(
                                        "falta el campo de texto {text_field:?} (o no es string)"
                                    ),
                                })?;
                        for m in pat.find_iter(txt) {
                            *acc.entry(m.as_str().as_bytes().to_vec()).or_insert(0) += 1;
                        }
                        Ok(acc)
                    },
                )
                .try_reduce(FxHashMap::default, |mut a, mut b| {
                    if a.len() < b.len() {
                        std::mem::swap(&mut a, &mut b);
                    }
                    for (k, v) in b {
                        *a.entry(k).or_insert(0) += v;
                    }
                    Ok(a)
                });
            for (k, v) in local? {
                *global_counts.entry(k).or_insert(0) += v;
            }
            batch.clear();
            Ok(())
        };

        for (idx, line_res) in reader.lines().enumerate() {
            let line = line_res?;
            batch.push((idx + 1, line));
            if batch.len() >= 512 {
                flush_batch(&mut batch, &mut word_counts)?;
            }
        }
        if !batch.is_empty() {
            flush_batch(&mut batch, &mut word_counts)?;
        }

        self.train_from_word_counts(word_counts, vocab_size)
    }

    fn train_from_word_counts(
        &mut self,
        word_counts: FxHashMap<Vec<u8>, i64>,
        vocab_size: usize,
    ) -> Result<(), BpeError> {
        let num_merges = vocab_size - 256;

        // Ordenar chunks únicos determinísticamente para reproducibilidad exacta
        let mut sorted_words: Vec<(Vec<u8>, i64)> = word_counts.into_iter().collect();
        sorted_words.sort_unstable_by(|a, b| a.0.cmp(&b.0));

        let mut words: Vec<WeightedWord> = sorted_words
            .into_iter()
            .map(|(bytes, count)| WeightedWord {
                ids: bytes.into_iter().map(u32::from).collect(),
                count,
            })
            .collect();

        let orig_len: u64 = words
            .iter()
            .map(|w| w.ids.len() as u64 * w.count as u64)
            .sum();

        // Conteo inicial de pares e índice invertido: par -> conjunto de word IDs
        let mut pair_counts: FxHashMap<(u32, u32), i64> = FxHashMap::default();
        let mut where_to_update: FxHashMap<(u32, u32), FxHashSet<usize>> = FxHashMap::default();

        for (wid, w) in words.iter().enumerate() {
            for pair in w.ids.windows(2) {
                let p = (pair[0], pair[1]);
                *pair_counts.entry(p).or_insert(0) += w.count;
                where_to_update.entry(p).or_default().insert(wid);
            }
        }

        // Poblar max-heap
        let mut heap: BinaryHeap<MergeCandidate> = BinaryHeap::with_capacity(pair_counts.len());
        for (&pair, &count) in &pair_counts {
            if count > 0 {
                heap.push(MergeCandidate { count, pair });
            }
        }

        let mut merges: FxHashMap<(u32, u32), u32> = FxHashMap::default();
        let mut merges_ordered: Vec<(u32, u32, u32)> = Vec::with_capacity(num_merges);
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.reserve(num_merges);

        let mut scratch: Vec<u32> = Vec::with_capacity(64);
        let mut changed_pairs: FxHashSet<(u32, u32)> = FxHashSet::default();

        for i in 0..num_merges {
            // Extraer el máximo real aplicando lazy refresh sobre el heap
            let best_pair = loop {
                let Some(cand) = heap.pop() else {
                    break None;
                };
                let cur = pair_counts.get(&cand.pair).copied().unwrap_or(0);
                if cur <= 0 {
                    continue;
                }
                if cur != cand.count {
                    heap.push(MergeCandidate {
                        count: cur,
                        pair: cand.pair,
                    });
                    continue;
                }
                break Some(cand.pair);
            };

            let Some((a, b)) = best_pair else {
                break;
            };

            let new_id = (256 + i) as u32;
            merges.insert((a, b), new_id);
            merges_ordered.push((a, b, new_id));

            let mut new_bytes =
                Vec::with_capacity(vocab[a as usize].len() + vocab[b as usize].len());
            new_bytes.extend_from_slice(&vocab[a as usize]);
            new_bytes.extend_from_slice(&vocab[b as usize]);
            vocab.push(new_bytes);

            // Actualizar incrementalmente solo las palabras que contenían (a, b)
            changed_pairs.clear();
            if let Some(wids) = where_to_update.remove(&(a, b)) {
                for wid in wids {
                    let w = &mut words[wid];
                    if !contains_pair(&w.ids, a, b) {
                        continue;
                    }
                    let w_count = w.count;

                    // Restar todos los pares viejos de esta palabra
                    for pair in w.ids.windows(2) {
                        let p = (pair[0], pair[1]);
                        if let Some(c) = pair_counts.get_mut(&p) {
                            *c -= w_count;
                        }
                        changed_pairs.insert(p);
                    }

                    // Aplicar merge (a, b) -> new_id
                    merge_into(&w.ids, a, b, new_id, &mut scratch);
                    std::mem::swap(&mut w.ids, &mut scratch);

                    // Sumar todos los pares nuevos de esta palabra e indexarlos
                    for pair in w.ids.windows(2) {
                        let p = (pair[0], pair[1]);
                        *pair_counts.entry(p).or_insert(0) += w_count;
                        where_to_update.entry(p).or_default().insert(wid);
                        changed_pairs.insert(p);
                    }
                }
            }

            // Re-insertar en el heap solo los pares cuyo conteo cambió
            for &p in &changed_pairs {
                let c = pair_counts.get(&p).copied().unwrap_or(0);
                if c > 0 {
                    heap.push(MergeCandidate { count: c, pair: p });
                } else {
                    pair_counts.remove(&p);
                }
            }
        }

        let final_len: u64 = words
            .iter()
            .map(|w| w.ids.len() as u64 * w.count as u64)
            .sum();

        self.compression_ratio = if orig_len > 0 {
            final_len as f64 / orig_len as f64
        } else {
            0.0
        };
        self.merges = merges;
        self.merges_ordered = merges_ordered;
        self.vocab = vocab;

        Ok(())
    }

    /// Encodea un chunk individual reutilizando dos buffers scratch.
    #[inline]
    fn encode_chunk_into(
        &self,
        chunk: &[u8],
        out: &mut Vec<u32>,
        buf1: &mut Vec<u32>,
        buf2: &mut Vec<u32>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if chunk.len() == 1 {
            out.push(u32::from(chunk[0]));
            return;
        }

        buf1.clear();
        buf1.extend(chunk.iter().map(|&b| u32::from(b)));

        while buf1.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pair = (0u32, 0u32);

            for w in buf1.windows(2) {
                let p = (w[0], w[1]);
                if let Some(&rank) = self.merges.get(&p) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pair = p;
                    }
                }
            }

            if best_rank == u32::MAX {
                break;
            }

            merge_into(buf1, best_pair.0, best_pair.1, best_rank, buf2);
            std::mem::swap(buf1, buf2);
        }

        out.extend_from_slice(buf1);
    }

    /// Encodea texto ignorando tokens especiales (solo pre-tokenización regex + BPE).
    pub fn encode_ordinary(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut buf1 = Vec::with_capacity(32);
        let mut buf2 = Vec::with_capacity(32);
        self.encode_ordinary_into(text, &mut out, &mut buf1, &mut buf2);
        out
    }

    #[inline]
    fn encode_ordinary_into(
        &self,
        text: &str,
        out: &mut Vec<u32>,
        buf1: &mut Vec<u32>,
        buf2: &mut Vec<u32>,
    ) {
        for m in self.compiled_pattern.find_iter(text) {
            self.encode_chunk_into(m.as_str().as_bytes(), out, buf1, buf2);
        }
    }

    /// Compila la regex auxiliar para tokens especiales permitidos (o `None` si no hay ninguno).
    fn build_special_regex(
        &self,
        allowed_special: Option<&HashSet<String>>,
    ) -> Option<(Regex, HashMap<&str, u32>)> {
        let allowed = allowed_special?;
        if allowed.is_empty() || self.special_tokens.is_empty() {
            return None;
        }

        let mut active: Vec<(&str, u32)> = self
            .special_tokens
            .iter()
            .filter(|(k, _)| allowed.contains(k.as_str()))
            .map(|(k, &v)| (k.as_str(), v))
            .collect();

        if active.is_empty() {
            return None;
        }

        // Más largos primero para evitar que un prefijo opaque un token más largo
        active.sort_unstable_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(b.0)));

        let pattern = active
            .iter()
            .map(|(k, _)| regex::escape(k))
            .collect::<Vec<_>>()
            .join("|");

        let re = Regex::new(&pattern).expect("regex::escape produce patrones siempre válidos");
        let map: HashMap<&str, u32> = active.into_iter().collect();
        Some((re, map))
    }

    fn encode_with_compiled_special(
        &self,
        text: &str,
        special: Option<&(Regex, HashMap<&str, u32>)>,
    ) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 2 + 4);
        let mut buf1 = Vec::with_capacity(32);
        let mut buf2 = Vec::with_capacity(32);

        match special {
            None => self.encode_ordinary_into(text, &mut out, &mut buf1, &mut buf2),
            Some((re, map)) => {
                let mut last = 0;
                for m in re.find_iter(text) {
                    if m.start() > last {
                        self.encode_ordinary_into(
                            &text[last..m.start()],
                            &mut out,
                            &mut buf1,
                            &mut buf2,
                        );
                    }
                    out.push(map[m.as_str()]);
                    last = m.end();
                }
                if last < text.len() {
                    self.encode_ordinary_into(&text[last..], &mut out, &mut buf1, &mut buf2);
                }
            }
        }
        out
    }

    /// Encodea texto con soporte opcional para tokens especiales permitidos.
    pub fn encode(&self, text: &str, allowed_special: Option<&HashSet<String>>) -> Vec<u32> {
        let special = self.build_special_regex(allowed_special);
        self.encode_with_compiled_special(text, special.as_ref())
    }

    /// Encodea un lote de textos en paralelo con Rayon.
    pub fn encode_batch<S: AsRef<str> + Sync>(
        &self,
        texts: &[S],
        allowed_special: Option<&HashSet<String>>,
    ) -> Vec<Vec<u32>> {
        let special = self.build_special_regex(allowed_special);
        texts
            .par_iter()
            .map(|t| self.encode_with_compiled_special(t.as_ref(), special.as_ref()))
            .collect()
    }

    /// Decodifica IDs a UTF-8 (`\u{FFFD}` en bytes inválidos; error en ID desconocido).
    pub fn decode(&self, ids: &[u32]) -> Result<String, BpeError> {
        let mut bytes = Vec::with_capacity(ids.len() * 3);
        for &id in ids {
            if let Some(b) = self.vocab.get(id as usize) {
                bytes.extend_from_slice(b);
            } else if let Some(s) = self.inverse_special_tokens.get(&id) {
                bytes.extend_from_slice(s.as_bytes());
            } else {
                return Err(BpeError::InvalidTokenId(id));
            }
        }
        Ok(String::from_utf8_lossy(&bytes).into_owned())
    }

    /// Guarda el tokenizador en JSON (formato 100% compatible con `lab/01_tokenizer/tokenizer.py`).
    pub fn save(&self, path: &Path) -> Result<(), BpeError> {
        let payload = SerializedTokenizer {
            pattern: self.pattern.clone(),
            special_tokens: self
                .special_tokens
                .iter()
                .map(|(k, &v)| (k.clone(), v))
                .collect(),
            merges: self
                .merges_ordered
                .iter()
                .map(|&(p0, p1, idx)| [p0, p1, idx])
                .collect(),
        };
        let file = File::create(path)?;
        let writer = BufWriter::new(file);
        serde_json::to_writer_pretty(writer, &payload)?;
        Ok(())
    }

    /// Carga un tokenizador desde JSON (entrenado en Rust o en `lab/01_tokenizer/tokenizer.py`).
    pub fn load(path: &Path) -> Result<Self, BpeError> {
        let file = File::open(path)?;
        let reader = BufReader::new(file);
        let data: SerializedTokenizer = serde_json::from_reader(reader)?;

        let mut tok = Self::new(Some(&data.pattern))?;

        let mut merges: FxHashMap<(u32, u32), u32> = FxHashMap::default();
        let mut merges_ordered: Vec<(u32, u32, u32)> = Vec::with_capacity(data.merges.len());
        let mut vocab: Vec<Vec<u8>> = (0u8..=255u8).map(|b| vec![b]).collect();
        vocab.reserve(data.merges.len());

        for [p0, p1, idx] in data.merges {
            let expected_idx = vocab.len() as u32;
            if idx != expected_idx {
                return Err(BpeError::InvalidMerge(format!(
                    "ID de merge no secuencial: esperado {expected_idx}, encontrado {idx}"
                )));
            }
            if (p0 as usize) >= vocab.len() || (p1 as usize) >= vocab.len() {
                return Err(BpeError::InvalidMerge(format!(
                    "padres ({p0}, {p1}) fuera de rango para vocab de tamaño {}",
                    vocab.len()
                )));
            }
            let mut merged =
                Vec::with_capacity(vocab[p0 as usize].len() + vocab[p1 as usize].len());
            merged.extend_from_slice(&vocab[p0 as usize]);
            merged.extend_from_slice(&vocab[p1 as usize]);
            vocab.push(merged);
            merges.insert((p0, p1), idx);
            merges_ordered.push((p0, p1, idx));
        }

        tok.merges = merges;
        tok.merges_ordered = merges_ordered;
        tok.vocab = vocab;
        tok.register_special_tokens(data.special_tokens.into_iter().collect())?;
        Ok(tok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_merge_into_overlaps() {
        let mut out = Vec::new();
        merge_into(&[98, 97, 110, 97, 110, 97], 97, 110, 256, &mut out);
        assert_eq!(out, vec![98, 256, 256, 97]);

        merge_into(&[1, 1, 1], 1, 1, 256, &mut out);
        assert_eq!(out, vec![256, 1]);

        merge_into(&[1, 1, 1, 1], 1, 1, 256, &mut out);
        assert_eq!(out, vec![256, 256]);

        merge_into(&[], 1, 1, 256, &mut out);
        assert!(out.is_empty());

        merge_into(&[42], 42, 42, 256, &mut out);
        assert_eq!(out, vec![42]);
    }

    #[test]
    fn test_train_encode_decode_roundtrip() {
        let sample = "En un lugar de la Mancha, de cuyo nombre no quiero acordarme, \
                      no ha mucho tiempo que vivía un hidalgo de los de lanza en astillero. \
                      ¿Cómo vivía? —dijo— ¡Rocinante! 1605\n"
            .repeat(10);

        let mut tok = BpeTokenizer::new(None).unwrap();
        tok.train(&sample, 300).unwrap();
        assert_eq!(tok.vocab.len(), 300);
        assert!(tok.compression_ratio > 0.0 && tok.compression_ratio < 0.7);

        let probe = "En un lugar de la Mancha, ¿cómo vivía? —dijo— 🚀 1605";
        let ids = tok.encode(probe, None);
        assert_eq!(tok.decode(&ids).unwrap(), probe);
    }

    #[test]
    fn test_special_tokens_and_batch() {
        let mut tok = BpeTokenizer::new(None).unwrap();
        tok.train("En un lugar de la Mancha, de la Mancha.", 270)
            .unwrap();
        tok.register_special_tokens(HashMap::from([
            ("<|endoftext|>".to_string(), 270),
            ("<|bos|>".to_string(), 271),
        ]))
        .unwrap();

        let allowed = HashSet::from(["<|endoftext|>".to_string(), "<|bos|>".to_string()]);
        let s = "<|bos|>Mancha,<|endoftext|>hidalgo?<|endoftext|>";
        let ids = tok.encode(s, Some(&allowed));

        assert_eq!(ids[0], 271);
        assert_eq!(*ids.last().unwrap(), 270);
        assert_eq!(tok.decode(&ids).unwrap(), s);

        // Pre-tokenización preservada entre especiales
        let mut expected = vec![271];
        expected.extend(tok.encode("Mancha,", None));
        expected.push(270);
        expected.extend(tok.encode("hidalgo?", None));
        expected.push(270);
        assert_eq!(ids, expected);

        // Batch paralelo coincide con encode individual
        let batch = vec![s.to_string(), "En un lugar".to_string()];
        let batch_ids = tok.encode_batch(&batch, Some(&allowed));
        assert_eq!(batch_ids[0], ids);
        assert_eq!(batch_ids[1], tok.encode("En un lugar", Some(&allowed)));
    }

    #[test]
    fn test_train_empty_and_invalid_vocab() {
        let mut tok = BpeTokenizer::new(None).unwrap();
        assert!(tok.train("hola", 200).is_err());

        tok.train("", 300).unwrap();
        assert_eq!(tok.vocab.len(), 256);
        assert_eq!(tok.compression_ratio, 0.0);
    }

    #[test]
    fn test_decode_invalid_utf8_and_unknown_id() {
        let tok = BpeTokenizer::new(None).unwrap();
        assert_eq!(tok.decode(&[195]).unwrap(), "\u{FFFD}");
        assert!(matches!(
            tok.decode(&[9999]),
            Err(BpeError::InvalidTokenId(9999))
        ));
    }

    #[test]
    fn test_special_tokens_validation() {
        let mut tok = BpeTokenizer::new(None).unwrap();
        tok.train(&"En un lugar de la Mancha ".repeat(50), 270)
            .unwrap();
        assert_eq!(tok.vocab.len(), 270);

        // ID que pisa un merge
        let err = tok.register_special_tokens(HashMap::from([("<|eot|>".to_string(), 260)]));
        assert!(matches!(err, Err(BpeError::InvalidSpecialToken(_))));
        // IDs duplicados
        let err = tok.register_special_tokens(HashMap::from([
            ("<|a|>".to_string(), 300),
            ("<|b|>".to_string(), 300),
        ]));
        assert!(matches!(err, Err(BpeError::InvalidSpecialToken(_))));
        // Un fallo no deja estado a medias
        assert!(tok.special_tokens.is_empty());

        tok.register_special_tokens(HashMap::from([("<|eot|>".to_string(), 270)]))
            .unwrap();
        // Reentrenar con un vocab que se comería al especial debe fallar
        assert!(matches!(
            tok.train("hola", 300),
            Err(BpeError::InvalidSpecialToken(_))
        ));
    }

    #[test]
    fn test_vocab_size_counts_gap_before_special() {
        let mut tok = BpeTokenizer::new(None).unwrap();
        tok.train("ab", 300).unwrap(); // solo 1 merge posible
        assert_eq!(tok.vocab.len(), 257);
        tok.register_special_tokens(HashMap::from([("<|eot|>".to_string(), 299)]))
            .unwrap();
        assert_eq!(tok.vocab_size(), 300);
    }

    #[test]
    fn test_deterministic_training() {
        let docs = vec![
            "En un lugar de la Mancha, de cuyo nombre no quiero acordarme.",
            "¿Y teniendo yo más alma, tengo menos libertad?",
            "En un lugar de la Mancha vivía un hidalgo de los de lanza.",
        ];
        let mut t1 = BpeTokenizer::new(None).unwrap();
        let mut t2 = BpeTokenizer::new(None).unwrap();
        t1.train_from_texts(&docs, 290).unwrap();
        t2.train_from_texts(&docs, 290).unwrap();
        assert_eq!(t1.merges_ordered, t2.merges_ordered);
        assert_eq!(t1.vocab, t2.vocab);
    }
}
