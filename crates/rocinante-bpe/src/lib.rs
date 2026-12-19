//! Bindings PyO3 para el motor BPE `rocinante-bpe`.

pub mod bpe;

pub use bpe::{BpeError, BpeTokenizer, DEFAULT_PATTERN};

#[cfg(feature = "python")]
mod py_bindings {
    use std::collections::{HashMap, HashSet};
    use std::path::PathBuf;

    use pyo3::exceptions::{PyIOError, PyValueError};
    use pyo3::prelude::*;
    use pyo3::types::{PyBytes, PyDict, PyType};

    use crate::bpe::{BpeError, BpeTokenizer, DEFAULT_PATTERN};

    fn to_py_err(err: BpeError) -> PyErr {
        match err {
            BpeError::Io(e) => PyIOError::new_err(e.to_string()),
            other => PyValueError::new_err(other.to_string()),
        }
    }

    #[pyclass(name = "Tokenizer")]
    pub struct PyTokenizer {
        inner: BpeTokenizer,
    }

    #[pymethods]
    impl PyTokenizer {
        #[new]
        #[pyo3(signature = (pattern = DEFAULT_PATTERN))]
        fn new(pattern: &str) -> PyResult<Self> {
            let inner = BpeTokenizer::new(Some(pattern)).map_err(to_py_err)?;
            Ok(Self { inner })
        }

        #[getter]
        fn pattern(&self) -> &str {
            &self.inner.pattern
        }

        #[getter]
        fn compression_ratio(&self) -> f64 {
            self.inner.compression_ratio
        }

        #[getter]
        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        #[getter]
        fn merges(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
            let dict = PyDict::new(py);
            for &(p0, p1, idx) in &self.inner.merges_ordered {
                dict.set_item((p0, p1), idx)?;
            }
            Ok(dict.unbind())
        }

        #[getter]
        fn vocab(&self, py: Python<'_>) -> PyResult<Py<PyDict>> {
            let dict = PyDict::new(py);
            for (idx, bytes) in self.inner.vocab.iter().enumerate() {
                dict.set_item(idx, PyBytes::new(py, bytes))?;
            }
            Ok(dict.unbind())
        }

        #[getter]
        fn special_tokens(&self) -> HashMap<String, u32> {
            self.inner.special_tokens.clone()
        }

        #[getter]
        fn inverse_special_tokens(&self) -> HashMap<u32, String> {
            self.inner.inverse_special_tokens.clone()
        }

        fn train(&mut self, py: Python<'_>, text: &str, vocab_size: usize) -> PyResult<()> {
            py.allow_threads(|| self.inner.train(text, vocab_size))
                .map_err(to_py_err)
        }

        fn train_from_texts(
            &mut self,
            py: Python<'_>,
            texts: Vec<String>,
            vocab_size: usize,
        ) -> PyResult<()> {
            py.allow_threads(|| self.inner.train_from_texts(&texts, vocab_size))
                .map_err(to_py_err)
        }

        #[pyo3(signature = (path, vocab_size, text_field = "text"))]
        fn train_from_jsonl(
            &mut self,
            py: Python<'_>,
            path: PathBuf,
            vocab_size: usize,
            text_field: &str,
        ) -> PyResult<()> {
            py.allow_threads(|| self.inner.train_from_jsonl(&path, vocab_size, text_field))
                .map_err(to_py_err)
        }

        fn register_special_tokens(
            &mut self,
            special_tokens: HashMap<String, u32>,
        ) -> PyResult<()> {
            self.inner
                .register_special_tokens(special_tokens)
                .map_err(to_py_err)
        }

        fn encode_ordinary(&self, py: Python<'_>, text: &str) -> Vec<u32> {
            py.allow_threads(|| self.inner.encode_ordinary(text))
        }

        #[pyo3(signature = (text, allowed_special = None))]
        fn encode(
            &self,
            py: Python<'_>,
            text: &str,
            allowed_special: Option<HashSet<String>>,
        ) -> Vec<u32> {
            py.allow_threads(|| self.inner.encode(text, allowed_special.as_ref()))
        }

        #[pyo3(signature = (texts, allowed_special = None))]
        fn encode_batch(
            &self,
            py: Python<'_>,
            texts: Vec<String>,
            allowed_special: Option<HashSet<String>>,
        ) -> Vec<Vec<u32>> {
            py.allow_threads(|| self.inner.encode_batch(&texts, allowed_special.as_ref()))
        }

        fn decode(&self, py: Python<'_>, ids: Vec<u32>) -> PyResult<String> {
            py.allow_threads(|| self.inner.decode(&ids))
                .map_err(to_py_err)
        }

        fn save(&self, py: Python<'_>, path: PathBuf) -> PyResult<()> {
            py.allow_threads(|| self.inner.save(&path))
                .map_err(to_py_err)
        }

        #[classmethod]
        fn load(_cls: &Bound<'_, PyType>, py: Python<'_>, path: PathBuf) -> PyResult<Self> {
            let inner = py
                .allow_threads(|| BpeTokenizer::load(&path))
                .map_err(to_py_err)?;
            Ok(Self { inner })
        }

        fn __repr__(&self) -> String {
            format!(
                "Tokenizer(vocab_size={}, merges={}, special_tokens={})",
                self.inner.vocab_size(),
                self.inner.merges_ordered.len(),
                self.inner.special_tokens.len()
            )
        }
    }

    #[pymodule]
    fn _rocinante_bpe(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("DEFAULT_PATTERN", DEFAULT_PATTERN)?;
        m.add_class::<PyTokenizer>()?;
        Ok(())
    }
}
