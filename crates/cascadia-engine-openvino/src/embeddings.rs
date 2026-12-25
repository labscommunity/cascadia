//! `/v1/embeddings` on OpenVINO GenAI's `TextEmbeddingPipeline`.

use std::collections::VecDeque;
use std::path::Path;

use async_trait::async_trait;
use cascadia_engine::{Builder, Engine, EngineError, EngineResult, LoadStream};
pub use cascadia_ov_genai_shim::Pooling;
use cascadia_ov_genai_shim::{Error as OvError, PluginConfig, TextEmbedder};
use cascadia_types::{Chunk, GenerationTask, LoadProgress, PeerLayout, ShardSpec, TaskId};
use futures::stream;

use crate::genai::{map_ov_err, prompt_over_limit};

/// Tokens in one engine call, padding included. GenAI pads every text to the
/// longest one, so 32 texts beside one of 8192 tokens would take many GB.
const BATCH_TOKENS: u32 = 16 * 1024;

/// Loads an embedding model exported for OpenVINO (`openvino_model.xml` plus
/// tokenizer IRs, as `optimum-cli export openvino --task feature-extraction`
/// writes them).
pub struct OvEmbeddingBuilder {
    model_path: String,
    device: String,
    pooling: Option<Pooling>,
    plugin: PluginConfig,
    loaded: Option<OvEmbeddingEngine>,
}

impl OvEmbeddingBuilder {
    /// `pooling` `None` reads it from the model's `1_Pooling/config.json`.
    pub fn new(
        model_path: impl Into<String>,
        device: impl Into<String>,
        pooling: Option<Pooling>,
        properties: Vec<(String, String)>,
    ) -> Self {
        Self {
            model_path: model_path.into(),
            device: device.into(),
            pooling,
            plugin: PluginConfig {
                entries: properties,
            },
            loaded: None,
        }
    }
}

#[async_trait]
impl Builder for OvEmbeddingBuilder {
    async fn connect(&mut self, peers: PeerLayout) -> EngineResult<()> {
        if peers.upstream.is_some() || peers.downstream.is_some() {
            return Err(EngineError::PeerRejected(
                "embeddings run on a single stage; do not configure peers".into(),
            ));
        }
        Ok(())
    }

    async fn load(&mut self, shard: ShardSpec) -> EngineResult<LoadStream> {
        if !(shard.is_first_stage && shard.is_last_stage) {
            return Err(EngineError::ShardRejected(
                "embeddings require --total 1".into(),
            ));
        }
        // NPU pipelines have a fixed length and cut a longer text silently.
        if self.device.trim().to_ascii_uppercase().starts_with("NPU") {
            return Err(EngineError::InvalidConfig(
                "embeddings run on CPU or GPU, not on NPU".into(),
            ));
        }
        let dir = Path::new(&self.model_path);
        for file in ["openvino_model.xml", "openvino_tokenizer.xml"] {
            if !dir.join(file).is_file() {
                return Err(EngineError::InvalidConfig(format!(
                    "{file} missing from {}. Export the model with \
                     `optimum-cli export openvino --task feature-extraction`",
                    self.model_path
                )));
            }
        }
        // GenAI stops at pooling and normalizing.
        match has_dense_layer(dir) {
            Some(false) => {}
            Some(true) => {
                return Err(EngineError::InvalidConfig(format!(
                    "{} has a dense layer after its pooling, which is not supported",
                    self.model_path
                )))
            }
            None => tracing::warn!(
                model = %self.model_path,
                "no modules.json, so a dense layer after the pooling would go unnoticed and \
                 give wrong vectors; copy the file from the original model to have it checked"
            ),
        }
        // The wrong pooling gives plausible but useless vectors, so never guess.
        let Some(pooling) = self.pooling.or_else(|| pooling_of(dir)) else {
            return Err(EngineError::InvalidConfig(format!(
                "{} does not say how the model pools its token vectors (no usable \
                 1_Pooling/config.json). Set the pooling its model card names \
                 (--embedding-pooling cls, mean or last)",
                self.model_path
            )));
        };
        let window = window_of(dir);
        tracing::info!(model = %self.model_path, ?pooling, ?window, "loading embedding model");
        let mut pipe = TextEmbedder::new(&self.model_path, &self.device, pooling, &self.plugin)
            .map_err(map_ov_err)?;
        if cuts_texts(&mut pipe, window).map_err(map_ov_err)? {
            return Err(EngineError::InvalidConfig(format!(
                "the tokenizer in {} cuts long texts itself, so nobody would notice the cut. \
                 Convert it again without a maximum length",
                self.model_path
            )));
        }
        self.loaded = Some(OvEmbeddingEngine {
            pipe: Box::new(pipe),
            window,
            pending: VecDeque::new(),
        });
        Ok(Box::pin(stream::iter([LoadProgress::ready()])))
    }

    fn build(self: Box<Self>) -> EngineResult<Box<dyn Engine>> {
        Ok(Box::new(self.loaded.ok_or(EngineError::NotLoaded)?))
    }
}

fn read_json(path: &Path) -> Option<serde_json::Value> {
    serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()
}

/// Whether the model projects its pooled vector. An `optimum-cli` export has no
/// `modules.json` to say so (`None`), but EmbeddingGemma is known by its type.
fn has_dense_layer(dir: &Path) -> Option<bool> {
    let Some(modules) = read_json(&dir.join("modules.json")) else {
        let gemma = model_type(&read_json(&dir.join("config.json"))?) == "gemma3_text";
        return gemma.then_some(true);
    };
    let mut modules = modules.as_array().into_iter().flatten();
    Some(modules.any(|m| m["type"].as_str().is_some_and(|t| t.ends_with(".Dense"))))
}

fn model_type(config: &serde_json::Value) -> &str {
    config["model_type"].as_str().unwrap_or_default()
}

/// Whether the tokenizer has a maximum length that cannot be switched off (a
/// converted SentencePiece one can): twice the text gives no more tokens.
fn cuts_texts(pipe: &mut dyn EmbedPipe, window: Option<u32>) -> Result<bool, OvError> {
    let mut tokens = |words: usize| pipe.count_tokens(&"a ".repeat(words)).map(|(n, _)| n);
    let words = window.unwrap_or(8192) as usize + 8;
    Ok(tokens(2 * words)? <= tokens(words)?)
}

/// The pooling the model's sentence-transformers files state, if it is exactly
/// one that GenAI has.
fn pooling_of(dir: &Path) -> Option<Pooling> {
    let config = read_json(&dir.join("1_Pooling").join("config.json"))?;
    let mut modes = config
        .as_object()?
        .iter()
        .filter(|(k, v)| k.starts_with("pooling_mode_") && v.as_bool() == Some(true))
        .map(|(k, _)| k.as_str());
    let pooling = match modes.next()? {
        "pooling_mode_cls_token" => Pooling::Cls,
        "pooling_mode_mean_tokens" => Pooling::Mean,
        "pooling_mode_lasttoken" => Pooling::LastToken,
        _ => return None,
    };
    modes.next().is_none().then_some(pooling)
}

/// The most tokens the model takes: the lower of its position table and its
/// tokenizer's limit. RoBERTa-type models use the first rows of that table for
/// padding (8192 of bge-m3's 8194 are left).
fn window_of(dir: &Path) -> Option<u32> {
    let positions = read_json(&dir.join("config.json")).and_then(|c| {
        let rows = cascadia_types::context_window_of(&c)?;
        let offset = ["roberta", "camembert", "mpnet", "data2vec-text"]
            .iter()
            .any(|t| model_type(&c).contains(t))
            .then(|| c["pad_token_id"].as_u64().unwrap_or(1) as u32 + 1);
        Some(rows.saturating_sub(offset.unwrap_or(0)))
    });
    let tokenizer = read_json(&dir.join("tokenizer_config.json"))
        .and_then(|c| u32::try_from(c.get("model_max_length")?.as_u64()?).ok())
        .filter(|&n| n > 0);
    match (positions, tokenizer) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    }
}

/// Test seam over [`TextEmbedder`].
trait EmbedPipe: Send {
    /// The text's tokens, and how many of them `embed` keeps.
    fn count_tokens(&mut self, text: &str) -> Result<(u32, u32), OvError>;
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, OvError>;
}

impl EmbedPipe for TextEmbedder {
    fn count_tokens(&mut self, text: &str) -> Result<(u32, u32), OvError> {
        TextEmbedder::count_tokens(self, text)
    }
    fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, OvError> {
        TextEmbedder::embed(self, texts)
    }
}

pub struct OvEmbeddingEngine {
    pipe: Box<dyn EmbedPipe>,
    window: Option<u32>,
    /// Queued tasks with their texts and each text's token count.
    pending: VecDeque<(TaskId, Vec<String>, Vec<u32>)>,
}

impl OvEmbeddingEngine {
    /// Embeds `texts` in calls of at most [`BATCH_TOKENS`], or one text.
    fn embed(&mut self, texts: &[String], tokens: &[u32]) -> Result<Vec<Vec<f32>>, OvError> {
        let mut vectors = Vec::with_capacity(texts.len());
        while vectors.len() < texts.len() {
            let start = vectors.len();
            let mut longest = 0;
            let fits = tokens[start..]
                .iter()
                .zip(1u32..)
                .take_while(|(&n, count)| {
                    longest = n.max(longest);
                    longest.saturating_mul(*count) <= BATCH_TOKENS
                });
            let end = start + fits.count().max(1);
            vectors.extend(self.pipe.embed(&texts[start..end])?);
        }
        Ok(vectors)
    }
}

impl Engine for OvEmbeddingEngine {
    fn warmup(&mut self) {
        if let Err(error) = self.pipe.embed(&["warmup".into()]) {
            tracing::warn!(%error, "embedding warmup failed");
        }
    }

    fn submit(&mut self, task: GenerationTask) -> EngineResult<()> {
        let Some(texts) = task.embedding else {
            return Err(EngineError::Backend(
                "this model only serves embeddings".into(),
            ));
        };
        if self.pending.len() >= crate::dist_spec::MAX_PENDING_TASKS {
            return Err(EngineError::QueueFull {
                queued: self.pending.len(),
                cap: crate::dist_spec::MAX_PENDING_TASKS,
            });
        }
        let mut tokens = Vec::with_capacity(texts.len());
        for text in &texts {
            let (n, kept) = self.pipe.count_tokens(text).map_err(map_ov_err)?;
            // Spaces, for a tokenizer that adds no special tokens.
            if n == 0 {
                return Err(EngineError::InvalidConfig(
                    "a text has no tokens for this model".into(),
                ));
            }
            let limit = if kept < n { Some(kept) } else { self.window };
            if let Some(message) = prompt_over_limit(n, limit.unwrap_or(0)) {
                return Err(EngineError::PromptTooLong(message));
            }
            tokens.push(n);
        }
        self.pending.push_back((task.task_id, texts, tokens));
        Ok(())
    }

    fn cancel(&mut self, task_id: &TaskId) {
        self.pending.retain(|(id, ..)| id != task_id);
    }

    fn step(&mut self) -> EngineResult<Vec<(TaskId, Chunk)>> {
        let Some((id, texts, tokens)) = self.pending.pop_front() else {
            return Ok(Vec::new());
        };
        let chunk = match self.embed(&texts, &tokens) {
            Ok(vectors) => {
                let mut chunk =
                    Chunk::final_marker(id.clone(), "").with_prompt_tokens(tokens.iter().sum());
                chunk.embeddings = Some(vectors);
                chunk
            }
            Err(error) => {
                tracing::warn!(task = %id, %error, "embedding failed");
                Chunk::error(id.clone(), error.to_string())
            }
        };
        Ok(vec![(id, chunk)])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A model directory with these files.
    fn model(files: &[(&str, &str)]) -> tempfile::TempDir {
        let dir = tempfile::tempdir().unwrap();
        for (name, text) in files {
            let path = dir.path().join(name);
            std::fs::create_dir_all(path.parent().unwrap()).unwrap();
            std::fs::write(path, text).unwrap();
        }
        dir
    }

    #[test]
    fn pooling_is_read_only_when_the_model_states_one_genai_has() {
        for (config, pooling) in [
            (
                r#"{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": false}"#,
                Some(Pooling::Cls),
            ),
            (
                r#"{"word_embedding_dimension": 384, "pooling_mode_mean_tokens": true, "include_prompt": true}"#,
                Some(Pooling::Mean),
            ),
            (
                r#"{"pooling_mode_lasttoken": true}"#,
                Some(Pooling::LastToken),
            ),
            (r#"{"pooling_mode_max_tokens": true}"#, None),
            (
                r#"{"pooling_mode_cls_token": true, "pooling_mode_mean_tokens": true}"#,
                None,
            ),
            ("{}", None),
        ] {
            let dir = model(&[("1_Pooling/config.json", config)]);
            assert_eq!(pooling_of(dir.path()), pooling, "{config}");
        }
        assert_eq!(pooling_of(model(&[]).path()), None);
    }

    #[test]
    fn the_window_is_the_lower_of_the_models_and_its_tokenizers() {
        let positions = ("config.json", r#"{"max_position_embeddings": 8194}"#);
        for (files, window) in [
            (
                vec![
                    positions,
                    ("tokenizer_config.json", r#"{"model_max_length": 8192}"#),
                ],
                Some(8192),
            ),
            // transformers' "no limit" value.
            (
                vec![
                    positions,
                    (
                        "tokenizer_config.json",
                        r#"{"model_max_length": 1000000000000000019884624838656}"#,
                    ),
                ],
                Some(8194),
            ),
            (vec![positions], Some(8194)),
            (
                vec![(
                    "config.json",
                    r#"{"model_type": "xlm-roberta", "pad_token_id": 1, "max_position_embeddings": 514}"#,
                )],
                Some(512),
            ),
            (vec![], None),
        ] {
            assert_eq!(window_of(model(&files).path()), window, "{files:?}");
        }
    }

    #[tokio::test]
    async fn load_refuses_what_would_give_wrong_vectors() {
        let files = [("openvino_model.xml", ""), ("openvino_tokenizer.xml", "")];
        let dir = model(&files);
        let load = |device: &'static str, dir: &Path| {
            let path = dir.to_str().unwrap().to_owned();
            async move {
                let mut b = OvEmbeddingBuilder::new(path, device, None, Vec::new());
                let loaded = b.load(ShardSpec::single_stage("m", device)).await;
                loaded.err().expect("refused").to_string()
            }
        };
        assert!(load("NPU", dir.path()).await.contains("not on NPU"));
        assert!(load("CPU", dir.path())
            .await
            .contains("--embedding-pooling"));
        let dense = r#"[{"type": "sentence_transformers.models.Pooling"},
                       {"type": "sentence_transformers.models.Dense"}]"#;
        let dir = model(&[files[0], files[1], ("modules.json", dense)]);
        assert!(load("CPU", dir.path()).await.contains("dense layer"));
        // As `optimum-cli` exports EmbeddingGemma: no modules.json.
        let gemma = ("config.json", r#"{"model_type": "gemma3_text"}"#);
        let dir = model(&[files[0], files[1], gemma]);
        assert!(load("CPU", dir.path()).await.contains("dense layer"));
        let empty = model(&[]);
        assert!(load("CPU", empty.path())
            .await
            .contains("openvino_model.xml missing"));
    }

    /// A word is a token and the first `.0` are kept; a vector is the text's
    /// length and how many texts were embedded with it.
    struct Words(u32);
    impl EmbedPipe for Words {
        fn count_tokens(&mut self, text: &str) -> Result<(u32, u32), OvError> {
            let n = text.split_whitespace().count() as u32;
            Ok((n, n.min(self.0)))
        }
        fn embed(&mut self, texts: &[String]) -> Result<Vec<Vec<f32>>, OvError> {
            let with = texts.len() as f32;
            Ok(texts.iter().map(|t| vec![t.len() as f32, with]).collect())
        }
    }

    fn task(id: &str, texts: &[&str]) -> GenerationTask {
        let mut task = GenerationTask::new(id, "");
        task.embedding = Some(texts.iter().map(|t| t.to_string()).collect());
        task
    }

    #[test]
    fn a_task_is_embedded_in_order_and_an_overlong_text_is_refused() {
        let engine = |kept, window| OvEmbeddingEngine {
            pipe: Box::new(Words(kept)),
            window,
            pending: VecDeque::new(),
        };
        // Over the stated window, or cut by a tokenizer whose files state none.
        for mut engine in [engine(9, Some(3)), engine(3, None)] {
            let refused = engine.submit(task("long", &["a", "a b c d"])).unwrap_err();
            assert!(
                matches!(&refused, EngineError::PromptTooLong(m)
                    if m.contains("4 tokens") && m.ends_with("at most 3")),
                "{refused}"
            );
        }
        let mut engine = engine(9, Some(3));
        let refused = engine.submit(task("spaces", &["  "])).unwrap_err();
        assert!(matches!(refused, EngineError::InvalidConfig(_)));
        assert!(engine.submit(GenerationTask::new("chat", "hi")).is_err());
        engine.submit(task("gone", &["x"])).unwrap();
        engine.submit(task("kept", &["a b c", "z"])).unwrap();
        engine.cancel(&"gone".into());

        let done = engine.step().unwrap();
        let [(id, chunk)] = done.as_slice() else {
            panic!("{done:?}")
        };
        assert_eq!(id, &TaskId::from("kept"));
        assert!(chunk.is_final);
        assert_eq!(chunk.embeddings, Some(vec![vec![5.0, 2.0], vec![1.0, 2.0]]));
        assert_eq!(chunk.prompt_tokens, Some(4));
        assert!(engine.step().unwrap().is_empty());
    }

    #[test]
    fn a_long_text_does_not_pad_its_neighbours_past_the_batch_limit() {
        let mut engine = OvEmbeddingEngine {
            pipe: Box::new(Words(u32::MAX)),
            window: None,
            pending: VecDeque::new(),
        };
        let half = "a ".repeat(BATCH_TOKENS as usize / 2);
        let over = "a ".repeat(BATCH_TOKENS as usize + 1);
        engine
            .submit(task("t", &["b", &half, "c", &over, "d"]))
            .unwrap();
        let (_, chunk) = engine.step().unwrap().remove(0);
        let with: Vec<f32> = chunk.embeddings.unwrap().iter().map(|v| v[1]).collect();
        assert_eq!(with, [2.0, 2.0, 1.0, 1.0, 1.0]);
        assert_eq!(
            chunk.prompt_tokens,
            Some(BATCH_TOKENS / 2 + BATCH_TOKENS + 4)
        );
    }

    #[test]
    fn a_tokenizer_that_always_cuts_is_found() {
        /// No switch turns its limit off, as in a SentencePiece conversion.
        struct Cut(u32);
        impl EmbedPipe for Cut {
            fn count_tokens(&mut self, text: &str) -> Result<(u32, u32), OvError> {
                let n = (text.split_whitespace().count() as u32).min(self.0);
                Ok((n, n))
            }
            fn embed(&mut self, _: &[String]) -> Result<Vec<Vec<f32>>, OvError> {
                unreachable!()
            }
        }
        for window in [Some(512), None] {
            assert!(cuts_texts(&mut Cut(512), window).unwrap());
            assert!(!cuts_texts(&mut Words(512), window).unwrap());
        }
    }
}
