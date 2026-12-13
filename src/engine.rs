//! The model lives on one thread and answers one request at a time.
//!
//! Qwen4 is a hybrid model: its attention cache can be cut at any position, but its recurrent
//! state cannot be rewound. So we save that state ("checkpoints") at message boundaries. A
//! follow-up request then only processes what changed instead of the whole conversation.

use std::ffi::CString;
use std::hash::{DefaultHasher, Hash, Hasher};
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::pin::pin;
use std::sync::Arc;
use std::time::Instant;

use anyhow::{bail, Context as _, Result};
use llama_cpp_2::context::params::{KvCacheType, LlamaContextParams, LlamaContextType};
use llama_cpp_2::context::LlamaContext;
use llama_cpp_2::llama_backend::LlamaBackend;
use llama_cpp_2::llama_batch::LlamaBatch;
use llama_cpp_2::model::params::LlamaModelParams;
use llama_cpp_2::model::LlamaModel;
use llama_cpp_2::mtmd::{
    mtmd_default_marker, MtmdBitmap, MtmdContext, MtmdContextParams, MtmdInputChunks, MtmdInputText,
};
use llama_cpp_2::sampling::LlamaSampler;
use llama_cpp_2::speculative::{MtpSpeculative, MtpSpeculativeParams};
use llama_cpp_2::token::LlamaToken;
use llama_cpp_2::{
    list_llama_ggml_backend_devices, LlamaBackendDeviceType, LlamaStateSeqFlags, SeqState,
};
use tokio::sync::{mpsc, oneshot};

const N_BATCH: usize = 2048;
const N_UBATCH: u32 = 512;
const MAX_CHECKPOINTS: usize = 12;
/// Larger images are scaled down to this many tokens, to save context.
const IMAGE_MAX_TOKENS: i32 = 1024;
/// GPU memory to leave free after loading. CUDA and the MTP predictor allocate more once work
/// starts (about 1.1 GiB with MTP and a long prompt), and llama.cpp aborts the process if that fails.
const GPU_HEADROOM_MTP: usize = 1792 * 1024 * 1024;
const GPU_HEADROOM_PLAIN: usize = 384 * 1024 * 1024;

#[derive(Clone)]
pub struct Config {
    pub model: PathBuf,
    pub ctx: u32,
    pub cpu_moe: u32,
    pub threads: i32,
    /// Tokens the built-in MTP predictor guesses per step; 0 turns it off.
    pub mtp: u32,
    /// Store the attention cache in 8 bits, which takes half the memory.
    pub kv_q8: bool,
    /// Image projector file; without it only text is accepted.
    pub mmproj: Option<PathBuf>,
    pub mmproj_gpu: bool,
}

/// One piece of a rendered prompt.
pub enum Part {
    Text(String),
    Image(Arc<[u8]>),
}

pub struct Sampling {
    pub temperature: f32,
    pub top_k: i32,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub frequency_penalty: f32,
    pub presence_penalty: f32,
    pub seed: u32,
}

pub struct Job {
    pub prompt: Vec<Part>,
    pub sampling: Sampling,
    pub max_tokens: Option<usize>,
    pub events: mpsc::UnboundedSender<Event>,
}

#[derive(Debug, Clone, Default)]
pub struct Stats {
    pub prompt_tokens: usize,
    pub cached_tokens: usize,
    pub completion_tokens: usize,
    pub prompt_seconds: f64,
    pub generation_seconds: f64,
    pub drafted: usize,
    pub draft_accepted: usize,
}

#[derive(Debug)]
pub enum Event {
    /// The prompt fits and is being processed.
    Started {
        prompt_tokens: usize,
        cached_tokens: usize,
    },
    /// Raw model text, special tags included.
    Text(String),
    Done {
        stats: Stats,
        truncated: bool,
    },
    ContextOverflow {
        prompt_tokens: usize,
        ctx: usize,
    },
    Error(String),
}

pub struct Info {
    pub chat_template: String,
    pub cpu_moe: u32,
}

/// Loads the model on a new thread and returns a queue for requests.
pub async fn start(config: Config) -> Result<(mpsc::Sender<Job>, Info)> {
    let (ready_tx, ready_rx) = oneshot::channel();
    let (job_tx, job_rx) = mpsc::channel(32);
    std::thread::Builder::new()
        .name("engine".into())
        .spawn(move || run(config, ready_tx, job_rx))?;
    let info = ready_rx
        .await
        .context("the engine stopped while loading")??;
    Ok((job_tx, info))
}

fn run(config: Config, ready: oneshot::Sender<Result<Info>>, mut jobs: mpsc::Receiver<Job>) {
    let loaded = LlamaBackend::init()
        .map_err(anyhow::Error::from)
        .and_then(|backend| load(&backend, &config).map(|(m, n)| (backend, m, n)));
    let (backend, model, cpu_moe) = match loaded {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let setup = (|| -> Result<(Runtime<'_>, Option<MtmdContext>, String)> {
        let template = model.chat_template(None)?.to_string()?;
        let vision = load_vision(&model, &config)?;
        Ok((Runtime::new(&backend, &model, &config)?, vision, template))
    })();
    let (runtime, vision, chat_template) = match setup {
        Ok(v) => v,
        Err(e) => {
            let _ = ready.send(Err(e));
            return;
        }
    };
    let mut session = Session {
        model: &model,
        runtime,
        vision,
        config,
        cached: Vec::new(),
        checkpoints: Vec::new(),
    };
    let _ = ready.send(Ok(Info {
        chat_template,
        cpu_moe,
    }));

    while let Some(job) = jobs.blocking_recv() {
        if job.events.is_closed() {
            continue;
        }
        if let Err(e) = session.handle(&job) {
            // The cache may be half written after an error, so start clean next time.
            session.forget();
            let _ = job.events.send(Event::Error(format!("{e:#}")));
        }
    }
}

/// Loads the model, keeping more expert weights in RAM until everything fits on the GPU.
fn load(backend: &LlamaBackend, config: &Config) -> Result<(LlamaModel, u32)> {
    let mut cpu_moe = config.cpu_moe;
    loop {
        eprintln!("Loading model with the experts of {cpu_moe} layers in RAM...");
        let attempt = load_model(backend, config, cpu_moe).and_then(|model| {
            // Contexts allocate the rest of the GPU memory, so try them before committing.
            let runtime = Runtime::new(backend, &model, config)?;
            let free = gpu_free_memory();
            drop(runtime);
            let headroom = if config.mtp > 0 {
                GPU_HEADROOM_MTP
            } else {
                GPU_HEADROOM_PLAIN
            };
            match free {
                Some(free) if free < headroom => {
                    bail!(
                        "only {} MiB of GPU memory would be left",
                        free / (1024 * 1024)
                    )
                }
                _ => Ok(model),
            }
        });
        match attempt {
            Ok(model) => return Ok((model, cpu_moe)),
            Err(e) if cpu_moe < 41 => {
                eprintln!("Did not fit ({e:#}); moving more to RAM.");
                cpu_moe = (cpu_moe + 2).min(41);
            }
            Err(e) => return Err(e.context("could not load the model; try a smaller --ctx")),
        }
    }
}

fn load_vision(model: &LlamaModel, config: &Config) -> Result<Option<MtmdContext>> {
    let Some(path) = &config.mmproj else {
        return Ok(None);
    };
    let params = MtmdContextParams {
        use_gpu: config.mmproj_gpu,
        print_timings: false,
        n_threads: config.threads,
        image_max_tokens: IMAGE_MAX_TOKENS,
        ..Default::default()
    };
    let path = path.to_str().context("the mmproj path is not UTF-8")?;
    let vision = MtmdContext::init_from_file(path, model, &params)
        .context("could not load the image projector")?;
    Ok(Some(vision))
}

fn gpu_free_memory() -> Option<usize> {
    list_llama_ggml_backend_devices()
        .into_iter()
        .find(|device| matches!(device.device_type, LlamaBackendDeviceType::Gpu))
        .map(|device| device.memory_free)
}

fn load_model(backend: &LlamaBackend, config: &Config, cpu_moe: u32) -> Result<LlamaModel> {
    let layers: Vec<String> = (0..cpu_moe).map(|i| i.to_string()).collect();
    let pattern = CString::new(format!(
        r"blk\.({})\.ffn_(up|down|gate)_exps",
        layers.join("|")
    ))?;
    let mut params = pin!(LlamaModelParams::default()
        .with_n_gpu_layers(999)
        .with_load_mtp(config.mtp > 0));
    if cpu_moe > 0 {
        params.as_mut().add_cpu_buft_override(&pattern);
    }
    Ok(LlamaModel::load_from_file(backend, &config.model, &params)?)
}

enum Runtime<'m> {
    Plain(LlamaContext<'m>),
    Mtp(MtpSpeculative<'m>),
}

impl<'m> Runtime<'m> {
    fn new(backend: &LlamaBackend, model: &'m LlamaModel, config: &Config) -> Result<Self> {
        let cache = if config.kv_q8 {
            KvCacheType::Q8_0
        } else {
            KvCacheType::F16
        };
        let params = || {
            LlamaContextParams::default()
                .with_type_k(cache)
                .with_type_v(cache)
                .with_n_ctx(NonZeroU32::new(config.ctx))
                .with_n_batch(N_BATCH as u32)
                .with_n_ubatch(N_UBATCH)
                .with_n_threads(config.threads)
                .with_n_threads_batch(config.threads)
                .with_offload_kqv(true)
                // Lets rejected MTP guesses be removed from the recurrent state.
                .with_n_rs_seq(config.mtp)
        };
        let target = model.new_context(backend, params())?;
        if config.mtp == 0 {
            return Ok(Self::Plain(target));
        }
        let draft_params = params()
            .with_n_rs_seq(0)
            .with_context_type(LlamaContextType::Mtp);
        let draft = model.new_context(backend, draft_params)?;
        let speculative = MtpSpeculativeParams {
            n_max: config.mtp as i32,
            ..Default::default()
        };
        Ok(Self::Mtp(MtpSpeculative::new(target, draft, speculative)?))
    }

    fn target(&mut self) -> &mut LlamaContext<'m> {
        match self {
            Self::Plain(ctx) => ctx,
            Self::Mtp(spec) => spec.target_context_mut(),
        }
    }

    fn draft(&mut self) -> Option<&mut LlamaContext<'m>> {
        match self {
            Self::Plain(_) => None,
            Self::Mtp(spec) => Some(spec.draft_context_mut()),
        }
    }

    /// Decodes a batch and lets the MTP predictor see it.
    fn decode(&mut self, batch: &mut LlamaBatch) -> Result<()> {
        self.target().decode(batch)?;
        if let Self::Mtp(spec) = self {
            spec.process(batch)?;
        }
        Ok(())
    }

    /// Removes everything from `pos` onwards. False if the model cannot rewind that far.
    fn truncate(&mut self, pos: usize) -> bool {
        let pos = Some(pos as u32);
        let ok = matches!(
            self.target().clear_kv_cache_seq(Some(0), pos, None),
            Ok(true)
        );
        // The MTP head remembers what it has seen too.
        match self.draft() {
            Some(draft) => matches!(draft.clear_kv_cache_seq(Some(0), pos, None), Ok(true)) && ok,
            None => ok,
        }
    }

    fn clear(&mut self) {
        self.target().clear_kv_cache();
        if let Some(draft) = self.draft() {
            draft.clear_kv_cache();
        }
    }
}

struct Checkpoint {
    pos: usize,
    state: SeqState,
}

/// An image in the current prompt.
struct Image {
    /// First position it takes, and how many.
    at: usize,
    positions: usize,
    /// Cache cells it takes, which is more than its positions.
    cells: usize,
    chunks: MtmdInputChunks,
}

/// A prompt as one entry per position. Positions covered by an image hold negative numbers
/// derived from its bytes, so that comparing prompts also compares their images.
struct Prompt {
    tokens: Vec<LlamaToken>,
    images: Vec<Image>,
}

impl Prompt {
    /// Cache cells used beyond one per position, for images that start before `end`.
    fn extra_cells(&self, end: usize) -> usize {
        self.images
            .iter()
            .filter(|i| i.at < end)
            .map(|i| i.cells.saturating_sub(i.positions))
            .sum()
    }
}

fn image_chunks(vision: &MtmdContext, bytes: &[u8]) -> Result<MtmdInputChunks> {
    let bitmap = MtmdBitmap::from_buffer(vision, bytes, false)?;
    let text = MtmdInputText {
        text: mtmd_default_marker().to_string(),
        add_special: false,
        parse_special: true,
    };
    Ok(vision.tokenize(text, &[&bitmap])?)
}

struct Session<'m> {
    model: &'m LlamaModel,
    runtime: Runtime<'m>,
    vision: Option<MtmdContext>,
    config: Config,
    /// Tokens currently in the model's memory, in order.
    cached: Vec<LlamaToken>,
    checkpoints: Vec<Checkpoint>,
}

impl Session<'_> {
    fn forget(&mut self) {
        self.runtime.clear();
        self.cached.clear();
        self.checkpoints.clear();
    }

    fn save_checkpoint(&mut self) -> Result<()> {
        let pos = self.cached.len();
        if pos == 0 || self.checkpoints.iter().any(|c| c.pos == pos) {
            return Ok(());
        }
        let flags = LlamaStateSeqFlags::PARTIAL_ONLY;
        let state = self.runtime.target().state_seq_get(0, flags)?;
        if self.checkpoints.len() == MAX_CHECKPOINTS {
            self.checkpoints.remove(0);
        }
        self.checkpoints.push(Checkpoint { pos, state });
        Ok(())
    }

    /// Rewinds memory to a prefix of `prompt` and returns how many tokens can be reused.
    fn reuse(&mut self, prompt: &[LlamaToken]) -> Result<usize> {
        // At least one token must be decoded again to get something to sample from.
        let common = self
            .cached
            .iter()
            .zip(&prompt[..prompt.len() - 1])
            .take_while(|(a, b)| a == b)
            .count();
        if common == self.cached.len() {
            return Ok(common);
        }
        // Newest saved state that lies inside the shared part.
        let found = self
            .checkpoints
            .iter()
            .enumerate()
            .filter(|(_, c)| c.pos <= common)
            .max_by_key(|(_, c)| c.pos)
            .map(|(i, c)| (i, c.pos));
        if let Some((index, pos)) = found {
            let checkpoint = &self.checkpoints[index];
            self.runtime.target().state_seq_set(&checkpoint.state, 0)?;
            if self.runtime.truncate(pos) {
                self.cached.truncate(pos);
                self.checkpoints.retain(|c| c.pos <= pos);
                return Ok(pos);
            }
        }
        self.forget();
        Ok(0)
    }

    fn tokenize(&self, parts: &[Part]) -> Prompt {
        let vocab = self.model.vocab();
        let mut prompt = Prompt {
            tokens: Vec::new(),
            images: Vec::new(),
        };
        for part in parts {
            match part {
                Part::Text(text) => {
                    prompt
                        .tokens
                        .extend(vocab.tokenize(text.as_bytes(), false, true))
                }
                Part::Image(bytes) => {
                    let chunks = self
                        .vision
                        .as_ref()
                        .context("no image projector")
                        .and_then(|vision| image_chunks(vision, bytes));
                    match chunks {
                        Ok(chunks) => {
                            let at = prompt.tokens.len();
                            let positions = chunks.total_positions().max(1) as usize;
                            let mut hash = DefaultHasher::new();
                            bytes.hash(&mut hash);
                            let hash = hash.finish() as u32;
                            prompt.tokens.extend((0..positions as u32).map(|i| {
                                let mixed = hash ^ i.wrapping_mul(2_654_435_761);
                                LlamaToken(-1 - (mixed & 0x7fff_fffe) as i32)
                            }));
                            prompt.images.push(Image {
                                at,
                                positions,
                                cells: chunks.total_tokens(),
                                chunks,
                            });
                        }
                        // Failing the request would leave the conversation stuck for good.
                        Err(e) => {
                            eprintln!("Skipped an image that could not be read: {e:#}");
                            prompt.tokens.extend(vocab.tokenize(
                                b"(an image that could not be read)",
                                false,
                                true,
                            ));
                        }
                    }
                }
            }
        }
        prompt
    }

    /// Runs an image through the projector and the model.
    fn decode_image(&mut self, image: &Image) -> Result<()> {
        let vision = self.vision.as_mut().context("no image projector")?;
        let end = image.chunks.eval_chunks(
            vision,
            self.runtime.target(),
            image.at as i32,
            0,
            N_BATCH as i32,
            false,
        )?;
        if end as usize != image.at + image.positions {
            bail!("the image took an unexpected number of positions");
        }
        // The MTP predictor cannot read images, but its positions must not have a gap.
        // One at a time, so it never looks for more rows than the model just produced.
        if let Runtime::Mtp(spec) = &mut self.runtime {
            let pad = self.model.vocab().eos();
            let mut batch = LlamaBatch::new(1, 1);
            for pos in image.at..image.at + image.positions {
                batch.clear();
                batch.add(pad, pos as i32, &[0], true)?;
                spec.process(&batch)?;
            }
        }
        Ok(())
    }

    fn handle(&mut self, job: &Job) -> Result<()> {
        let parsed = self.tokenize(&job.prompt);
        let vocab = self.model.vocab();
        let prompt = &parsed.tokens;
        let cells = prompt.len() + parsed.extra_cells(prompt.len());
        let ctx = self.config.ctx as usize;
        // Room for the prompt, one answer token and the MTP guesses.
        let reserve = self.config.mtp as usize + 2;
        if prompt.is_empty() {
            bail!("empty prompt");
        }
        if cells + reserve >= ctx {
            let _ = job.events.send(Event::ContextOverflow {
                prompt_tokens: cells,
                ctx,
            });
            return Ok(());
        }
        let start = Instant::now();
        let reused = self.reuse(prompt)?;
        let cached_cells = reused + parsed.extra_cells(reused);
        let _ = job.events.send(Event::Started {
            prompt_tokens: cells,
            cached_tokens: cached_cells,
        });
        let mut stats = Stats {
            prompt_tokens: cells,
            cached_tokens: cached_cells,
            ..Stats::default()
        };

        // Save a checkpoint where each of the last few messages begins.
        let marker = vocab.tokenize(b"<|im_start|>", false, true);
        let marker = *marker.first().context("model has no <|im_start|> token")?;
        let mut boundaries: Vec<usize> = (0..prompt.len())
            .rev()
            .filter(|&i| prompt[i] == marker)
            .take(3)
            .filter(|&i| i > reused)
            .collect();
        boundaries.reverse();

        let mut batch = LlamaBatch::new(N_BATCH, 1);
        while self.cached.len() < prompt.len() {
            if job.events.is_closed() {
                return Ok(());
            }
            let from = self.cached.len();
            let to = if let Some(image) = parsed.images.iter().find(|i| i.at == from) {
                self.decode_image(image).context("reading an image")?;
                from + image.positions
            } else {
                let stop = boundaries.iter().copied().find(|&b| b > from);
                let next_image = parsed.images.iter().map(|i| i.at).find(|&at| at > from);
                let to = stop
                    .unwrap_or(prompt.len())
                    .min(next_image.unwrap_or(prompt.len()))
                    .min(from + N_BATCH);
                batch.clear();
                for (pos, &token) in prompt.iter().enumerate().take(to).skip(from) {
                    batch.add(token, pos as i32, &[0], pos + 1 == prompt.len())?;
                }
                self.runtime
                    .decode(&mut batch)
                    .context("reading the prompt")?;
                to
            };
            self.cached.extend_from_slice(&prompt[from..to]);
            if boundaries.contains(&to) {
                self.save_checkpoint()?;
            }
        }
        // The predictor looks tokens up in the prompt, so give it only real ones.
        let pad = vocab.eos();
        let plain: Vec<LlamaToken> = prompt
            .iter()
            .map(|&t| if t.0 < 0 { pad } else { t })
            .collect();
        if let Runtime::Mtp(spec) = &mut self.runtime {
            spec.begin(&plain)?;
        }
        stats.prompt_seconds = start.elapsed().as_secs_f64();
        let extra = parsed.extra_cells(prompt.len());
        self.generate(job, &plain, extra, &mut batch, stats)
    }

    fn generate(
        &mut self,
        job: &Job,
        prompt: &[LlamaToken],
        extra_cells: usize,
        batch: &mut LlamaBatch<'_>,
        mut stats: Stats,
    ) -> Result<()> {
        let ctx = self.config.ctx as usize;
        let reserve = self.config.mtp as usize + 2;
        let max_tokens = job.max_tokens.unwrap_or(usize::MAX).max(1);
        let mut sampler = build_sampler(&job.sampling, self.model.vocab().n_tokens());
        let mut output = Output {
            model: self.model,
            events: &job.events,
            bytes: Vec::new(),
            count: 0,
            max_tokens,
        };
        let start = Instant::now();
        let last = batch.n_tokens() - 1;
        let mut token = sampler.sample(self.runtime.target(), last);
        let mut truncated = false;

        'generate: while !self.model.vocab().is_eog(token) {
            if !output.push(token) {
                truncated = output.count >= max_tokens;
                break;
            }
            let past = self.cached.len();
            if past + extra_cells + reserve >= ctx {
                truncated = true;
                break;
            }
            let draft = match &mut self.runtime {
                Runtime::Mtp(spec) => spec.draft(past as i32, token, prompt)?,
                Runtime::Plain(_) => Vec::new(),
            };
            // Guessing wrote into the predictor's memory. Undo that, so it can now
            // take in the same positions with the tokens the model really produces.
            if let Some(ctx) = self.runtime.draft() {
                if !matches!(
                    ctx.clear_kv_cache_seq(Some(0), Some(past as u32), None),
                    Ok(true)
                ) {
                    bail!("could not rewind the MTP predictor");
                }
            }
            let sent = token;
            batch.clear();
            batch.add(sent, past as i32, &[0], true)?;
            for (i, &guess) in draft.iter().enumerate() {
                batch.add(guess, (past + 1 + i) as i32, &[0], true)?;
            }
            self.runtime.decode(batch).context("generating")?;

            // Sample after each decoded token for as long as the guesses turn out right.
            let mut accepted = 0;
            let mut finished = false;
            loop {
                token = sampler.sample(self.runtime.target(), accepted as i32);
                if accepted >= draft.len() || token != draft[accepted] {
                    break;
                }
                if self.model.vocab().is_eog(token) {
                    finished = true;
                    break;
                }
                if !output.push(token) {
                    truncated = output.count >= max_tokens;
                    finished = true;
                    break;
                }
                accepted += 1;
            }

            self.cached.push(sent);
            self.cached.extend_from_slice(&draft[..accepted]);
            stats.drafted += draft.len();
            stats.draft_accepted += accepted;
            if !draft.is_empty() {
                if !self.runtime.truncate(past + 1 + accepted) {
                    bail!("could not remove rejected MTP guesses");
                }
                if let Runtime::Mtp(spec) = &mut self.runtime {
                    spec.accept(accepted as u16)?;
                }
            }
            if finished {
                break 'generate;
            }
        }

        output.flush();
        stats.completion_tokens = output.count;
        stats.generation_seconds = start.elapsed().as_secs_f64();
        let _ = job.events.send(Event::Done { stats, truncated });
        Ok(())
    }
}

/// Turns tokens into text, holding back bytes until they form whole characters.
struct Output<'a> {
    model: &'a LlamaModel,
    events: &'a mpsc::UnboundedSender<Event>,
    bytes: Vec<u8>,
    count: usize,
    max_tokens: usize,
}

impl Output<'_> {
    /// Sends one token. False means stop: the limit is reached or the client left.
    fn push(&mut self, token: LlamaToken) -> bool {
        if self.count >= self.max_tokens {
            return false;
        }
        self.bytes
            .extend(self.model.vocab().token_to_piece(token, true, None));
        self.count += 1;
        let valid = match std::str::from_utf8(&self.bytes) {
            Ok(_) => self.bytes.len(),
            // An unfinished character at the end: keep it for the next token.
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(_) => self.bytes.len(),
        };
        if valid == 0 {
            return true;
        }
        let text = String::from_utf8_lossy(&self.bytes[..valid]).into_owned();
        self.bytes.drain(..valid);
        self.events.send(Event::Text(text)).is_ok()
    }

    fn flush(&mut self) {
        if !self.bytes.is_empty() {
            let text = String::from_utf8_lossy(&self.bytes).into_owned();
            let _ = self.events.send(Event::Text(text));
            self.bytes.clear();
        }
    }
}

fn build_sampler(s: &Sampling, n_vocab: i32) -> LlamaSampler {
    let mut chain = Vec::new();
    if s.repeat_penalty != 1.0 || s.frequency_penalty != 0.0 || s.presence_penalty != 0.0 {
        chain.push(LlamaSampler::penalties(
            n_vocab,
            64,
            s.repeat_penalty,
            s.frequency_penalty,
            s.presence_penalty,
        ));
    }
    if s.temperature <= 0.0 {
        chain.push(LlamaSampler::greedy());
    } else {
        chain.push(LlamaSampler::top_k(s.top_k));
        chain.push(LlamaSampler::top_p(s.top_p, 1));
        chain.push(LlamaSampler::min_p(s.min_p, 1));
        chain.push(LlamaSampler::temp(s.temperature));
        chain.push(LlamaSampler::dist(s.seed));
    }
    LlamaSampler::chain_simple(chain)
}
