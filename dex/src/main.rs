mod gpt;
mod ops;
mod tokenizer;

use gpt::{AdamW, Cache, Config, Dex};
use ops::{num_threads, Rng};
use std::env;
use std::f32::consts::PI;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::time::Instant;
use tokenizer::BpeTokenizer;

enum DataFormat {
    Bytes,
    U32,
}

struct TokenStream {
    file: File,
    format: DataFormat,
    len: usize,
    raw_buf: Vec<u8>,
}

impl TokenStream {
    fn open(path: &Path, is_u32: bool) -> Self {
        let file = File::open(path)
            .unwrap_or_else(|e| panic!("failed to open {}: {e}", path.display()));
        let byte_len = file
            .metadata()
            .unwrap_or_else(|e| panic!("failed to stat {}: {e}", path.display()))
            .len();
        let (format, len) = if is_u32 {
            assert_eq!(
                byte_len % 4,
                0,
                "token file {} size ({byte_len}) is not divisible by 4",
                path.display()
            );
            (DataFormat::U32, (byte_len / 4) as usize)
        } else {
            (DataFormat::Bytes, byte_len as usize)
        };
        Self {
            file,
            format,
            len,
            raw_buf: Vec::new(),
        }
    }

    fn read_window(&mut self, start: usize, count: usize, out: &mut [u32]) {
        assert!(start + count <= self.len);
        assert_eq!(out.len(), count);
        match self.format {
            DataFormat::Bytes => {
                self.raw_buf.resize(count, 0);
                self.file.seek(SeekFrom::Start(start as u64)).expect("seek failed");
                self.file.read_exact(&mut self.raw_buf).expect("read failed");
                for (dst, &b) in out.iter_mut().zip(self.raw_buf.iter()) {
                    *dst = b as u32;
                }
            }
            DataFormat::U32 => {
                self.raw_buf.resize(count * 4, 0);
                self.file
                    .seek(SeekFrom::Start((start as u64) * 4))
                    .expect("seek failed");
                self.file.read_exact(&mut self.raw_buf).expect("read failed");
                for (dst, chunk) in out.iter_mut().zip(self.raw_buf.chunks_exact(4)) {
                    *dst = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                }
            }
        }
    }
}

fn is_token_file(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|e| e.to_str()).map(|s| s.to_ascii_lowercase()).as_deref(),
        Some("u32") | Some("tokens")
    )
}

struct TrainArgs {
    data_path: PathBuf,
    val_data_path: Option<PathBuf>,
    out_path: PathBuf,
    resume_path: Option<PathBuf>,
    tokenizer_path: Option<PathBuf>,
    preset: String,
    n_layers: Option<usize>,
    n_heads: Option<usize>,
    d_model: Option<usize>,
    d_ff: Option<usize>,
    max_seq_len: Option<usize>,
    vocab_size: Option<usize>,
    steps: usize,
    seq_len: Option<usize>,
    grad_accum: usize,
    lr: f32,
    min_lr: f32,
    warmup: usize,
    weight_decay: f32,
    max_grad_norm: f32,
    eval_every: usize,
    eval_batches: usize,
    sample_every: Option<usize>,
    save_every: usize,
    weights_only: bool,
    gen_tokens: usize,
    prompt: String,
    temp: f32,
    top_k: usize,
    seed: u64,
}

impl Default for TrainArgs {
    fn default() -> Self {
        Self {
            data_path: PathBuf::from("../Data/tinyshakespeare.txt"),
            val_data_path: None,
            out_path: PathBuf::from("dex_10m.bin"),
            resume_path: None,
            tokenizer_path: None,
            preset: String::from("10m"),
            n_layers: None,
            n_heads: None,
            d_model: None,
            d_ff: None,
            max_seq_len: None,
            vocab_size: None,
            steps: 60,
            seq_len: None,
            grad_accum: 2,
            lr: 6e-4,
            min_lr: 6e-5,
            warmup: 8,
            weight_decay: 0.1,
            max_grad_norm: 1.0,
            eval_every: 10,
            eval_batches: 4,
            sample_every: None,
            save_every: 0,
            weights_only: false,
            gen_tokens: 180,
            prompt: String::from("Once upon a time"),
            temp: 0.85,
            top_k: 24,
            seed: 1337,
        }
    }
}

impl TrainArgs {
    fn build_config(&self, tok_vocab_size: Option<usize>) -> Config {
        let mut cfg = Config::from_preset(&self.preset)
            .unwrap_or_else(|| panic!("unknown preset `{}` (tiny|1m|10m|30m|125m|300m|1b)", self.preset));
        if let Some(v) = self.n_layers {
            cfg.n_layers = v;
        }
        if let Some(v) = self.n_heads {
            cfg.n_heads = v;
        }
        if let Some(v) = self.d_model {
            cfg.d_model = v;
            if self.d_ff.is_none() {
                cfg.d_ff = v * 4;
            }
        }
        if let Some(v) = self.d_ff {
            cfg.d_ff = v;
        }
        if let Some(v) = self.max_seq_len {
            cfg.max_seq_len = v;
        }
        if let Some(v) = tok_vocab_size {
            cfg.vocab_size = v;
        }
        if let Some(v) = self.vocab_size {
            cfg.vocab_size = v;
        }
        cfg.validate();
        cfg
    }
}

fn resolve_seq_len(requested: Option<usize>, max_seq_len: usize) -> usize {
    let seq_len = requested.unwrap_or(max_seq_len).min(max_seq_len);
    assert!(seq_len > 0, "--seq-len must be > 0");
    seq_len
}

fn cosine_lr(step: usize, total_steps: usize, warmup: usize, max_lr: f32, min_lr: f32) -> f32 {
    if step < warmup {
        return max_lr * ((step + 1) as f32 / warmup.max(1) as f32);
    }
    if step >= total_steps {
        return min_lr;
    }
    let progress = (step - warmup) as f32 / (total_steps - warmup).max(1) as f32;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (PI * progress).cos())
}

fn eval_split(
    dex: &Dex,
    stream: &mut TokenStream,
    lo: usize,
    hi: usize,
    cache: &mut Cache,
    seq_len: usize,
    n_batches: usize,
    window: &mut [u32],
) -> f32 {
    let mut rng = Rng::new(987654);
    let span = hi - lo - seq_len - 1;
    let mut sum = 0.0f32;
    for _ in 0..n_batches {
        let start = lo + rng.gen_range_usize(span);
        stream.read_window(start, seq_len + 1, window);
        sum += dex.eval_loss(&window[..seq_len], &window[1..seq_len + 1], cache);
    }
    sum / n_batches as f32
}

fn encode_prompt(prompt: &str, tok: Option<&BpeTokenizer>) -> Vec<u32> {
    if let Some(t) = tok {
        t.encode(prompt, false, false)
    } else {
        prompt.as_bytes().iter().map(|&b| b as u32).collect()
    }
}

fn decode_output(ids: &[u32], tok: Option<&BpeTokenizer>, skip_special_tokens: bool) -> String {
    if let Some(t) = tok {
        t.decode(ids, skip_special_tokens)
    } else {
        let bytes: Vec<u8> = ids.iter().filter(|&&id| id < 256).map(|&id| id as u8).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

fn print_sample(
    dex: &Dex,
    tok: Option<&BpeTokenizer>,
    prompt: &str,
    max_new_tokens: usize,
    temp: f32,
    top_k: usize,
    seed: u64,
    skip_special_tokens: bool,
) {
    let mut rng = Rng::new(seed);
    let prompt_ids = encode_prompt(prompt, tok);
    let t0 = Instant::now();
    let out_ids = dex.generate(&prompt_ids, max_new_tokens, temp, top_k, &mut rng);
    let elapsed = t0.elapsed().as_secs_f32();
    let text = decode_output(&out_ids, tok, skip_special_tokens);
    println!(
        "--- Dex sample ({max_new_tokens} new tokens in {elapsed:.2}s, temp={temp}, top_k={top_k}) ---"
    );
    println!("{text}");
    println!("----------------------------------------------------------------------");
}

fn parse_train_args(args: &[String]) -> TrainArgs {
    let mut cfg = TrainArgs::default();
    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize| -> &str {
            *i += 1;
            args.get(*i)
                .unwrap_or_else(|| panic!("missing value after {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--data" => cfg.data_path = PathBuf::from(next(&mut i)),
            "--val-data" => cfg.val_data_path = Some(PathBuf::from(next(&mut i))),
            "--out" => cfg.out_path = PathBuf::from(next(&mut i)),
            "--resume" => cfg.resume_path = Some(PathBuf::from(next(&mut i))),
            "--tokenizer" => cfg.tokenizer_path = Some(PathBuf::from(next(&mut i))),
            "--preset" => cfg.preset = next(&mut i).to_string(),
            "--layers" => cfg.n_layers = Some(next(&mut i).parse().expect("invalid --layers")),
            "--heads" => cfg.n_heads = Some(next(&mut i).parse().expect("invalid --heads")),
            "--d-model" => cfg.d_model = Some(next(&mut i).parse().expect("invalid --d-model")),
            "--d-ff" => cfg.d_ff = Some(next(&mut i).parse().expect("invalid --d-ff")),
            "--max-seq" => cfg.max_seq_len = Some(next(&mut i).parse().expect("invalid --max-seq")),
            "--vocab" => cfg.vocab_size = Some(next(&mut i).parse().expect("invalid --vocab")),
            "--steps" => cfg.steps = next(&mut i).parse().expect("invalid --steps"),
            "--seq-len" => cfg.seq_len = Some(next(&mut i).parse().expect("invalid --seq-len")),
            "--grad-accum" => cfg.grad_accum = next(&mut i).parse().expect("invalid --grad-accum"),
            "--lr" => cfg.lr = next(&mut i).parse().expect("invalid --lr"),
            "--min-lr" => cfg.min_lr = next(&mut i).parse().expect("invalid --min-lr"),
            "--warmup" => cfg.warmup = next(&mut i).parse().expect("invalid --warmup"),
            "--weight-decay" => cfg.weight_decay = next(&mut i).parse().expect("invalid --weight-decay"),
            "--max-grad-norm" => cfg.max_grad_norm = next(&mut i).parse().expect("invalid --max-grad-norm"),
            "--eval-every" => cfg.eval_every = next(&mut i).parse().expect("invalid --eval-every"),
            "--eval-batches" => cfg.eval_batches = next(&mut i).parse().expect("invalid --eval-batches"),
            "--sample-every" => cfg.sample_every = Some(next(&mut i).parse().expect("invalid --sample-every")),
            "--save-every" => cfg.save_every = next(&mut i).parse().expect("invalid --save-every"),
            "--weights-only" => cfg.weights_only = true,
            "--gen-tokens" => cfg.gen_tokens = next(&mut i).parse().expect("invalid --gen-tokens"),
            "--prompt" => cfg.prompt = next(&mut i).to_string(),
            "--temp" => cfg.temp = next(&mut i).parse().expect("invalid --temp"),
            "--top-k" => cfg.top_k = next(&mut i).parse().expect("invalid --top-k"),
            "--seed" => cfg.seed = next(&mut i).parse().expect("invalid --seed"),
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }
    cfg
}

fn ensure_parent_dir(path: &Path) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
        }
    }
}

fn open_stream_with_optional_tok(
    path: &Path,
    tok: Option<&BpeTokenizer>,
    tag: &str,
) -> (TokenStream, Option<PathBuf>) {
    if is_token_file(path) {
        (TokenStream::open(path, true), None)
    } else if let Some(t) = tok {
        let tmp = env::temp_dir().join(format!("dex_{tag}_tokens_{}.u32", std::process::id()));
        let n = t
            .encode_file_to_u32(path, &tmp, false, false)
            .unwrap_or_else(|e| panic!("failed to tokenize {}: {e}", path.display()));
        println!("Stream-tokenized {} -> {} ({n} tokens)", path.display(), tmp.display());
        (TokenStream::open(&tmp, true), Some(tmp))
    } else {
        (TokenStream::open(path, false), None)
    }
}

fn run_train(args: TrainArgs) {
    ensure_parent_dir(&args.out_path);

    let tok = args.tokenizer_path.as_ref().map(|p| {
        BpeTokenizer::load(p)
            .unwrap_or_else(|e| panic!("failed to load tokenizer {}: {e}", p.display()))
    });

    let (mut dex, mut opt, start_step) = if let Some(ref resume_path) = args.resume_path {
        let (loaded_dex, loaded_opt, step) = Dex::load(resume_path)
            .unwrap_or_else(|e| panic!("failed to resume {}: {e}", resume_path.display()));
        if let Some(o) = loaded_opt {
            println!("Resumed weights + AdamW state from {} at step {}", resume_path.display(), step);
            (loaded_dex, o, step)
        } else {
            let mut fresh = AdamW::new(loaded_dex.num_params());
            fresh.step = step;
            println!(
                "Resumed weights from {} at step {} (checkpoint had no optimizer state)",
                resume_path.display(),
                step
            );
            (loaded_dex, fresh, step)
        }
    } else {
        let cfg = args.build_config(tok.as_ref().map(|t| t.vocab_size()));
        let model = Dex::new(cfg, args.seed);
        let optimizer = AdamW::new(model.num_params());
        (model, optimizer, 0)
    };

    if let Some(ref t) = tok {
        assert_eq!(
            t.vocab_size(),
            dex.cfg.vocab_size,
            "tokenizer vocab_size ({}) != model vocab_size ({})",
            t.vocab_size(),
            dex.cfg.vocab_size
        );
    }

    let cfg = dex.cfg;
    let seq_len = resolve_seq_len(args.seq_len, cfg.max_seq_len);

    let (mut train_stream, temp_train_u32) =
        open_stream_with_optional_tok(&args.data_path, tok.as_ref(), "train");
    let (mut val_stream_opt, temp_val_u32) = if let Some(ref vp) = args.val_data_path {
        let (vs, tmp) = open_stream_with_optional_tok(vp, tok.as_ref(), "val");
        (Some(vs), tmp)
    } else {
        (None, None)
    };

    let (train_lo, train_hi, val_lo, val_hi) = if let Some(ref vs) = val_stream_opt {
        assert!(
            train_stream.len > seq_len + 1,
            "train dataset too short ({} tokens) for seq_len={}",
            train_stream.len,
            seq_len
        );
        assert!(
            vs.len > seq_len + 1,
            "val dataset too short ({} tokens) for seq_len={}",
            vs.len,
            seq_len
        );
        (0, train_stream.len, 0, vs.len)
    } else {
        assert!(
            train_stream.len > seq_len + 20,
            "dataset too short ({} tokens) for seq_len={}",
            train_stream.len,
            seq_len
        );
        let split = ((train_stream.len * 9) / 10).max(seq_len + 2);
        if train_stream.len - split > seq_len + 1 {
            (0, split, split, train_stream.len)
        } else {
            (0, train_stream.len, 0, train_stream.len)
        }
    };

    let ram_mb = (dex.num_params() as f64 * 16.0) / (1024.0 * 1024.0);
    let total_steps = start_step + args.steps;
    let sample_every = args.sample_every.unwrap_or(args.eval_every);

    println!("=== Dex (Pure Rust) ===");
    println!(
        "Config: layers={} heads={} d_model={} head_dim={} d_ff={} vocab={} max_seq={}",
        cfg.n_layers,
        cfg.n_heads,
        cfg.d_model,
        cfg.head_dim(),
        cfg.d_ff,
        cfg.vocab_size,
        cfg.max_seq_len
    );
    println!(
        "Parameters: {} ({:.3}M) | Est. state RAM (w+g+m+v): {:.1} MB | CPU threads: {}",
        dex.num_params(),
        dex.num_params() as f64 / 1e6,
        ram_mb,
        num_threads()
    );
    let val_label = args
        .val_data_path
        .as_ref()
        .map(|p| p.display().to_string())
        .unwrap_or_else(|| "90/10 split".to_string());
    println!(
        "Dataset: train={} ({} tokens) | val={} ({} tokens)",
        args.data_path.display(),
        train_hi - train_lo,
        val_label,
        val_hi - val_lo
    );
    println!(
        "Training: steps={}..={} (+{}) seq_len={} grad_accum={} tokens/step={} lr={:.2e}..{:.2e} sample_every={}",
        start_step + 1,
        total_steps,
        args.steps,
        seq_len,
        args.grad_accum,
        seq_len * args.grad_accum,
        args.lr,
        args.min_lr,
        sample_every
    );

    let mut cache = Cache::new(cfg, seq_len);
    let mut window = vec![0u32; seq_len + 1];
    let mut rng = Rng::new(args.seed.wrapping_add(1).wrapping_add(start_step as u64));
    let train_span = train_hi - train_lo - seq_len - 1;

    let init_val = {
        let vs = val_stream_opt.as_mut().unwrap_or(&mut train_stream);
        eval_split(&dex, vs, val_lo, val_hi, &mut cache, seq_len, args.eval_batches, &mut window)
    };
    println!(
        "step {:4} | val_loss={init_val:.4} (random baseline ~ {:.4})",
        start_step,
        (cfg.vocab_size as f32).ln()
    );

    let t_train_start = Instant::now();
    let inv_accum = 1.0 / args.grad_accum as f32;

    for step in (start_step + 1)..=total_steps {
        let t_step = Instant::now();
        let lr = cosine_lr(step - 1, total_steps, args.warmup, args.lr, args.min_lr);

        dex.zero_grad();
        let mut step_loss = 0.0f32;
        for _ in 0..args.grad_accum {
            let start = train_lo + rng.gen_range_usize(train_span);
            train_stream.read_window(start, seq_len + 1, &mut window);
            let loss = dex.forward_backward(
                &window[..seq_len],
                &window[1..seq_len + 1],
                &mut cache,
            );
            step_loss += loss;
        }
        step_loss *= inv_accum;

        if args.grad_accum > 1 {
            for g in &mut dex.grads {
                *g *= inv_accum;
            }
        }

        let grad_norm = opt.step(
            &mut dex,
            lr,
            0.9,
            0.95,
            1e-8,
            args.weight_decay,
            args.max_grad_norm,
        );
        let step_ms = t_step.elapsed().as_secs_f32() * 1000.0;
        let tok_s = (seq_len * args.grad_accum) as f32 / (step_ms / 1000.0).max(1e-6);

        if step == start_step + 1 || step % args.eval_every == 0 || step == total_steps {
            let val_loss = {
                let vs = val_stream_opt.as_mut().unwrap_or(&mut train_stream);
                eval_split(&dex, vs, val_lo, val_hi, &mut cache, seq_len, args.eval_batches, &mut window)
            };
            println!(
                "step {:4} | train_loss={step_loss:.4} | val_loss={val_loss:.4} | gnorm={grad_norm:.3} | lr={lr:.2e} | {step_ms:.0}ms ({tok_s:.1} tok/s)",
                step
            );
        } else {
            println!(
                "step {:4} | train_loss={step_loss:.4} | gnorm={grad_norm:.3} | lr={lr:.2e} | {step_ms:.0}ms ({tok_s:.1} tok/s)",
                step
            );
        }

        if args.gen_tokens > 0 && sample_every > 0 && step % sample_every == 0 && step < total_steps {
            print_sample(
                &dex,
                tok.as_ref(),
                &args.prompt,
                args.gen_tokens,
                args.temp,
                args.top_k,
                args.seed,
                false,
            );
        }

        if args.save_every > 0 && step % args.save_every == 0 && step < total_steps {
            let save_opt = if args.weights_only { None } else { Some(&opt) };
            dex.save(&args.out_path, save_opt)
                .unwrap_or_else(|e| panic!("failed to save checkpoint {}: {e}", args.out_path.display()));
            println!("Saved intermediate checkpoint to {}", args.out_path.display());
        }
    }

    let total_s = t_train_start.elapsed().as_secs_f32();
    println!("Training finished in {total_s:.1}s.");

    let save_opt = if args.weights_only { None } else { Some(&opt) };
    dex.save(&args.out_path, save_opt)
        .unwrap_or_else(|e| panic!("failed to save checkpoint {}: {e}", args.out_path.display()));
    println!(
        "Saved DEXGPT02 checkpoint to {} ({:.2} MB, step={}, optimizer={}).",
        args.out_path.display(),
        fs::metadata(&args.out_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0),
        opt.step,
        !args.weights_only
    );

    if let Some(tmp) = temp_val_u32 {
        let _ = fs::remove_file(tmp);
    }
    if let Some(tmp) = temp_train_u32 {
        let _ = fs::remove_file(tmp);
    }

    if args.gen_tokens > 0 {
        print_sample(
            &dex,
            tok.as_ref(),
            &args.prompt,
            args.gen_tokens,
            args.temp,
            args.top_k,
            args.seed,
            false,
        );
    }
}

fn run_generate(args: &[String]) {
    let mut model_path = PathBuf::from("dex_10m.bin");
    let mut tokenizer_path: Option<PathBuf> = None;
    let mut prompt = String::from("Once upon a time");
    let mut max_new_tokens = 200usize;
    let mut temp = 0.85f32;
    let mut top_k = 24usize;
    let mut seed = 42u64;
    let mut show_specials = false;

    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize| -> &str {
            *i += 1;
            args.get(*i)
                .unwrap_or_else(|| panic!("missing value after {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--model" => model_path = PathBuf::from(next(&mut i)),
            "--tokenizer" => tokenizer_path = Some(PathBuf::from(next(&mut i))),
            "--prompt" => prompt = next(&mut i).to_string(),
            "--tokens" => max_new_tokens = next(&mut i).parse().expect("invalid --tokens"),
            "--temp" => temp = next(&mut i).parse().expect("invalid --temp"),
            "--top-k" => top_k = next(&mut i).parse().expect("invalid --top-k"),
            "--seed" => seed = next(&mut i).parse().expect("invalid --seed"),
            "--show-specials" => show_specials = true,
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    let tok = tokenizer_path.as_ref().map(|p| {
        BpeTokenizer::load(p)
            .unwrap_or_else(|e| panic!("failed to load tokenizer {}: {e}", p.display()))
    });
    let (dex, _, step) = Dex::load(&model_path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", model_path.display()));
    if let Some(ref t) = tok {
        assert_eq!(
            t.vocab_size(),
            dex.cfg.vocab_size,
            "tokenizer vocab_size ({}) != model vocab_size ({})",
            t.vocab_size(),
            dex.cfg.vocab_size
        );
    }
    println!(
        "Loaded {} ({:.3}M params, vocab={}, step={step}).",
        model_path.display(),
        dex.num_params() as f64 / 1e6,
        dex.cfg.vocab_size
    );
    print_sample(&dex, tok.as_ref(), &prompt, max_new_tokens, temp, top_k, seed, !show_specials);
}

fn run_tokenize(args: &[String]) {
    let mut tok_path: Option<PathBuf> = None;
    let mut data_path: Option<PathBuf> = None;
    let mut out_path: Option<PathBuf> = None;
    let mut add_bos = false;
    let mut add_eos = false;

    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize| -> &str {
            *i += 1;
            args.get(*i)
                .unwrap_or_else(|| panic!("missing value after {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--tokenizer" => tok_path = Some(PathBuf::from(next(&mut i))),
            "--data" => data_path = Some(PathBuf::from(next(&mut i))),
            "--out" => out_path = Some(PathBuf::from(next(&mut i))),
            "--add-bos" => add_bos = true,
            "--add-eos" => add_eos = true,
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    let tok_path = tok_path.expect("missing --tokenizer");
    let data_path = data_path.expect("missing --data");
    let out_path = out_path.expect("missing --out");
    let tok = BpeTokenizer::load(&tok_path)
        .unwrap_or_else(|e| panic!("failed to load tokenizer {}: {e}", tok_path.display()));
    let n = tok
        .encode_file_to_u32(&data_path, &out_path, add_bos, add_eos)
        .unwrap_or_else(|e| panic!("failed to encode {}: {e}", data_path.display()));
    println!("Encoded {} -> {} ({n} uint32 tokens)", data_path.display(), out_path.display());
}

fn print_presets() {
    println!("Presets (byte-level vocab=256; pass --tokenizer or --vocab 32000 for BPE):");
    for name in ["tiny", "1m", "10m", "30m", "125m", "300m", "1b"] {
        let c = Config::from_preset(name).unwrap();
        let p = c.param_count();
        let ram_mb = (p as f64 * 16.0) / (1024.0 * 1024.0);
        println!(
            "  {name:5} | {:>13} ({:7.2}M) | L={:2} H={:2} D={:4} FF={:4} T={:4} | RAM(w+g+m+v)={:7.1} MB",
            p,
            p as f64 / 1e6,
            c.n_layers,
            c.n_heads,
            c.d_model,
            c.d_ff,
            c.max_seq_len,
            ram_mb
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("train") => run_train(parse_train_args(&args[1..])),
        Some("generate") => run_generate(&args[1..]),
        Some("tokenize") => run_tokenize(&args[1..]),
        Some("presets") => print_presets(),
        Some("info") | None => {
            print_presets();
            println!("\nUsage:");
            println!("  cargo run --release -- tokenize --tokenizer dex_tok_32k.json --data corpus.txt --out corpus.u32");
            println!("  cargo run --release -- train --data corpus.u32 --tokenizer dex_tok_32k.json --preset 10m --out dex_10m.bin --steps 200");
            println!("  cargo run --release -- train --data YOUR.txt --layers 12 --heads 8 --d-model 512 --d-ff 2048 --max-seq 512 --out custom.bin");
            println!("  cargo run --release -- train --data corpus.u32 --tokenizer dex_tok_32k.json --resume dex_10m.bin --out dex_10m.bin --steps 200");
            println!("  cargo run --release -- generate --model dex_10m.bin --tokenizer dex_tok_32k.json --prompt \"வணக்கம்\" --tokens 200");
        }
        Some(other) => panic!("unknown subcommand `{other}` (use train | generate | tokenize | presets | info)"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_seq_len_matches_preset_max_seq_len() {
        for name in ["tiny", "1m", "10m", "30m", "125m", "300m", "1b"] {
            let args = parse_train_args(&["--preset".to_string(), name.to_string()]);
            assert_eq!(args.seq_len, None);
            let cfg = args.build_config(None);
            assert_eq!(resolve_seq_len(args.seq_len, cfg.max_seq_len), cfg.max_seq_len);
        }
    }

    #[test]
    fn test_explicit_seq_len_lowers_and_clamps() {
        let custom = parse_train_args(&["--max-seq".to_string(), "64".to_string()]);
        let cfg = custom.build_config(None);
        assert_eq!(resolve_seq_len(custom.seq_len, cfg.max_seq_len), 64);

        let lowered = parse_train_args(&[
            "--preset".to_string(),
            "10m".to_string(),
            "--seq-len".to_string(),
            "48".to_string(),
        ]);
        assert_eq!(
            resolve_seq_len(lowered.seq_len, lowered.build_config(None).max_seq_len),
            48
        );

        let clamped = parse_train_args(&[
            "--preset".to_string(),
            "10m".to_string(),
            "--seq-len".to_string(),
            "512".to_string(),
        ]);
        assert_eq!(
            resolve_seq_len(clamped.seq_len, clamped.build_config(None).max_seq_len),
            256
        );
    }

    #[test]
    fn test_build_config_uses_tokenizer_vocab_size() {
        let args = parse_train_args(&["--preset".to_string(), "10m".to_string()]);
        let cfg = args.build_config(Some(8_000));
        assert_eq!(cfg.vocab_size, 8_000);
        assert_eq!(cfg.param_count(), 12_483_200);
    }

    #[test]
    fn test_val_data_and_sample_every_flags() {
        let args = parse_train_args(&[
            "--data".to_string(),
            "train.u32".to_string(),
            "--val-data".to_string(),
            "valid.u32".to_string(),
            "--sample-every".to_string(),
            "100".to_string(),
        ]);
        assert_eq!(args.val_data_path, Some(PathBuf::from("valid.u32")));
        assert_eq!(args.sample_every, Some(100));
    }
}
