mod gpt;
mod ops;

use gpt::{AdamW, Cache, Config, Dex};
use ops::{num_threads, Rng};
use std::env;
use std::f32::consts::PI;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

struct TrainArgs {
    data_path: PathBuf,
    out_path: PathBuf,
    resume_path: Option<PathBuf>,
    preset: String,
    n_layers: Option<usize>,
    n_heads: Option<usize>,
    d_model: Option<usize>,
    d_ff: Option<usize>,
    max_seq_len: Option<usize>,
    vocab_size: Option<usize>,
    steps: usize,
    seq_len: usize,
    grad_accum: usize,
    lr: f32,
    min_lr: f32,
    warmup: usize,
    weight_decay: f32,
    max_grad_norm: f32,
    eval_every: usize,
    eval_batches: usize,
    save_every: usize,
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
            out_path: PathBuf::from("F:/dex/dex_10m.bin"),
            resume_path: None,
            preset: String::from("10m"),
            n_layers: None,
            n_heads: None,
            d_model: None,
            d_ff: None,
            max_seq_len: None,
            vocab_size: None,
            steps: 60,
            seq_len: 48,
            grad_accum: 2,
            lr: 6e-4,
            min_lr: 6e-5,
            warmup: 8,
            weight_decay: 0.1,
            max_grad_norm: 1.0,
            eval_every: 10,
            eval_batches: 4,
            save_every: 0,
            gen_tokens: 180,
            prompt: String::from("First Citizen:\n"),
            temp: 0.85,
            top_k: 24,
            seed: 1337,
        }
    }
}

impl TrainArgs {
    fn build_config(&self) -> Config {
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
        if let Some(v) = self.vocab_size {
            cfg.vocab_size = v;
        }
        cfg.validate();
        cfg
    }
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

fn eval_split(dex: &Dex, data: &[u8], cache: &mut Cache, seq_len: usize, n_batches: usize) -> f32 {
    let mut rng = Rng::new(987654);
    let max_start = data.len() - seq_len - 1;
    let mut sum = 0.0f32;
    for _ in 0..n_batches {
        let start = rng.gen_range_usize(max_start);
        sum += dex.eval_loss(
            &data[start..start + seq_len],
            &data[start + 1..start + seq_len + 1],
            cache,
        );
    }
    sum / n_batches as f32
}

fn print_sample(dex: &Dex, prompt: &str, max_new_tokens: usize, temp: f32, top_k: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    let t0 = Instant::now();
    let out_bytes = dex.generate(prompt.as_bytes(), max_new_tokens, temp, top_k, &mut rng);
    let elapsed = t0.elapsed().as_secs_f32();
    let text = String::from_utf8_lossy(&out_bytes);
    println!(
        "--- Dex sample ({max_new_tokens} new bytes in {elapsed:.2}s, temp={temp}, top_k={top_k}) ---"
    );
    println!("{text}");
    println!("---------------------------------------------------------------------");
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
            "--out" => cfg.out_path = PathBuf::from(next(&mut i)),
            "--resume" => cfg.resume_path = Some(PathBuf::from(next(&mut i))),
            "--preset" => cfg.preset = next(&mut i).to_string(),
            "--layers" => cfg.n_layers = Some(next(&mut i).parse().expect("invalid --layers")),
            "--heads" => cfg.n_heads = Some(next(&mut i).parse().expect("invalid --heads")),
            "--d-model" => cfg.d_model = Some(next(&mut i).parse().expect("invalid --d-model")),
            "--d-ff" => cfg.d_ff = Some(next(&mut i).parse().expect("invalid --d-ff")),
            "--max-seq" => cfg.max_seq_len = Some(next(&mut i).parse().expect("invalid --max-seq")),
            "--vocab" => cfg.vocab_size = Some(next(&mut i).parse().expect("invalid --vocab")),
            "--steps" => cfg.steps = next(&mut i).parse().expect("invalid --steps"),
            "--seq-len" => cfg.seq_len = next(&mut i).parse().expect("invalid --seq-len"),
            "--grad-accum" => cfg.grad_accum = next(&mut i).parse().expect("invalid --grad-accum"),
            "--lr" => cfg.lr = next(&mut i).parse().expect("invalid --lr"),
            "--min-lr" => cfg.min_lr = next(&mut i).parse().expect("invalid --min-lr"),
            "--warmup" => cfg.warmup = next(&mut i).parse().expect("invalid --warmup"),
            "--weight-decay" => cfg.weight_decay = next(&mut i).parse().expect("invalid --weight-decay"),
            "--max-grad-norm" => cfg.max_grad_norm = next(&mut i).parse().expect("invalid --max-grad-norm"),
            "--eval-every" => cfg.eval_every = next(&mut i).parse().expect("invalid --eval-every"),
            "--eval-batches" => cfg.eval_batches = next(&mut i).parse().expect("invalid --eval-batches"),
            "--save-every" => cfg.save_every = next(&mut i).parse().expect("invalid --save-every"),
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

fn ensure_parent_dir(path: &PathBuf) {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)
                .unwrap_or_else(|e| panic!("failed to create {}: {e}", parent.display()));
        }
    }
}

fn run_train(args: TrainArgs) {
    let data = fs::read(&args.data_path)
        .unwrap_or_else(|e| panic!("failed to read {}: {e}", args.data_path.display()));
    assert!(
        data.len() > args.seq_len + 20,
        "dataset too short ({} bytes) for seq_len={}",
        data.len(),
        args.seq_len
    );
    ensure_parent_dir(&args.out_path);

    let split = ((data.len() * 9) / 10).max(args.seq_len + 2);
    let (train_data, val_data) = if data.len() - split > args.seq_len + 1 {
        (&data[..split], &data[split..])
    } else {
        (&data[..], &data[..])
    };

    let mut dex = if let Some(ref resume_path) = args.resume_path {
        let loaded = Dex::load(resume_path)
            .unwrap_or_else(|e| panic!("failed to resume {}: {e}", resume_path.display()));
        println!("Resumed weights from {}", resume_path.display());
        loaded
    } else {
        let cfg = args.build_config();
        Dex::new(cfg, args.seed)
    };
    let cfg = dex.cfg;
    let seq_len = args.seq_len.min(cfg.max_seq_len);
    let ram_mb = (dex.num_params() as f64 * 16.0) / (1024.0 * 1024.0);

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
    println!(
        "Dataset: {} ({} bytes; train={}, val={})",
        args.data_path.display(),
        data.len(),
        train_data.len(),
        val_data.len()
    );
    println!(
        "Training: steps={} seq_len={} grad_accum={} tokens/step={} lr={:.2e}..{:.2e}",
        args.steps,
        seq_len,
        args.grad_accum,
        seq_len * args.grad_accum,
        args.lr,
        args.min_lr
    );

    let mut opt = AdamW::new(dex.num_params());
    let mut cache = Cache::new(cfg, seq_len);
    let mut rng = Rng::new(args.seed + 1);
    let max_train_start = train_data.len() - seq_len - 1;

    let init_val = eval_split(&dex, val_data, &mut cache, seq_len, args.eval_batches);
    println!(
        "step    0 | val_loss={init_val:.4} (random byte baseline ~ {:.4})",
        (cfg.vocab_size as f32).ln()
    );

    let t_train_start = Instant::now();
    let inv_accum = 1.0 / args.grad_accum as f32;

    for step in 1..=args.steps {
        let t_step = Instant::now();
        let lr = cosine_lr(step - 1, args.steps, args.warmup, args.lr, args.min_lr);

        dex.zero_grad();
        let mut step_loss = 0.0f32;
        for _ in 0..args.grad_accum {
            let start = rng.gen_range_usize(max_train_start);
            let loss = dex.forward_backward(
                &train_data[start..start + seq_len],
                &train_data[start + 1..start + seq_len + 1],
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

        if step == 1 || step % args.eval_every == 0 || step == args.steps {
            let val_loss = eval_split(&dex, val_data, &mut cache, seq_len, args.eval_batches);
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

        if args.save_every > 0 && step % args.save_every == 0 && step < args.steps {
            dex.save(&args.out_path)
                .unwrap_or_else(|e| panic!("failed to save checkpoint {}: {e}", args.out_path.display()));
            println!("Saved intermediate checkpoint to {}", args.out_path.display());
        }
    }

    let total_s = t_train_start.elapsed().as_secs_f32();
    println!("Training finished in {total_s:.1}s.");

    dex.save(&args.out_path)
        .unwrap_or_else(|e| panic!("failed to save checkpoint {}: {e}", args.out_path.display()));
    println!(
        "Saved checkpoint to {} ({:.2} MB).",
        args.out_path.display(),
        fs::metadata(&args.out_path).map(|m| m.len()).unwrap_or(0) as f64 / (1024.0 * 1024.0)
    );

    if args.gen_tokens > 0 {
        print_sample(&dex, &args.prompt, args.gen_tokens, args.temp, args.top_k, args.seed);
    }
}

fn run_generate(args: &[String]) {
    let mut model_path = PathBuf::from("F:/dex/dex_10m.bin");
    let mut prompt = String::from("First Citizen:\n");
    let mut max_new_tokens = 200usize;
    let mut temp = 0.85f32;
    let mut top_k = 24usize;
    let mut seed = 42u64;

    let mut i = 0;
    while i < args.len() {
        let next = |i: &mut usize| -> &str {
            *i += 1;
            args.get(*i)
                .unwrap_or_else(|| panic!("missing value after {}", args[*i - 1]))
        };
        match args[i].as_str() {
            "--model" => model_path = PathBuf::from(next(&mut i)),
            "--prompt" => prompt = next(&mut i).to_string(),
            "--tokens" => max_new_tokens = next(&mut i).parse().expect("invalid --tokens"),
            "--temp" => temp = next(&mut i).parse().expect("invalid --temp"),
            "--top-k" => top_k = next(&mut i).parse().expect("invalid --top-k"),
            "--seed" => seed = next(&mut i).parse().expect("invalid --seed"),
            other => panic!("unknown flag: {other}"),
        }
        i += 1;
    }

    let dex = Dex::load(&model_path)
        .unwrap_or_else(|e| panic!("failed to load {}: {e}", model_path.display()));
    println!(
        "Loaded {} ({:.3}M params).",
        model_path.display(),
        dex.num_params() as f64 / 1e6
    );
    print_sample(&dex, &prompt, max_new_tokens, temp, top_k, seed);
}

fn print_presets() {
    println!("Presets:");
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
        Some("presets") => print_presets(),
        Some("info") | None => {
            print_presets();
            println!("\nUsage:");
            println!("  cargo run --release -- train --data YOUR.txt --preset 10m --out F:/dex/dex_10m.bin --steps 200");
            println!("  cargo run --release -- train --data YOUR.txt --layers 12 --heads 8 --d-model 512 --d-ff 2048 --max-seq 512 --out F:/dex/custom.bin");
            println!("  cargo run --release -- train --data YOUR.txt --resume F:/dex/dex_10m.bin --out F:/dex/dex_10m.bin --steps 200");
            println!("  cargo run --release -- generate --model F:/dex/dex_10m.bin --prompt \"Hello\" --tokens 200");
        }
        Some(other) => panic!("unknown subcommand `{other}` (use train | generate | presets | info)"),
    }
}
