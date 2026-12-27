use crate::ops::{
    cross_entropy_loss, cross_entropy_loss_and_grad, dot, gelu_backward, gelu_forward,
    layernorm_backward, layernorm_forward, matmul_nn_acc, matmul_nt, matmul_tn_acc,
    softmax_inplace, Rng,
};
use std::fs::File;
use std::io::{self, Read, Write};
use std::ops::Range;
use std::path::Path;

const CHECKPOINT_MAGIC_V2: &[u8; 8] = b"DEXGPT02";
const CHECKPOINT_MAGIC_V1: &[u8; 8] = b"DEXGPT01";
const FLAG_HAS_OPTIMIZER: u64 = 1;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Config {
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_model: usize,
    pub d_ff: usize,
}

impl Config {
    pub fn dex_10m() -> Self {
        Self {
            vocab_size: 256,
            max_seq_len: 256,
            n_layers: 8,
            n_heads: 8,
            d_model: 320,
            d_ff: 1280,
        }
    }

    pub fn from_preset(name: &str) -> Option<Self> {
        let cfg = match name.to_ascii_lowercase().as_str() {
            "tiny" => Self {
                vocab_size: 256,
                max_seq_len: 128,
                n_layers: 4,
                n_heads: 4,
                d_model: 128,
                d_ff: 512,
            },
            "1m" => Self {
                vocab_size: 256,
                max_seq_len: 256,
                n_layers: 5,
                n_heads: 4,
                d_model: 128,
                d_ff: 512,
            },
            "10m" => Self::dex_10m(),
            "30m" => Self {
                vocab_size: 256,
                max_seq_len: 512,
                n_layers: 10,
                n_heads: 8,
                d_model: 512,
                d_ff: 2048,
            },
            "125m" => Self {
                vocab_size: 256,
                max_seq_len: 1024,
                n_layers: 18,
                n_heads: 12,
                d_model: 768,
                d_ff: 3072,
            },
            "300m" | "350m" => Self {
                vocab_size: 256,
                max_seq_len: 1024,
                n_layers: 24,
                n_heads: 16,
                d_model: 1024,
                d_ff: 4096,
            },
            "1b" => Self {
                vocab_size: 256,
                max_seq_len: 1024,
                n_layers: 24,
                n_heads: 16,
                d_model: 2048,
                d_ff: 8192,
            },
            _ => return None,
        };
        Some(cfg)
    }

    pub fn param_count(&self) -> usize {
        let d = self.d_model;
        let per_layer = 4 * d + 3 * d * d + d * d + 2 * self.d_ff * d;
        self.vocab_size * d + self.max_seq_len * d + self.n_layers * per_layer + 2 * d
    }

    pub fn validate(&self) {
        assert!(self.vocab_size > 0, "vocab_size must be > 0");
        assert!(self.max_seq_len > 0, "max_seq_len must be > 0");
        assert!(self.n_layers > 0, "n_layers must be > 0");
        assert!(self.n_heads > 0, "n_heads must be > 0");
        assert!(self.d_model > 0 && self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads");
        assert!(self.d_ff > 0, "d_ff must be > 0");
    }

    pub fn head_dim(&self) -> usize {
        assert_eq!(self.d_model % self.n_heads, 0);
        self.d_model / self.n_heads
    }
}

#[derive(Clone, Debug)]
struct LayerLayout {
    ln1_g: Range<usize>,
    ln1_b: Range<usize>,
    wqkv: Range<usize>,
    wo: Range<usize>,
    ln2_g: Range<usize>,
    ln2_b: Range<usize>,
    w1: Range<usize>,
    w2: Range<usize>,
}

#[derive(Clone, Debug)]
struct ParamLayout {
    wte: Range<usize>,
    wpe: Range<usize>,
    layers: Vec<LayerLayout>,
    ln_f_g: Range<usize>,
    ln_f_b: Range<usize>,
    total: usize,
    decay_mask: Vec<bool>,
}

impl ParamLayout {
    fn build(cfg: Config) -> Self {
        let mut cursor = 0usize;
        let mut decay_mask = Vec::new();
        let mut alloc = |len: usize, decay: bool| -> Range<usize> {
            let start = cursor;
            cursor += len;
            decay_mask.resize(cursor, decay);
            start..cursor
        };

        let d = cfg.d_model;
        let v = cfg.vocab_size;
        let t = cfg.max_seq_len;
        let ff = cfg.d_ff;

        let wte = alloc(v * d, true);
        let wpe = alloc(t * d, true);
        let mut layers = Vec::with_capacity(cfg.n_layers);
        for _ in 0..cfg.n_layers {
            layers.push(LayerLayout {
                ln1_g: alloc(d, false),
                ln1_b: alloc(d, false),
                wqkv: alloc(3 * d * d, true),
                wo: alloc(d * d, true),
                ln2_g: alloc(d, false),
                ln2_b: alloc(d, false),
                w1: alloc(ff * d, true),
                w2: alloc(d * ff, true),
            });
        }
        let ln_f_g = alloc(d, false);
        let ln_f_b = alloc(d, false);

        Self {
            wte,
            wpe,
            layers,
            ln_f_g,
            ln_f_b,
            total: cursor,
            decay_mask,
        }
    }
}

pub struct Cache {
    seq_len: usize,
    x: Vec<Vec<f32>>,
    ln1_out: Vec<Vec<f32>>,
    ln1_xhat: Vec<Vec<f32>>,
    ln1_rstd: Vec<Vec<f32>>,
    qkv: Vec<Vec<f32>>,
    probs: Vec<Vec<f32>>,
    attn_out: Vec<Vec<f32>>,
    x_mid: Vec<Vec<f32>>,
    ln2_out: Vec<Vec<f32>>,
    ln2_xhat: Vec<Vec<f32>>,
    ln2_rstd: Vec<Vec<f32>>,
    fc: Vec<Vec<f32>>,
    act: Vec<Vec<f32>>,
    ln_f_out: Vec<f32>,
    ln_f_xhat: Vec<f32>,
    ln_f_rstd: Vec<f32>,
    logits: Vec<f32>,
    dlogits: Vec<f32>,
    dx_cur: Vec<f32>,
    dx_mid: Vec<f32>,
    dx_prev: Vec<f32>,
    d_ln_out: Vec<f32>,
    d_attn_out: Vec<f32>,
    d_qkv: Vec<f32>,
    d_act: Vec<f32>,
    d_fc: Vec<f32>,
    dp: Vec<f32>,
    ds: Vec<f32>,
}

impl Cache {
    pub fn new(cfg: Config, seq_len: usize) -> Self {
        let d = cfg.d_model;
        let l = cfg.n_layers;
        let h = cfg.n_heads;
        let ff = cfg.d_ff;
        let v = cfg.vocab_size;

        Self {
            seq_len,
            x: (0..=l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln1_out: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln1_xhat: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln1_rstd: (0..l).map(|_| vec![0.0; seq_len]).collect(),
            qkv: (0..l).map(|_| vec![0.0; seq_len * 3 * d]).collect(),
            probs: (0..l).map(|_| vec![0.0; h * seq_len * seq_len]).collect(),
            attn_out: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            x_mid: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln2_out: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln2_xhat: (0..l).map(|_| vec![0.0; seq_len * d]).collect(),
            ln2_rstd: (0..l).map(|_| vec![0.0; seq_len]).collect(),
            fc: (0..l).map(|_| vec![0.0; seq_len * ff]).collect(),
            act: (0..l).map(|_| vec![0.0; seq_len * ff]).collect(),
            ln_f_out: vec![0.0; seq_len * d],
            ln_f_xhat: vec![0.0; seq_len * d],
            ln_f_rstd: vec![0.0; seq_len],
            logits: vec![0.0; seq_len * v],
            dlogits: vec![0.0; seq_len * v],
            dx_cur: vec![0.0; seq_len * d],
            dx_mid: vec![0.0; seq_len * d],
            dx_prev: vec![0.0; seq_len * d],
            d_ln_out: vec![0.0; seq_len * d],
            d_attn_out: vec![0.0; seq_len * d],
            d_qkv: vec![0.0; seq_len * 3 * d],
            d_act: vec![0.0; seq_len * ff],
            d_fc: vec![0.0; seq_len * ff],
            dp: vec![0.0; seq_len],
            ds: vec![0.0; seq_len],
        }
    }
}

pub struct KvCache {
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    pos: usize,
    x: Vec<f32>,
    ln_out: Vec<f32>,
    xhat: Vec<f32>,
    rstd: [f32; 1],
    qkv: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    fc: Vec<f32>,
    act: Vec<f32>,
    scores: Vec<f32>,
    logits: Vec<f32>,
}

impl KvCache {
    pub fn new(cfg: Config) -> Self {
        let d = cfg.d_model;
        let t = cfg.max_seq_len;
        Self {
            k: (0..cfg.n_layers).map(|_| vec![0.0; t * d]).collect(),
            v: (0..cfg.n_layers).map(|_| vec![0.0; t * d]).collect(),
            pos: 0,
            x: vec![0.0; d],
            ln_out: vec![0.0; d],
            xhat: vec![0.0; d],
            rstd: [0.0; 1],
            qkv: vec![0.0; 3 * d],
            attn_out: vec![0.0; d],
            proj: vec![0.0; d],
            fc: vec![0.0; cfg.d_ff],
            act: vec![0.0; cfg.d_ff],
            scores: vec![0.0; t],
            logits: vec![0.0; cfg.vocab_size],
        }
    }

    pub fn clear(&mut self) {
        self.pos = 0;
    }
}

pub struct AdamW {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: usize,
}

impl AdamW {
    pub fn new(num_params: usize) -> Self {
        Self {
            m: vec![0.0; num_params],
            v: vec![0.0; num_params],
            step: 0,
        }
    }

    pub fn from_state(m: Vec<f32>, v: Vec<f32>, step: usize) -> Self {
        assert_eq!(m.len(), v.len());
        Self { m, v, step }
    }

    pub fn step(
        &mut self,
        dex: &mut Dex,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        max_grad_norm: f32,
    ) -> f32 {
        let mut grad_norm_sq = 0.0f64;
        for &g in &dex.grads {
            grad_norm_sq += (g as f64) * (g as f64);
        }
        let grad_norm = grad_norm_sq.sqrt() as f32;
        let clip_scale = if max_grad_norm > 0.0 && grad_norm > max_grad_norm {
            max_grad_norm / (grad_norm + 1e-6)
        } else {
            1.0
        };

        self.step += 1;
        let bc1 = 1.0 - beta1.powi(self.step as i32);
        let bc2 = 1.0 - beta2.powi(self.step as i32);
        let one_minus_b1 = 1.0 - beta1;
        let one_minus_b2 = 1.0 - beta2;
        let decay_factor = 1.0 - lr * weight_decay;

        for i in 0..dex.params.len() {
            let g = dex.grads[i] * clip_scale;
            let mi = beta1 * self.m[i] + one_minus_b1 * g;
            let vi = beta2 * self.v[i] + one_minus_b2 * g * g;
            self.m[i] = mi;
            self.v[i] = vi;

            let m_hat = mi / bc1;
            let v_hat = vi / bc2;
            let mut p = dex.params[i];
            if dex.layout.decay_mask[i] {
                p *= decay_factor;
            }
            dex.params[i] = p - lr * m_hat / (v_hat.sqrt() + eps);
        }

        grad_norm
    }
}

pub struct Dex {
    pub cfg: Config,
    layout: ParamLayout,
    pub params: Vec<f32>,
    pub grads: Vec<f32>,
}

impl Dex {
    pub fn new(cfg: Config, seed: u64) -> Self {
        let layout = ParamLayout::build(cfg);
        let mut params = vec![0.0f32; layout.total];
        let grads = vec![0.0f32; layout.total];
        let mut rng = Rng::new(seed);

        let base_std = 0.02f32;
        let resid_std = base_std / (2.0 * cfg.n_layers as f32).sqrt();

        for p in &mut params[layout.wte.clone()] {
            *p = rng.next_normal(base_std);
        }
        for p in &mut params[layout.wpe.clone()] {
            *p = rng.next_normal(base_std);
        }
        for layer in &layout.layers {
            params[layer.ln1_g.clone()].fill(1.0);
            params[layer.ln1_b.clone()].fill(0.0);
            for p in &mut params[layer.wqkv.clone()] {
                *p = rng.next_normal(base_std);
            }
            for p in &mut params[layer.wo.clone()] {
                *p = rng.next_normal(resid_std);
            }
            params[layer.ln2_g.clone()].fill(1.0);
            params[layer.ln2_b.clone()].fill(0.0);
            for p in &mut params[layer.w1.clone()] {
                *p = rng.next_normal(base_std);
            }
            for p in &mut params[layer.w2.clone()] {
                *p = rng.next_normal(resid_std);
            }
        }
        params[layout.ln_f_g.clone()].fill(1.0);
        params[layout.ln_f_b.clone()].fill(0.0);

        Self {
            cfg,
            layout,
            params,
            grads,
        }
    }

    pub fn num_params(&self) -> usize {
        self.params.len()
    }

    pub fn zero_grad(&mut self) {
        self.grads.fill(0.0);
    }

    pub fn forward(&self, tokens: &[u32], cache: &mut Cache) {
        let t_len = tokens.len();
        assert_eq!(t_len, cache.seq_len);
        assert!(t_len > 0 && t_len <= self.cfg.max_seq_len);

        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hs = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let v = self.cfg.vocab_size;
        let scale = 1.0 / (hs as f32).sqrt();

        let wte = &self.params[self.layout.wte.clone()];
        let wpe = &self.params[self.layout.wpe.clone()];
        {
            let x0 = &mut cache.x[0];
            for t in 0..t_len {
                let tok = tokens[t] as usize;
                assert!(tok < v, "token ID {tok} out of range for vocab_size={v}");
                let te = &wte[tok * d..(tok + 1) * d];
                let pe = &wpe[t * d..(t + 1) * d];
                let dst = &mut x0[t * d..(t + 1) * d];
                for i in 0..d {
                    dst[i] = te[i] + pe[i];
                }
            }
        }

        for l in 0..self.cfg.n_layers {
            let ll = &self.layout.layers[l];
            let ln1_g = &self.params[ll.ln1_g.clone()];
            let ln1_b = &self.params[ll.ln1_b.clone()];
            let wqkv = &self.params[ll.wqkv.clone()];
            let wo = &self.params[ll.wo.clone()];
            let ln2_g = &self.params[ll.ln2_g.clone()];
            let ln2_b = &self.params[ll.ln2_b.clone()];
            let w1 = &self.params[ll.w1.clone()];
            let w2 = &self.params[ll.w2.clone()];

            layernorm_forward(
                &mut cache.ln1_out[l],
                &mut cache.ln1_xhat[l],
                &mut cache.ln1_rstd[l],
                &cache.x[l],
                ln1_g,
                ln1_b,
                t_len,
                d,
            );

            matmul_nt(&mut cache.qkv[l], &cache.ln1_out[l], wqkv, t_len, 3 * d, d);

            let qkv = &cache.qkv[l];
            let probs = &mut cache.probs[l];
            let attn_out = &mut cache.attn_out[l];
            attn_out.fill(0.0);

            for head in 0..h {
                let head_off = head * hs;
                for qt in 0..t_len {
                    let q_vec = &qkv[qt * 3 * d + head_off..qt * 3 * d + head_off + hs];
                    let p_row =
                        &mut probs[(head * t_len + qt) * t_len..(head * t_len + qt) * t_len + t_len];
                    for kt in 0..=qt {
                        let k_vec = &qkv[kt * 3 * d + d + head_off..kt * 3 * d + d + head_off + hs];
                        p_row[kt] = scale * dot(q_vec, k_vec);
                    }
                    for kt in (qt + 1)..t_len {
                        p_row[kt] = 0.0;
                    }
                    softmax_inplace(&mut p_row[..=qt]);

                    let out_vec = &mut attn_out[qt * d + head_off..qt * d + head_off + hs];
                    for kt in 0..=qt {
                        let p = p_row[kt];
                        let v_vec = &qkv
                            [kt * 3 * d + 2 * d + head_off..kt * 3 * d + 2 * d + head_off + hs];
                        for i in 0..hs {
                            out_vec[i] += p * v_vec[i];
                        }
                    }
                }
            }

            let x_mid = &mut cache.x_mid[l];
            matmul_nt(x_mid, &cache.attn_out[l], wo, t_len, d, d);
            let x_in = &cache.x[l];
            for (dst, &src) in x_mid.iter_mut().zip(x_in.iter()) {
                *dst += src;
            }

            layernorm_forward(
                &mut cache.ln2_out[l],
                &mut cache.ln2_xhat[l],
                &mut cache.ln2_rstd[l],
                &cache.x_mid[l],
                ln2_g,
                ln2_b,
                t_len,
                d,
            );

            matmul_nt(&mut cache.fc[l], &cache.ln2_out[l], w1, t_len, ff, d);
            gelu_forward(&mut cache.act[l], &cache.fc[l]);

            let (_, x_next_slice) = cache.x.split_at_mut(l + 1);
            let x_next = &mut x_next_slice[0];
            matmul_nt(x_next, &cache.act[l], w2, t_len, d, ff);
            let xm = &cache.x_mid[l];
            for (dst, &src) in x_next.iter_mut().zip(xm.iter()) {
                *dst += src;
            }
        }

        let ln_f_g = &self.params[self.layout.ln_f_g.clone()];
        let ln_f_b = &self.params[self.layout.ln_f_b.clone()];
        layernorm_forward(
            &mut cache.ln_f_out,
            &mut cache.ln_f_xhat,
            &mut cache.ln_f_rstd,
            &cache.x[self.cfg.n_layers],
            ln_f_g,
            ln_f_b,
            t_len,
            d,
        );

        matmul_nt(&mut cache.logits, &cache.ln_f_out, wte, t_len, v, d);
    }

    pub fn forward_backward(&mut self, tokens: &[u32], targets: &[u32], cache: &mut Cache) -> f32 {
        let t_len = tokens.len();
        assert_eq!(t_len, targets.len());

        self.forward(tokens, cache);

        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hs = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let v = self.cfg.vocab_size;
        let scale = 1.0 / (hs as f32).sqrt();

        let loss = cross_entropy_loss_and_grad(
            &mut cache.dlogits,
            &cache.logits,
            targets,
            t_len,
            v,
        );

        cache.d_ln_out.fill(0.0);
        matmul_nn_acc(
            &mut cache.d_ln_out,
            &cache.dlogits,
            &self.params[self.layout.wte.clone()],
            t_len,
            v,
            d,
        );
        matmul_tn_acc(
            &mut self.grads[self.layout.wte.clone()],
            &cache.dlogits,
            &cache.ln_f_out,
            t_len,
            v,
            d,
        );

        cache.dx_cur.fill(0.0);
        {
            let lg = self.layout.ln_f_g.clone();
            let lb = self.layout.ln_f_b.clone();
            let (dg_part, db_part) = split_pair_mut(&mut self.grads, &lg, &lb);
            layernorm_backward(
                &mut cache.dx_cur,
                dg_part,
                db_part,
                &cache.d_ln_out,
                &cache.ln_f_xhat,
                &cache.ln_f_rstd,
                &self.params[lg],
                t_len,
                d,
            );
        }

        for l in (0..self.cfg.n_layers).rev() {
            let ll = &self.layout.layers[l];

            cache.dx_mid.copy_from_slice(&cache.dx_cur);

            cache.d_act.fill(0.0);
            matmul_nn_acc(
                &mut cache.d_act,
                &cache.dx_cur,
                &self.params[ll.w2.clone()],
                t_len,
                d,
                ff,
            );
            matmul_tn_acc(
                &mut self.grads[ll.w2.clone()],
                &cache.dx_cur,
                &cache.act[l],
                t_len,
                d,
                ff,
            );

            gelu_backward(&mut cache.d_fc, &cache.d_act, &cache.fc[l]);

            cache.d_ln_out.fill(0.0);
            matmul_nn_acc(
                &mut cache.d_ln_out,
                &cache.d_fc,
                &self.params[ll.w1.clone()],
                t_len,
                ff,
                d,
            );
            matmul_tn_acc(
                &mut self.grads[ll.w1.clone()],
                &cache.d_fc,
                &cache.ln2_out[l],
                t_len,
                ff,
                d,
            );

            {
                let (dg_part, db_part) =
                    split_pair_mut(&mut self.grads, &ll.ln2_g, &ll.ln2_b);
                layernorm_backward(
                    &mut cache.dx_mid,
                    dg_part,
                    db_part,
                    &cache.d_ln_out,
                    &cache.ln2_xhat[l],
                    &cache.ln2_rstd[l],
                    &self.params[ll.ln2_g.clone()],
                    t_len,
                    d,
                );
            }

            cache.dx_prev.copy_from_slice(&cache.dx_mid);

            cache.d_attn_out.fill(0.0);
            matmul_nn_acc(
                &mut cache.d_attn_out,
                &cache.dx_mid,
                &self.params[ll.wo.clone()],
                t_len,
                d,
                d,
            );
            matmul_tn_acc(
                &mut self.grads[ll.wo.clone()],
                &cache.dx_mid,
                &cache.attn_out[l],
                t_len,
                d,
                d,
            );

            cache.d_qkv.fill(0.0);
            let qkv = &cache.qkv[l];
            let probs = &cache.probs[l];
            let d_attn_out = &cache.d_attn_out;
            let d_qkv = &mut cache.d_qkv;
            let dp = &mut cache.dp;
            let ds = &mut cache.ds;

            for head in 0..h {
                let head_off = head * hs;
                for qt in 0..t_len {
                    let dout = &d_attn_out[qt * d + head_off..qt * d + head_off + hs];
                    let p_row =
                        &probs[(head * t_len + qt) * t_len..(head * t_len + qt) * t_len + t_len];

                    let mut dot_p_dp = 0.0f32;
                    for kt in 0..=qt {
                        let v_vec = &qkv
                            [kt * 3 * d + 2 * d + head_off..kt * 3 * d + 2 * d + head_off + hs];
                        let dpk = dot(dout, v_vec);
                        dp[kt] = dpk;
                        let p = p_row[kt];
                        dot_p_dp += p * dpk;

                        let dv_vec = &mut d_qkv
                            [kt * 3 * d + 2 * d + head_off..kt * 3 * d + 2 * d + head_off + hs];
                        for i in 0..hs {
                            dv_vec[i] += p * dout[i];
                        }
                    }

                    for kt in 0..=qt {
                        ds[kt] = scale * p_row[kt] * (dp[kt] - dot_p_dp);
                    }

                    let q_vec = &qkv[qt * 3 * d + head_off..qt * 3 * d + head_off + hs];
                    for kt in 0..=qt {
                        let dsk = ds[kt];
                        let k_vec = &qkv[kt * 3 * d + d + head_off..kt * 3 * d + d + head_off + hs];
                        let dq_vec =
                            &mut d_qkv[qt * 3 * d + head_off..qt * 3 * d + head_off + hs];
                        for i in 0..hs {
                            dq_vec[i] += dsk * k_vec[i];
                        }
                        let dk_vec =
                            &mut d_qkv[kt * 3 * d + d + head_off..kt * 3 * d + d + head_off + hs];
                        for i in 0..hs {
                            dk_vec[i] += dsk * q_vec[i];
                        }
                    }
                }
            }

            cache.d_ln_out.fill(0.0);
            matmul_nn_acc(
                &mut cache.d_ln_out,
                &cache.d_qkv,
                &self.params[ll.wqkv.clone()],
                t_len,
                3 * d,
                d,
            );
            matmul_tn_acc(
                &mut self.grads[ll.wqkv.clone()],
                &cache.d_qkv,
                &cache.ln1_out[l],
                t_len,
                3 * d,
                d,
            );

            {
                let (dg_part, db_part) =
                    split_pair_mut(&mut self.grads, &ll.ln1_g, &ll.ln1_b);
                layernorm_backward(
                    &mut cache.dx_prev,
                    dg_part,
                    db_part,
                    &cache.d_ln_out,
                    &cache.ln1_xhat[l],
                    &cache.ln1_rstd[l],
                    &self.params[ll.ln1_g.clone()],
                    t_len,
                    d,
                );
            }

            std::mem::swap(&mut cache.dx_cur, &mut cache.dx_prev);
        }

        let wte_grad = &mut self.grads[self.layout.wte.clone()];
        for t in 0..t_len {
            let tok = tokens[t] as usize;
            let src = &cache.dx_cur[t * d..(t + 1) * d];
            let dst = &mut wte_grad[tok * d..(tok + 1) * d];
            for i in 0..d {
                dst[i] += src[i];
            }
        }
        let wpe_grad = &mut self.grads[self.layout.wpe.clone()];
        for t in 0..t_len {
            let src = &cache.dx_cur[t * d..(t + 1) * d];
            let dst = &mut wpe_grad[t * d..(t + 1) * d];
            for i in 0..d {
                dst[i] += src[i];
            }
        }

        loss
    }

    pub fn eval_loss(&self, tokens: &[u32], targets: &[u32], cache: &mut Cache) -> f32 {
        self.forward(tokens, cache);
        cross_entropy_loss(&cache.logits, targets, tokens.len(), self.cfg.vocab_size)
    }

    pub fn forward_token<'a>(&self, token: u32, kv: &'a mut KvCache) -> &'a [f32] {
        let pos = kv.pos;
        assert!(pos < self.cfg.max_seq_len);
        let d = self.cfg.d_model;
        let h = self.cfg.n_heads;
        let hs = self.cfg.head_dim();
        let ff = self.cfg.d_ff;
        let v = self.cfg.vocab_size;
        let scale = 1.0 / (hs as f32).sqrt();

        let wte = &self.params[self.layout.wte.clone()];
        let wpe = &self.params[self.layout.wpe.clone()];
        let tok = token as usize;
        assert!(tok < v, "token ID {tok} out of range for vocab_size={v}");
        for i in 0..d {
            kv.x[i] = wte[tok * d + i] + wpe[pos * d + i];
        }

        for l in 0..self.cfg.n_layers {
            let ll = &self.layout.layers[l];
            layernorm_forward(
                &mut kv.ln_out,
                &mut kv.xhat,
                &mut kv.rstd,
                &kv.x,
                &self.params[ll.ln1_g.clone()],
                &self.params[ll.ln1_b.clone()],
                1,
                d,
            );
            matmul_nt(
                &mut kv.qkv,
                &kv.ln_out,
                &self.params[ll.wqkv.clone()],
                1,
                3 * d,
                d,
            );

            kv.k[l][pos * d..(pos + 1) * d].copy_from_slice(&kv.qkv[d..2 * d]);
            kv.v[l][pos * d..(pos + 1) * d].copy_from_slice(&kv.qkv[2 * d..3 * d]);

            kv.attn_out.fill(0.0);
            for head in 0..h {
                let head_off = head * hs;
                let q_vec = &kv.qkv[head_off..head_off + hs];
                let s_slice = &mut kv.scores[..=pos];
                for kt in 0..=pos {
                    let k_vec = &kv.k[l][kt * d + head_off..kt * d + head_off + hs];
                    s_slice[kt] = scale * dot(q_vec, k_vec);
                }
                softmax_inplace(s_slice);

                let out_vec = &mut kv.attn_out[head_off..head_off + hs];
                for kt in 0..=pos {
                    let p = s_slice[kt];
                    let v_vec = &kv.v[l][kt * d + head_off..kt * d + head_off + hs];
                    for i in 0..hs {
                        out_vec[i] += p * v_vec[i];
                    }
                }
            }

            matmul_nt(
                &mut kv.proj,
                &kv.attn_out,
                &self.params[ll.wo.clone()],
                1,
                d,
                d,
            );
            for i in 0..d {
                kv.x[i] += kv.proj[i];
            }

            layernorm_forward(
                &mut kv.ln_out,
                &mut kv.xhat,
                &mut kv.rstd,
                &kv.x,
                &self.params[ll.ln2_g.clone()],
                &self.params[ll.ln2_b.clone()],
                1,
                d,
            );
            matmul_nt(
                &mut kv.fc,
                &kv.ln_out,
                &self.params[ll.w1.clone()],
                1,
                ff,
                d,
            );
            gelu_forward(&mut kv.act, &kv.fc);
            matmul_nt(
                &mut kv.proj,
                &kv.act,
                &self.params[ll.w2.clone()],
                1,
                d,
                ff,
            );
            for i in 0..d {
                kv.x[i] += kv.proj[i];
            }
        }

        layernorm_forward(
            &mut kv.ln_out,
            &mut kv.xhat,
            &mut kv.rstd,
            &kv.x,
            &self.params[self.layout.ln_f_g.clone()],
            &self.params[self.layout.ln_f_b.clone()],
            1,
            d,
        );
        matmul_nt(&mut kv.logits, &kv.ln_out, wte, 1, v, d);
        kv.pos += 1;
        &kv.logits
    }

    pub fn generate(
        &self,
        prompt: &[u32],
        max_new_tokens: usize,
        temperature: f32,
        top_k: usize,
        rng: &mut Rng,
    ) -> Vec<u32> {
        let mut out = prompt.to_vec();
        if out.is_empty() {
            out.push(b'\n' as u32);
        }
        let mut kv = KvCache::new(self.cfg);
        let mut last_logits = vec![0.0f32; self.cfg.vocab_size];

        let start = out.len().saturating_sub(self.cfg.max_seq_len - 1);
        for &tok in &out[start..] {
            last_logits.copy_from_slice(self.forward_token(tok, &mut kv));
        }

        for _ in 0..max_new_tokens {
            let next_tok = sample_logits(&last_logits, temperature, top_k, rng);
            out.push(next_tok);

            if kv.pos >= self.cfg.max_seq_len {
                kv.clear();
                let win_start = out.len() - (self.cfg.max_seq_len - 1);
                for &tok in &out[win_start..] {
                    last_logits.copy_from_slice(self.forward_token(tok, &mut kv));
                }
            } else {
                last_logits.copy_from_slice(self.forward_token(next_tok, &mut kv));
            }
        }
        out
    }

    pub fn save(&self, path: &Path, opt: Option<&AdamW>) -> io::Result<()> {
        let mut file = File::create(path)?;
        file.write_all(CHECKPOINT_MAGIC_V2)?;
        let step = opt.map_or(0, |o| o.step) as u64;
        let flags = if opt.is_some() { FLAG_HAS_OPTIMIZER } else { 0 };
        for val in [
            self.cfg.vocab_size as u64,
            self.cfg.max_seq_len as u64,
            self.cfg.n_layers as u64,
            self.cfg.n_heads as u64,
            self.cfg.d_model as u64,
            self.cfg.d_ff as u64,
            self.params.len() as u64,
            step,
            flags,
        ] {
            file.write_all(&val.to_le_bytes())?;
        }
        write_f32_slice(&mut file, &self.params)?;
        if let Some(o) = opt {
            assert_eq!(o.m.len(), self.params.len());
            assert_eq!(o.v.len(), self.params.len());
            write_f32_slice(&mut file, &o.m)?;
            write_f32_slice(&mut file, &o.v)?;
        }
        Ok(())
    }

    pub fn load(path: &Path) -> io::Result<(Self, Option<AdamW>, usize)> {
        let mut file = File::open(path)?;
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        let (cfg, n_params, step, flags) = if &magic == CHECKPOINT_MAGIC_V2 {
            let mut header = [0u64; 9];
            for h in &mut header {
                let mut buf = [0u8; 8];
                file.read_exact(&mut buf)?;
                *h = u64::from_le_bytes(buf);
            }
            (
                Config {
                    vocab_size: header[0] as usize,
                    max_seq_len: header[1] as usize,
                    n_layers: header[2] as usize,
                    n_heads: header[3] as usize,
                    d_model: header[4] as usize,
                    d_ff: header[5] as usize,
                },
                header[6] as usize,
                header[7] as usize,
                header[8],
            )
        } else if &magic == CHECKPOINT_MAGIC_V1 {
            let mut header = [0u64; 7];
            for h in &mut header {
                let mut buf = [0u8; 8];
                file.read_exact(&mut buf)?;
                *h = u64::from_le_bytes(buf);
            }
            (
                Config {
                    vocab_size: header[0] as usize,
                    max_seq_len: header[1] as usize,
                    n_layers: header[2] as usize,
                    n_heads: header[3] as usize,
                    d_model: header[4] as usize,
                    d_ff: header[5] as usize,
                },
                header[6] as usize,
                0usize,
                0u64,
            )
        } else {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "invalid checkpoint magic header",
            ));
        };

        cfg.validate();
        let layout = ParamLayout::build(cfg);
        if layout.total != n_params {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "checkpoint param count mismatch",
            ));
        }

        let params = read_f32_vec(&mut file, n_params)?;
        let opt = if (flags & FLAG_HAS_OPTIMIZER) != 0 {
            let m = read_f32_vec(&mut file, n_params)?;
            let v = read_f32_vec(&mut file, n_params)?;
            Some(AdamW::from_state(m, v, step))
        } else {
            None
        };

        Ok((
            Self {
                cfg,
                layout,
                params,
                grads: vec![0.0f32; n_params],
            },
            opt,
            step,
        ))
    }
}

fn write_f32_slice(file: &mut File, data: &[f32]) -> io::Result<()> {
    let mut bytes = Vec::with_capacity(data.len().min(65_536) * 4);
    for chunk in data.chunks(65_536) {
        bytes.clear();
        for &w in chunk {
            bytes.extend_from_slice(&w.to_le_bytes());
        }
        file.write_all(&bytes)?;
    }
    Ok(())
}

fn read_f32_vec(file: &mut File, count: usize) -> io::Result<Vec<f32>> {
    let mut out = Vec::with_capacity(count);
    let mut remaining = count;
    let mut raw = vec![0u8; remaining.min(65_536) * 4];
    while remaining > 0 {
        let take = remaining.min(65_536);
        let slice = &mut raw[..take * 4];
        file.read_exact(slice)?;
        for chunk in slice.chunks_exact(4) {
            out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        remaining -= take;
    }
    Ok(out)
}

fn split_pair_mut<'a>(
    slice: &'a mut [f32],
    a: &Range<usize>,
    b: &Range<usize>,
) -> (&'a mut [f32], &'a mut [f32]) {
    assert!(a.end <= b.start, "expected non-overlapping ordered ranges");
    let (left, right) = slice.split_at_mut(b.start);
    (&mut left[a.clone()], &mut right[..b.end - b.start])
}

pub fn sample_logits(logits: &[f32], temperature: f32, top_k: usize, rng: &mut Rng) -> u32 {
    if temperature <= 0.0 || top_k == 1 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in logits.iter().enumerate() {
            if v > best_v {
                best_v = v;
                best_i = i;
            }
        }
        return best_i as u32;
    }

    let inv_temp = 1.0 / temperature;
    let mut cands: Vec<(usize, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i, v * inv_temp))
        .collect();

    if top_k > 0 && top_k < cands.len() {
        cands.sort_unstable_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        cands.truncate(top_k);
    }

    let mut probs: Vec<f32> = cands.iter().map(|&(_, s)| s).collect();
    softmax_inplace(&mut probs);

    let r = rng.next_f32();
    let mut cdf = 0.0f32;
    for (idx, &p) in probs.iter().enumerate() {
        cdf += p;
        if r <= cdf {
            return cands[idx].0 as u32;
        }
    }
    cands.last().unwrap().0 as u32
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tiny_cfg() -> Config {
        Config {
            vocab_size: 16,
            max_seq_len: 8,
            n_layers: 2,
            n_heads: 2,
            d_model: 8,
            d_ff: 16,
        }
    }

    #[test]
    fn test_10m_param_count() {
        let cfg = Config::dex_10m();
        let layout = ParamLayout::build(cfg);
        assert_eq!(layout.total, 10_005_120);
    }

    #[test]
    fn test_vocab_over_256_and_u32_tokens() {
        let mut cfg_32k = Config::dex_10m();
        cfg_32k.vocab_size = 32_000;
        cfg_32k.validate();
        assert_eq!(cfg_32k.param_count(), 20_163_200);

        let cfg = Config {
            vocab_size: 512,
            max_seq_len: 8,
            n_layers: 1,
            n_heads: 2,
            d_model: 8,
            d_ff: 16,
        };
        let mut dex = Dex::new(cfg, 11);
        let tokens = [300u32, 412, 511, 256];
        let targets = [412u32, 511, 256, 42];
        let mut cache = Cache::new(cfg, tokens.len());
        let loss = dex.forward_backward(&tokens, &targets, &mut cache);
        assert!(loss.is_finite());
        let mut rng = Rng::new(5);
        let out = dex.generate(&tokens, 3, 0.8, 16, &mut rng);
        assert_eq!(out.len(), 7);
    }

    fn layernorm_f64(x: &[f64], gamma: &[f64], beta: &[f64], m: usize, d: usize) -> Vec<f64> {
        let eps = 1e-5_f32 as f64;
        let inv_d = 1.0 / (d as f64);
        let mut out = vec![0.0f64; m * d];
        for t in 0..m {
            let xt = &x[t * d..(t + 1) * d];
            let yt = &mut out[t * d..(t + 1) * d];
            let mean: f64 = xt.iter().sum::<f64>() * inv_d;
            let var: f64 = xt.iter().map(|&v| (v - mean) * (v - mean)).sum::<f64>() * inv_d;
            let rstd = 1.0 / (var + eps).sqrt();
            for i in 0..d {
                yt[i] = ((xt[i] - mean) * rstd) * gamma[i] + beta[i];
            }
        }
        out
    }

    fn linear_f64(x: &[f64], w: &[f64], m: usize, n: usize, k: usize) -> Vec<f64> {
        let mut y = vec![0.0f64; m * n];
        for t in 0..m {
            for o in 0..n {
                let mut sum = 0.0f64;
                for i in 0..k {
                    sum += x[t * k + i] * w[o * k + i];
                }
                y[t * n + o] = sum;
            }
        }
        y
    }

    fn eval_loss_f64(cfg: Config, layout: &ParamLayout, params: &[f64], tokens: &[u32], targets: &[u32]) -> f64 {
        let t_len = tokens.len();
        let d = cfg.d_model;
        let h = cfg.n_heads;
        let hs = cfg.head_dim();
        let ff = cfg.d_ff;
        let v = cfg.vocab_size;
        let scale = 1.0 / (hs as f64).sqrt();

        let wte = &params[layout.wte.clone()];
        let wpe = &params[layout.wpe.clone()];
        let mut x = vec![0.0f64; t_len * d];
        for t in 0..t_len {
            let tok = tokens[t] as usize;
            for i in 0..d {
                x[t * d + i] = wte[tok * d + i] + wpe[t * d + i];
            }
        }

        let c = 0.797_884_56_f32 as f64;
        let k_coeff = 0.044_715_f32 as f64;

        for ll in &layout.layers {
            let ln1 = layernorm_f64(&x, &params[ll.ln1_g.clone()], &params[ll.ln1_b.clone()], t_len, d);
            let qkv = linear_f64(&ln1, &params[ll.wqkv.clone()], t_len, 3 * d, d);
            let mut attn_out = vec![0.0f64; t_len * d];
            for head in 0..h {
                let off = head * hs;
                for qt in 0..t_len {
                    let mut scores = vec![0.0f64; qt + 1];
                    let mut max_s = f64::NEG_INFINITY;
                    for kt in 0..=qt {
                        let mut s = 0.0f64;
                        for i in 0..hs {
                            s += qkv[qt * 3 * d + off + i] * qkv[kt * 3 * d + d + off + i];
                        }
                        s *= scale;
                        scores[kt] = s;
                        if s > max_s {
                            max_s = s;
                        }
                    }
                    let mut sum_e = 0.0f64;
                    for sc in &mut scores {
                        *sc = (*sc - max_s).exp();
                        sum_e += *sc;
                    }
                    for kt in 0..=qt {
                        let p = scores[kt] / sum_e;
                        for i in 0..hs {
                            attn_out[qt * d + off + i] += p * qkv[kt * 3 * d + 2 * d + off + i];
                        }
                    }
                }
            }
            let proj = linear_f64(&attn_out, &params[ll.wo.clone()], t_len, d, d);
            let x_mid: Vec<f64> = x.iter().zip(proj.iter()).map(|(a, b)| a + b).collect();
            let ln2 = layernorm_f64(&x_mid, &params[ll.ln2_g.clone()], &params[ll.ln2_b.clone()], t_len, d);
            let fc = linear_f64(&ln2, &params[ll.w1.clone()], t_len, ff, d);
            let act: Vec<f64> = fc
                .iter()
                .map(|&val| {
                    let u = c * (val + k_coeff * val * val * val);
                    0.5 * val * (1.0 + u.tanh())
                })
                .collect();
            let mlp = linear_f64(&act, &params[ll.w2.clone()], t_len, d, ff);
            x = x_mid.iter().zip(mlp.iter()).map(|(a, b)| a + b).collect();
        }

        let ln_f = layernorm_f64(&x, &params[layout.ln_f_g.clone()], &params[layout.ln_f_b.clone()], t_len, d);
        let logits = linear_f64(&ln_f, wte, t_len, v, d);

        let mut total_loss = 0.0f64;
        for pos in 0..t_len {
            let row = &logits[pos * v..(pos + 1) * v];
            let max_v = row.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let sum_e: f64 = row.iter().map(|&val| (val - max_v).exp()).sum();
            total_loss += (max_v + sum_e.ln()) - row[targets[pos] as usize];
        }
        total_loss / (t_len as f64)
    }

    #[test]
    fn test_gradient_check_finite_difference() {
        let cfg = tiny_cfg();
        let mut dex = Dex::new(cfg, 42);
        let tokens = [1u32, 4, 2, 7, 3, 5];
        let targets = [4u32, 2, 7, 3, 5, 9];
        let mut cache = Cache::new(cfg, tokens.len());

        dex.zero_grad();
        let _loss = dex.forward_backward(&tokens, &targets, &mut cache);
        let analytic = dex.grads.clone();

        let mut params_f64: Vec<f64> = dex.params.iter().map(|&w| w as f64).collect();
        let eps = 1e-6_f64;
        let mut max_rel_err = 0.0_f64;
        let mut max_abs_err = 0.0_f64;

        for i in 0..params_f64.len() {
            let orig = params_f64[i];

            params_f64[i] = orig + eps;
            let lp = eval_loss_f64(cfg, &dex.layout, &params_f64, &tokens, &targets);

            params_f64[i] = orig - eps;
            let lm = eval_loss_f64(cfg, &dex.layout, &params_f64, &tokens, &targets);

            params_f64[i] = orig;

            let numeric = (lp - lm) / (2.0 * eps);
            let grad_a = analytic[i] as f64;
            let diff = (grad_a - numeric).abs();
            let denom = grad_a.abs().max(numeric.abs()).max(1e-3);
            let rel = diff / denom;
            if diff > max_abs_err {
                max_abs_err = diff;
            }
            if rel > max_rel_err {
                max_rel_err = rel;
            }
            assert!(
                rel < 1e-4 && diff < 1e-5,
                "param {i} grad mismatch: analytic={grad_a} numeric={numeric} diff={diff} rel={rel}"
            );
        }
        eprintln!(
            "Checked {} params (f32 analytic vs f64 fd): max_abs_err={max_abs_err:.6e}, max_rel_err={max_rel_err:.6e}",
            params_f64.len()
        );
    }

    #[test]
    fn test_kv_cache_matches_full_forward() {
        let cfg = tiny_cfg();
        let dex = Dex::new(cfg, 123);
        let tokens = [3u32, 1, 14, 0, 5, 2];
        let mut cache = Cache::new(cfg, tokens.len());
        dex.forward(&tokens, &mut cache);

        let mut kv = KvCache::new(cfg);
        let v = cfg.vocab_size;
        for (pos, &tok) in tokens.iter().enumerate() {
            let kv_logits = dex.forward_token(tok, &mut kv);
            let full_logits = &cache.logits[pos * v..(pos + 1) * v];
            for i in 0..v {
                assert!(
                    (kv_logits[i] - full_logits[i]).abs() < 1e-5,
                    "mismatch at pos={pos}, tok={i}: kv={} full={}",
                    kv_logits[i],
                    full_logits[i]
                );
            }
        }
    }

    #[test]
    fn test_overfit_tiny_sequence() {
        let cfg = tiny_cfg();
        let mut dex = Dex::new(cfg, 7);
        let mut opt = AdamW::new(dex.num_params());
        let tokens = [1u32, 2, 3, 4, 5, 6];
        let targets = [2u32, 3, 4, 5, 6, 7];
        let mut cache = Cache::new(cfg, tokens.len());

        let init_loss = dex.eval_loss(&tokens, &targets, &mut cache);
        let mut last_loss = init_loss;
        for _ in 0..80 {
            dex.zero_grad();
            last_loss = dex.forward_backward(&tokens, &targets, &mut cache);
            opt.step(&mut dex, 3e-2, 0.9, 0.95, 1e-8, 0.0, 1.0);
        }
        assert!(
            last_loss < 0.05 && last_loss < init_loss * 0.05,
            "failed to overfit: init={init_loss} last={last_loss}"
        );
    }

    #[test]
    fn test_checkpoint_roundtrip() {
        let cfg = tiny_cfg();
        let mut dex = Dex::new(cfg, 99);
        let mut opt = AdamW::new(dex.num_params());
        let tokens = [1u32, 2, 3, 4];
        let targets = [2u32, 3, 4, 5];
        let mut cache = Cache::new(cfg, tokens.len());

        for _ in 0..5 {
            dex.zero_grad();
            dex.forward_backward(&tokens, &targets, &mut cache);
            opt.step(&mut dex, 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0);
        }

        let path = std::env::temp_dir().join(format!("dex_test_ckpt_{}.bin", std::process::id()));
        dex.save(&path, Some(&opt)).expect("save failed");
        let (mut loaded, loaded_opt, loaded_step) = Dex::load(&path).expect("load failed");
        let _ = std::fs::remove_file(&path);
        let mut loaded_opt = loaded_opt.expect("missing optimizer state");

        assert_eq!(dex.cfg, loaded.cfg);
        assert_eq!(dex.params, loaded.params);
        assert_eq!(loaded_step, 5);
        assert_eq!(loaded_opt.step, 5);
        assert_eq!(loaded_opt.m, opt.m);
        assert_eq!(loaded_opt.v, opt.v);

        dex.zero_grad();
        let loss_a = dex.forward_backward(&tokens, &targets, &mut cache);
        opt.step(&mut dex, 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0);

        loaded.zero_grad();
        let loss_b = loaded.forward_backward(&tokens, &targets, &mut cache);
        loaded_opt.step(&mut loaded, 1e-2, 0.9, 0.95, 1e-8, 0.1, 1.0);

        assert_eq!(loss_a, loss_b);
        assert_eq!(dex.params, loaded.params);
        assert_eq!(opt.m, loaded_opt.m);
        assert_eq!(opt.v, loaded_opt.v);
    }

    #[test]
    fn test_legacy_v1_checkpoint_load() {
        let cfg = tiny_cfg();
        let dex = Dex::new(cfg, 77);
        let path = std::env::temp_dir().join(format!("dex_test_v1_{}.bin", std::process::id()));
        {
            let mut file = File::create(&path).unwrap();
            file.write_all(CHECKPOINT_MAGIC_V1).unwrap();
            for val in [
                cfg.vocab_size as u64,
                cfg.max_seq_len as u64,
                cfg.n_layers as u64,
                cfg.n_heads as u64,
                cfg.d_model as u64,
                cfg.d_ff as u64,
                dex.params.len() as u64,
            ] {
                file.write_all(&val.to_le_bytes()).unwrap();
            }
            write_f32_slice(&mut file, &dex.params).unwrap();
        }
        let (loaded, opt, step) = Dex::load(&path).expect("v1 load failed");
        let _ = std::fs::remove_file(&path);
        assert!(opt.is_none());
        assert_eq!(step, 0);
        assert_eq!(dex.cfg, loaded.cfg);
        assert_eq!(dex.params, loaded.params);
    }
}
