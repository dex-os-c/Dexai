use std::f32::consts::PI;
use std::thread;

const PARALLEL_THRESHOLD: usize = 512 * 1024;

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32) * (1.0 / (1u32 << 24) as f32)
    }

    pub fn next_normal(&mut self, std_dev: f32) -> f32 {
        let u1 = self.next_f32().max(1e-7);
        let u2 = self.next_f32();
        let z = (-2.0 * u1.ln()).sqrt() * (2.0 * PI * u2).cos();
        z * std_dev
    }

    pub fn gen_range_usize(&mut self, upper: usize) -> usize {
        debug_assert!(upper > 0);
        (self.next_u64() as usize) % upper
    }
}

pub fn num_threads() -> usize {
    thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(1)
        .max(1)
}

#[inline(always)]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    debug_assert_eq!(a.len(), b.len());
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let chunks_a = a.chunks_exact(8);
    let chunks_b = b.chunks_exact(8);
    let rem_a = chunks_a.remainder();
    let rem_b = chunks_b.remainder();
    for (ca, cb) in chunks_a.zip(chunks_b) {
        s0 += ca[0] * cb[0] + ca[4] * cb[4];
        s1 += ca[1] * cb[1] + ca[5] * cb[5];
        s2 += ca[2] * cb[2] + ca[6] * cb[6];
        s3 += ca[3] * cb[3] + ca[7] * cb[7];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&xa, &xb) in rem_a.iter().zip(rem_b.iter()) {
        sum += xa * xb;
    }
    sum
}

pub fn matmul_nt(y: &mut [f32], x: &[f32], w: &[f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(y.len(), m * n);

    let threads = if m * n * k >= PARALLEL_THRESHOLD {
        num_threads().min(n).max(1)
    } else {
        1
    };

    if threads == 1 {
        matmul_nt_slice(y, x, w, m, n, k);
        return;
    }

    if m >= threads {
        let rows_per = m.div_ceil(threads);
        thread::scope(|scope| {
            for (ti, y_chunk) in y.chunks_mut(rows_per * n).enumerate() {
                let m_start = ti * rows_per;
                let m_len = y_chunk.len() / n;
                let x_chunk = &x[m_start * k..(m_start + m_len) * k];
                scope.spawn(move || {
                    matmul_nt_slice(y_chunk, x_chunk, w, m_len, n, k);
                });
            }
        });
    } else {
        let cols_per = n.div_ceil(threads);
        thread::scope(|scope| {
            let mut n_offset = 0;
            for y_chunk in y.chunks_mut(cols_per) {
                let n_len = y_chunk.len();
                let w_chunk = &w[n_offset * k..(n_offset + n_len) * k];
                scope.spawn(move || {
                    for o in 0..n_len {
                        let wo = &w_chunk[o * k..(o + 1) * k];
                        y_chunk[o] = dot(&x[..k], wo);
                    }
                });
                n_offset += n_len;
            }
        });
    }
}

#[inline]
fn matmul_nt_slice(y: &mut [f32], x: &[f32], w: &[f32], m: usize, n: usize, k: usize) {
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        let yt = &mut y[t * n..(t + 1) * n];
        let mut o = 0;
        while o + 4 <= n {
            let w0 = &w[o * k..(o + 1) * k];
            let w1 = &w[(o + 1) * k..(o + 2) * k];
            let w2 = &w[(o + 2) * k..(o + 3) * k];
            let w3 = &w[(o + 3) * k..(o + 4) * k];
            let mut s0 = 0.0f32;
            let mut s1 = 0.0f32;
            let mut s2 = 0.0f32;
            let mut s3 = 0.0f32;
            for i in 0..k {
                let xi = xt[i];
                s0 += xi * w0[i];
                s1 += xi * w1[i];
                s2 += xi * w2[i];
                s3 += xi * w3[i];
            }
            yt[o] = s0;
            yt[o + 1] = s1;
            yt[o + 2] = s2;
            yt[o + 3] = s3;
            o += 4;
        }
        while o < n {
            let wo = &w[o * k..(o + 1) * k];
            yt[o] = dot(xt, wo);
            o += 1;
        }
    }
}

pub fn matmul_nn_acc(dx: &mut [f32], dy: &[f32], w: &[f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(dy.len(), m * n);
    debug_assert_eq!(w.len(), n * k);
    debug_assert_eq!(dx.len(), m * k);

    let threads = if m * n * k >= PARALLEL_THRESHOLD && m >= 2 {
        num_threads().min(m).max(1)
    } else {
        1
    };

    if threads == 1 {
        matmul_nn_acc_slice(dx, dy, w, m, n, k);
        return;
    }

    let rows_per = m.div_ceil(threads);
    thread::scope(|scope| {
        for (ti, dx_chunk) in dx.chunks_mut(rows_per * k).enumerate() {
            let m_start = ti * rows_per;
            let m_len = dx_chunk.len() / k;
            let dy_chunk = &dy[m_start * n..(m_start + m_len) * n];
            scope.spawn(move || {
                matmul_nn_acc_slice(dx_chunk, dy_chunk, w, m_len, n, k);
            });
        }
    });
}

#[inline]
fn matmul_nn_acc_slice(dx: &mut [f32], dy: &[f32], w: &[f32], m: usize, n: usize, k: usize) {
    for t in 0..m {
        let dxt = &mut dx[t * k..(t + 1) * k];
        let dyt = &dy[t * n..(t + 1) * n];
        for o in 0..n {
            let d = dyt[o];
            if d == 0.0 {
                continue;
            }
            let wo = &w[o * k..(o + 1) * k];
            for i in 0..k {
                dxt[i] += d * wo[i];
            }
        }
    }
}

pub fn matmul_tn_acc(dw: &mut [f32], dy: &[f32], x: &[f32], m: usize, n: usize, k: usize) {
    debug_assert_eq!(dy.len(), m * n);
    debug_assert_eq!(x.len(), m * k);
    debug_assert_eq!(dw.len(), n * k);

    let threads = if m * n * k >= PARALLEL_THRESHOLD && n >= 2 {
        num_threads().min(n).max(1)
    } else {
        1
    };

    if threads == 1 {
        matmul_tn_acc_slice(dw, dy, x, m, n, 0, n, k);
        return;
    }

    let out_per = n.div_ceil(threads);
    thread::scope(|scope| {
        for (ti, dw_chunk) in dw.chunks_mut(out_per * k).enumerate() {
            let n_start = ti * out_per;
            let n_len = dw_chunk.len() / k;
            scope.spawn(move || {
                matmul_tn_acc_slice(dw_chunk, dy, x, m, n, n_start, n_len, k);
            });
        }
    });
}

#[inline]
fn matmul_tn_acc_slice(
    dw_chunk: &mut [f32],
    dy: &[f32],
    x: &[f32],
    m: usize,
    n: usize,
    n_start: usize,
    n_len: usize,
    k: usize,
) {
    for t in 0..m {
        let xt = &x[t * k..(t + 1) * k];
        let dyt = &dy[t * n + n_start..t * n + n_start + n_len];
        for o in 0..n_len {
            let d = dyt[o];
            if d == 0.0 {
                continue;
            }
            let dwo = &mut dw_chunk[o * k..(o + 1) * k];
            for i in 0..k {
                dwo[i] += d * xt[i];
            }
        }
    }
}

pub fn layernorm_forward(
    y: &mut [f32],
    xhat: &mut [f32],
    rstd: &mut [f32],
    x: &[f32],
    gamma: &[f32],
    beta: &[f32],
    m: usize,
    d: usize,
) {
    const EPS: f32 = 1e-5;
    let inv_d = 1.0 / (d as f32);
    for t in 0..m {
        let xt = &x[t * d..(t + 1) * d];
        let yt = &mut y[t * d..(t + 1) * d];
        let xht = &mut xhat[t * d..(t + 1) * d];

        let mut mean = 0.0f32;
        for &v in xt {
            mean += v;
        }
        mean *= inv_d;

        let mut var = 0.0f32;
        for &v in xt {
            let diff = v - mean;
            var += diff * diff;
        }
        let rs = 1.0 / (var * inv_d + EPS).sqrt();
        rstd[t] = rs;

        for i in 0..d {
            let xh = (xt[i] - mean) * rs;
            xht[i] = xh;
            yt[i] = xh * gamma[i] + beta[i];
        }
    }
}

pub fn layernorm_backward(
    dx: &mut [f32],
    dgamma: &mut [f32],
    dbeta: &mut [f32],
    dy: &[f32],
    xhat: &[f32],
    rstd: &[f32],
    gamma: &[f32],
    m: usize,
    d: usize,
) {
    let inv_d = 1.0 / (d as f32);
    for t in 0..m {
        let dyt = &dy[t * d..(t + 1) * d];
        let xht = &xhat[t * d..(t + 1) * d];
        let dxt = &mut dx[t * d..(t + 1) * d];
        let rs = rstd[t];

        let mut mean_dxhat = 0.0f32;
        let mut mean_dxhat_xhat = 0.0f32;
        for i in 0..d {
            let dxh = dyt[i] * gamma[i];
            mean_dxhat += dxh;
            mean_dxhat_xhat += dxh * xht[i];
            dgamma[i] += dyt[i] * xht[i];
            dbeta[i] += dyt[i];
        }
        mean_dxhat *= inv_d;
        mean_dxhat_xhat *= inv_d;

        for i in 0..d {
            let dxh = dyt[i] * gamma[i];
            dxt[i] += rs * (dxh - mean_dxhat - xht[i] * mean_dxhat_xhat);
        }
    }
}

const SQRT_2_OVER_PI: f32 = 0.797_884_56;
const GELU_COEFF: f32 = 0.044_715;

#[inline(always)]
pub fn gelu_forward(out: &mut [f32], x: &[f32]) {
    for (o, &v) in out.iter_mut().zip(x.iter()) {
        let u = SQRT_2_OVER_PI * (v + GELU_COEFF * v * v * v);
        *o = 0.5 * v * (1.0 + u.tanh());
    }
}

#[inline(always)]
pub fn gelu_backward(dx: &mut [f32], dy: &[f32], x: &[f32]) {
    for ((dx_i, &dy_i), &v) in dx.iter_mut().zip(dy.iter()).zip(x.iter()) {
        let v2 = v * v;
        let u = SQRT_2_OVER_PI * (v + GELU_COEFF * v2 * v);
        let t = u.tanh();
        let sech2 = 1.0 - t * t;
        let du = SQRT_2_OVER_PI * (1.0 + 3.0 * GELU_COEFF * v2);
        *dx_i = dy_i * (0.5 * (1.0 + t) + 0.5 * v * sech2 * du);
    }
}

pub fn softmax_inplace(x: &mut [f32]) {
    let mut max_v = f32::NEG_INFINITY;
    for &v in x.iter() {
        if v > max_v {
            max_v = v;
        }
    }
    let mut sum = 0.0f32;
    for v in x.iter_mut() {
        let e = (*v - max_v).exp();
        *v = e;
        sum += e;
    }
    let inv = 1.0 / sum;
    for v in x.iter_mut() {
        *v *= inv;
    }
}

pub fn cross_entropy_loss_and_grad(
    dlogits: &mut [f32],
    logits: &[f32],
    targets: &[u32],
    t: usize,
    v: usize,
) -> f32 {
    let inv_t = 1.0 / (t as f32);
    let mut total_loss = 0.0f32;

    for pos in 0..t {
        let row = &logits[pos * v..(pos + 1) * v];
        let drow = &mut dlogits[pos * v..(pos + 1) * v];
        let target = targets[pos] as usize;
        assert!(target < v, "target token ID {target} out of range for vocab_size={v}");

        let mut max_v = f32::NEG_INFINITY;
        for &val in row {
            if val > max_v {
                max_v = val;
            }
        }
        let mut sum = 0.0f32;
        for (o, &val) in drow.iter_mut().zip(row.iter()) {
            let e = (val - max_v).exp();
            *o = e;
            sum += e;
        }
        let inv_sum = 1.0 / sum;
        total_loss += (max_v + sum.ln()) - row[target];
        for o in drow.iter_mut() {
            *o *= inv_sum * inv_t;
        }
        drow[target] -= inv_t;
    }

    total_loss * inv_t
}

pub fn cross_entropy_loss(logits: &[f32], targets: &[u32], t: usize, v: usize) -> f32 {
    let inv_t = 1.0 / (t as f32);
    let mut total_loss = 0.0f32;
    for pos in 0..t {
        let row = &logits[pos * v..(pos + 1) * v];
        let target = targets[pos] as usize;
        assert!(target < v, "target token ID {target} out of range for vocab_size={v}");
        let mut max_v = f32::NEG_INFINITY;
        for &val in row {
            if val > max_v {
                max_v = val;
            }
        }
        let mut sum = 0.0f32;
        for &val in row {
            sum += (val - max_v).exp();
        }
        total_loss += (max_v + sum.ln()) - row[target];
    }
    total_loss * inv_t
}
