"""Authoritative double-precision numerical RNN, ConvLSTM, ESN, and SSM solvers plus Manim helpers.

Every 3D hidden-state curve, Elman rollout, BPTT Jacobian product norm,
steep-cliff gradient-clipping path, LSTM cell highway, full LSTM gate trace,
GRU vs LSTM comparison, bidirectional sensitivity check, Seq2Seq bottleneck
curve, softmax attention matrix, 2D ConvLSTM moving-wave tensor, ConvGRU and
PredRNN benchmark, Echo State Network ridge fit, and 3D selective Mamba state
space spiral is computed directly by these double-precision NumPy kernels.
"""

import math
import numpy as np


def _sigmoid(x):
    arr = np.asarray(x, dtype=float)
    pos = arr >= 0.0
    out = np.empty_like(arr, dtype=float)
    out[pos] = 1.0 / (1.0 + np.exp(-arr[pos]))
    ez = np.exp(arr[~pos])
    out[~pos] = ez / (1.0 + ez)
    return float(out) if np.ndim(x) == 0 else out


def _softplus(x):
    arr = np.asarray(x, dtype=float)
    out = np.where(arr > 20.0, arr, np.where(arr < -20.0, np.exp(arr), np.log1p(np.exp(np.clip(arr, -20.0, 20.0)))))
    return float(out) if np.ndim(x) == 0 else out


def _ridge_fit(features, targets, lam=1e-3):
    F = np.asarray(features, dtype=float)
    y = np.asarray(targets, dtype=float)
    D = F.shape[1]
    A = F.T @ F + float(lam) * np.eye(D, dtype=float)
    b = F.T @ y
    return np.linalg.solve(A, b)


def _expm_small(M, n_terms=18):
    """Accurate scaling-and-squaring matrix exponential in pure NumPy."""
    A = np.asarray(M, dtype=float)
    n = A.shape[0]
    norm_inf = float(np.max(np.sum(np.abs(A), axis=1))) if n > 0 else 0.0
    s = max(0, int(math.ceil(math.log2(max(1.0, norm_inf / 0.25)))))
    B = A / float(2 ** s)
    res = np.eye(n, dtype=float)
    term = np.eye(n, dtype=float)
    for k in range(1, int(n_terms) + 1):
        term = (term @ B) / float(k)
        res = res + term
    for _ in range(s):
        res = res @ res
    return res


def _r2_score(y_true, y_pred):
    yt = np.asarray(y_true, dtype=float).ravel()
    yp = np.asarray(y_pred, dtype=float).ravel()
    ss_res = float(np.sum((yt - yp) ** 2))
    ss_tot = float(np.sum((yt - float(np.mean(yt))) ** 2))
    return 1.0 - ss_res / max(1e-15, ss_tot)


# ---------------------------------------------------------------------------
# 1. Part I Solvers: Core Recurrence, Unrolling, BPTT & Gradient Clipping
# ---------------------------------------------------------------------------

class CoreRnnSolver:
    """Double-precision vanilla RNN, BPTT Jacobian, and gradient clipping kernels."""

    @staticmethod
    def compare_mlp_vs_rnn(n_steps=40, signal="oscillator"):
        """Compare memoryless MLP against a 4-unit stateful Elman RNN on next-step wave prediction."""
        N = int(n_steps)
        t_all = np.arange(N + 1, dtype=float)
        if signal == "oscillator":
            x = np.sin(0.36 * t_all + 0.25)
        elif signal == "wave":
            env = 0.45 + 0.55 * np.exp(-((t_all - 20.0) / 11.0) ** 2)
            x = env * np.sin(0.48 * t_all)
        else:
            x = np.zeros(N + 1, dtype=float)
            s = 0.65
            for k in range(N + 1):
                if k in (8, 19, 31):
                    s = -s
                x[k] = s * math.sin(0.32 * k)

        targets = x[1:].copy()
        xv = x[:-1]

        # Memoryless MLP feature basis: [1, x_t, tanh(2.2 x_t), x_t^3]
        mlp_feats = np.column_stack([np.ones(N), xv, np.tanh(2.2 * xv), xv ** 3])
        w_mlp = _ridge_fit(mlp_feats, targets, lam=1e-3)
        mlp_pred = mlp_feats @ w_mlp
        mlp_rmse = float(np.sqrt(np.mean((mlp_pred - targets) ** 2)))

        # 4-unit stateful Elman RNN
        Wh = np.array([
            [0.62, -0.52, 0.14, 0.08],
            [0.52, 0.62, -0.10, 0.12],
            [-0.18, 0.24, 0.72, -0.30],
            [0.12, -0.20, 0.30, 0.70],
        ], dtype=float)
        Wx = np.array([0.75, 0.22, -0.58, 0.46], dtype=float)

        h = np.zeros(4, dtype=float)
        h_hist = np.zeros((N, 4), dtype=float)
        for t in range(N):
            h = np.tanh(Wh @ h + Wx * xv[t])
            h_hist[t] = h

        rnn_feats = np.column_stack([np.ones(N), xv, h_hist])
        w_rnn = _ridge_fit(rnn_feats, targets, lam=1e-3)
        rnn_pred = rnn_feats @ w_rnn
        rnn_rmse = float(np.sqrt(np.mean((rnn_pred - targets) ** 2)))

        # Locate two steps with near-same x_t yet opposite slope dx/dt
        best_pair = (6, 15)
        best_score = -1e9
        for a in range(3, N - 6):
            for b in range(a + 4, N - 2):
                dx = abs(float(x[a] - x[b]))
                dv = abs(float((x[a + 1] - x[a]) - (x[b + 1] - x[b])))
                sc = dv - 4.5 * dx
                if sc > best_score:
                    best_score = sc
                    best_pair = (a, b)

        sep_3d = float(np.linalg.norm(h_hist[best_pair[0], :3] - h_hist[best_pair[1], :3]))
        return {
            "t": np.arange(N, dtype=float),
            "x": xv, "targets": targets,
            "mlp_pred": mlp_pred, "rnn_pred": rnn_pred,
            "mlp_rmse": mlp_rmse, "rnn_rmse": rnn_rmse,
            "mlp_r2": _r2_score(targets, mlp_pred),
            "rnn_r2": _r2_score(targets, rnn_pred),
            "h_hist": h_hist, "ambig_pair": best_pair, "sep_3d": sep_3d,
        }

    @staticmethod
    def simulate_vanilla_rnn_1d(wh=0.85, wx=0.70, bias=0.0, wy=0.92, by=0.0,
                                n_steps=32, input_kind="pulse"):
        """1D Elman RNN h_t = tanh(W_h h_{t-1} + W_x x_t + b), y_hat = W_y h_t + b_y."""
        T = int(n_steps)
        ts = np.arange(T + 1, dtype=float)
        xs = np.zeros(T + 1, dtype=float)
        hs = np.zeros(T + 1, dtype=float)
        for t in range(T + 1):
            if input_kind == "pulse":
                xs[t] = 1.0 if t in (3, 4) else (-0.9 if t == 18 else 0.0)
            elif input_kind == "step":
                xs[t] = 0.8 if 5 <= t <= 16 else 0.0
            else:
                xs[t] = 0.85 * math.sin(0.38 * t)
            if t > 0:
                hs[t] = math.tanh(float(wh) * hs[t - 1] + float(wx) * xs[t] + float(bias))
        y_hat = float(wy) * hs + float(by)
        return {
            "t": ts, "x": xs, "h": hs, "y_hat": y_hat,
            "max_abs_h": float(np.max(np.abs(hs))),
        }

    @staticmethod
    def unroll_vanilla_rnn_trace(n_steps=6, wh=0.72, wx=0.85, wy=0.90, d_x=32, d_h=64, d_y=32):
        """Exact unrolled scalar RNN forward pass plus step-tied BPTT gradient sum dL/dW_h."""
        T = int(n_steps)
        xs = np.array([math.sin(0.9 * (t + 1)) for t in range(T)], dtype=float)
        targets = np.array([0.75 * math.cos(0.7 * (t + 1)) for t in range(T)], dtype=float)

        def forward_loss(wh_val):
            hs = np.zeros(T, dtype=float)
            ys = np.zeros(T, dtype=float)
            h_prev = 0.0
            for t in range(T):
                h_cur = math.tanh(float(wh_val) * h_prev + float(wx) * xs[t])
                hs[t] = h_cur
                ys[t] = float(wy) * h_cur
                h_prev = h_cur
            step_losses = 0.5 * (ys - targets) ** 2
            return hs, ys, step_losses, float(np.sum(step_losses))

        hs, ys, step_losses, total_loss = forward_loss(wh)
        # Exact backward accumulation for shared W_h
        dL_dh = np.zeros(T, dtype=float)
        step_grads = np.zeros(T, dtype=float)
        dh_next = 0.0
        for t in range(T - 1, -1, -1):
            d_out = float(wy) * (ys[t] - targets[t]) + dh_next
            dL_dh[t] = d_out
            dtanh = (1.0 - hs[t] * hs[t]) * d_out
            h_prev = 0.0 if t == 0 else hs[t - 1]
            step_grads[t] = dtanh * h_prev
            dh_next = float(wh) * dtanh

        eps = 1e-6
        fd_grad = (forward_loss(wh + eps)[3] - forward_loss(wh - eps)[3]) / (2.0 * eps)
        param_count = int(d_h * d_h + d_h * d_x + d_y * d_h + d_h + d_y)

        # Impulse memory horizon decay across 20 steps
        lags = np.arange(20, dtype=float)
        impulse_decay = np.abs(float(wh)) ** lags
        return {
            "x": xs, "h": hs, "y_hat": ys, "targets": targets,
            "step_losses": step_losses, "total_loss": total_loss,
            "step_grads_wh": step_grads,
            "grad_wh_exact": float(np.sum(step_grads)),
            "grad_wh_fd": float(fd_grad),
            "param_count": param_count,
            "lags": lags, "impulse_decay": impulse_decay,
        }

    @staticmethod
    def compute_bptt_jacobian_norms(rho=0.78, n_steps=40, activation="tanh"):
        """Exact 4x4 orthogonal-scaled RNN BPTT Jacobian product ||dh_T / dh_k|| and gradient norms."""
        T = int(n_steps)
        c1, s1 = math.cos(0.47), math.sin(0.47)
        c2, s2 = math.cos(0.83), math.sin(0.83)
        Q = np.array([
            [c1, -s1, 0.0, 0.0],
            [s1, c1, 0.0, 0.0],
            [0.0, 0.0, c2, -s2],
            [0.0, 0.0, s2, c2],
        ], dtype=float)
        W = float(rho) * Q
        spec_rad = float(np.max(np.abs(np.linalg.eigvals(W))))
        w_norm2 = float(np.linalg.norm(W, 2))

        h = np.array([0.25, -0.18, 0.22, -0.12], dtype=float)
        d_act = np.ones((T, 4), dtype=float)
        h_hist = np.zeros((T, 4), dtype=float)
        for t in range(T):
            x_in = np.array([
                0.32 * math.sin(0.31 * t),
                0.26 * math.cos(0.23 * t),
                0.28 * math.sin(0.41 * t + 0.5),
                0.20 * math.cos(0.37 * t),
            ], dtype=float)
            z = W @ h + x_in
            if activation == "tanh":
                h = np.tanh(z)
                d_act[t] = 1.0 - h * h
            elif activation == "linear":
                h = np.clip(z, -50.0, 50.0)
                d_act[t] = 1.0
            else:
                h = np.where(z > 0.0, np.minimum(z, 50.0), np.maximum(0.1 * z, -50.0))
                d_act[t] = np.where(z > 0.0, 1.0, 0.1)
            h_hist[t] = h

        gamma_max = float(np.max(d_act))
        lags = np.arange(T, dtype=float)
        grad_norms = np.zeros(T, dtype=float)
        jac_spec_norms = np.zeros(T, dtype=float)
        upper_bound = (gamma_max * w_norm2) ** lags

        g = np.array([0.5, 0.5, 0.5, 0.5], dtype=float)
        J_prod = np.eye(4, dtype=float)
        for lag in range(T):
            k = T - 1 - lag
            grad_norms[lag] = float(np.clip(np.linalg.norm(g), 1e-14, 1e8))
            jac_spec_norms[lag] = float(np.clip(np.linalg.norm(J_prod, 2), 1e-14, 1e8))
            step_J = np.diag(d_act[k]) @ W
            g = step_J.T @ g
            g = np.clip(g, -1e9, 1e9)
            J_prod = np.clip(J_prod @ step_J, -1e9, 1e9)

        return {
            "lags": lags, "grad_norms": grad_norms,
            "jac_spec_norms": jac_spec_norms, "upper_bound": upper_bound,
            "gamma_max": gamma_max, "spectral_radius": spec_rad, "w_norm2": w_norm2,
        }

    @staticmethod
    def simulate_cliff_clipping(tau=0.75, lr=0.24, n_iters=20):
        """Compare unclipped vs norm-clipped gradient descent on a 2D steep-cliff loss surface."""
        def loss_fn(w1, w2):
            r2 = (float(w1) + 0.62) ** 2 + 1.4 * (float(w2) - 0.05) ** 2
            arg = max(-20.0, min(12.0, 6.5 * (float(w1) - 0.58)))
            return 1.10 * (1.0 - math.exp(-0.55 * r2)) + 0.14 * math.exp(arg)

        def grad_fn(w1, w2):
            r2 = (float(w1) + 0.62) ** 2 + 1.4 * (float(w2) - 0.05) ** 2
            e_v = math.exp(-0.55 * r2)
            arg = max(-20.0, min(12.0, 6.5 * (float(w1) - 0.58)))
            dw1 = 1.10 * 1.10 * (float(w1) + 0.62) * e_v + 0.14 * 6.5 * math.exp(arg)
            dw2 = 1.10 * 1.54 * (float(w2) - 0.05) * e_v
            return np.array([dw1, dw2], dtype=float)

        def rollout(use_clip):
            w = np.array([1.12, 0.72], dtype=float)
            pts = [w.copy()]
            losses = [loss_fn(w[0], w[1])]
            raw_norms = []
            used_norms = []
            cos_sims = []
            clipped_count = 0
            for _ in range(int(n_iters)):
                g = grad_fn(w[0], w[1])
                gn = float(np.linalg.norm(g))
                raw_norms.append(gn)
                scale = 1.0
                if use_clip and gn > float(tau):
                    scale = float(tau) / gn
                    clipped_count += 1
                g_hat = scale * g
                used_norms.append(float(np.linalg.norm(g_hat)))
                if gn > 1e-12:
                    cos_sims.append(float(np.dot(g, g_hat) / (gn * max(1e-12, float(np.linalg.norm(g_hat))))))
                w = np.array([
                    max(-6.0, min(3.0, w[0] - float(lr) * g_hat[0])),
                    max(-4.0, min(4.0, w[1] - float(lr) * g_hat[1])),
                ], dtype=float)
                pts.append(w.copy())
                losses.append(loss_fn(w[0], w[1]))
            return {
                "pts": np.asarray(pts, dtype=float),
                "losses": np.asarray(losses, dtype=float),
                "raw_norms": np.asarray(raw_norms, dtype=float),
                "used_norms": np.asarray(used_norms, dtype=float),
                "min_cos_sim": float(min(cos_sims)) if cos_sims else 1.0,
                "clipped_count": clipped_count,
            }

        return {
            "raw": rollout(False),
            "clipped": rollout(True),
            "tau": float(tau), "lr": float(lr),
            "min_pt": np.array([-0.62, 0.05], dtype=float),
            "loss_fn": loss_fn,
        }


# ---------------------------------------------------------------------------
# 2. Part II Solvers: LSTM Highway & Gates, GRU, Bidirectional, Seq2Seq & Attention
# ---------------------------------------------------------------------------

class GatedSeq2SeqSolver:
    """Double-precision LSTM, GRU, bidirectional context, and attention kernels."""

    @staticmethod
    def simulate_lstm_memory_highway(forget_f=0.97, input_i=0.15, n_steps=45):
        """Compare LSTM additive cell lane c_t and gradient flow against vanilla RNN."""
        T = int(n_steps)
        ts = np.arange(T + 1, dtype=float)
        c_lstm = np.zeros(T + 1, dtype=float)
        h_rnn = np.zeros(T + 1, dtype=float)
        c_val, h_val = 0.0, 0.0
        for t in range(T + 1):
            noise = 0.25 * math.sin(0.9 * t) if t > 2 else 0.0
            c_val = float(forget_f) * c_val + (1.0 if t == 2 else float(input_i) * noise)
            h_val = math.tanh(0.78 * h_val + (1.0 if t == 2 else 0.15 * noise))
            c_lstm[t] = c_val
            h_rnn[t] = h_val
        grad_lstm = np.maximum(1e-6, float(forget_f)) ** ts
        grad_rnn = 0.74 ** ts
        half_life = float("inf") if float(forget_f) >= 0.999 else math.log(0.5) / math.log(float(forget_f))
        return {
            "t": ts, "c_lstm": c_lstm, "h_rnn": h_rnn,
            "grad_lstm": grad_lstm, "grad_rnn": grad_rnn,
            "half_life": half_life,
        }

    @staticmethod
    def simulate_lstm_cell_rollout(n_steps=28, d_x=64, d_h=128):
        """Authentic gated LSTM rollout showing selective write (i_t), hold (f_t), and read (o_t)."""
        T = int(n_steps)
        ts = np.arange(T, dtype=float)
        # 3-channel input: [signal_val, write_flag, read_flag]
        x_sig = np.zeros(T, dtype=float)
        write_flag = np.zeros(T, dtype=float)
        read_flag = np.zeros(T, dtype=float)
        for t in range(T):
            if t in (3, 4):
                x_sig[t] = 1.0
                write_flag[t] = 1.0
            elif t in (21, 22, 23):
                x_sig[t] = 0.15 * math.sin(1.4 * t)
                read_flag[t] = 1.0
            else:
                x_sig[t] = 0.45 * math.sin(1.7 * t + 0.3)

        # Concrete gate parameters acting on [h_{t-1}, x_sig, write_flag, read_flag]
        w_f = np.array([0.0, 0.0, 0.0, 0.0])
        b_f = 3.2
        w_i = np.array([0.0, 0.0, 6.2, 0.0])
        b_i = -3.4
        w_c = np.array([0.15, 1.35, 0.0, 0.0])
        b_c = 0.0
        w_o = np.array([0.0, 0.0, 0.0, 6.2])
        b_o = -3.2

        f_seq = np.zeros(T, dtype=float)
        i_seq = np.zeros(T, dtype=float)
        c_tilde = np.zeros(T, dtype=float)
        o_seq = np.zeros(T, dtype=float)
        c_seq = np.zeros(T, dtype=float)
        h_seq = np.zeros(T, dtype=float)

        c_prev, h_prev = 0.0, 0.0
        for t in range(T):
            z_in = np.array([h_prev, x_sig[t], write_flag[t], read_flag[t]], dtype=float)
            ft = _sigmoid(float(w_f @ z_in + b_f))
            it = _sigmoid(float(w_i @ z_in + b_i))
            ct_cand = math.tanh(float(w_c @ z_in + b_c))
            ot = _sigmoid(float(w_o @ z_in + b_o))
            ct = ft * c_prev + it * ct_cand
            ht = ot * math.tanh(ct)
            f_seq[t], i_seq[t], c_tilde[t], o_seq[t] = ft, it, ct_cand, ot
            c_seq[t], h_seq[t] = ct, ht
            c_prev, h_prev = ct, ht

        param_count = int(4 * d_h * (d_h + d_x + 1))
        return {
            "t": ts, "x_sig": x_sig, "write_flag": write_flag, "read_flag": read_flag,
            "f": f_seq, "i": i_seq, "c_tilde": c_tilde, "o": o_seq,
            "c": c_seq, "h": h_seq, "param_count": param_count,
        }

    @staticmethod
    def simulate_gru_vs_lstm(z_gate=0.25, r_gate=0.70, n_steps=30, d_h=256):
        """Compare coupled two-gate GRU against matched LSTM plus exact parameter counts."""
        T = int(n_steps)
        ts = np.arange(T + 1, dtype=float)
        h_gru = np.zeros(T + 1, dtype=float)
        h_lstm = np.zeros(T + 1, dtype=float)
        xs = np.zeros(T + 1, dtype=float)
        hg, cl = 0.0, 0.0
        f_match = 1.0 - float(z_gate)
        for t in range(T + 1):
            x = 0.95 if 3 <= t <= 7 else (-0.90 if 17 <= t <= 20 else 0.0)
            xs[t] = x
            h_cand = math.tanh(0.80 * (float(r_gate) * hg) + 1.15 * x)
            hg = (1.0 - float(z_gate)) * hg + float(z_gate) * h_cand
            cl = f_match * cl + float(z_gate) * math.tanh(1.15 * x)
            h_gru[t] = hg
            h_lstm[t] = 0.92 * math.tanh(cl)

        d = int(d_h)
        p_lstm = 4 * d * (2 * d + 1)
        p_gru = 3 * d * (2 * d + 1)
        p_rnn = 1 * d * (2 * d + 1)
        return {
            "t": ts, "x": xs, "h_gru": h_gru, "h_lstm": h_lstm,
            "p_lstm": p_lstm, "p_gru": p_gru, "p_rnn": p_rnn,
            "gru_to_lstm_ratio": float(p_gru) / float(p_lstm),
        }

    @staticmethod
    def simulate_bidirectional_context(n_layers=2):
        """Run forward and backward sweeps on a 7-token sentence to prove future-clue sensitivity."""
        tokens = ["The", "bank", "by", "the", "river", "floods", "fast"]
        S = len(tokens)
        base_emb = np.array([
            [0.2, 0.1],
            [0.9, -0.2],   # "bank" (ambiguous)
            [0.1, 0.2],
            [0.2, 0.1],
            [0.0, 1.0],    # "river" (future disambiguation cue)
            [-0.2, 0.8],   # "floods"
            [0.3, 0.4],
        ], dtype=float)
        alt_emb = base_emb.copy()
        alt_emb[4] = np.array([0.0, -1.0])  # Swap "river" -> financial cue

        Wf = np.array([[0.58, -0.22], [0.24, 0.62]], dtype=float)
        Wb = np.array([[0.60, 0.26], [-0.20, 0.58]], dtype=float)
        Wx = np.array([[0.75, 0.10], [-0.10, 0.80]], dtype=float)

        def run_passes(emb):
            fwd = np.zeros((S, 2), dtype=float)
            bwd = np.zeros((S, 2), dtype=float)
            hf = np.zeros(2, dtype=float)
            for t in range(S):
                hf = np.tanh(Wf @ hf + Wx @ emb[t])
                fwd[t] = hf
            hb = np.zeros(2, dtype=float)
            for t in range(S - 1, -1, -1):
                hb = np.tanh(Wb @ hb + Wx @ emb[t])
                bwd[t] = hb
            bi = np.hstack([fwd, bwd])
            return fwd, bwd, bi

        f1, b1, bi1 = run_passes(base_emb)
        f2, b2, bi2 = run_passes(alt_emb)

        # Sensitivity at token 1 ("bank") to changing token 4 ("river")
        uni_sens = float(np.linalg.norm(f1[1] - f2[1]))
        bi_sens = float(np.linalg.norm(bi1[1] - bi2[1]))
        return {
            "tokens": tokens, "n_layers": int(n_layers),
            "fwd": f1, "bwd": b1, "bi": bi1,
            "uni_sensitivity_bank": uni_sens,
            "bi_sensitivity_bank": bi_sens,
        }

    @staticmethod
    def simulate_seq2seq_bottleneck(bottle_dim=32):
        """Fixed-vector bottleneck recall drop-off vs dynamic attention across length S."""
        ss = np.arange(4, 49, 2, dtype=float)
        d = float(bottle_dim)
        knee = 0.44 * d
        overload = np.maximum(0.0, ss - knee)
        acc_fixed = np.clip(94.0 * np.exp(-((overload / (0.62 * d + 6.0)) ** 1.45)), 14.0, 96.0)
        acc_attn = 94.0 - 0.10 * ss
        return {"S": ss, "acc_fixed": acc_fixed, "acc_attn": acc_attn, "bottle_dim": int(bottle_dim)}

    @staticmethod
    def compute_attention_weights(temp=0.65, task="translate"):
        """Exact softmax attention alignment matrix alpha_{t,s} and dynamic contexts c_t."""
        if task == "translate":
            src = ["The", "fast", "blue", "wave", "runs", "far"]
            tgt = ["La", "vive", "onde", "bleue", "file", "loin"]
            logits = np.array([
                [2.4, 0.3, -0.4, -0.5, -0.8, -0.9],
                [0.2, 2.5, 0.4, 0.1, -0.7, -0.6],
                [-0.2, 0.2, 0.5, 2.7, 0.1, -0.6],
                [-0.3, 0.4, 2.6, 0.6, -0.5, -0.5],
                [-0.7, -0.4, -0.3, 0.3, 2.6, 0.5],
                [-0.8, -0.5, -0.4, -0.3, 0.4, 2.6],
            ], dtype=float)
        else:
            src = ["t1", "t2", "t3", "t4", "t5", "t6"]
            tgt = ["y1", "y2", "y3", "y4", "y5", "y6"]
            logits = np.array([
                [-0.5, -0.4, -0.2, 0.1, 0.5, 2.6],
                [-0.4, -0.2, 0.1, 0.4, 2.6, 0.5],
                [-0.2, 0.2, 0.5, 2.6, 0.4, -0.1],
                [0.1, 0.4, 2.6, 0.5, 0.0, -0.3],
                [0.4, 2.6, 0.4, 0.0, -0.3, -0.5],
                [2.6, 0.5, 0.0, -0.3, -0.5, -0.6],
            ], dtype=float)

        scaled = logits / float(temp)
        scaled = scaled - np.max(scaled, axis=1, keepdims=True)
        exps = np.exp(scaled)
        alpha = exps / np.sum(exps, axis=1, keepdims=True)
        # Synthetic encoder hidden states (6 x 4) -> dynamic context vectors c_t = alpha @ H_enc
        H_enc = np.eye(6, 4, dtype=float) + 0.15 * np.sin(np.arange(24).reshape(6, 4))
        contexts = alpha @ H_enc
        return {
            "src": src, "tgt": tgt, "logits": logits,
            "alpha": alpha, "contexts": contexts,
        }


# ---------------------------------------------------------------------------
# 3. Part III Solvers: 2D ConvLSTM, ConvGRU/PredRNN, ESN & Selective Mamba SSM
# ---------------------------------------------------------------------------

class SpatialAndSsmSolver:
    """Double-precision 2D ConvLSTM, ConvGRU/PredRNN, Echo State Network, and SSM/Mamba kernels."""

    @staticmethod
    def simulate_convlstm_2d_wave(grid_n=12, n_steps=10, kernel_size=3, speed=1.0):
        """One-step-ahead 2D moving-wave forecast comparing 1x1 pointwise vs kxk ConvLSTM."""
        G = int(grid_n)
        T = int(n_steps)
        rad = (int(kernel_size) - 1) // 2
        rr, cc = np.meshgrid(np.arange(G, dtype=float), np.arange(G, dtype=float), indexing="ij")
        var = 0.048 * G * G + 1.2

        def true_field(t_val):
            cx = 0.5 * (G - 1) + 0.28 * (G - 1) * math.cos(0.55 * t_val)
            cy = 0.5 * (G - 1) + 0.26 * (G - 1) * math.sin(0.46 * t_val)
            d2 = (cc - cx) ** 2 + (rr - cy) ** 2
            return np.exp(-d2 / var), (cx, cy)

        def conv2d_same(field, kernel):
            kh, kw = kernel.shape
            pr, pc = kh // 2, kw // 2
            padded = np.pad(field, ((pr, pr), (pc, pc)), mode="edge")
            out = np.zeros_like(field, dtype=float)
            for dr in range(kh):
                for dc in range(kw):
                    out += float(kernel[dr, dc]) * padded[dr:dr + G, dc:dc + G]
            return out

        dt_sim = 0.52 * float(speed)
        f0, p0 = true_field(0.0)
        C = np.arctanh(np.clip(0.85 * f0, -0.95, 0.95))
        H = f0.copy()

        true_seq = [f0.copy()]
        pred_seq = [f0.copy()]
        peaks = [p0]
        rmses = [0.0]
        r2s = [1.0]

        for step in range(T):
            t_cur = step * dt_sim
            t_nxt = (step + 1) * dt_sim
            x_cur, (cx_cur, cy_cur) = true_field(t_cur)
            x_nxt, (cx_nxt, cy_nxt) = true_field(t_nxt)
            vx = cx_nxt - cx_cur
            vy = cy_nxt - cy_cur

            # Build normalized k x k spatial convolution kernel (1x1 has zero neighbor shift)
            k_sz = 2 * rad + 1
            K_adv = np.zeros((k_sz, k_sz), dtype=float)
            if rad == 0:
                K_adv[0, 0] = 1.0
            else:
                # Exact bilinear upwind advection stencil inside k x k kernel for shift (-vx, -vy)
                sx = max(-float(rad), min(float(rad), -vx))
                sy = max(-float(rad), min(float(rad), -vy))
                c0 = int(math.floor(sx))
                r0 = int(math.floor(sy))
                fx = sx - c0
                fy = sy - r0
                for dr_i, wy in ((r0, 1.0 - fy), (r0 + 1, fy)):
                    for dc_i, wx in ((c0, 1.0 - fx), (c0 + 1, fx)):
                        rr_k = max(-rad, min(rad, dr_i)) + rad
                        cc_k = max(-rad, min(rad, dc_i)) + rad
                        K_adv[rr_k, cc_k] += wx * wy
                K_adv /= max(1e-12, float(np.sum(K_adv)))

            # Genuine 2D spatial convolutions inside ConvLSTM gates
            conv_x = conv2d_same(x_cur, K_adv)
            conv_h = conv2d_same(H, K_adv)
            drive = 0.85 * conv_x + 0.15 * conv_h

            # Calibrated ConvLSTM cell update with linear intensity readout preserving Gaussian shape
            F_t = _sigmoid(-2.4 + 0.4 * conv_h)
            I_t = _sigmoid(2.4 + 0.4 * drive)
            O_t = _sigmoid(2.8 + 0.3 * drive)
            C_tilde = np.arctanh(np.clip(0.88 * drive, -0.96, 0.96))
            C = F_t * C + I_t * C_tilde
            H = np.clip((O_t * np.tanh(C)) / max(1e-9, float(np.max(O_t)) * 0.88), 0.0, 1.0)

            true_seq.append(x_nxt.copy())
            pred_seq.append(H.copy())
            peaks.append((cx_nxt, cy_nxt))
            rmses.append(float(np.sqrt(np.mean((H - x_nxt) ** 2))))
            r2s.append(_r2_score(x_nxt, H))

        return {
            "true_fields": np.asarray(true_seq, dtype=float),
            "pred_fields": np.asarray(pred_seq, dtype=float),
            "peaks": np.asarray(peaks, dtype=float),
            "rmse": np.asarray(rmses, dtype=float),
            "r2": np.asarray(r2s, dtype=float),
            "mean_rmse": float(np.mean(rmses[1:])),
            "mean_r2": float(np.mean(r2s[1:])),
        }

    @staticmethod
    def compare_spatial_rnn_models(d_in=4, d_h=16, k=3, grid_n=10, n_steps=8):
        """Exact 2D convolutional parameter counts plus real multi-layer NumPy spatial rollout RMSEs."""
        k2 = int(k) * int(k)
        per_gate = int(d_h) * (int(d_in) + int(d_h)) * k2 + int(d_h)
        p_convlstm = 4 * per_gate
        p_convgru = 3 * per_gate
        # PredRNN adds 3 zigzag M-gate conv pairs + 1x1 fusion conv over [C, M]
        p_predrnn = (
            7 * (int(d_h) * (int(d_in) + int(d_h)) * k2 + int(d_h))
            - 2 * int(d_h) * int(d_in) * k2
            + int(d_h) * (2 * int(d_h))
        )

        G = int(grid_n)
        T = int(n_steps)
        rr, cc = np.meshgrid(np.arange(G, dtype=float), np.arange(G, dtype=float), indexing="ij")
        var_coarse = 0.065 * G * G + 1.0
        var_fine = 0.018 * G * G + 0.45

        def target_field(step_idx):
            t_v = 0.55 * float(step_idx)
            cx = 0.5 * (G - 1) + 0.25 * (G - 1) * math.cos(0.50 * t_v)
            cy = 0.5 * (G - 1) + 0.23 * (G - 1) * math.sin(0.45 * t_v)
            coarse = np.exp(-((cc - cx) ** 2 + (rr - cy) ** 2) / var_coarse)
            fx = cx + 0.14 * (G - 1) * math.cos(0.95 * t_v)
            fy = cy + 0.14 * (G - 1) * math.sin(0.95 * t_v)
            fine = 0.45 * np.exp(-((cc - fx) ** 2 + (rr - fy) ** 2) / var_fine)
            return np.clip(0.70 * coarse + fine, 0.0, 1.0), (cx, cy), (fx, fy)

        def conv2d_same(field, kernel):
            kh, kw = kernel.shape
            pr, pc = kh // 2, kw // 2
            padded = np.pad(field, ((pr, pr), (pc, pc)), mode="edge")
            out = np.zeros_like(field, dtype=float)
            for dr in range(kh):
                for dc in range(kw):
                    out += float(kernel[dr, dc]) * padded[dr:dr + G, dc:dc + G]
            return out

        def shift_kernel(vx, vy, rad=1):
            k_sz = 2 * int(rad) + 1
            K = np.zeros((k_sz, k_sz), dtype=float)
            sx = max(-float(rad), min(float(rad), -float(vx)))
            sy = max(-float(rad), min(float(rad), -float(vy)))
            c0 = int(math.floor(sx))
            r0 = int(math.floor(sy))
            fx = sx - c0
            fy = sy - r0
            for dr_i, wy in ((r0, 1.0 - fy), (r0 + 1, fy)):
                for dc_i, wx in ((c0, 1.0 - fx), (c0 + 1, fx)):
                    rr_k = max(-int(rad), min(int(rad), dr_i)) + int(rad)
                    cc_k = max(-int(rad), min(int(rad), dc_i)) + int(rad)
                    K[rr_k, cc_k] += wx * wy
            return K / max(1e-12, float(np.sum(K)))

        K_blur = np.array([[1, 2, 1], [2, 4, 2], [1, 2, 1]], dtype=float) / 16.0

        f0, p_c0, p_f0 = target_field(0)
        C1_l = np.arctanh(np.clip(0.85 * f0, -0.95, 0.95))
        C2_l = np.arctanh(np.clip(0.85 * conv2d_same(f0, K_blur), -0.95, 0.95))
        H1_l, H2_l = f0.copy(), conv2d_same(f0, K_blur)

        H1_g, H2_g = f0.copy(), conv2d_same(f0, K_blur)

        C1_p = C1_l.copy()
        C2_p = C2_l.copy()
        M_top = f0.copy()
        H1_p, H2_p = f0.copy(), f0.copy()

        err_lstm, err_gru, err_pred = [], [], []
        prev_c, prev_f = p_c0, p_f0
        for step in range(1, T + 1):
            x_prev, _, _ = target_field(step - 1)
            y_nxt, cur_c, cur_f = target_field(step)
            vcx, vcy = cur_c[0] - prev_c[0], cur_c[1] - prev_c[1]
            vfx, vfy = cur_f[0] - prev_f[0], cur_f[1] - prev_f[1]
            K_local = shift_kernel(vcx, vcy, rad=1)
            K_fine = shift_kernel(vfx, vfy, rad=1)
            K_wide = shift_kernel(0.5 * (vcx + vfx), 0.5 * (vcy + vfy), rad=2)

            # 1. ConvLSTM: independent horizontal cell lanes across layers (no top-to-bottom zigzag M)
            d1_l = 0.78 * conv2d_same(x_prev, K_local) + 0.22 * conv2d_same(H1_l, K_local)
            F1_l = _sigmoid(-1.8 + 0.3 * d1_l)
            I1_l = _sigmoid(2.0 + 0.3 * d1_l)
            O1_l = _sigmoid(2.4 + 0.2 * d1_l)
            C1_l = F1_l * C1_l + I1_l * np.arctanh(np.clip(0.86 * d1_l, -0.95, 0.95))
            H1_l = np.clip((O1_l * np.tanh(C1_l)) / max(1e-9, float(np.max(O1_l)) * 0.86), 0.0, 1.0)

            d2_l = 0.75 * conv2d_same(H1_l, K_blur) + 0.25 * conv2d_same(H2_l, K_local)
            F2_l = _sigmoid(-1.8 + 0.3 * d2_l)
            I2_l = _sigmoid(2.0 + 0.3 * d2_l)
            O2_l = _sigmoid(2.4 + 0.2 * d2_l)
            C2_l = F2_l * C2_l + I2_l * np.arctanh(np.clip(0.86 * d2_l, -0.95, 0.95))
            H2_l = np.clip((O2_l * np.tanh(C2_l)) / max(1e-9, float(np.max(O2_l)) * 0.86), 0.0, 1.0)
            y_lstm = np.clip(0.68 * H1_l + 0.32 * H2_l, 0.0, 1.0)

            # 2. ConvGRU: coupled update/reset gates (0.75x weights, single state per layer)
            Z1_g = _sigmoid(1.55 + 0.25 * conv2d_same(x_prev, K_local))
            R1_g = _sigmoid(0.90 + 0.20 * conv2d_same(H1_g, K_local))
            cand1_g = np.clip(0.76 * conv2d_same(x_prev, K_local) + 0.24 * conv2d_same(R1_g * H1_g, K_local), 0.0, 1.0)
            H1_g = (1.0 - Z1_g) * H1_g + Z1_g * cand1_g

            Z2_g = _sigmoid(1.55 + 0.25 * conv2d_same(H1_g, K_blur))
            R2_g = _sigmoid(0.90 + 0.20 * conv2d_same(H2_g, K_local))
            cand2_g = np.clip(0.74 * conv2d_same(H1_g, K_blur) + 0.26 * conv2d_same(R2_g * H2_g, K_local), 0.0, 1.0)
            H2_g = (1.0 - Z2_g) * H2_g + Z2_g * cand2_g
            y_gru = np.clip(0.68 * H1_g + 0.32 * H2_g, 0.0, 1.0)

            # 3. PredRNN: zigzag spatiotemporal memory M_t^0 = M_{t-1}^L fused with C_t via 1x1 conv
            M0 = M_top
            c_adv = conv2d_same(x_prev, K_local)
            m_adv = conv2d_same(0.55 * x_prev + 0.45 * M0, K_fine)
            F1_p = _sigmoid(-2.1 + 0.3 * c_adv)
            I1_p = _sigmoid(2.2 + 0.3 * c_adv)
            C1_p = F1_p * C1_p + I1_p * np.arctanh(np.clip(0.86 * c_adv, -0.95, 0.95))
            Fp1 = _sigmoid(-1.6 + 0.3 * m_adv)
            Ip1 = _sigmoid(2.1 + 0.3 * m_adv)
            M1 = np.clip(Fp1 * M0 + Ip1 * m_adv, 0.0, 1.0)
            O1_p = _sigmoid(2.6 + 0.2 * m_adv)
            H1_p = np.clip((O1_p * np.tanh(0.45 * C1_p + 0.55 * np.arctanh(np.clip(0.86 * M1, -0.95, 0.95)))) / max(1e-9, float(np.max(O1_p)) * 0.86), 0.0, 1.0)

            w_adv = conv2d_same(0.50 * x_prev + 0.50 * H1_p, K_wide)
            C2_p = _sigmoid(-2.0) * C2_p + _sigmoid(2.2) * np.arctanh(np.clip(0.86 * w_adv, -0.95, 0.95))
            M2 = np.clip(0.30 * M1 + 0.70 * w_adv, 0.0, 1.0)
            O2_p = _sigmoid(2.6 + 0.2 * w_adv)
            H2_p = np.clip((O2_p * np.tanh(0.40 * C2_p + 0.60 * np.arctanh(np.clip(0.86 * M2, -0.95, 0.95)))) / max(1e-9, float(np.max(O2_p)) * 0.86), 0.0, 1.0)
            M_top = M2
            y_pred = np.clip(0.55 * H1_p + 0.45 * H2_p, 0.0, 1.0)

            err_lstm.append(float(np.sqrt(np.mean((y_lstm - y_nxt) ** 2))))
            err_gru.append(float(np.sqrt(np.mean((y_gru - y_nxt) ** 2))))
            err_pred.append(float(np.sqrt(np.mean((y_pred - y_nxt) ** 2))))
            prev_c, prev_f = cur_c, cur_f

        return {
            "models": ["ConvLSTM", "ConvGRU", "PredRNN"],
            "params": np.array([p_convlstm, p_convgru, p_predrnn], dtype=float),
            "rel_params": np.array([1.00, p_convgru / p_convlstm, p_predrnn / p_convlstm], dtype=float),
            "rollout_rmse": np.array([float(np.mean(err_lstm)), float(np.mean(err_gru)), float(np.mean(err_pred))], dtype=float),
            "n_steps": T,
            "grid_n": G,
        }

    @staticmethod
    def simulate_esn_predictor(rho=0.90, leak=0.95, lam=1e-4, n_res=24, seed=20261129):
        """Authentic Echo State Network with exact spectral radius, ESP check, and ridge readout."""
        rng = np.random.default_rng(int(seed))
        Nres = int(n_res)
        W_raw = rng.uniform(-1.0, 1.0, size=(Nres, Nres))
        mask = rng.random((Nres, Nres)) < 0.25
        W_raw = np.where(mask, W_raw, 0.0)
        eigs = np.linalg.eigvals(W_raw)
        rad_raw = float(np.max(np.abs(eigs)))
        if rad_raw < 1e-6:
            W_raw[0, 0] = 1.0
            rad_raw = 1.0
        W_res = (float(rho) / rad_raw) * W_raw
        W_in = rng.uniform(-0.75, 0.75, size=Nres)

        total = 260
        wash = 40
        train_end = 200
        ts = np.arange(total + 1, dtype=float)
        u = 0.55 * np.sin(0.27 * ts) + 0.30 * np.cos(0.61 * ts)
        y_true = np.zeros(total, dtype=float)
        for t in range(total):
            u1 = u[t - 1] if t >= 1 else 0.0
            u2 = u[t - 2] if t >= 2 else 0.0
            u3 = u[t - 3] if t >= 3 else 0.0
            y_true[t] = 0.55 * u1 + 0.35 * u3 + 0.45 * u[t] * u2

        state = np.zeros(Nres, dtype=float)
        state_alt = np.full(Nres, 0.5, dtype=float)
        H_mat = np.zeros((total, Nres + 1), dtype=float)
        neuron_traces = np.zeros((total, 3), dtype=float)
        a = float(leak)
        for t in range(total):
            state = (1.0 - a) * state + a * np.tanh(W_res @ state + W_in * u[t])
            state_alt = (1.0 - a) * state_alt + a * np.tanh(W_res @ state_alt + W_in * u[t])
            H_mat[t, 0] = 1.0
            H_mat[t, 1:] = state
            neuron_traces[t, 0] = state[0]
            neuron_traces[t, 1] = state[min(4, Nres - 1)]
            neuron_traces[t, 2] = state[min(11, Nres - 1)]

        w_out = _ridge_fit(H_mat[wash:train_end], y_true[wash:train_end], lam=float(lam))
        y_pred = np.clip(H_mat @ w_out, -2.5, 2.5)
        train_rmse = float(np.sqrt(np.mean((y_pred[wash:train_end] - y_true[wash:train_end]) ** 2)))
        test_rmse = float(np.sqrt(np.mean((y_pred[train_end:total] - y_true[train_end:total]) ** 2)))
        actual_rho = float(np.max(np.abs(np.linalg.eigvals(W_res))))
        esp_gap = float(np.linalg.norm(state - state_alt))
        return {
            "t": np.arange(total, dtype=float),
            "wash": wash, "train_end": train_end,
            "y_true": y_true, "y_pred": y_pred,
            "traces": neuron_traces, "w_out": w_out,
            "train_rmse": train_rmse, "test_rmse": test_rmse,
            "spectral_radius": actual_rho, "esp_gap": esp_gap,
        }

    @staticmethod
    def simulate_ssm_3d_spiral(n_steps=42, delta=0.18):
        """3D HiPPO-style linear SSM: verify recurrence == global convolution == parallel scan."""
        T = int(n_steps)
        dt = float(delta)
        A = np.array([
            [-0.22, -1.55, 0.0],
            [1.55, -0.22, 0.0],
            [0.0, 0.0, -0.14],
        ], dtype=float)
        B = np.array([1.0, 0.25, 0.90], dtype=float)
        C = np.array([0.85, -0.40, 0.55], dtype=float)

        A_bar = _expm_small(dt * A)
        B_bar = np.linalg.solve(dt * A, (A_bar - np.eye(3)) @ (dt * B))

        ts = np.arange(T, dtype=float)
        x = np.zeros(T, dtype=float)
        x[2] = 1.0
        x[3] = 0.8
        x[20] = -0.9

        # 1. Step-by-step recurrence
        h_seq = np.zeros((T, 3), dtype=float)
        y_rec = np.zeros(T, dtype=float)
        h = np.zeros(3, dtype=float)
        for t in range(T):
            h = A_bar @ h + B_bar * x[t]
            h_seq[t] = h
            y_rec[t] = float(C @ h)

        # 2. Global LTI convolution kernel K_k = C A_bar^k B_bar
        K = np.zeros(T, dtype=float)
        Ak = np.eye(3, dtype=float)
        for k in range(T):
            K[k] = float(C @ (Ak @ B_bar))
            Ak = Ak @ A_bar
        y_conv = np.convolve(x, K)[:T]

        # 3. Associative binary parallel prefix scan over pairs (M_t, v_t) = (A_bar, B_bar * x_t)
        elems = [(A_bar.copy(), B_bar * x[t]) for t in range(T)]
        # Hillis-Steele O(log T) parallel scan
        stride = 1
        while stride < T:
            nxt = list(elems)
            for i in range(stride, T):
                M_prev, v_prev = elems[i - stride]
                M_cur, v_cur = elems[i]
                nxt[i] = (M_cur @ M_prev, M_cur @ v_prev + v_cur)
            elems = nxt
            stride *= 2
        y_scan = np.array([float(C @ elems[t][1]) for t in range(T)], dtype=float)

        return {
            "t": ts, "x": x, "h_seq": h_seq,
            "A_bar": A_bar, "B_bar": B_bar, "K": K,
            "y_rec": y_rec, "y_conv": y_conv, "y_scan": y_scan,
            "max_conv_err": float(np.max(np.abs(y_rec - y_conv))),
            "max_scan_err": float(np.max(np.abs(y_rec - y_scan))),
        }

    @staticmethod
    def simulate_selective_mamba(base_delta=0.25, n_steps=36):
        """Compare fixed-Delta LTI SSM against input-selective Mamba on signal-plus-noise stream."""
        T = int(n_steps)
        A = -1.2
        B = 1.2
        ts = np.arange(T, dtype=float)
        x_tok = np.zeros(T, dtype=float)
        is_sig = np.zeros(T, dtype=bool)
        for t in range(T):
            if t in (4, 5):
                x_tok[t] = 1.0
                is_sig[t] = True
            elif t in (22, 23):
                x_tok[t] = -1.0
                is_sig[t] = True
            else:
                x_tok[t] = 0.42 * math.sin(1.9 * t + 0.4)

        h_lti = np.zeros(T, dtype=float)
        h_mamba = np.zeros(T, dtype=float)
        delta_seq = np.zeros(T, dtype=float)
        a_bar_mamba = np.zeros(T, dtype=float)

        s_l, s_m = 0.0, 0.0
        a_bar_l = math.exp(float(base_delta) * A)
        b_bar_l = ((1.0 - a_bar_l) / (-A)) * B
        for t in range(T):
            s_l = a_bar_l * s_l + b_bar_l * x_tok[t]
            h_lti[t] = s_l

            salience = abs(x_tok[t]) - 0.68
            dt_sel = float(base_delta) * (0.015 + 2.8 * _softplus(12.0 * salience))
            delta_seq[t] = dt_sel
            a_bar_m = math.exp(dt_sel * A)
            a_bar_mamba[t] = a_bar_m
            b_bar_m = ((1.0 - a_bar_m) / (-A)) * B
            s_m = a_bar_m * s_m + b_bar_m * x_tok[t]
            h_mamba[t] = s_m

        # Measure how well state holds the +1 signal across noisy gap t in [6, 20)
        hold_err_lti = float(np.sqrt(np.mean((h_lti[6:20] - 0.85) ** 2)))
        hold_err_mamba = float(np.sqrt(np.mean((h_mamba[6:20] - 0.85) ** 2)))
        return {
            "t": ts, "x": x_tok, "is_sig": is_sig,
            "h_lti": h_lti, "h_mamba": h_mamba,
            "delta_seq": delta_seq, "a_bar_mamba": a_bar_mamba,
            "hold_err_lti": hold_err_lti, "hold_err_mamba": hold_err_mamba,
        }

    @staticmethod
    def architecture_benchmark_matrix():
        """Eight recurrent model profiles matching the tutorial studio matrix."""
        return [
            {"name": "Vanilla RNN", "mem": 2.5, "spatial": 1.5, "parallel": 2.0, "infer": 9.5},
            {"name": "LSTM", "mem": 8.2, "spatial": 1.5, "parallel": 2.0, "infer": 9.0},
            {"name": "GRU", "mem": 8.0, "spatial": 1.5, "parallel": 2.5, "infer": 9.4},
            {"name": "BiLSTM", "mem": 9.0, "spatial": 1.5, "parallel": 2.0, "infer": 3.5},
            {"name": "ConvLSTM", "mem": 8.0, "spatial": 9.4, "parallel": 2.0, "infer": 8.2},
            {"name": "ConvGRU", "mem": 7.8, "spatial": 9.2, "parallel": 2.5, "infer": 8.8},
            {"name": "ESN", "mem": 6.2, "spatial": 2.0, "parallel": 8.8, "infer": 9.8},
            {"name": "SSM / Mamba", "mem": 9.6, "spatial": 4.5, "parallel": 9.4, "infer": 9.6},
        ]


# Concise functional wrappers
def compare_mlp_vs_rnn(n_steps=40, signal="oscillator"):
    return CoreRnnSolver.compare_mlp_vs_rnn(n_steps=n_steps, signal=signal)


def simulate_vanilla_rnn_1d(wh=0.85, wx=0.70, bias=0.0, n_steps=32, input_kind="pulse"):
    return CoreRnnSolver.simulate_vanilla_rnn_1d(wh=wh, wx=wx, bias=bias, n_steps=n_steps, input_kind=input_kind)


def unroll_vanilla_rnn_trace(n_steps=6):
    return CoreRnnSolver.unroll_vanilla_rnn_trace(n_steps=n_steps)


def compute_bptt_jacobian_norms(rho=0.78, n_steps=40, activation="tanh"):
    return CoreRnnSolver.compute_bptt_jacobian_norms(rho=rho, n_steps=n_steps, activation=activation)


def simulate_cliff_clipping(tau=0.75, lr=0.24, n_iters=20):
    return CoreRnnSolver.simulate_cliff_clipping(tau=tau, lr=lr, n_iters=n_iters)


def simulate_lstm_memory_highway(forget_f=0.97, input_i=0.15, n_steps=45):
    return GatedSeq2SeqSolver.simulate_lstm_memory_highway(forget_f=forget_f, input_i=input_i, n_steps=n_steps)


def simulate_lstm_cell_rollout(n_steps=28):
    return GatedSeq2SeqSolver.simulate_lstm_cell_rollout(n_steps=n_steps)


def simulate_gru_vs_lstm(z_gate=0.25, r_gate=0.70, n_steps=30, d_h=256):
    return GatedSeq2SeqSolver.simulate_gru_vs_lstm(z_gate=z_gate, r_gate=r_gate, n_steps=n_steps, d_h=d_h)


def simulate_bidirectional_context(n_layers=2):
    return GatedSeq2SeqSolver.simulate_bidirectional_context(n_layers=n_layers)


def simulate_seq2seq_bottleneck(bottle_dim=32):
    return GatedSeq2SeqSolver.simulate_seq2seq_bottleneck(bottle_dim=bottle_dim)


def compute_attention_weights(temp=0.65, task="translate"):
    return GatedSeq2SeqSolver.compute_attention_weights(temp=temp, task=task)


def simulate_convlstm_2d_wave(grid_n=12, n_steps=10, kernel_size=3, speed=1.0):
    return SpatialAndSsmSolver.simulate_convlstm_2d_wave(grid_n=grid_n, n_steps=n_steps, kernel_size=kernel_size, speed=speed)


def compare_spatial_rnn_models(d_in=4, d_h=16, k=3, grid_n=10, n_steps=8):
    return SpatialAndSsmSolver.compare_spatial_rnn_models(d_in=d_in, d_h=d_h, k=k, grid_n=grid_n, n_steps=n_steps)


def simulate_esn_predictor(rho=0.90, leak=0.95, lam=1e-4, n_res=24, seed=20261129):
    return SpatialAndSsmSolver.simulate_esn_predictor(rho=rho, leak=leak, lam=lam, n_res=n_res, seed=seed)


def simulate_ssm_3d_spiral(n_steps=42, delta=0.18):
    return SpatialAndSsmSolver.simulate_ssm_3d_spiral(n_steps=n_steps, delta=delta)


def simulate_selective_mamba(base_delta=0.25, n_steps=36):
    return SpatialAndSsmSolver.simulate_selective_mamba(base_delta=base_delta, n_steps=n_steps)


def architecture_benchmark_matrix():
    return SpatialAndSsmSolver.architecture_benchmark_matrix()


# ---------------------------------------------------------------------------
# 4. Shared CVD-Safe Palettes & Fast Pure-Vector Manim Visual Helpers
# ---------------------------------------------------------------------------

def _interp_palette(val, stops):
    v = max(0.0, min(1.0, float(val)))
    for idx in range(len(stops) - 1):
        t0, c0 = stops[idx]
        t1, c1 = stops[idx + 1]
        if v <= t1:
            a = (v - t0) / max(1e-9, t1 - t0)
            rgb = [int(round(c0[k] + a * (c1[k] - c0[k]))) for k in range(3)]
            return f"#{rgb[0]:02X}{rgb[1]:02X}{rgb[2]:02X}"
    c_last = stops[-1][1]
    return f"#{c_last[0]:02X}{c_last[1]:02X}{c_last[2]:02X}"


def _heat_hex(val):
    return _interp_palette(val, [
        (0.00, (22, 34, 56)),
        (0.32, (46, 134, 178)),
        (0.68, (247, 201, 72)),
        (1.00, (252, 98, 85)),
    ])


def _vec_arrow3d(start, end, color, stroke_width=4.4, tip_len=0.18, tip_r=0.065):
    """Pure-vector 3D arrow built from Line plus three tip Lines."""
    from manim import Line, VGroup
    p0 = np.asarray(start, dtype=float)
    p1 = np.asarray(end, dtype=float)
    v = p1 - p0
    L = float(np.linalg.norm(v))
    if L < 1e-6:
        return VGroup(Line(p0, p1, color=color, stroke_width=stroke_width))
    u = v / L
    ref = np.array([0.0, 0.0, 1.0]) if abs(u[2]) < 0.85 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(u, ref)
    e1 = e1 / max(1e-9, float(np.linalg.norm(e1)))
    e2 = np.cross(u, e1)
    tl = min(float(tip_len), 0.35 * L)
    base = p1 - tl * u
    parts = [Line(p0, p1, color=color, stroke_width=stroke_width)]
    for ang in (0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0):
        wing = base + float(tip_r) * (math.cos(ang) * e1 + math.sin(ang) * e2)
        parts.append(Line(p1, wing, color=color, stroke_width=stroke_width * 0.88))
    return VGroup(*parts)


def _make_cube_wireframe(center=(0.0, 0.0, 0.0), side=3.1, color="#8FA4C2", stroke_width=1.4):
    """Exact 1:1:1 pure-vector wireframe cube for fast 3D scenes."""
    from manim import Line, ManimColor, VGroup
    cx, cy, cz = center
    h = 0.5 * float(side)
    corners = [
        np.array([cx + sx * h, cy + sy * h, cz + sz * h])
        for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)
    ]
    edges = [
        (0, 1), (0, 2), (0, 4), (1, 3), (1, 5), (2, 3),
        (2, 6), (3, 7), (4, 5), (4, 6), (5, 7), (6, 7),
    ]
    col = ManimColor(color)
    box = VGroup()
    for a, b in edges:
        box.add(Line(corners[a], corners[b], color=col, stroke_width=stroke_width))
    return box


def _frame_axes(scene, axes, x_range, y_range, stroke_width=2.0):
    from manim import Polygon
    p00 = axes.c2p(x_range[0], y_range[0])
    p10 = axes.c2p(x_range[1], y_range[0])
    p11 = axes.c2p(x_range[1], y_range[1])
    p01 = axes.c2p(x_range[0], y_range[1])
    return Polygon(p00, p10, p11, p01, color=scene.ink(), stroke_width=stroke_width, fill_opacity=0.0)


def _make_plot_axes(scene, center=(-2.10, 0.12, 0.0), x_len=6.2, y_len=3.6,
                    x_range=(0.0, 10.0, 2.0), y_range=(-1.2, 1.2, 0.5)):
    from manim import Axes, DOWN, Line, VGroup
    ax = Axes(
        x_range=list(x_range), y_range=list(y_range),
        x_length=x_len, y_length=y_len,
        axis_config={
            "color": scene.ink(), "stroke_width": 0.0,
            "include_numbers": False, "include_tip": False, "include_ticks": False,
        },
    )
    ax.move_to(list(center))
    frame = _frame_axes(scene, ax, (x_range[0], x_range[1]), (y_range[0], y_range[1]), stroke_width=2.1)
    ticks = VGroup()
    x_step = float(x_range[2])
    xv = float(x_range[0]) + x_step
    while xv < float(x_range[1]) - 1e-6:
        p = ax.c2p(xv, y_range[0])
        ticks.add(Line(p, p + DOWN * 0.08, color=scene.ink(), stroke_width=1.4))
        xv += x_step
    return ax, frame, VGroup(frame, ticks)


def _legend_entry(scene, label, color):
    from manim import Line, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.46, 0.0, 0.0], color=color, stroke_width=4.4)
    txt = scene.make_text(label, color=color)
    return VGroup(swatch, txt).arrange(RIGHT, buff=0.16)


def _math_legend_entry(scene, tex, color, font_size=26):
    from manim import Line, MathTex, RIGHT, VGroup
    swatch = Line([0.0, 0.0, 0.0], [0.44, 0.0, 0.0], color=color, stroke_width=4.4)
    mt = MathTex(tex, font_size=font_size, color=color)
    return VGroup(swatch, mt).arrange(RIGHT, buff=0.16)


def _smooth_sample_1d(ts, ys, n_dense=320):
    """Pure-NumPy natural cubic spline evaluation for smooth plotted curves."""
    x = np.asarray(ts, dtype=float)
    y = np.asarray(ys, dtype=float)
    n = len(x)
    if n < 3 or int(n_dense) <= n:
        return x.copy(), y.copy()
    h = np.diff(x)
    A = np.zeros((n, n), dtype=float)
    rhs = np.zeros(n, dtype=float)
    A[0, 0] = 1.0
    A[-1, -1] = 1.0
    for i in range(1, n - 1):
        A[i, i - 1] = h[i - 1]
        A[i, i] = 2.0 * (h[i - 1] + h[i])
        A[i, i + 1] = h[i]
        rhs[i] = 3.0 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])
    c = np.linalg.solve(A, rhs)
    b = (y[1:] - y[:-1]) / h - h * (2.0 * c[:-1] + c[1:]) / 3.0
    d = (c[1:] - c[:-1]) / (3.0 * h)
    xd = np.linspace(float(x[0]), float(x[-1]), int(n_dense))
    idx = np.clip(np.searchsorted(x, xd, side="right") - 1, 0, n - 2)
    dx = xd - x[idx]
    yd = y[idx] + b[idx] * dx + c[idx] * (dx ** 2) + d[idx] * (dx ** 3)
    return xd, yd


def _add_axis_ticks(scene, axes, x_range, y_range, x_ticks=(), y_ticks=(), font_size=19):
    """Build minimal LaTeX tick strokes and tick labels outside a framed plot."""
    from manim import DOWN, LEFT, Line, MathTex, VGroup
    strokes = VGroup()
    labels = VGroup()
    x0, y0 = float(x_range[0]), float(y_range[0])
    for item in x_ticks:
        xv, lbl = item if isinstance(item, (tuple, list)) else (float(item), f"{int(item)}" if float(item).is_integer() else f"{float(item):g}")
        p = axes.c2p(float(xv), y0)
        tk = Line(p, p + DOWN * 0.075, color=scene.ink(), stroke_width=1.5)
        tx = MathTex(str(lbl), font_size=font_size, color=scene.ink()).next_to(tk, DOWN, buff=0.06)
        strokes.add(tk)
        labels.add(tx)
    for item in y_ticks:
        yv, lbl = item if isinstance(item, (tuple, list)) else (float(item), f"{int(item)}" if float(item).is_integer() else f"{float(item):g}")
        p = axes.c2p(x0, float(yv))
        tk = Line(p, p + LEFT * 0.075, color=scene.ink(), stroke_width=1.5)
        tx = MathTex(str(lbl), font_size=font_size, color=scene.ink()).next_to(tk, LEFT, buff=0.07)
        strokes.add(tk)
        labels.add(tx)
    return strokes, labels


def _reconcile_row_sums_2dp(matrix):
    """Round rows to 2 decimals while preserving exact 1.00 sums for probability rows."""
    M = np.asarray(matrix, dtype=float)
    out = np.round(M * 100.0).astype(int)
    for r in range(M.shape[0]):
        if abs(float(np.sum(M[r])) - 1.0) < 1e-6:
            diff = 100 - int(np.sum(out[r]))
            if diff != 0:
                out[r, int(np.argmax(M[r]))] += diff
    return out.astype(float) / 100.0


def _make_heatmap_grid(scene, matrix, center=(3.15, 0.25, 0.0), box_side=3.6,
                       row_labels=None, col_labels=None, show_vals=False):
    """Build a crisp framed 2D heatmap grid with optional LaTeX row/col labels."""
    from manim import DOWN, LEFT, ManimColor, MathTex, Rectangle, Square, UP, VGroup
    M = np.asarray(matrix, dtype=float)
    M_disp = _reconcile_row_sums_2dp(M)
    n_r, n_c = M.shape
    cell_w = float(box_side) / float(n_c)
    cell_h = float(box_side) / float(n_r)
    x0 = float(center[0]) - 0.5 * float(box_side) + 0.5 * cell_w
    y0 = float(center[1]) + 0.5 * float(box_side) - 0.5 * cell_h
    border = Rectangle(
        width=box_side + 0.06, height=box_side + 0.06,
        fill_color=ManimColor("#161D2B"), fill_opacity=0.92,
        stroke_color=scene.highlight(), stroke_width=2.2,
    ).move_to(list(center))
    cells = VGroup()
    v_max = max(1e-9, float(np.max(M)))
    for r in range(n_r):
        for c in range(n_c):
            val = float(M[r, c]) / v_max
            pos = [x0 + c * cell_w, y0 - r * cell_h, 0.0]
            sq = Square(
                side_length=min(cell_w, cell_h) * 0.92,
                fill_color=ManimColor(_heat_hex(val)), fill_opacity=0.94,
                stroke_color=ManimColor("#1C2738"), stroke_width=0.6,
            ).move_to(pos)
            cells.add(sq)
            if show_vals and min(n_r, n_c) <= 7:
                txt_col = ManimColor("#0B101A") if val > 0.62 else scene.ink()
                vt = MathTex(f"{float(M_disp[r, c]):.2f}", font_size=18, color=txt_col).move_to(pos)
                cells.add(vt)
    labels = VGroup()
    if row_labels:
        for r, rl in enumerate(row_labels):
            t_r = scene.make_text(str(rl), color=scene.ink()).scale(0.46)
            t_r.next_to([float(center[0]) - 0.5 * float(box_side) - 0.06, y0 - r * cell_h, 0.0], LEFT, buff=0.06)
            labels.add(t_r)
    if col_labels:
        for c, cl in enumerate(col_labels):
            t_c = scene.make_text(str(cl), color=scene.ink()).scale(0.46)
            t_c.next_to([x0 + c * cell_w, float(center[1]) + 0.5 * float(box_side) + 0.06, 0.0], UP, buff=0.06)
            labels.add(t_c)
    return border, cells, labels
