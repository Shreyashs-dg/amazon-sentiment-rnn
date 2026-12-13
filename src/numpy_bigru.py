"""Pure NumPy inference for the tuned BiGRU, so the app does not need TensorFlow.
Follows Keras' GRU (reset_after=True): gate order is update, reset, candidate."""
import numpy as np


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class NumpyBiGRU:
    def __init__(self, weights_path):
        w = np.load(weights_path)
        self.emb = w["embedding"].astype(np.float32)
        self.fw = (w["fw_kernel"], w["fw_recurrent"], w["fw_bias"])
        self.bw = (w["bw_kernel"], w["bw_recurrent"], w["bw_bias"])
        self.d1 = (w["dense1_w"], w["dense1_b"])
        self.d2 = (w["dense2_w"], w["dense2_b"])

    @staticmethod
    def _gru(x_proj, mask, recurrent, bias_rec, reverse):
        batch, steps, _ = x_proj.shape
        h = np.zeros((batch, recurrent.shape[0]), dtype=np.float32)
        order = range(steps - 1, -1, -1) if reverse else range(steps)
        for t in order:
            hu = h @ recurrent + bias_rec
            xz, xr, xh = np.split(x_proj[:, t], 3, axis=1)
            hz, hr, hh = np.split(hu, 3, axis=1)
            z = _sigmoid(xz + hz)                    # update gate
            r = _sigmoid(xr + hr)                    # reset gate
            cand = np.tanh(xh + r * hh)              # candidate state
            h = np.where(mask[:, t][:, None], z * h + (1 - z) * cand, h)   # padding keeps the old state
        return h

    def _forward(self, X):
        X = X[:, :max(int((X != 0).sum(axis=1).max()), 1)]      # cut padding nobody needs
        mask = X != 0
        e = self.emb[X]
        h_fw = self._gru(e @ self.fw[0] + self.fw[2][0], mask, self.fw[1], self.fw[2][1], reverse=False)
        h_bw = self._gru(e @ self.bw[0] + self.bw[2][0], mask, self.bw[1], self.bw[2][1], reverse=True)
        h = np.concatenate([h_fw, h_bw], axis=1)
        h = np.maximum(h @ self.d1[0] + self.d1[1], 0)
        return _sigmoid(h @ self.d2[0] + self.d2[1]).ravel()

    def predict(self, X, chunk_size=128):
        """X: integer array (n, max_len) of word ids, 0 = padding. Returns P(positive) for each row."""
        X = np.asarray(X)
        out = np.zeros(len(X), dtype=np.float32)
        order = np.argsort((X != 0).sum(axis=1))            # similar lengths together = less wasted work
        for start in range(0, len(order), chunk_size):
            idx = order[start:start + chunk_size]
            out[idx] = self._forward(X[idx])
        return out