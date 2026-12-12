"""Tier 4: small sequence models over the last L draws of 100 numbers.

Preferred backend
-----------------
PyTorch LSTM or Transformer encoder (``pip install torch`` on desktop/CI).
Input is a ``(L, 100)`` matrix of per-draw two-digit counts, and the model emits
100 next-draw probabilities at once.

Fallback backend
----------------
A shared temporal logistic model over the per-number hit lags.  It is a genuine
sequence learner (weights over time lags are fitted), needs only NumPy, and is
what runs on Android/Termux where PyTorch wheels are unavailable.  The backend
used is always reported in ``predictions_next.json``.
"""

from __future__ import annotations

import logging
import math
from typing import Any

import numpy as np

from .config import ModelConfig
from .models import LogisticModel, clip_probability

LOGGER = logging.getLogger(__name__)
N_NUMBERS = 100
INPUT_SCALE = 6.0


def _lag_matrix(hits: np.ndarray, draw_indices: np.ndarray, length: int) -> np.ndarray:
    """Stack per-number hit lags: shape (len(indices)*100, length), oldest first."""
    output = np.empty((len(draw_indices) * N_NUMBERS, length), dtype=np.float32)
    for position, draw in enumerate(draw_indices):
        start = max(0, draw - length + 1)
        window = hits[start : draw + 1]
        if window.shape[0] < length:
            padded = np.zeros((length, N_NUMBERS), dtype=np.float32)
            padded[-window.shape[0] :] = window
            window = padded
        output[position * N_NUMBERS : (position + 1) * N_NUMBERS] = window.T
    return output


class SequenceModelBase:
    name = "deep_sequence"
    backend = "numpy"

    def describe(self) -> dict[str, str]:
        return {"name": self.name, "backend": self.backend}


class LagSequenceModel(SequenceModelBase):
    """Shared temporal logistic regression over hit lags (NumPy fallback)."""

    backend = "numpy_lag_logistic"

    def __init__(self, cfg: ModelConfig, *, length: int | None = None):
        self.cfg = cfg
        self.length = int(length or cfg.deep_sequence_length)
        self.length = max(5, min(self.length, 100))
        self.model: LogisticModel | None = None
        self._hits: np.ndarray | None = None

    def fit(self, counts: np.ndarray, train_end: int) -> "LagSequenceModel":
        counts = np.asarray(counts)
        hits = (counts > 0).astype(np.float32)
        self._hits = hits
        start = max(self.length - 1, 0)
        last_target = train_end - 1
        valid_draws = np.arange(start, max(start, last_target), dtype=np.int64)
        if valid_draws.size == 0:
            raise ValueError("Not enough draws to fit the sequence model")
        max_draws = max(200, min(2500, self.cfg.deep_max_train_samples))
        if valid_draws.size > max_draws:
            rng = np.random.default_rng(self.cfg.random_seed)
            valid_draws = np.sort(rng.choice(valid_draws, size=max_draws, replace=False))
        features = _lag_matrix(hits, valid_draws, self.length)
        labels = hits[valid_draws + 1].reshape(-1)
        self.model = LogisticModel(
            l2=0.5,
            learning_rate=0.02,
            epochs=max(6, min(14, self.cfg.deep_epochs + 6)),
            batch_size=8192,
            seed=self.cfg.random_seed,
        )
        self.model.fit(features, labels)
        return self

    def predict_draws(self, counts: np.ndarray, start: int, end: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Sequence model is not fitted")
        start = max(0, start)
        end = min(counts.shape[0], end)
        output = np.full((end - start, N_NUMBERS), 0.2377, dtype=np.float64)
        if end <= start:
            return output
        draws = np.arange(start, end, dtype=np.int64)
        usable = draws >= self.length - 1
        if np.any(usable):
            # Online evaluation: counts up to the predicted draw are observed.
            hits = (np.asarray(counts) > 0).astype(np.float32)
            features = _lag_matrix(hits, draws[usable], self.length)
            probabilities = self.model.predict_proba(features).reshape(-1, N_NUMBERS)
            output[usable] = probabilities
        return clip_probability(output)


def _torch_available() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except Exception:
        return False


class TorchSequenceModel(SequenceModelBase):
    """LSTM or Transformer encoder trained on (L, 100) count sequences."""

    name = "deep_sequence"

    def __init__(self, cfg: ModelConfig, *, length: int | None = None):
        if not _torch_available():
            raise RuntimeError("PyTorch is not installed")
        import torch
        from torch import nn

        self.torch = torch
        self.nn = nn
        self.cfg = cfg
        self.length = max(5, int(length or cfg.deep_sequence_length))
        self.arch = (getattr(cfg, "deep_arch", "lstm") or "lstm").lower()
        self.backend = f"torch_{self.arch}"
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if self.device.type == "cpu":
            torch.set_num_threads(max(1, cfg.deep_torch_threads))
        self.model: Any = None
        self._hits: np.ndarray | None = None
        self._counts: np.ndarray | None = None

    def _build_model(self):
        nn = self.nn
        hidden = max(8, self.cfg.deep_hidden)

        class LSTMNet(nn.Module):
            def __init__(self):
                super().__init__()
                self.lstm = nn.LSTM(
                    input_size=N_NUMBERS,
                    hidden_size=hidden,
                    num_layers=max(1, self.cfg.deep_layers),
                    batch_first=True,
                    dropout=0.1 if self.cfg.deep_layers > 1 else 0.0,
                )
                self.norm = nn.LayerNorm(hidden)
                self.head = nn.Linear(hidden, N_NUMBERS)

            def forward(self, x):
                output, _ = self.lstm(x)
                return self.head(self.norm(output[:, -1]))

        class TransformerNet(nn.Module):
            def __init__(self):
                super().__init__()
                heads = max(1, self.cfg.deep_transformer_heads)
                while hidden % heads != 0 and heads > 1:
                    heads -= 1
                self.projection = nn.Linear(N_NUMBERS, hidden)
                self.position = nn.Parameter(torch.zeros(1, 128, hidden))
                layer = nn.TransformerEncoderLayer(
                    d_model=hidden,
                    nhead=heads,
                    dim_feedforward=hidden * 2,
                    dropout=0.1,
                    activation="gelu",
                    batch_first=True,
                    norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(layer, num_layers=max(1, self.cfg.deep_layers))
                self.norm = nn.LayerNorm(hidden)
                self.head = nn.Linear(hidden, N_NUMBERS)

            def forward(self, x):
                length = x.shape[1]
                hidden_states = self.projection(x) + self.position[:, :length]
                encoded = self.encoder(hidden_states)
                return self.head(self.norm(encoded[:, -1]))

        model = TransformerNet() if "transform" in self.arch else LSTMNet()
        return model.to(self.device)

    def _sequences(
        self, counts_source: np.ndarray, draw_indices: np.ndarray
    ) -> np.ndarray:
        counts = np.minimum(np.asarray(counts_source), INPUT_SCALE) / INPUT_SCALE
        output = np.empty((len(draw_indices), self.length, N_NUMBERS), dtype=np.float32)
        for position, draw in enumerate(draw_indices):
            start = max(0, draw - self.length + 1)
            window = counts[start : draw + 1]
            if window.shape[0] < self.length:
                padded = np.zeros((self.length, N_NUMBERS), dtype=np.float32)
                padded[-window.shape[0] :] = window
                window = padded
            output[position] = window
        return output

    def fit(self, counts: np.ndarray, train_end: int) -> "TorchSequenceModel":
        counts = np.asarray(counts)
        self._counts = counts.astype(np.float32)
        self._hits = (counts > 0).astype(np.float32)
        torch = self.torch
        torch.manual_seed(self.cfg.random_seed)
        np.random.seed(self.cfg.random_seed)

        valid = np.arange(self.length - 1, max(self.length - 1, train_end - 1), dtype=np.int64)
        if valid.size < 30:
            raise ValueError("Not enough sequence samples")
        validation_size = max(10, int(valid.size * self.cfg.deep_val_fraction))
        train_indices = valid[:-validation_size]
        validation_indices = valid[-validation_size:]
        max_samples = max(200, self.cfg.deep_max_train_samples)
        if train_indices.size > max_samples:
            rng = np.random.default_rng(self.cfg.random_seed)
            train_indices = np.sort(rng.choice(train_indices, size=max_samples, replace=False))

        train_x = self._sequences(self._counts, train_indices)
        train_y = self._hits[train_indices + 1]
        validation_x = self._sequences(self._counts, validation_indices)
        validation_y = self._hits[validation_indices + 1]

        self.model = self._build_model()
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.cfg.deep_learning_rate,
            weight_decay=self.cfg.deep_weight_decay,
        )
        loss_fn = self.nn.BCEWithLogitsLoss()
        batch_size = max(8, self.cfg.deep_batch_size)
        best_loss = math.inf
        best_state = {key: value.detach().clone() for key, value in self.model.state_dict().items()}
        patience = 0
        epochs = max(1, self.cfg.deep_epochs)
        rng = np.random.default_rng(self.cfg.random_seed)

        for epoch in range(epochs):
            self.model.train()
            order = rng.permutation(train_x.shape[0])
            for start in range(0, order.size, batch_size):
                index = order[start : start + batch_size]
                batch_x = torch.from_numpy(train_x[index]).to(self.device)
                batch_y = torch.from_numpy(train_y[index].astype(np.float32)).to(self.device)
                optimizer.zero_grad(set_to_none=True)
                logits = self.model(batch_x)
                loss = loss_fn(logits, batch_y)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

            self.model.eval()
            with torch.no_grad():
                validation_logits = torch.cat(
                    [
                        self.model(
                            torch.from_numpy(validation_x[start : start + 256]).to(self.device)
                        ).cpu()
                        for start in range(0, validation_x.shape[0], 256)
                    ],
                    dim=0,
                )
                validation_loss = float(
                    loss_fn(validation_logits, torch.from_numpy(validation_y.astype(np.float32)))
                )
            LOGGER.info("Deep %s epoch %d/%d val_logloss=%.5f", self.backend, epoch + 1, epochs, validation_loss)
            if validation_loss < best_loss - 1e-5:
                best_loss = validation_loss
                best_state = {
                    key: value.detach().clone() for key, value in self.model.state_dict().items()
                }
                patience = 0
            else:
                patience += 1
                if patience >= 2:
                    break
        self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_draws(self, counts: np.ndarray, start: int, end: int) -> np.ndarray:
        if self.model is None:
            raise RuntimeError("Sequence model is not fitted")
        torch = self.torch
        start = max(0, start)
        end = min(counts.shape[0], end)
        output = np.full((end - start, N_NUMBERS), 0.2377, dtype=np.float64)
        if end <= start:
            return output
        draws = np.arange(start, end, dtype=np.int64)
        usable = draws >= self.length - 1
        if not np.any(usable):
            return output
        sequences = self._sequences(counts, draws[usable])
        self.model.eval()
        chunks: list[np.ndarray] = []
        with torch.no_grad():
            for offset in range(0, sequences.shape[0], 256):
                batch = torch.from_numpy(sequences[offset : offset + 256]).to(self.device)
                probabilities = torch.sigmoid(self.model(batch)).cpu().numpy()
                chunks.append(probabilities)
        output[usable] = np.concatenate(chunks, axis=0)
        return clip_probability(output)


def create_sequence_model(cfg: ModelConfig, *, length: int | None = None) -> SequenceModelBase | None:
    requested = (cfg.deep_backend or "auto").lower()
    if requested == "off":
        return None
    if requested in {"auto", "torch"} and _torch_available():
        try:
            return TorchSequenceModel(cfg, length=length)
        except Exception as exc:
            LOGGER.warning("PyTorch sequence model unavailable (%s); using NumPy fallback", exc)
    if requested == "torch":
        LOGGER.warning("PyTorch requested but not installed; using NumPy sequence fallback")
    return LagSequenceModel(cfg, length=length)
