"""
DeepChESM3ERTa (A part of the IniuvaVIU project)
Autor: Dr. Sina Abdollahi
Copyright: Iniuva GmbH, Hamburg, Germany

ESM3_DFP - compound branch = DRUG FINGERPRINT ONLY (Morgan), NO ChemBERTa.

Identical to DeepChemBERTa in every hyperparameter, loss, training loop, and the ESM3
protein branch. The ONLY difference is the compound side: this model uses just the Morgan
fingerprint (no ChemBERTa embedding). Two independent heads (therm regression + stab classifier).
"""

import csv
import json
import os
import time

import numpy as np
import tensorflow as tf
from tensorflow.keras import Model, layers, regularizers

try:
    from sklearn.metrics import average_precision_score, roc_auc_score
except Exception:
    average_precision_score = roc_auc_score = None


# ----------------------------------------------------------------------------------------------
# Metric helpers (identical to DeepChemBERTa)
# ----------------------------------------------------------------------------------------------
_MAX_METRICS = ("aupr", "auroc", "auc", "f1", "r2", "precision", "recall", "pearson", "acc")


def metric_is_maximized(name):
    return name.split("_")[-1].lower() in _MAX_METRICS


def _safe_auroc(y, p):
    if roc_auc_score is None or len(np.unique(y)) < 2:
        return float("nan")
    return float(roc_auc_score(y, p))


def _safe_aupr(y, p):
    if average_precision_score is None or y.sum() == 0:
        return float("nan")
    return float(average_precision_score(y, p))


def two_head_metrics(y_reg, reg_pred, y_cls, cls_prob, stab_threshold=1.0,
                     cls_decision=0.5, reg_sample_weight=None):
    y_reg = np.asarray(y_reg, dtype=np.float64).reshape(-1)
    reg_pred = np.asarray(reg_pred, dtype=np.float64).reshape(-1)
    y_cls = np.asarray(y_cls, dtype=np.float64).reshape(-1)
    cls_prob = np.asarray(cls_prob, dtype=np.float64).reshape(-1)

    pred_bin = (cls_prob >= cls_decision).astype(int)
    tp = int(np.sum((y_cls == 1) & (pred_bin == 1)))
    fp = int(np.sum((y_cls == 0) & (pred_bin == 1)))
    fn = int(np.sum((y_cls == 1) & (pred_bin == 0)))
    tn = int(np.sum((y_cls == 0) & (pred_bin == 0)))
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0

    err = reg_pred - y_reg
    ss_res = float(np.sum(err ** 2))
    ss_tot = float(np.sum((y_reg - y_reg.mean()) ** 2))
    pos = y_cls == 1
    err_pos = err[pos]

    return {
        "aupr": _safe_aupr(y_cls, cls_prob), "auroc": _safe_auroc(y_cls, cls_prob),
        "precision": precision, "recall": recall, "f1": f1, "n_pos": int(y_cls.sum()),
        "rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
        "r2": float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan"),
        "rmse_stab": float(np.sqrt(np.mean(err_pos ** 2))) if err_pos.size else float("nan"),
        "baseline_rmse_stab": float(np.sqrt(np.mean(y_reg[pos] ** 2))) if pos.any() else float("nan"),
    }


# ----------------------------------------------------------------------------------------------
# Model  (compound side = Morgan fingerprint only)
# ----------------------------------------------------------------------------------------------
class Drug_Target_Prediction:

    INPUT_NAMES = ("morgan", "protein")
    OUTPUT_NAMES = ("therm", "stab")

    def __init__(self, dropout=0.2, chemberta_layers=(384, 128), drug_layers=(512, 128),
                 protein_layers=(512, 128), protein_dim=4608,
                 fc_layers=(384, 128), final_fc_layers=(32, 8),
                 learning_rate=1e-4, l2_reg=1e-4, clipnorm=1.0, activation="relu",
                 drug_len=2048, chemberta_len=384, huber_delta=2.0, label_mean=0.0,
                 stab_threshold=1.0, cls_pos_weight=1.0, cls_loss_weight=1.0, reg_loss_weight=1.0,
                 cls_loss="focal", focal_alpha=0.75, focal_gamma=2.0, seed=42, **unused):
        if unused:
            print(f"[ESM3_DFP] Ignoring unused parameters: {sorted(unused)}")
        self.config = {
            "dropout": float(dropout),
            "chemberta_layers": self._as_list(chemberta_layers),  # kept for config compat (unused)
            "drug_layers": self._as_list(drug_layers),
            "protein_layers": self._as_list(protein_layers),
            "protein_dim": int(protein_dim),
            "fc_layers": self._as_list(fc_layers),
            "final_fc_layers": self._as_list(final_fc_layers),
            "learning_rate": float(learning_rate), "l2_reg": float(l2_reg),
            "clipnorm": None if clipnorm is None else float(clipnorm),
            "activation": activation, "drug_len": int(drug_len), "chemberta_len": int(chemberta_len),
            "huber_delta": float(huber_delta), "label_mean": float(label_mean),
            "stab_threshold": float(stab_threshold), "cls_pos_weight": float(cls_pos_weight),
            "cls_loss_weight": float(cls_loss_weight), "reg_loss_weight": float(reg_loss_weight),
            "cls_loss": str(cls_loss), "focal_alpha": float(focal_alpha),
            "focal_gamma": float(focal_gamma), "seed": int(seed),
        }
        tf.keras.utils.set_random_seed(self.config["seed"])
        self.history = []
        self.training_losses = {"Training Loss": [], "Validation Loss": []}
        self.model = self._build()
        self._compile()
        self._forward = tf.function(lambda x: self.model(x, training=False), reduce_retracing=True)

    @staticmethod
    def _as_list(value):
        if value is None or value == 0:
            return []
        if isinstance(value, (int, np.integer)):
            return [int(value)]
        return [int(v) for v in value]

    def _reg(self):
        l2 = self.config["l2_reg"]
        return regularizers.l2(l2) if l2 > 0 else None

    def _dense_block(self, x, units, name):
        c = self.config
        x = layers.Dense(units, use_bias=False, kernel_initializer="glorot_normal",
                         kernel_regularizer=self._reg(), name=f"{name}_dense")(x)
        x = layers.BatchNormalization(name=f"{name}_bn")(x)
        x = layers.Activation(c["activation"], name=f"{name}_act")(x)
        return layers.Dropout(c["dropout"], name=f"{name}_drop")(x)

    # ---- architecture: Morgan branch + ESM3 protein branch -> trunk ----
    def _trunk(self, in_d, in_p):
        c = self.config
        x_d = in_d
        for i, u in enumerate(c["drug_layers"]):
            x_d = self._dense_block(x_d, u, f"morgan_{i}")
        x_p = in_p
        for i, u in enumerate(c["protein_layers"]):
            x_p = self._dense_block(x_p, u, f"protein_{i}")
        x = layers.Concatenate(name="interaction_concat")([x_d, x_p])
        for i, u in enumerate(c["fc_layers"]):
            x = self._dense_block(x, u, f"fc_{i}")
        for i, u in enumerate(c["final_fc_layers"]):
            x = self._dense_block(x, u, f"final_fc_{i}")
        return x

    def _build(self):
        c = self.config
        in_d = layers.Input(shape=(c["drug_len"],), name="morgan")
        in_p = layers.Input(shape=(c["protein_dim"],), name="protein")
        trunk = self._trunk(in_d, in_p)
        reg = layers.Dense(1, activation="linear", kernel_initializer="glorot_normal",
                           bias_initializer=tf.keras.initializers.Constant(c["label_mean"]),
                           name="therm")(trunk)
        stab = layers.Dense(1, activation="sigmoid", kernel_initializer="glorot_normal",
                            name="stab")(trunk)
        return Model(inputs=[in_d, in_p], outputs=[reg, stab], name="ESM3_DFP")

    def _compile(self):
        c = self.config
        opt_kwargs = {"learning_rate": c["learning_rate"]}
        if c["clipnorm"]:
            opt_kwargs["clipnorm"] = c["clipnorm"]
        if c["cls_loss"] == "focal":
            stab_loss = tf.keras.losses.BinaryFocalCrossentropy(
                apply_class_balancing=True, alpha=c["focal_alpha"], gamma=c["focal_gamma"])
        else:
            stab_loss = tf.keras.losses.BinaryCrossentropy()
        self.model.compile(
            optimizer=tf.keras.optimizers.Adam(**opt_kwargs),
            loss=[tf.keras.losses.Huber(delta=c["huber_delta"]), stab_loss],
            loss_weights=[c["reg_loss_weight"], c["cls_loss_weight"]],
            metrics=[[tf.keras.metrics.RootMeanSquaredError(name="rmse")],
                     [tf.keras.metrics.AUC(name="auc", curve="PR")]])

    def summary(self):
        self.model.summary()

    # ---- data pipeline (morgan + protein only) ----
    def _batch_inputs(self, data, idx, protein_dic):
        protein = np.stack([protein_dic[s] for s in data["sequences"][idx]]).astype(np.float32, copy=False)
        return {"morgan": np.asarray(data["morgan"][idx], dtype=np.float32), "protein": protein}

    def _train_dataset(self, data, protein_dic, batch_size, min_last_batch, oversample_pos_frac=None):
        n = len(data["sequences"])
        y_reg = np.asarray(data["y"], dtype=np.float32)
        y_cls = np.asarray(data["y_cls"], dtype=np.float32)
        w_reg = np.asarray(data["w"], dtype=np.float32) if data.get("w") is not None else np.ones(n, np.float32)
        w_cls = np.asarray(data["w_cls"], dtype=np.float32) if data.get("w_cls") is not None else np.ones(n, np.float32)

        full, rest = divmod(n, batch_size)
        steps = max(full + (1 if rest >= min_last_batch else 0), 1)
        rng = np.random.default_rng(self.config["seed"])
        pos_idx = np.where(y_cls == 1)[0]
        neg_idx = np.where(y_cls == 0)[0]
        use_oversample = (oversample_pos_frac is not None and 0 < oversample_pos_frac < 1
                          and pos_idx.size > 0 and neg_idx.size > 0)
        n_pos_b = int(round(oversample_pos_frac * batch_size)) if use_oversample else 0
        n_pos_b = min(max(n_pos_b, 1), batch_size - 1) if use_oversample else 0

        def gen():
            if use_oversample:
                for _ in range(steps):
                    idx = np.concatenate([rng.choice(pos_idx, size=n_pos_b, replace=True),
                                          rng.choice(neg_idx, size=batch_size - n_pos_b,
                                                     replace=neg_idx.size < batch_size)])
                    rng.shuffle(idx)
                    yield (self._batch_inputs(data, idx, protein_dic),
                           (y_reg[idx], y_cls[idx]), (w_reg[idx], w_cls[idx]))
            else:
                perm = rng.permutation(n)
                for b in range(steps):
                    idx = perm[b * batch_size:(b + 1) * batch_size]
                    yield (self._batch_inputs(data, idx, protein_dic),
                           (y_reg[idx], y_cls[idx]), (w_reg[idx], w_cls[idx]))

        c = self.config
        sig = (
            {"morgan": tf.TensorSpec((None, c["drug_len"]), tf.float32),
             "protein": tf.TensorSpec((None, c["protein_dim"]), tf.float32)},
            (tf.TensorSpec((None,), tf.float32), tf.TensorSpec((None,), tf.float32)),
            (tf.TensorSpec((None,), tf.float32), tf.TensorSpec((None,), tf.float32)),
        )
        ds = tf.data.Dataset.from_generator(gen, output_signature=sig)
        return ds.repeat().prefetch(2), steps

    # ---- prediction / evaluation ----
    def predict_data(self, data, protein_dic, batch_size=128):
        n = len(data["sequences"])
        reg_out, cls_out = [], []
        for start in range(0, n, batch_size):
            idx = np.arange(start, min(start + batch_size, n))
            reg, stab = self._forward(self._batch_inputs(data, idx, protein_dic))
            reg_out.append(np.asarray(reg).reshape(-1))
            cls_out.append(np.asarray(stab).reshape(-1))
        if not reg_out:
            return np.zeros(0, np.float32), np.zeros(0, np.float32)
        return np.concatenate(reg_out), np.concatenate(cls_out)

    def evaluate_data(self, data, protein_dic, batch_size=128):
        reg_pred, cls_prob = self.predict_data(data, protein_dic, batch_size)
        c = self.config
        metrics = two_head_metrics(data["y"], reg_pred, data["y_cls"], cls_prob,
                                   stab_threshold=c["stab_threshold"], reg_sample_weight=data.get("w"))
        return (reg_pred, cls_prob), metrics

    # ---- training (identical loop to DeepChemBERTa) ----
    def train(self, train_data, protein_dic, val_data=None, epochs=150, batch_size=128,
              monitor="val_aupr", patience=20, lr_patience=6, lr_factor=0.5, min_lr=1e-6,
              min_last_batch=32, train_eval_size=20000, oversample_pos_frac=None,
              history_csv=None, verbose=1):
        if val_data is None:
            monitor = "train_aupr"
        maximize = metric_is_maximized(monitor)
        dataset, steps = self._train_dataset(train_data, protein_dic, batch_size, min_last_batch,
                                             oversample_pos_frac=oversample_pos_frac)
        n_train = len(train_data["sequences"])
        rng = np.random.default_rng(self.config["seed"] + 1)
        sub = np.sort(rng.choice(n_train, size=min(train_eval_size, n_train), replace=False))
        train_eval = {k: (v[sub] if isinstance(v, np.ndarray) and len(v) == n_train else v)
                      for k, v in train_data.items()}
        owner = self

        class _Monitor(tf.keras.callbacks.Callback):
            def __init__(self):
                super().__init__()
                self.best = -np.inf if maximize else np.inf
                self.best_epoch = -1
                self.best_weights = None
                self.wait = self.lr_wait = 0
                self.t0 = time.time()

            def _lr(self):
                return float(tf.keras.backend.get_value(self.model.optimizer.learning_rate))

            def _set_lr(self, v):
                lr = self.model.optimizer.learning_rate
                lr.assign(v) if hasattr(lr, "assign") else tf.keras.backend.set_value(lr, v)

            def _improved(self, cur):
                return cur > self.best + 1e-6 if maximize else cur < self.best - 1e-6

            def on_epoch_end(self, epoch, logs=None):
                rec = {"epoch": epoch + 1, "lr": self._lr()}
                _, tr = owner.evaluate_data(train_eval, protein_dic, batch_size)
                rec.update({f"train_{k}": v for k, v in tr.items()})
                if val_data is not None:
                    _, va = owner.evaluate_data(val_data, protein_dic, batch_size)
                    rec.update({f"val_{k}": v for k, v in va.items()})
                rec["time_s"] = round(time.time() - self.t0, 1)
                owner.history.append(rec)
                owner.training_losses["Training Loss"].append(rec.get("train_rmse"))
                if val_data is not None:
                    owner.training_losses["Validation Loss"].append(rec.get("val_rmse"))
                if history_csv:
                    owner._write_history(history_csv)
                cur = rec.get(monitor, np.nan)
                msg = (f"  train[aupr={rec['train_aupr']:.3f} f1={rec['train_f1']:.3f} "
                       f"rmse={rec['train_rmse']:.3f}]")
                if val_data is not None:
                    msg += (f" | val[aupr={rec['val_aupr']:.3f} auroc={rec['val_auroc']:.3f} "
                            f"P={rec['val_precision']:.3f} R={rec['val_recall']:.3f} "
                            f"f1={rec['val_f1']:.3f} rmse_stab={rec['val_rmse_stab']:.3f}]")
                if np.isfinite(cur) and self._improved(cur):
                    self.best, self.best_epoch = cur, epoch + 1
                    self.best_weights = self.model.get_weights()
                    self.wait = self.lr_wait = 0
                    msg += f"  * best {monitor}={cur:.4f}"
                else:
                    self.wait += 1
                    self.lr_wait += 1
                    if self.lr_wait >= lr_patience:
                        new_lr = max(self._lr() * lr_factor, min_lr)
                        if new_lr < self._lr():
                            self._set_lr(new_lr)
                            msg += f"  lr->{new_lr:.2e}"
                        self.lr_wait = 0
                    if self.wait >= patience:
                        self.model.stop_training = True
                        msg += f"  early stop"
                if verbose:
                    print(msg)

            def on_train_end(self, logs=None):
                if self.best_weights is not None:
                    self.model.set_weights(self.best_weights)
                    print(f"Restored best weights from epoch {self.best_epoch} ({monitor}={self.best:.4f})")

        cb = _Monitor()
        self.model.fit(dataset, epochs=epochs, steps_per_epoch=steps, callbacks=[cb],
                       shuffle=False, verbose=verbose)
        return self.history

    def _write_history(self, path):
        keys = []
        for rec in self.history:
            keys += [k for k in rec if k not in keys]
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=keys)
            w.writeheader()
            w.writerows(self.history)

    # ---- persistence ----
    @staticmethod
    def _base_path(path):
        for ext in (".weights.h5", ".h5", ".keras", ".json"):
            if path.endswith(ext):
                return path[: -len(ext)]
        return path

    def save(self, path, extra=None):
        base = self._base_path(path)
        os.makedirs(os.path.dirname(base) or ".", exist_ok=True)
        self.model.save_weights(base + ".weights.h5")
        with open(base + ".json", "w") as fh:
            json.dump({"config": self.config, "extra": extra or {}}, fh, indent=2)
        print(f"Saved model to {base}.weights.h5 and {base}.json")

    @classmethod
    def load(cls, path):
        base = cls._base_path(path)
        with open(base + ".json") as fh:
            meta = json.load(fh)
        obj = cls(**meta["config"])
        obj.model.load_weights(base + ".weights.h5")
        print(f"Loaded model from {base}.weights.h5")
        return obj, meta.get("extra", {})
