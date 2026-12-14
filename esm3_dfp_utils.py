"""
DeepChESM3ERTa (A part of the IniuvaVIU project)
Autor: Dr. Sina Abdollahi
Copyright: Iniuva GmbH, Hamburg, Germany

Data / training / testing / inference for the ESM3_DFP model.

ESM3_DFP = compound side is the Morgan DRUG FINGERPRINT ONLY (no ChemBERTa) + ESM3 protein.
This utils is self-contained for that model: it does NOT load or require the ChemBERTa
embeddings pickle. Everything else (label transform, bin weights, ESM3 protein standardization,
training loop, save/load, timing, output columns) is identical to the main model.

Usage (via main_ESM3_DFP.py):
    python main_ESM3_DFP.py --data PAH -T Train -v Val -t Test -s dfp_model
"""

import argparse
import os
import pickle
import time
from functools import lru_cache

import numpy as np
import pandas as pd
from rdkit import Chem
from rdkit.Chem.rdFingerprintGenerator import GetMorganGenerator

from ESM3_DFP import Drug_Target_Prediction

# ----------------------------------------------------------------------------------------------
# Configuration
# ----------------------------------------------------------------------------------------------
# Protein-LEVEL ESM3 embeddings: sequence -> one (protein_dim,) vector (mean||max||std pooled).
ESM3_PICKLE = "ESM3_Embeddings_ChEMBL_PAH_I65T_GCDH_R227P.pickle"
PROTEIN_DIM = 4608  # ESM3 dim 1536 x 3 (mean, max, std)

SEQ_COL = "Sequence"
SMILES_COL = "Canonical SMILES"
LABEL_COL = "delta_Thermal_Shift"

# Bin edges used only for the imbalance-aware sample weights.
BIN_EDGES = [-np.inf, -6, -4.5, -3.5, -2.5, -1.5, -1.0, -0.8, -0.6, -0.24, 0.0,
             0.5, 1.0, 1.5, 2.0, 2.5, 3.2, 4, 4.8, 6.0, np.inf]
WEIGHT_ALPHA = 0.35           # weight = 1 / count**alpha, then normalised to mean 1
TAIL_LO, TAIL_HI = -6.0, 6.0  # values beyond these are compressed into [-7,-6] and [6,7]

STAB_THRESHOLD = 1.0          # classification positive class: raw dTm > STAB_THRESHOLD = stabilizer
CLS_POS_WEIGHT_MULT = 1.0     # extra multiplier on the auto pos_weight (neg/pos) for the BCE

MORGAN_RADIUS = 2
MORGAN_BITS = 2048


# ----------------------------------------------------------------------------------------------
# Embedding dictionary (loaded lazily) — ESM3 protein only
# ----------------------------------------------------------------------------------------------
_esm3_dic = None


def _load_pickle(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def get_esm3_dic():
    global _esm3_dic
    if _esm3_dic is None:
        _esm3_dic = _load_pickle(ESM3_PICKLE)
    return _esm3_dic


# ----------------------------------------------------------------------------------------------
# Feature extraction (Morgan fingerprint)
# ----------------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _morgan_cached(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError(f"Invalid SMILES string: {smiles}")
    gen = GetMorganGenerator(radius=MORGAN_RADIUS, fpSize=MORGAN_BITS, includeChirality=True)
    return np.asarray(gen.GetFingerprintAsNumPy(mol), dtype=np.float32)


def generate_morgan_fp(smiles):
    return _morgan_cached(smiles)


def fit_protein_norm(esm_dic, sequences):
    """Per-dimension mean/std of the protein vectors over the TRAINING sequences."""
    uniq = sorted(set(sequences))
    missing = [s for s in uniq if s not in esm_dic]
    if missing:
        raise KeyError(f"{len(missing)} sequences missing from ESM3 embeddings (e.g. {missing[0][:40]})")
    V = np.stack([np.asarray(esm_dic[s], dtype=np.float64) for s in uniq])
    mean = V.mean(axis=0)
    std = V.std(axis=0)
    std[std < 1e-6] = 1.0
    return {"mean": mean.astype(np.float32).tolist(), "std": std.astype(np.float32).tolist()}


def apply_protein_norm(esm_dic, norm):
    mean = np.asarray(norm["mean"], dtype=np.float32)
    std = np.asarray(norm["std"], dtype=np.float32)
    return {s: ((np.asarray(v, dtype=np.float32) - mean) / std).astype(np.float32)
            for s, v in esm_dic.items()}


# ----------------------------------------------------------------------------------------------
# Label transform (fitted on training data, reused everywhere)
# ----------------------------------------------------------------------------------------------
def fit_label_transform(values):
    values = np.asarray(values, dtype=np.float64)
    low = values[values < TAIL_LO]
    high = values[values > TAIL_HI]
    return {
        "low_min": float(low.min()) if low.size else TAIL_LO,
        "high_max": float(high.max()) if high.size else TAIL_HI,
        "mean": float(np.clip(values, -7, 7).mean()),
    }


def apply_label_transform(values, tr):
    v = np.asarray(values, dtype=np.float64).copy()
    low_min, high_max = tr["low_min"], tr["high_max"]
    lo = v < TAIL_LO
    if lo.any() and high_max != low_min and low_min < TAIL_LO:
        v[lo] = -7 + (v[lo] - low_min) * 1.0 / (TAIL_LO - low_min)
    hi = v > TAIL_HI
    if hi.any() and high_max > TAIL_HI:
        v[hi] = 6 + (v[hi] - high_max) * 1.0 / (high_max - TAIL_HI)
    return np.clip(v, -7.0, 7.0)


def compute_sample_weights(scaled_values):
    binned = pd.Series(pd.cut(scaled_values, bins=BIN_EDGES, right=False))
    counts = binned.value_counts().sort_index()
    per_bin = 1.0 / np.power(counts.replace(0, np.nan), WEIGHT_ALPHA)
    w = binned.map(per_bin, na_action="ignore").astype(float).to_numpy()
    w = np.where(np.isfinite(w), w, np.nanmean(w))
    return w / w.mean()


# ----------------------------------------------------------------------------------------------
# Parsing  (Morgan + ESM3 only — no ChemBERTa)
# ----------------------------------------------------------------------------------------------
def _read_concat(csv_path):
    if isinstance(csv_path, (list, tuple)):
        return pd.concat([pd.read_csv(p) for p in csv_path], ignore_index=True)
    return pd.read_csv(csv_path)


def parse_to_standard(csv_path, label_transform=None, with_label=True, fit_transform=False):
    df = _read_concat(csv_path)
    data = {
        "sequences": df[SEQ_COL].to_numpy(),
        "smiles": df[SMILES_COL].to_numpy(),
        "morgan": np.stack([generate_morgan_fp(s) for s in df[SMILES_COL]]),
    }
    if with_label:
        raw = df[LABEL_COL].to_numpy(dtype=np.float64)
        if fit_transform or label_transform is None:
            label_transform = fit_label_transform(raw)
        scaled = apply_label_transform(raw, label_transform)
        data["y"] = scaled.astype(np.float32)
        data["y_raw"] = raw.astype(np.float32)
        data["w"] = compute_sample_weights(scaled).astype(np.float32)
        y_cls = (raw > STAB_THRESHOLD).astype(np.float32)
        data["y_cls"] = y_cls
        n_pos = float(y_cls.sum()); n_neg = float(len(y_cls) - n_pos)
        pos_weight = (n_neg / n_pos) * CLS_POS_WEIGHT_MULT if n_pos > 0 else 1.0
        w_cls = np.where(y_cls == 1, pos_weight, 1.0).astype(np.float64)
        w_cls = w_cls / w_cls.mean()
        data["w_cls"] = w_cls.astype(np.float32)
        data["cls_pos_weight"] = pos_weight
    return data, label_transform


def parse_for_inference(csv_path):
    df = _read_concat(csv_path)
    data = {
        "sequences": df[SEQ_COL].to_numpy(),
        "morgan": np.stack([generate_morgan_fp(s) for s in df[SMILES_COL]]),
    }
    return data, df[SEQ_COL].to_numpy(), df[SMILES_COL].to_numpy()


def report_overlap(train_paths, other_paths):
    def pairs(p):
        d = _read_concat(p)
        return set(zip(d[SEQ_COL], d[SMILES_COL]))
    train_pairs = pairs(train_paths)
    for name, path in other_paths.items():
        if path:
            paths = path if isinstance(path, (list, tuple)) else [path]
            paths = [q for q in paths if os.path.exists(q)]
            if paths:
                common = train_pairs & pairs(paths)
                if common:
                    print(f"[WARNING] {len(common)} (sequence, SMILES) pairs shared between train and {name}")


# ----------------------------------------------------------------------------------------------
# Default hyperparameters  (same as the main model)
# ----------------------------------------------------------------------------------------------
def get_args():
    return argparse.Namespace(
        protein_layers=[512, 128], protein_dim=PROTEIN_DIM,
        drug_layers=[512, 128], chemberta_layers=[384, 128],   # chemberta_* unused by ESM3_DFP
        fc_layers=[384, 128], final_fc_layers=[32, 8],
        learning_rate=1e-4, l2_reg=1e-4, clipnorm=1.0,
        n_epoch=150, patience=20, lr_patience=6,
        drug_len=2048, chemberta_len=384, activation="relu", dropout=0.2,
        batch_size=128, huber_delta=2.0,
        cls_loss_weight=1.0, reg_loss_weight=1.0,
        cls_loss="focal", focal_alpha=0.75, focal_gamma=2.0,
        oversample_pos_frac=None, monitor="val_aupr",
    )


# ----------------------------------------------------------------------------------------------
# Metric printing / saving
# ----------------------------------------------------------------------------------------------
def _print_metrics(tag, m):
    print(f"{tag} STAB  AUPR={m['aupr']:.4f}  AUROC={m['auroc']:.4f}  "
          f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}  (n_pos={m['n_pos']})")
    print(f"{tag} dTm   RMSE={m['rmse']:.4f}  MAE={m['mae']:.4f}  R2={m['r2']:.4f}  "
          f"RMSE_stab={m['rmse_stab']:.4f} (predict-0 baseline {m['baseline_rmse_stab']:.4f})")


def _id_columns(data, output_cols):
    cols = {}
    if output_cols in ("sequence", "both") and data.get("sequences") is not None:
        cols[SEQ_COL] = np.asarray(data["sequences"]).reshape(-1)
    if output_cols in ("smiles", "both") and data.get("smiles") is not None:
        cols[SMILES_COL] = np.asarray(data["smiles"]).reshape(-1)
    return cols


def evaluate_and_save(model, data, result_path, name, protein_dic,
                      is_validation=False, output_cols="both"):
    t0 = time.perf_counter()
    (reg_pred, cls_prob), m = model.evaluate_data(data, protein_dic)
    predict_s = time.perf_counter() - t0
    _print_metrics("[val]" if is_validation else "[test]", m)

    if not is_validation and result_path is not None:
        os.makedirs(result_path, exist_ok=True)
        cols = _id_columns(data, output_cols)
        cols.update({
            "predicted_dTm": reg_pred, "stab_probability": cls_prob,
            "therm_true": np.asarray(data["y"]).reshape(-1),
            "stab_true": np.asarray(data["y_cls"]).reshape(-1),
        })
        if "y_raw" in data:
            cols["therm_true_raw"] = np.asarray(data["y_raw"]).reshape(-1)
        pd.DataFrame(cols).to_csv(f"{result_path}/prediction_{name}.csv", index=False)
        pd.DataFrame([m]).to_csv(f"{result_path}/metrics_{name}.csv", index=False)
    return m, predict_s, int(len(cls_prob))


# ----------------------------------------------------------------------------------------------
# Execution-time reporting
# ----------------------------------------------------------------------------------------------
def _fmt_per_sample(seconds, n):
    if not n:
        return "n/a"
    per = seconds / n
    return f"{per * 1e3:.3f} ms" if per < 1.0 else f"{per:.4f} s"


def report_timings(timings, result_path=None):
    if not timings:
        return
    print("\n==================== Execution-time summary ====================")
    print(f"{'Stage':<12}{'N':>9}{'Total (s)':>13}{'Per sample':>15}{'Per sample/epoch':>20}")
    rows = []
    for stage, t in timings.items():
        tot, n, ep = t["total"], t["n"], t.get("epochs")
        per_sample = _fmt_per_sample(tot, n)
        per_se = _fmt_per_sample(tot, n * ep) if ep else ""
        print(f"{stage:<12}{n:>9}{tot:>13.3f}{per_sample:>15}{per_se:>20}")
        rows.append({"stage": stage, "n_samples": n, "total_s": round(tot, 4),
                     "per_sample_s": round(tot / n, 8) if n else None,
                     "per_sample_ms": round(tot / n * 1e3, 5) if n else None,
                     "epochs": ep,
                     "per_sample_per_epoch_ms": round(tot / (n * ep) * 1e3, 5) if (ep and n) else None})
    print("===============================================================")
    print("(Training 'per sample' is over the whole run; 'per sample/epoch' divides by epochs run.)")
    if result_path is not None:
        os.makedirs(result_path, exist_ok=True)
        pd.DataFrame(rows).to_csv(f"{result_path}/execution_times.csv", index=False)
        print(f"Saved timing table -> {result_path}/execution_times.csv")


# ----------------------------------------------------------------------------------------------
# Main entry point
# ----------------------------------------------------------------------------------------------
def run_esm3_dfp(data_path, result_path=None, load_modell=None, save_model=None,
                 train=None, validation=None, test=None, inference=None, overrides=None,
                 output_cols="both"):
    global WEIGHT_ALPHA, STAB_THRESHOLD, CLS_POS_WEIGHT_MULT
    args = get_args()
    overrides = dict(overrides or {})
    if "weight_alpha" in overrides:
        WEIGHT_ALPHA = float(overrides.pop("weight_alpha"))
    if "stab_threshold" in overrides:
        STAB_THRESHOLD = float(overrides.pop("stab_threshold"))
    if "cls_pos_weight_mult" in overrides:
        CLS_POS_WEIGHT_MULT = float(overrides.pop("cls_pos_weight_mult"))
    for key, value in overrides.items():
        if value is not None:
            setattr(args, key, value)
    print(f"[config] MODEL=ESM3_DFP  stab_threshold={STAB_THRESHOLD}  cls_loss={args.cls_loss}  "
          f"focal_alpha={args.focal_alpha}  focal_gamma={args.focal_gamma}  "
          f"oversample_pos_frac={args.oversample_pos_frac}  dropout={args.dropout}  l2_reg={args.l2_reg}  "
          f"weight_alpha={WEIGHT_ALPHA}  cls_pos_weight_mult={CLS_POS_WEIGHT_MULT}  "
          f"monitor={args.monitor}  patience={args.patience}  n_epoch={args.n_epoch}")
    if result_path:
        os.makedirs(result_path, exist_ok=True)

    datasets_root = os.path.dirname(os.path.normpath(data_path)) or "."

    def resolve(names):
        out = []
        for n in str(names).split(","):
            n = n.strip()
            base = datasets_root if ("/" in n or os.sep in n) else data_path
            out.append(os.path.join(base, f"{n}.csv"))
        return out

    model = None
    label_transform = None
    protein_norm = None
    timings = {}

    if load_modell:
        print(f">>> Loading model: {load_modell}")
        model, extra = Drug_Target_Prediction.load(f"saved_models/{load_modell}")
        label_transform = extra.get("label_transform")
        protein_norm = extra.get("protein_norm")

    if train:
        print(f">>> Training on: {train}")
        train_csv = resolve(train)
        train_data, label_transform = parse_to_standard(train_csv, with_label=True, fit_transform=True)
        report_overlap(train_csv, {"validation": resolve(validation) if validation else None,
                                   "test": resolve(test) if test else None})
        label_mean = float(np.mean(train_data["y"]))
        pos_weight = float(train_data.get("cls_pos_weight", 1.0))
        n_pos = int(train_data["y_cls"].sum())
        print(f"[data] train stabilizers (dTm>{STAB_THRESHOLD}): {n_pos}/{len(train_data['y_cls'])} "
              f"({100.0 * n_pos / len(train_data['y_cls']):.2f}%)  BCE pos_weight={pos_weight:.2f}")
        if args.cls_loss == "focal":
            train_data["w_cls"] = np.ones_like(train_data["w_cls"], dtype=np.float32)

        protein_norm = fit_protein_norm(get_esm3_dic(), train_data["sequences"])
        prot_dic = apply_protein_norm(get_esm3_dic(), protein_norm)

        val_data = None
        if validation:
            val_data, _ = parse_to_standard(resolve(validation),
                                            label_transform=label_transform, with_label=True)
        if model is None:
            model = Drug_Target_Prediction(
                dropout=args.dropout, drug_layers=args.drug_layers,
                chemberta_layers=args.chemberta_layers,
                protein_layers=args.protein_layers, protein_dim=args.protein_dim,
                fc_layers=args.fc_layers, final_fc_layers=args.final_fc_layers,
                learning_rate=args.learning_rate, l2_reg=args.l2_reg, clipnorm=args.clipnorm,
                activation=args.activation, drug_len=args.drug_len, chemberta_len=args.chemberta_len,
                huber_delta=args.huber_delta, label_mean=label_mean,
                stab_threshold=STAB_THRESHOLD, cls_pos_weight=pos_weight,
                cls_loss_weight=args.cls_loss_weight, reg_loss_weight=args.reg_loss_weight,
                cls_loss=args.cls_loss, focal_alpha=args.focal_alpha, focal_gamma=args.focal_gamma,
            )
        model.summary()

        history_csv = f"{result_path}/Training_Validation_History.csv" if result_path else None
        t0 = time.perf_counter()
        model.train(train_data, prot_dic, val_data=val_data,
                    epochs=args.n_epoch, batch_size=args.batch_size,
                    monitor=args.monitor if val_data is not None else "train_aupr",
                    patience=args.patience, lr_patience=args.lr_patience,
                    oversample_pos_frac=args.oversample_pos_frac, history_csv=history_csv)
        train_s = time.perf_counter() - t0
        epochs_run = len(model.history)
        print(f"Training time: {train_s:.1f}s over {epochs_run} epochs "
              f"({len(train_data['sequences'])} samples)")
        timings["Training"] = {"total": train_s, "n": len(train_data["sequences"]), "epochs": epochs_run}

    if save_model and model is not None:
        model.save(f"saved_models/{save_model}",
                   extra={"label_transform": label_transform, "protein_norm": protein_norm})

    prot_dic_eval = apply_protein_norm(get_esm3_dic(), protein_norm) if protein_norm else get_esm3_dic()

    if test and model is not None:
        print(f">>> Testing on: {test}")
        test_tag = str(test).replace(",", "+")
        test_data, _ = parse_to_standard(resolve(test),
                                         label_transform=label_transform, with_label=True)
        _, test_s, n_test = evaluate_and_save(model, test_data, result_path, test_tag,
                                              prot_dic_eval, is_validation=False, output_cols=output_cols)
        print(f"Testing time: {test_s:.3f}s ({n_test} samples, {_fmt_per_sample(test_s, n_test)}/sample)")
        timings["Testing"] = {"total": test_s, "n": n_test}

    result_df = pd.DataFrame()
    if inference and model is not None:
        print(f">>> Inference on: {inference}")
        infer_tag = str(inference).replace(",", "+")
        infer_data, seqs, cpds = parse_for_inference(resolve(inference))
        t0 = time.perf_counter()
        reg_pred, cls_prob = model.predict_data(infer_data, prot_dic_eval)
        infer_s = time.perf_counter() - t0
        n_inf = int(len(cls_prob))
        print(f"Inference time: {infer_s:.3f}s ({n_inf} samples, {_fmt_per_sample(infer_s, n_inf)}/sample)")
        timings["Inference"] = {"total": infer_s, "n": n_inf}
        cols = _id_columns({"sequences": seqs, "smiles": cpds}, output_cols)
        cols.update({"stab_probability": cls_prob, "predicted_dTm": reg_pred})
        result_df = pd.DataFrame(cols)
        if result_path is not None:
            result_df.to_csv(f"{result_path}/inference_{infer_tag}.csv", index=False)

    report_timings(timings, result_path)
    return result_df
