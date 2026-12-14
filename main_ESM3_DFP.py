"""
DeepChESM3ERTa (A part of the IniuvaVIU project)
Autor: Dr. Sina Abdollahi
Copyright: Iniuva GmbH, Hamburg, Germany

Command-line runner for the ESM3_DFP model (Morgan fingerprint + ESM3 protein; NO ChemBERTa).

Examples
    # train on Train, validate on Val, test on Test, and save the model
    python main_ESM3_DFP.py --data PAH -T Train -v Val -t Test -s dfp_model

    # load a saved model and test only
    python main_ESM3_DFP.py --data PAH -l dfp_model -t Test

    # inference on new compounds with a saved model
    python main_ESM3_DFP.py --data PAH -l dfp_model -i new_compounds

Data layout: datasets/<--data>/<name>.csv   (e.g. datasets/PAH/Train.csv, Val.csv, Test.csv)
Results go to results/<--data>/ ; models to saved_models/.
"""

import argparse
import os
import time

# IMPORTANT: import RDKit BEFORE TensorFlow (libstdc++ / GLIBCXX load order).
from rdkit import Chem  # noqa: F401

import tensorflow as tf

from esm3_dfp_utils import run_esm3_dfp


if tf.config.list_physical_devices("GPU"):
    print("GPU available:", tf.config.list_physical_devices("GPU"))
else:
    print("No GPU detected - running on CPU.")


if __name__ == "__main__":
    start_time = time.time()
    parser = argparse.ArgumentParser(description="ESM3_DFP training / testing / inference")

    # data / IO
    parser.add_argument("--data", required=True, type=str, help="dataset folder under datasets/")
    parser.add_argument("--load_model", "-l", type=str, help="load an existing model by name")
    parser.add_argument("--save_model", "-s", type=str, help="name to save the trained model under")
    parser.add_argument("--train", "-T", type=str, help="training CSV basename (without .csv)")
    parser.add_argument("--val", "-v", type=str, help="validation CSV basename")
    parser.add_argument("--test", "-t", type=str, help="test CSV basename")
    parser.add_argument("--inference", "-i", type=str, help="inference CSV basename")
    parser.add_argument("--output_cols", "-o", type=str, default="both",
                        choices=["none", "sequence", "smiles", "both"],
                        help="identifier columns in the output CSVs: 'sequence', 'smiles', "
                             "'both' (default), or 'none'.")

    # ---- tunable hyperparameters (None -> defaults in get_args) ----
    parser.add_argument("--stab_threshold", type=float, default=None,
                        help="positive class = dTm > this (default 1.0).")
    parser.add_argument("--cls_pos_weight_mult", type=float, default=None,
                        help="extra multiplier on the auto BCE pos_weight (default 1.0).")
    parser.add_argument("--cls_loss_weight", type=float, default=None,
                        help="weight of the classification loss (default 1.0).")
    parser.add_argument("--reg_loss_weight", type=float, default=None,
                        help="weight of the dTm-regression loss (default 1.0).")
    parser.add_argument("--cls_loss", type=str, default=None, choices=["focal", "bce"],
                        help="classifier loss (default focal).")
    parser.add_argument("--focal_alpha", type=float, default=None,
                        help="focal class-balancing weight on the positive class (default 0.75).")
    parser.add_argument("--focal_gamma", type=float, default=None,
                        help="focal focusing strength (default 2.0).")
    parser.add_argument("--oversample_pos_frac", type=float, default=None,
                        help="force this fraction of positives per batch, e.g. 0.2 (default off).")
    parser.add_argument("--dropout", type=float, default=None, help="dropout rate (default 0.2).")
    parser.add_argument("--weight_alpha", type=float, default=None,
                        help="rare-bin weight exponent for the regression head (default 0.35).")
    parser.add_argument("--l2_reg", type=float, default=None, help="L2 weight decay (default 1e-4).")
    parser.add_argument("--learning_rate", type=float, default=None, help="Adam LR (default 1e-4).")
    parser.add_argument("--patience", type=int, default=None, help="early-stopping patience (default 20).")
    parser.add_argument("--epochs", type=int, default=None, dest="n_epoch",
                        help="max training epochs (default 150).")
    parser.add_argument("--batch_size", type=int, default=None, help="training batch size (default 128).")
    parser.add_argument("--monitor", type=str, default=None,
                        choices=["val_aupr", "val_auroc", "val_f1", "val_rmse", "val_rmse_stab"],
                        help="metric for best-model / early stopping (default val_aupr).")

    args = parser.parse_args()

    data_path = f"datasets/{args.data}"
    result_path = f"results/{args.data}"
    os.makedirs(result_path, exist_ok=True)
    os.makedirs("saved_models", exist_ok=True)

    overrides = {
        "stab_threshold": args.stab_threshold, "cls_pos_weight_mult": args.cls_pos_weight_mult,
        "cls_loss_weight": args.cls_loss_weight, "reg_loss_weight": args.reg_loss_weight,
        "cls_loss": args.cls_loss, "focal_alpha": args.focal_alpha, "focal_gamma": args.focal_gamma,
        "oversample_pos_frac": args.oversample_pos_frac, "dropout": args.dropout,
        "weight_alpha": args.weight_alpha, "l2_reg": args.l2_reg, "learning_rate": args.learning_rate,
        "patience": args.patience, "n_epoch": args.n_epoch, "batch_size": args.batch_size,
        "monitor": args.monitor,
    }
    overrides = {k: v for k, v in overrides.items() if v is not None}

    run_esm3_dfp(
        data_path, result_path,
        args.load_model, args.save_model,
        args.train, args.val, args.test, args.inference,
        overrides=overrides, output_cols=args.output_cols,
    )

    print(f"\tTotal execution time: {time.time() - start_time:.1f}s")
