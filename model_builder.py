import argparse
import logging
import sys

import matplotlib.pyplot as plt
import numpy as np
import optuna
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import cross_val_score, train_test_split
from xgboost import XGBClassifier

EXIT_SUCCESS = 0
EXIT_DATA_LOAD_FAILURE = 1

# DEBUG
# python pitch_predictor\models\model_builder.py -x "C:\Users\Henry\Documents\Baseball_Training_Data\x_updated.npy" -y "C:\Users\Henry\Documents\Baseball_Training_Data\y_updated.npy" -s "C:\Users\Henry\Documents\Baseball_Training_Data\model_one.json" -v
# python pitch_predictor\models\model_builder.py -x "C:\Users\Henry\Documents\Baseball_Training_Data\x_model_2.npy" -y "C:\Users\Henry\Documents\Baseball_Training_Data\y_model_2.npy" -s "C:\Users\Henry\Documents\Baseball_Training_Data\model_two.json" -v


def main():
    def load_data(location):
        try:
            logger.info("Loading data from %s", location)
            return np.load(location)
        except FileNotFoundError:
            logger.error("Could not find file at %s", location)
            raise
        except ValueError:
            logger.error(
                "File at %s not correctly formatted for model creation",
                location,
            )
            raise

    def objective(trial):
        params = {
            "max_depth": trial.suggest_int("max_depth", 3, 10),
            "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 100, 1000),
            # "scale_pos_weight": trial.suggest_float("scale_pos_weight", 0.5, 2.0),
            "device": "cuda",
            "tree_method": "hist",
        }

        model = XGBClassifier(**params)
        scores = cross_val_score(model, X_train, y_train, cv=5, scoring="neg_log_loss")
        return scores.mean()

    parser = argparse.ArgumentParser(
        description="Generate the model for classifying fastball or not fastball"
    )
    parser.add_argument(
        "-x",
        "--x-location",
        dest="x_location",
        required=True,
        help="Path to feature data",
    )
    parser.add_argument(
        "-y",
        "--y-location",
        dest="y_location",
        required=True,
        help="Path to target data",
    )
    parser.add_argument(
        "-s",
        "--save-location",
        dest="save_location",
        help="Location to save model if desired",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Display info logs",
    )
    args = parser.parse_args()

    level = logging.INFO if args.verbose else logging.WARNING
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(message)s",
    )
    logger = logging.getLogger(__name__)

    try:
        x = load_data(args.x_location)
    except (FileNotFoundError, ValueError):
        return EXIT_DATA_LOAD_FAILURE

    try:
        y = load_data(args.y_location)
    except (FileNotFoundError, ValueError):
        return EXIT_DATA_LOAD_FAILURE

    logger.info("Splitting data into training and test")
    X_train, X_test, y_train, y_test = train_test_split(
        x, y, test_size=0.05, random_state=42, stratify=y
    )

    logger.info("Running study, go get your snacks")
    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=10, show_progress_bar=args.verbose)

    logger.info("Best F1: %s", study.best_value)
    logger.info("Best params: %s", study.best_params)

    logger.info("Training final model")
    model = XGBClassifier(**study.best_params)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    # details of model performance
    n_classes = len(np.unique(y_test))
    average = "binary" if n_classes == 2 else "macro"

    if n_classes == 2:
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
    else:
        y_pred_proba = model.predict_proba(X_test)
        auc = roc_auc_score(y_test, y_pred_proba, multi_class="ovr")

    logger.info("Accuracy: %s", accuracy_score(y_test, y_pred))
    logger.info("Precision: %s", precision_score(y_test, y_pred, average=average))
    logger.info("Recall: %s", recall_score(y_test, y_pred, average=average))
    logger.info("F1: %s", f1_score(y_test, y_pred, average=average))
    logger.info("ROC AUC: %s", auc)
    logger.info("Confusion matrix:\n%s", confusion_matrix(y_test, y_pred))
    logger.info("Full report:\n%s", classification_report(y_test, y_pred))

    # graphing stuff
    y_prob = model.predict_proba(X_test)  # shape (n_samples, 3)
    classes = model.classes_

    _, ax = plt.subplots(figsize=(6, 6))
    for i, cls in enumerate(classes):
        y_true_binary = (y_test == cls).astype(int)
        prob_true, prob_pred = calibration_curve(
            y_true_binary, y_prob[:, i], n_bins=10, strategy="uniform"
        )
        ax.plot(prob_pred, prob_true, marker="o", label=f"Class {cls}")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Perfect calibration")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Observed fraction positive")
    ax.set_title("Calibration curve (One-vs-Rest)")
    ax.legend()
    plt.savefig("calibration_curve.png")

    if args.save_location:
        logger.info("Saving model to %s", args.save_location)
        model.save_model(args.save_location)

    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
