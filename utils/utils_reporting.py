import csv
from datetime import datetime
import time
import tensorflow as tf
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


REPORT_PATH = "../reports/model_performance_report.csv"

CSV_COLUMNS = [
    "model_name",
    "num_params",
    "train_time_sec",
    "train_time",
    "timestamp",
    "accuracy",
    "precision",
    "recall",
    "f1",
    "support",
    "final_accuracy",
    "final_loss",
    "final_val_accuracy",
    "final_val_loss",
    "final_learning_rate",
    "epochs_trained",
    "test_loss",
    "loss",
    "framework",
]


def init_report_csv(path: str = REPORT_PATH):
    """Create CSV with header if it does not exist yet."""
    try:
        with open(path, "x", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(CSV_COLUMNS)
    except FileExistsError:
        pass  # already exists


def seconds_to_hms_str(sec: float) -> str:
    m, s = divmod(int(sec), 60)
    h, m = divmod(m, 60)
    if h > 0:
        return f"{h:d} h {m:02d} min {s:02d} sec"
    else:
        return f"{m:d} min {s:02d} sec"


def append_model_result(
    model_name: str,
    model,
    history,
    y_true,
    y_pred,
    train_start_time: float,
    final_val_loss: float,
    final_val_accuracy: float,
    framework: str = "TensorFlow",
    report_path: str = REPORT_PATH,
):
    """Append one row of metrics to the CSV."""
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

    # timings
    train_time_sec = time.time() - train_start_time
    train_time_str = seconds_to_hms_str(train_time_sec)

    # model size
    num_params = int(model.count_params())

    # basic metrics on y_true / y_pred (validation or test)
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred))
    rec = float(recall_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred))
    support = float(len(y_true))

    # final metrics from history
    final_accuracy = float(history.history["accuracy"][-1])
    final_loss = float(history.history["loss"][-1])

    # epochs actually trained
    epochs_trained = float(len(history.history["loss"]))

    # learning rate (assume Adam)
    opt = model.optimizer
    try:
        lr = float(tf.keras.backend.get_value(opt.learning_rate))
    except Exception:
        lr = np.nan

    row = [
        model_name,
        num_params,
        round(train_time_sec, 2),
        train_time_str,
        datetime.now().strftime("%Y-%m-%d %H:%M"),
        acc,
        prec,
        rec,
        f1,
        support,
        final_accuracy,
        final_loss,
        final_val_accuracy,
        final_val_loss,
        lr,
        epochs_trained,
        np.nan,   # test_loss (if you tiveres)
        np.nan,   # loss extra se quiseres
        framework,
    ]

    init_report_csv(report_path)
    with open(report_path, "a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(row)

def append_model_result_sklearn(
    model_name: str,
    model,
    y_true,
    y_pred,
    train_start_time: float,
    report_path: str = REPORT_PATH,
):
    """Log LR/SVM-like models into the same CSV."""
    train_time_sec = time.time() - train_start_time
    train_time_str = seconds_to_hms_str(train_time_sec)

    # métricas básicas
    acc = float(accuracy_score(y_true, y_pred))
    prec = float(precision_score(y_true, y_pred))
    rec = float(recall_score(y_true, y_pred))
    f1 = float(f1_score(y_true, y_pred))
    support = float(len(y_true))

    # tentar obter num_params (coef_) se existir
    try:
        if hasattr(model, "coef_"):
            num_params = float(model.coef_.size)
        else:
            num_params = np.nan
    except Exception:
        num_params = np.nan

    row = [
        model_name,
        num_params,
        round(train_time_sec, 2),                  # train_time_sec
        train_time_str,                            # train_time (string)
        datetime.now().strftime("%Y-%m-%d %H:%M"), # timestamp
        acc, prec, rec, f1, support,
        acc,       # final_accuracy (usamos o próprio acc)
        np.nan,    # final_loss
        acc,       # final_val_accuracy
        np.nan,    # final_val_loss
        np.nan,    # final_learning_rate
        np.nan,    # epochs_trained
        np.nan,    # test_loss
        np.nan,    # loss
        "sklearn", # framework
    ]

    init_report_csv(report_path)
    with open(report_path, "a", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(row)
