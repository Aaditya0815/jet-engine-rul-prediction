"""Evaluation metrics for regression and maintenance-alert classification."""
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

WARNING_RUL = 30   # a maintenance warning is raised when predicted RUL <= 30 cycles


def nasa_score(y_true, y_pred):
    """NASA asymmetric score (Saxena et al., 2008). d = predicted - true.
    Late predictions (d > 0) are punished more than early ones, because they are dangerous."""
    d = np.asarray(y_pred) - np.asarray(y_true)
    return float(np.sum(np.where(d < 0, np.exp(-d / 13) - 1, np.exp(d / 10) - 1)))


def false_alarm_rate(y_true, y_pred, threshold=WARNING_RUL):
    """Share of HEALTHY engines (true RUL > threshold) that wrongly get a warning (predicted RUL <= threshold)."""
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    healthy = y_true > threshold
    return float(np.mean(y_pred[healthy] <= threshold)) if healthy.any() else float("nan")


def classification_metrics(y_true, y_pred, threshold=WARNING_RUL):
    """Binary alert metrics at RUL <= threshold (positive = engine needs maintenance)."""
    y_true_pos = np.asarray(y_true) <= threshold
    y_pred_pos = np.asarray(y_pred) <= threshold
    tp = int(np.sum(y_true_pos & y_pred_pos))
    fp = int(np.sum(~y_true_pos & y_pred_pos))
    tn = int(np.sum(~y_true_pos & ~y_pred_pos))
    fn = int(np.sum(y_true_pos & ~y_pred_pos))

    precision = tp / (tp + fp) if (tp + fp) > 0 else float("nan")
    recall = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    specificity = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    f1 = (2 * precision * recall / (precision + recall)
          if np.isfinite(precision) and np.isfinite(recall) and (precision + recall) > 0
          else 0.0)
    far = fp / (tn + fp) if (tn + fp) > 0 else float("nan")

    return {
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "alert_precision": float(precision),
        "alert_recall": float(recall),
        "alert_specificity": float(specificity),
        "alert_f1": float(f1),
        "false_alarm_rate": float(far),
    }


def evaluate(y_true, y_pred, rul_cap=125):
    y_true_arr, y_pred_arr = np.asarray(y_true), np.asarray(y_pred)
    cls = classification_metrics(y_true_arr, y_pred_arr, WARNING_RUL)
    return {
        "MAE": float(mean_absolute_error(y_true_arr, y_pred_arr)),
        "RMSE": float(np.sqrt(mean_squared_error(y_true_arr, y_pred_arr))),
        "RMSE_capped": float(np.sqrt(mean_squared_error(np.minimum(y_true_arr, rul_cap), y_pred_arr))),
        "R2": float(r2_score(y_true_arr, y_pred_arr)),
        "NASA_score": nasa_score(y_true_arr, y_pred_arr),
        "false_alarm_rate": cls["false_alarm_rate"],
        "alert_precision": cls["alert_precision"],
        "alert_recall": cls["alert_recall"],
        "alert_specificity": cls["alert_specificity"],
        "alert_f1": cls["alert_f1"],
        "missed_failures": cls["fn"],
        "false_alarms": cls["fp"],
    }
