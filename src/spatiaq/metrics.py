"""Test-set metrics of the original pipeline (no torch needed).

ARI, NMI, AMI, FMI, Completeness, Homogeneity, Accuracy, Precision / Recall / F1 (weighted),
MCC and PR-AUC (macro average precision from the class probabilities when given).
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    adjusted_mutual_info_score,
    fowlkes_mallows_score,
    completeness_score,
    homogeneity_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    matthews_corrcoef,
    average_precision_score
)
from sklearn.preprocessing import label_binarize

METRIC_NAMES = ("ARI", "NMI", "AMI", "FMI", "Completeness", "Homogeneity", "Accuracy", "Precision",
                "Recall", "F1", "MCC", "PR-AUC")


def compute_all_metrics(y_true, y_pred, y_score=None, classes=None):
    """
    完全复刻原始代码中的指标计算逻辑。
    y_true 和 y_pred 应当是包含类别名称的数组或 Series。
    """
    # 1. 数据对齐与清洗 (剔除真值中的 NaN)
    mask = ~pd.isna(y_true)
    y_t = np.array(y_true[mask])
    y_p = np.array(y_pred[mask])
    
    if len(y_t) == 0:
        return {}

    metrics = {}
    
    # --- 聚类/相似度指标 ---
    metrics['ARI'] = adjusted_rand_score(y_t, y_p)
    metrics['NMI'] = normalized_mutual_info_score(y_t, y_p)
    metrics['AMI'] = adjusted_mutual_info_score(y_t, y_p)
    metrics['FMI'] = fowlkes_mallows_score(y_t, y_p)
    metrics['Completeness'] = completeness_score(y_t, y_p)
    metrics['Homogeneity'] = homogeneity_score(y_t, y_p)
    
    # --- 分类准确性指标 ---
    metrics['Accuracy'] = accuracy_score(y_t, y_p)
    metrics['Precision'] = precision_score(y_t, y_p, average='weighted', zero_division=0)
    metrics['Recall'] = recall_score(y_t, y_p, average='weighted', zero_division=0)
    metrics['F1'] = f1_score(y_t, y_p, average='weighted', zero_division=0)
    metrics['MCC'] = matthews_corrcoef(y_t, y_p)

    # --- PR-AUC (use probabilities when supplied) ---
    metric_classes = np.asarray(
        list(classes) if classes is not None else np.unique(np.concatenate([y_t, y_p])),
        dtype=object,
    )
    if len(metric_classes) > 1:
        y_true_bin = label_binarize(y_t, classes=metric_classes)
        if y_score is None:
            score_values = label_binarize(y_p, classes=metric_classes)
        else:
            score_values = np.asarray(y_score)[mask]
            if score_values.ndim != 2 or score_values.shape[1] != len(metric_classes):
                raise ValueError("y_score columns must match classes")

        if y_true_bin.shape[1] == 1:
            if score_values.ndim == 2 and score_values.shape[1] == 2:
                score_values = score_values[:, 1]
            metrics['PR-AUC'] = average_precision_score(
                y_true_bin.ravel(), np.asarray(score_values).ravel()
            )
        else:
            metrics['PR-AUC'] = average_precision_score(
                y_true_bin, score_values, average='macro'
            )
    else:
        metrics['PR-AUC'] = np.nan

    return metrics
