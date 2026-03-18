#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Titration spectrum analysis with fluorescence baseline removal.

Default baseline method: low-percentile envelope + Gaussian smoothing (fast).
Optional: ALS baseline per spectrum (slower).

Outputs:
- runs/analysis_summary.json
- runs/material_trends.csv
- runs/report.md
"""
import argparse
import json
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd


def write_progress(
    progress_file: Optional[str],
    status: str,
    step: str,
    message: str,
    done: int,
    total: int,
    extra: Optional[Dict[str, object]] = None,
) -> None:
    if not progress_file:
        return
    payload = {
        "status": status,
        "step": step,
        "message": message,
        "done": int(done),
        "total": int(total),
    }
    if extra:
        payload.update(extra)
    os.makedirs(os.path.dirname(progress_file), exist_ok=True)
    tmp = f"{progress_file}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    os.replace(tmp, progress_file)


def write_partial_summary(
    partial_summary_file: Optional[str],
    step: str,
    summary: Dict[str, object],
) -> None:
    if not partial_summary_file:
        return
    payload = {
        "updated_at_step": step,
        "summary": sanitize_for_json(summary),
    }
    os.makedirs(os.path.dirname(partial_summary_file), exist_ok=True)
    tmp = f"{partial_summary_file}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2, allow_nan=False)
    os.replace(tmp, partial_summary_file)


def read_csv_with_fallback(path: str) -> pd.DataFrame:
    for enc in ("utf-8", "utf-8-sig", "gbk", "gb18030"):
        try:
            return pd.read_csv(path, encoding=enc)
        except Exception:
            continue
    # final fallback without encoding
    return pd.read_csv(path)


def find_spectral_columns(cols: List[str]) -> List[str]:
    spec_cols = []
    for c in cols:
        try:
            float(c)
            spec_cols.append(c)
        except Exception:
            pass
    return spec_cols


def baseline_percentile(x: np.ndarray, win: int, sigma: float, percentile: float) -> np.ndarray:
    from scipy.ndimage import percentile_filter, gaussian_filter1d

    # low-percentile envelope along wavelength axis
    b = percentile_filter(x, percentile=percentile, size=(1, win), mode="nearest")
    b = gaussian_filter1d(b, sigma=sigma, axis=1, mode="nearest")
    return b


def baseline_als(x: np.ndarray, lam: float, p: float, niter: int, downsample: int) -> np.ndarray:
    try:
        from .als import fun_als
    except Exception:
        from als import fun_als

    n_spectra, n_w = x.shape
    if downsample < 1:
        downsample = 1

    if downsample == 1:
        b = np.zeros_like(x)
        for i in range(n_spectra):
            b[i] = fun_als(x[i], lam=lam, p=p, niter=niter)
        return b

    # downsample wavelength axis, run ALS, then interpolate back
    idx = np.arange(0, n_w, downsample)
    b_ds = np.zeros((n_spectra, len(idx)))
    for i in range(n_spectra):
        b_ds[i] = fun_als(x[i, idx], lam=lam, p=p, niter=niter)

    b = np.zeros_like(x)
    full_x = np.arange(n_w)
    for i in range(n_spectra):
        b[i] = np.interp(full_x, idx, b_ds[i])
    return b


def linear_trend(y: np.ndarray) -> Tuple[float, float]:
    from sklearn.linear_model import LinearRegression

    idx = np.arange(len(y)).reshape(-1, 1)
    reg = LinearRegression().fit(idx, y)
    return float(reg.coef_[0]), float(reg.score(idx, y))


def sanitize_for_json(obj):
    if isinstance(obj, float):
        if np.isnan(obj) or np.isinf(obj):
            return None
        return obj
    if isinstance(obj, (np.floating,)):
        val = float(obj)
        if np.isnan(val) or np.isinf(val):
            return None
        return val
    if isinstance(obj, (list, tuple)):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    return obj


def analyze_instrument_capability(
    wave: np.ndarray,
    x_raw: np.ndarray,
    x_corr: np.ndarray,
    pca_explained_ratio: np.ndarray,
    n_time: int,
) -> Dict[str, object]:
    wave = np.asarray(wave, dtype=float)
    x_raw = np.asarray(x_raw, dtype=float)
    x_corr = np.asarray(x_corr, dtype=float)
    pca_explained_ratio = np.asarray(pca_explained_ratio, dtype=float)

    n_wave = int(len(wave))
    wave_min = float(np.min(wave)) if n_wave else 0.0
    wave_max = float(np.max(wave)) if n_wave else 0.0
    wave_span = float(wave_max - wave_min)
    if n_wave > 1:
        steps = np.diff(np.sort(wave))
        step_median = float(np.median(steps))
        step_cv = float(np.std(steps) / (np.mean(steps) + 1e-12))
    else:
        step_median = 0.0
        step_cv = 0.0

    signal_rms = float(np.sqrt(np.mean(np.square(x_corr)))) if x_corr.size else 0.0
    if n_wave > 1 and x_corr.size:
        noise_rms = float(np.sqrt(np.mean(np.square(np.diff(x_corr, axis=1)))) / np.sqrt(2.0))
    else:
        noise_rms = 1e-12
    snr_linear = float(signal_rms / (noise_rms + 1e-12))
    snr_db = float(20.0 * np.log10(max(snr_linear, 1e-12)))

    corrected_p = np.percentile(x_corr, [1, 50, 99]) if x_corr.size else [0.0, 0.0, 0.0]
    dyn_range = float(corrected_p[2] - corrected_p[0])
    top3 = float(np.sum(pca_explained_ratio[:3])) if pca_explained_ratio.size else 0.0
    eff_rank95 = int(np.searchsorted(np.cumsum(pca_explained_ratio), 0.95) + 1) if pca_explained_ratio.size else 0

    snr_factor = float(np.clip((snr_db - 5.0) / 35.0, 0.0, 1.0))
    sampling_factor = float(np.clip(6.0 / (step_median + 1e-12), 0.0, 1.0)) if step_median > 0 else 0.0
    stability_factor = float(np.clip(1.0 - 20.0 * step_cv, 0.0, 1.0))
    sample_factor = float(np.clip(np.log1p(max(n_time, 0)) / np.log(201.0), 0.0, 1.0))
    structure_factor = float(np.clip(top3, 0.0, 1.0))

    blended = (
        0.35 * snr_factor
        + 0.20 * sampling_factor
        + 0.15 * stability_factor
        + 0.15 * sample_factor
        + 0.15 * structure_factor
    )
    optimistic_bound = float(np.clip(0.55 + 0.40 * blended, 0.55, 0.98))
    optimistic_low = float(np.clip(optimistic_bound - 0.06, 0.45, optimistic_bound))
    conservative_bound = float(np.clip(optimistic_bound - 0.08, 0.45, optimistic_bound))
    conservative_low = float(np.clip(conservative_bound - 0.06, 0.35, conservative_bound))

    table_rows = [
        {"name": "波数范围", "value": f"{wave_min:.1f} ~ {wave_max:.1f} cm⁻¹", "impact": "决定可观测反应信息覆盖度"},
        {"name": "波数跨度", "value": f"{wave_span:.1f} cm⁻¹", "impact": "跨度越大，反应特征捕获潜力越高"},
        {"name": "采样通道数", "value": f"{n_wave}", "impact": "通道越多，细节分辨能力越强"},
        {"name": "采样间隔(中位)", "value": f"{step_median:.3f} cm⁻¹", "impact": "间隔越小，潜在分辨能力越高"},
        {"name": "通道间隔稳定性(CV)", "value": f"{step_cv:.4f}", "impact": "越稳定越利于模型泛化"},
        {"name": "信噪比估计", "value": f"{snr_db:.2f} dB", "impact": "直接影响趋势识别和变点定位"},
        {"name": "动态范围(P99-P1)", "value": f"{dyn_range:.4g}", "impact": "反应响应幅度越大越易准确评估"},
        {"name": "前3主成分解释率", "value": f"{top3 * 100:.2f}%", "impact": "越高说明反应主信号更集中"},
        {"name": "95%有效秩", "value": f"{eff_rank95}", "impact": "反映谱图复杂度与可建模难度"},
        {"name": "时间采样点数", "value": f"{int(n_time)}", "impact": "采样越充分，上限越高且更稳定"},
    ]

    return {
        "table_rows": table_rows,
        "metrics": {
            "wavenumber_min": wave_min,
            "wavenumber_max": wave_max,
            "wavenumber_span": wave_span,
            "channels": n_wave,
            "sampling_step_median": step_median,
            "sampling_step_cv": step_cv,
            "snr_db_estimate": snr_db,
            "dynamic_range_p99_p1": dyn_range,
            "pca_top3_explained": top3,
            "effective_rank_95": eff_rank95,
            "time_points": int(n_time),
        },
        "reaction_accuracy_upper_bound": {
            "modes": {
                "conservative": {
                    "value_pct": float(conservative_bound * 100.0),
                    "range_low_pct": float(conservative_low * 100.0),
                    "range_high_pct": float(conservative_bound * 100.0),
                },
                "optimistic": {
                    "value_pct": float(optimistic_bound * 100.0),
                    "range_low_pct": float(optimistic_low * 100.0),
                    "range_high_pct": float(optimistic_bound * 100.0),
                },
            },
            "default_mode": "conservative",
            "basis": "基于SNR、采样间隔、通道稳定性、时间采样充分性与主成分结构的经验上限估计",
            "note": "该上限为方法可达性能的乐观估计，真实效果仍受标注质量、工艺波动和域偏移影响。",
        },
    }


def _safe_corr(a: np.ndarray, b: np.ndarray) -> float:
    if len(a) < 2 or len(b) < 2:
        return 0.0
    if np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def compute_trend_features(y: np.ndarray) -> Dict[str, float]:
    y = np.asarray(y, dtype=float)
    n = len(y)
    if n == 0:
        return {
            "start": 0.0,
            "end": 0.0,
            "delta": 0.0,
            "delta_pct": None,
            "range": 0.0,
            "peak_idx": 0,
            "peak_val": 0.0,
            "valley_idx": 0,
            "valley_val": 0.0,
            "up_ratio": 0.0,
            "down_ratio": 0.0,
            "net_change_ratio": 0.0,
        }

    start = float(y[0])
    end = float(y[-1])
    delta = end - start
    delta_pct = (delta / abs(start)) * 100.0 if start != 0 else None
    peak_idx = int(np.argmax(y))
    peak_val = float(y[peak_idx])
    valley_idx = int(np.argmin(y))
    valley_val = float(y[valley_idx])
    y_range = float(peak_val - valley_val)

    if n > 1:
        diff = np.diff(y)
        up_ratio = float(np.mean(diff > 0))
        down_ratio = float(np.mean(diff < 0))
        total_abs = float(np.sum(np.abs(diff)))
    else:
        up_ratio = 0.0
        down_ratio = 0.0
        total_abs = 0.0

    net_change_ratio = float(abs(delta) / total_abs) if total_abs > 1e-12 else 0.0
    return {
        "start": start,
        "end": end,
        "delta": float(delta),
        "delta_pct": delta_pct,
        "range": y_range,
        "peak_idx": peak_idx,
        "peak_val": peak_val,
        "valley_idx": valley_idx,
        "valley_val": valley_val,
        "up_ratio": up_ratio,
        "down_ratio": down_ratio,
        "net_change_ratio": net_change_ratio,
    }


def classify_trend(y: np.ndarray, reaction_progress: np.ndarray) -> Dict[str, object]:
    f = compute_trend_features(y)
    n = len(y)
    mid_low = int(n * 0.2)
    mid_high = int(n * 0.8)
    eps = 0.08 * f["range"] if f["range"] > 1e-12 else 0.0
    corr_progress = _safe_corr(np.asarray(y, dtype=float), reaction_progress)
    y_arr = np.asarray(y, dtype=float)

    if n > 4:
        early = y_arr[: max(2, int(n * 0.2))]
        middle = y_arr[int(n * 0.4): max(int(n * 0.6), int(n * 0.4) + 2)]
        late = y_arr[min(int(n * 0.8), n - 2):]
        first_half = y_arr[: max(3, n // 2)]
        second_half = y_arr[n // 2:]
        slope_first, _ = linear_trend(first_half)
        slope_second, _ = linear_trend(second_half)
        slope_late, _ = linear_trend(late)
        early_mean = float(np.mean(early))
        middle_mean = float(np.mean(middle))
        late_mean = float(np.mean(late))
        early_std = float(np.std(early))
    else:
        slope_first = slope_second = slope_late = 0.0
        early_mean = middle_mean = late_mean = float(np.mean(y_arr)) if n else 0.0
        early_std = 0.0

    peak_prominence = f["peak_val"] - max(f["start"], f["end"])
    valley_prominence = min(f["start"], f["end"]) - f["valley_val"]
    is_middle_peak = (mid_low <= f["peak_idx"] <= mid_high) and (peak_prominence > eps)
    is_middle_valley = (mid_low <= f["valley_idx"] <= mid_high) and (valley_prominence > eps)

    late_rise = (
        (late_mean - early_mean > max(eps, 0.12 * f["range"]))
        and (abs(early_std) < max(1e-12, 0.25 * f["range"]))
        and (slope_second > slope_first)
    )
    late_plateau = (
        (late_mean - early_mean > max(eps, 0.1 * f["range"]))
        and (abs(slope_late) < max(1e-12, 0.10 * (f["range"] / max(n, 1))))
        and (middle_mean < late_mean)
    )

    if f["range"] <= 1e-12:
        category = "杂质"
        behavior = "变化较小"
        confidence = 0.7
        reason = "整体振幅极小，趋势近似平稳。"
    elif is_middle_peak or is_middle_valley:
        category = "中间生成物"
        behavior = "先升后降" if is_middle_peak else "先降后升"
        confidence = min(
            1.0,
            0.45 + 0.35 * abs(corr_progress) + 0.20 * (peak_prominence if is_middle_peak else valley_prominence) / (f["range"] + 1e-12),
        )
        reason = (
            f"在反应中段出现{'峰值' if is_middle_peak else '谷值'}（索引 {f['peak_idx'] if is_middle_peak else f['valley_idx']}），"
            f"且前后阶段回落/回升，符合中间体或暂态杂质特征。"
        )
    elif late_rise:
        category = "中间加入物质"
        behavior = "后期生成"
        confidence = min(1.0, 0.5 + 0.3 * abs(corr_progress) + 0.2 * f["net_change_ratio"])
        reason = (
            "前段基本平稳，后段开始明显上升，符合反应达到诱导期后生成新物质的特征。"
        )
    elif late_plateau:
        category = "产物"
        behavior = "后期平台"
        confidence = min(1.0, 0.5 + 0.25 * f["up_ratio"] + 0.25 * abs(corr_progress))
        reason = (
            "后期增速减缓并趋于平台，可能由平衡建立、底物耗尽或与副产物/杂质共存导致净增受限。"
        )
    elif f["delta"] < -eps:
        category = "反应物"
        behavior = "持续消耗" if f["down_ratio"] >= 0.5 else "总体下降伴随波动"
        confidence = min(1.0, 0.4 + 0.4 * f["down_ratio"] + 0.2 * f["net_change_ratio"])
        reason = (
            f"整体净变化为下降（{f['start']:.4g}→{f['end']:.4g}），"
            f"下降步占比 {f['down_ratio']:.0%}，符合反应物随反应推进被消耗。"
        )
    elif f["delta"] > eps:
        category = "产物"
        behavior = "持续生成" if f["up_ratio"] >= 0.5 else "总体上升伴随波动"
        confidence = min(1.0, 0.4 + 0.4 * f["up_ratio"] + 0.2 * f["net_change_ratio"])
        reason = (
            f"整体净变化为上升（{f['start']:.4g}→{f['end']:.4g}），"
            f"上升步占比 {f['up_ratio']:.0%}，符合产物逐步累积。"
        )
    else:
        category = "杂质"
        behavior = "变化较小"
        confidence = min(1.0, 0.5 + 0.5 * (1.0 - f["net_change_ratio"]))
        reason = "起止变化幅度相对整体波动较小，且缺乏稳定单调趋势，更接近背景杂质或弱响应组分。"

    return {
        "category": category,
        "behavior": behavior,
        "confidence": float(confidence),
        "reason": reason,
        "corr_progress": float(corr_progress),
        **f,
    }


def build_spectral_aggregate_trends(
    xc: np.ndarray,
    wave: np.ndarray,
    reaction_progress: np.ndarray,
) -> List[Dict[str, object]]:
    from sklearn.decomposition import PCA

    n_time, n_wave = xc.shape
    if n_time < 5 or n_wave < 3:
        return []

    n_comp = max(2, min(10, n_time - 1, n_wave))
    pca = PCA(n_components=n_comp)
    scores = pca.fit_transform(xc)
    xc_denoised = pca.inverse_transform(scores)

    wave_range = np.ptp(xc_denoised, axis=0)
    if not np.isfinite(wave_range).any():
        return []

    q = float(np.percentile(wave_range, 75))
    active_idx = np.where(wave_range >= q)[0]
    if len(active_idx) < 25:
        q = float(np.percentile(wave_range, 60))
        active_idx = np.where(wave_range >= q)[0]
    if len(active_idx) == 0:
        active_idx = np.argsort(wave_range)[-min(30, n_wave):]

    raw_candidates: List[Dict[str, object]] = []
    for idx in active_idx.tolist():
        y = xc_denoised[:, idx]
        analyzed = classify_trend(y, reaction_progress)
        if analyzed["range"] < max(1e-12, q * 0.6):
            continue
        if analyzed["behavior"] == "变化较小":
            continue
        raw_candidates.append({
            "idx": int(idx),
            "wave": float(wave[idx]),
            "values": y,
            "analysis": analyzed,
            "score": float(analyzed["confidence"]) * (float(analyzed["range"]) + 1e-12),
        })

    if not raw_candidates:
        return []

    grouped: Dict[str, List[Dict[str, object]]] = {}
    for item in raw_candidates:
        grouped.setdefault(item["analysis"]["behavior"], []).append(item)

    agg_trends: List[Dict[str, object]] = []
    for behavior, items in grouped.items():
        items_sorted = sorted(items, key=lambda x: x["score"], reverse=True)
        selected = items_sorted[: min(16, max(4, len(items_sorted)))]
        weights = np.array([max(float(it["analysis"]["range"]), 1e-12) for it in selected], dtype=float)
        values = np.array([it["values"] for it in selected], dtype=float)
        y_agg = np.average(values, axis=0, weights=weights)
        agg_analyzed = classify_trend(y_agg, reaction_progress)
        waves_sel = sorted([it["wave"] for it in selected])
        wave_lo = int(round(waves_sel[0]))
        wave_hi = int(round(waves_sel[-1]))
        member_waves = [round(w, 1) for w in waves_sel[:5]]
        agg_trends.append({
            "name": f"{agg_analyzed['behavior']}聚合 ({wave_lo}-{wave_hi} cm⁻¹)",
            "wave": float(np.average(np.array(waves_sel), weights=weights)),
            "source": "光谱聚合",
            "category": agg_analyzed["category"],
            "behavior": agg_analyzed["behavior"],
            "reason": (
                f"{agg_analyzed['reason']} 该趋势由 {len(selected)} 个高活跃波段聚合而成，"
                f"代表波段示例: {', '.join([str(int(w)) for w in member_waves])} cm⁻¹。"
            ),
            "confidence": float(min(1.0, agg_analyzed["confidence"] + 0.1)),
            "delta": float(agg_analyzed["delta"]),
            "start": float(agg_analyzed["start"]),
            "end": float(agg_analyzed["end"]),
            "corr_progress": float(agg_analyzed["corr_progress"]),
            "members_count": int(len(selected)),
            "members_waves": member_waves,
            "values": y_agg.tolist(),
        })

    return sorted(
        agg_trends,
        key=lambda it: float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9),
        reverse=True,
    )


def build_spectral_corr_trends(
    xc: np.ndarray,
    wave: np.ndarray,
    reaction_progress: np.ndarray,
    df: pd.DataFrame,
    chem_cols: List[str],
) -> List[Dict[str, object]]:
    if not chem_cols:
        return []

    trends = []
    x_std = np.std(xc, axis=0)
    valid = x_std > 1e-12
    for col in chem_cols:
        y_ref = df[col].to_numpy(dtype=float)
        if np.std(y_ref) <= 1e-12:
            continue

        y0 = (y_ref - np.mean(y_ref)) / (np.std(y_ref) + 1e-12)
        x0 = (xc - np.mean(xc, axis=0)) / (x_std + 1e-12)
        corr = np.mean(x0 * y0[:, None], axis=0)
        corr = np.where(valid, corr, 0.0)

        top_n = int(min(max(8, len(wave) // 100), 30))
        idx = np.argsort(np.abs(corr))[-top_n:]
        idx = idx[np.abs(corr[idx]) > 0.2]
        if len(idx) < 4:
            continue

        weights = np.abs(corr[idx]) * (np.ptp(xc[:, idx], axis=0) + 1e-12)
        y_agg = np.average(xc[:, idx], axis=1, weights=weights)
        fit_corr = _safe_corr(y_agg, y_ref)
        if fit_corr < 0:
            y_agg = -y_agg
            fit_corr = -fit_corr

        ref_cls = classify_trend(y_ref, reaction_progress)
        agg_cls = classify_trend(y_agg, reaction_progress)
        waves_sel = sorted(wave[idx].tolist())

        trends.append({
            "name": f"{col} 匹配聚合 ({int(round(waves_sel[0]))}-{int(round(waves_sel[-1]))} cm⁻¹)",
            "wave": float(np.average(np.array(wave[idx]), weights=weights)),
            "source": "相关性匹配",
            "category": ref_cls["category"],
            "behavior": ref_cls["behavior"],
            "reason": (
                f"与标注物质“{col}”趋势相关性高（corr={fit_corr:.3f}），"
                f"聚合后曲线可较好拟合该物质的摩尔比变化。"
            ),
            "confidence": float(min(1.0, 0.5 + 0.5 * fit_corr)),
            "delta": float(agg_cls["delta"]),
            "start": float(agg_cls["start"]),
            "end": float(agg_cls["end"]),
            "corr_progress": float(agg_cls["corr_progress"]),
            "fit_corr_label": float(fit_corr),
            "members_count": int(len(idx)),
            "members_waves": [round(float(w), 1) for w in waves_sel[:6]],
            "values": y_agg.tolist(),
        })

    return sorted(
        trends,
        key=lambda it: float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9),
        reverse=True,
    )


def build_spectral_nmf_trends(
    xc: np.ndarray,
    wave: np.ndarray,
    reaction_progress: np.ndarray,
) -> List[Dict[str, object]]:
    from sklearn.decomposition import NMF

    n_time, n_wave = xc.shape
    if n_time < 6 or n_wave < 6:
        return []

    x_shift = xc - np.min(xc)
    if np.max(x_shift) <= 1e-12:
        return []

    n_comp = min(6, max(3, min(n_time - 1, n_wave - 1)))
    model = NMF(n_components=n_comp, init="nndsvda", random_state=0, max_iter=1200)
    w = model.fit_transform(x_shift)
    h = model.components_

    comp_strength = np.std(w, axis=0) * (np.sum(h, axis=1) + 1e-12)
    denom = float(np.max(comp_strength)) + 1e-12
    trends = []
    for i in range(n_comp):
        y = w[:, i]
        cls = classify_trend(y, reaction_progress)
        if cls["behavior"] == "变化较小":
            continue
        top_idx = np.argsort(h[i])[-6:]
        waves_sel = sorted(wave[top_idx].tolist())
        strength = float(comp_strength[i] / denom)
        trends.append({
            "name": f"NMF组分{i + 1} ({int(round(waves_sel[0]))}-{int(round(waves_sel[-1]))} cm⁻¹)",
            "wave": float(np.mean(wave[top_idx])),
            "source": "NMF组分",
            "category": cls["category"],
            "behavior": cls["behavior"],
            "reason": (
                f"{cls['reason']} 该趋势由NMF分离得到，代表波段: "
                f"{', '.join([str(int(w)) for w in waves_sel])} cm⁻¹。"
            ),
            "confidence": float(min(1.0, 0.45 + 0.35 * strength + 0.2 * cls["confidence"])),
            "delta": float(cls["delta"]),
            "start": float(cls["start"]),
            "end": float(cls["end"]),
            "corr_progress": float(cls["corr_progress"]),
            "members_count": int(len(top_idx)),
            "members_waves": [round(float(w), 1) for w in waves_sel],
            "values": y.tolist(),
        })

    return sorted(
        trends,
        key=lambda it: float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9),
        reverse=True,
    )


def build_spectral_mcrals_trends(
    xc: np.ndarray,
    wave: np.ndarray,
    reaction_progress: np.ndarray,
) -> List[Dict[str, object]]:
    from scipy.optimize import nnls
    from sklearn.decomposition import PCA

    n_time, n_wave = xc.shape
    if n_time < 6 or n_wave < 6:
        return []

    x_shift = xc - np.min(xc)
    if np.max(x_shift) <= 1e-12:
        return []

    n_comp = min(5, max(3, min(n_time - 1, n_wave - 1)))
    pca = PCA(n_components=n_comp, random_state=0)
    c = np.abs(pca.fit_transform(x_shift))
    s = np.abs(pca.components_)

    for _ in range(80):
        for i in range(n_time):
            c[i, :], _ = nnls(s.T, x_shift[i, :])
        for j in range(n_wave):
            s[:, j], _ = nnls(c, x_shift[:, j])

    comp_strength = np.std(c, axis=0) * (np.sum(s, axis=1) + 1e-12)
    denom = float(np.max(comp_strength)) + 1e-12
    trends = []
    for i in range(n_comp):
        y = c[:, i]
        cls = classify_trend(y, reaction_progress)
        if cls["behavior"] == "变化较小":
            continue
        top_idx = np.argsort(s[i])[-8:]
        waves_sel = sorted(wave[top_idx].tolist())
        strength = float(comp_strength[i] / denom)
        trends.append({
            "name": f"MCR-ALS组分{i + 1} ({int(round(waves_sel[0]))}-{int(round(waves_sel[-1]))} cm⁻¹)",
            "wave": float(np.mean(wave[top_idx])),
            "source": "MCR-ALS组分",
            "category": cls["category"],
            "behavior": cls["behavior"],
            "reason": (
                f"{cls['reason']} 该趋势来自MCR-ALS分解的浓度曲线，"
                f"代表波段: {', '.join([str(int(w)) for w in waves_sel[:6]])} cm⁻¹。"
            ),
            "confidence": float(min(1.0, 0.45 + 0.35 * strength + 0.2 * cls["confidence"])),
            "delta": float(cls["delta"]),
            "start": float(cls["start"]),
            "end": float(cls["end"]),
            "corr_progress": float(cls["corr_progress"]),
            "members_count": int(len(top_idx)),
            "members_waves": [round(float(w), 1) for w in waves_sel[:6]],
            "values": y.tolist(),
        })

    return sorted(
        trends,
        key=lambda it: float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9),
        reverse=True,
    )


def _dtw_distance(a: np.ndarray, b: np.ndarray) -> float:
    n, m = len(a), len(b)
    dp = np.full((n + 1, m + 1), np.inf, dtype=float)
    dp[0, 0] = 0.0
    for i in range(1, n + 1):
        ai = a[i - 1]
        for j in range(1, m + 1):
            cost = abs(ai - b[j - 1])
            dp[i, j] = cost + min(dp[i - 1, j], dp[i, j - 1], dp[i - 1, j - 1])
    return float(dp[n, m] / (n + m))


def build_spectral_dtw_trends(
    xc: np.ndarray,
    wave: np.ndarray,
    reaction_progress: np.ndarray,
) -> List[Dict[str, object]]:
    n_time, n_wave = xc.shape
    if n_time < 8 or n_wave < 6:
        return []

    t = np.linspace(0.0, 1.0, n_time)
    templates = {
        "持续消耗": 1 - t,
        "持续生成": t,
        "先升后降": np.sin(np.pi * t),
        "先降后升": 1 - np.sin(np.pi * t),
        "后期生成": np.clip((t - 0.55) / 0.45, 0.0, 1.0),
        "后期平台": np.where(t < 0.7, t / 0.7, 1.0),
    }

    wave_range = np.ptp(xc, axis=0)
    q = float(np.percentile(wave_range, 70))
    active_idx = np.where(wave_range >= q)[0]
    if len(active_idx) < 30:
        active_idx = np.argsort(wave_range)[-min(60, n_wave):]

    grouped: Dict[str, List[Dict[str, object]]] = {}
    for idx in active_idx.tolist():
        y = xc[:, idx]
        y_min = float(np.min(y))
        y_max = float(np.max(y))
        if y_max - y_min < 1e-12:
            continue
        y_norm = (y - y_min) / (y_max - y_min)
        dists = {k: _dtw_distance(y_norm, tpl) for k, tpl in templates.items()}
        beh = min(dists, key=dists.get)
        sim = 1.0 / (1.0 + dists[beh])
        if sim < 0.55:
            continue
        grouped.setdefault(beh, []).append({
            "idx": idx,
            "wave": float(wave[idx]),
            "values": y,
            "sim": float(sim),
        })

    trends: List[Dict[str, object]] = []
    for beh, items in grouped.items():
        items = sorted(items, key=lambda it: it["sim"], reverse=True)[:12]
        weights = np.array([it["sim"] for it in items], dtype=float)
        values = np.array([it["values"] for it in items], dtype=float)
        y_agg = np.average(values, axis=0, weights=weights)
        cls = classify_trend(y_agg, reaction_progress)
        waves_sel = sorted([it["wave"] for it in items])
        trends.append({
            "name": f"DTW-{beh}聚合 ({int(round(waves_sel[0]))}-{int(round(waves_sel[-1]))} cm⁻¹)",
            "wave": float(np.average(np.array(waves_sel), weights=weights)),
            "source": "DTW模板匹配",
            "category": cls["category"],
            "behavior": cls["behavior"],
            "reason": f"与“{beh}”模板时序相似度高，经DTW聚合得到该代表趋势。",
            "confidence": float(min(1.0, 0.45 + 0.45 * float(np.mean(weights)))),
            "delta": float(cls["delta"]),
            "start": float(cls["start"]),
            "end": float(cls["end"]),
            "corr_progress": float(cls["corr_progress"]),
            "members_count": int(len(items)),
            "members_waves": [round(float(w), 1) for w in waves_sel[:6]],
            "values": y_agg.tolist(),
        })

    return sorted(
        trends,
        key=lambda it: float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9),
        reverse=True,
    )


def select_representatives(items: List[Dict[str, object]]) -> Dict[str, Dict[str, object]]:
    reps: Dict[str, Dict[str, object]] = {}
    if not items:
        return reps

    def _score(it: Dict[str, object]) -> float:
        return float(it.get("confidence", 0.0)) * (abs(float(it.get("delta", 0.0))) + 1e-9)

    for category in ("反应物", "产物", "中间加入物质", "中间生成物", "杂质"):
        cand = [it for it in items if it.get("category") == category]
        if cand:
            reps[category] = max(cand, key=_score)

    reps["变化最大"] = max(items, key=lambda it: abs(float(it.get("delta", 0.0))))
    return reps


def main():
    parser = argparse.ArgumentParser(description="Analyze titration spectrum with fluorescence baseline removal")
    parser.add_argument("--csv", default="datasets/raw/滴定实验1027.csv", help="Path to CSV")
    parser.add_argument("--baseline-method", choices=["percentile", "als"], default="percentile")
    parser.add_argument("--percentile", type=float, default=10.0, help="Percentile for envelope baseline")
    parser.add_argument("--win", type=int, default=201, help="Window size for percentile filter")
    parser.add_argument("--sigma", type=float, default=30.0, help="Gaussian sigma along wavelength axis")
    parser.add_argument("--als-lam", type=float, default=1e6)
    parser.add_argument("--als-p", type=float, default=0.01)
    parser.add_argument("--als-niter", type=int, default=10)
    parser.add_argument("--als-downsample", type=int, default=5, help="Downsample step for ALS (>=1)")
    parser.add_argument("--top-k", type=int, default=12, help="Number of key wavelengths")
    parser.add_argument("--change-k", type=int, default=5, help="Number of change points")
    parser.add_argument("--heatmap-wave-step", type=int, default=20, help="Downsample step for wavelength axis")
    parser.add_argument("--heatmap-time-step", type=int, default=1, help="Downsample step for time axis")
    parser.add_argument(
        "--spectral-method",
        choices=["none", "hybrid", "pca", "corr", "nmf", "mcrals", "dtw"],
        default="hybrid",
        help="Method for representative spectral trend extraction",
    )
    parser.add_argument("--spectral-quick-top", type=int, default=0, help="Keep top-N spectral trends for fast preview")
    parser.add_argument("--progress-file", default="", help="Write backend progress JSON to this path")
    parser.add_argument("--partial-summary-file", default="", help="Write partial summary JSON for progressive frontend rendering")
    parser.add_argument("--out-dir", default="runs")
    args = parser.parse_args()
    progress_file = args.progress_file.strip()
    partial_summary_file = args.partial_summary_file.strip()
    total_steps = 7
    write_progress(progress_file, "running", "init", "任务初始化", 0, total_steps)

    try:
        df = read_csv_with_fallback(args.csv)
        cols = list(df.columns)
        spec_cols = find_spectral_columns(cols)
        if not spec_cols:
            raise ValueError("No spectral columns found (numeric column names).")
        write_progress(
            progress_file,
            "running",
            "read_csv",
            "已读取CSV并识别光谱列",
            1,
            total_steps,
            {"rows": int(len(df)), "spectral_cols": int(len(spec_cols))},
        )

        wave = np.array(spec_cols, dtype=float)
        x = df[spec_cols].to_numpy(dtype=float)

        if args.baseline_method == "percentile":
            b = baseline_percentile(x, win=args.win, sigma=args.sigma, percentile=args.percentile)
            baseline_method = f"percentile_filter(p={args.percentile})+gaussian(sigma={args.sigma})"
        else:
            b = baseline_als(x, lam=args.als_lam, p=args.als_p, niter=args.als_niter, downsample=args.als_downsample)
            baseline_method = f"ALS(lam={args.als_lam},p={args.als_p},niter={args.als_niter},downsample={args.als_downsample})"
        write_progress(
            progress_file,
            "running",
            "baseline",
            "完成基线校正与荧光干扰估计",
            2,
            total_steps,
            {"baseline_method": args.baseline_method},
        )

        xc = x - b
        baseline_mean = b.mean(axis=1)
        slope, r2 = linear_trend(baseline_mean)
        start = float(baseline_mean[0])
        end = float(baseline_mean[-1])
        delta = end - start
        delta_pct = (delta / abs(start)) * 100.0 if start != 0 else None
        write_partial_summary(
            partial_summary_file,
            "baseline",
            {
                "baseline_method": baseline_method,
                "baseline_mean_slope": slope,
                "baseline_mean_r2": r2,
                "baseline_mean_start": start,
                "baseline_mean_end": end,
                "baseline_mean_delta": delta,
                "baseline_mean_delta_pct": delta_pct,
                "baseline_mean_series": baseline_mean.tolist(),
            },
        )

        var = xc.var(axis=0)
        top_idx = np.argsort(var)[-args.top_k:][::-1]
        key_waves = wave[top_idx]
        key_var = var[top_idx]

        from sklearn.decomposition import PCA
        pca = PCA(n_components=3)
        scores = pca.fit_transform(xc)
        pc1 = scores[:, 0]
        pc2 = scores[:, 1] if scores.shape[1] > 1 else np.zeros_like(pc1)
        pc1_min = float(np.min(pc1))
        pc1_max = float(np.max(pc1))
        if pc1_max != pc1_min:
            reaction_progress = ((pc1 - pc1_min) / (pc1_max - pc1_min)).tolist()
        else:
            reaction_progress = [0.0 for _ in pc1]
        pc1_diff = np.diff(pc1)
        cp_idx = np.argsort(np.abs(pc1_diff))[-args.change_k:][::-1]
        change_points = sorted((cp_idx + 1).tolist())
        write_progress(progress_file, "running", "pca_change_points", "完成PCA与关键变化点提取", 3, total_steps)

        if "DTime" in df.columns:
            dt = pd.to_datetime(df["DTime"])
            time_labels = [str(t) for t in dt]
            change_times = [str(dt[i]) for i in change_points]
        else:
            time_labels = [str(i) for i in range(len(df))]
            change_times = [str(i) for i in change_points]

        reaction_progress_np = np.asarray(reaction_progress, dtype=float)
        write_partial_summary(
            partial_summary_file,
            "pca_change_points",
            {
                "key_waves": key_waves.tolist(),
                "key_var": key_var.tolist(),
                "change_points_index": change_points,
                "change_points_time": change_times,
                "time_labels": time_labels,
                "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
                "pca_scores": [[float(a), float(b)] for a, b in zip(pc1, pc2)],
                "reaction_progress": reaction_progress,
            },
        )
        chem_cols = [c for c in cols if "摩尔比" in c]
        trends = []
        correlations = {}
        trend_series = []
        trend_candidates = []
        for c in chem_cols:
            y = df[c].to_numpy(dtype=float)
            slope_c, r2_c = linear_trend(y)
            analyzed = classify_trend(y, reaction_progress_np)
            start_c = float(analyzed["start"])
            end_c = float(analyzed["end"])
            delta_c = float(analyzed["delta"])
            delta_pct_c = analyzed["delta_pct"]
            direction = "增加" if delta_c > 0 else "减少" if delta_c < 0 else "基本不变"
            corr_pc1 = _safe_corr(pc1, y)
            correlations[c] = corr_pc1
            trends.append({
                "name": c,
                "slope": float(slope_c),
                "r2": float(r2_c),
                "start": start_c,
                "end": end_c,
                "delta": delta_c,
                "delta_pct": delta_pct_c,
                "direction": direction,
                "category": analyzed["category"],
                "behavior": analyzed["behavior"],
                "peak_index": int(analyzed["peak_idx"]),
                "peak_value": float(analyzed["peak_val"]),
                "corr_pc1": corr_pc1,
                "corr_progress": float(analyzed["corr_progress"]),
                "confidence": float(analyzed["confidence"]),
                "reason": analyzed["reason"],
            })
            trend_series.append({
                "name": c,
                "category": analyzed["category"],
                "behavior": analyzed["behavior"],
                "reason": analyzed["reason"],
                "values": y.tolist(),
            })
            trend_candidates.append({
                "name": c,
                "source": "摩尔比",
                "category": analyzed["category"],
                "behavior": analyzed["behavior"],
                "reason": analyzed["reason"],
                "confidence": float(analyzed["confidence"]),
                "delta": delta_c,
                "start": start_c,
                "end": end_c,
                "corr_progress": float(analyzed["corr_progress"]),
                "values": y.tolist(),
            })
        trend_representatives = select_representatives(trend_candidates)
        write_progress(progress_file, "running", "material_trends", "完成标注物质趋势分析", 4, total_steps, {"chem_cols": len(chem_cols)})
        write_partial_summary(
            partial_summary_file,
            "material_trends",
            {
                "trend_series": trend_series,
                "trend_candidates": trend_candidates,
                "trend_representatives": trend_representatives,
                "chem_cols_corr_pc1": correlations,
            },
        )

        if args.spectral_method == "none":
            spectral_point_trends = []
        else:
            spectral_pca = build_spectral_aggregate_trends(xc=xc, wave=wave, reaction_progress=reaction_progress_np)
            spectral_corr = build_spectral_corr_trends(
                xc=xc,
                wave=wave,
                reaction_progress=reaction_progress_np,
                df=df,
                chem_cols=chem_cols,
            )
            spectral_nmf = build_spectral_nmf_trends(xc=xc, wave=wave, reaction_progress=reaction_progress_np)
            spectral_mcrals = build_spectral_mcrals_trends(xc=xc, wave=wave, reaction_progress=reaction_progress_np)
            spectral_dtw = build_spectral_dtw_trends(xc=xc, wave=wave, reaction_progress=reaction_progress_np)

            if args.spectral_method == "pca":
                spectral_point_trends = spectral_pca
            elif args.spectral_method == "corr":
                spectral_point_trends = spectral_corr or spectral_pca
            elif args.spectral_method == "nmf":
                spectral_point_trends = spectral_nmf or spectral_pca
            elif args.spectral_method == "mcrals":
                spectral_point_trends = spectral_mcrals or spectral_nmf or spectral_pca
            elif args.spectral_method == "dtw":
                spectral_point_trends = spectral_dtw or spectral_pca
            else:
                merged = spectral_corr + spectral_mcrals + spectral_nmf + spectral_dtw + spectral_pca
                seen = set()
                spectral_point_trends = []
                for item in merged:
                    key = (item.get("source"), item.get("behavior"), item.get("category"))
                    if key in seen:
                        continue
                    seen.add(key)
                    spectral_point_trends.append(item)

        if args.spectral_quick_top > 0 and spectral_point_trends:
            spectral_point_trends = spectral_point_trends[: int(args.spectral_quick_top)]

        if not spectral_point_trends:
            for i, idx in enumerate(top_idx.tolist()):
                wave_i = float(wave[idx])
                y = xc[:, idx]
                analyzed = classify_trend(y, reaction_progress_np)
                if analyzed["behavior"] == "变化较小":
                    continue
                spectral_point_trends.append({
                    "name": f"{int(round(wave_i))} cm⁻¹",
                    "wave": wave_i,
                    "source": "光谱点",
                    "category": analyzed["category"],
                    "behavior": analyzed["behavior"],
                    "reason": analyzed["reason"],
                    "confidence": float(analyzed["confidence"]),
                    "delta": float(analyzed["delta"]),
                    "start": float(analyzed["start"]),
                    "end": float(analyzed["end"]),
                    "corr_progress": float(analyzed["corr_progress"]),
                    "variance_rank": int(i + 1),
                    "values": y.tolist(),
                })
        write_progress(progress_file, "running", "spectral_trends", "完成代表性光谱趋势提取", 5, total_steps)

        spectral_representatives = select_representatives(spectral_point_trends)
        write_partial_summary(
            partial_summary_file,
            "spectral_trends",
            {
                "spectral_method": args.spectral_method,
                "spectral_point_trends": spectral_point_trends,
                "spectral_representatives": spectral_representatives,
            },
        )
        wave_step = max(1, int(args.heatmap_wave_step))
        time_step = max(1, int(args.heatmap_time_step))
        wave_idx = np.arange(0, len(wave), wave_step)
        time_idx = np.arange(0, len(df), time_step)
        heatmap_values = xc[np.ix_(time_idx, wave_idx)]
        write_progress(progress_file, "running", "assemble_summary", "完成热力图与摘要数据组装", 6, total_steps)
        instrument_analysis = analyze_instrument_capability(
            wave=wave,
            x_raw=x,
            x_corr=xc,
            pca_explained_ratio=pca.explained_variance_ratio_,
            n_time=len(df),
        )

        os.makedirs(args.out_dir, exist_ok=True)
        summary = {
            "baseline_method": baseline_method,
            "baseline_mean_slope": slope,
            "baseline_mean_r2": r2,
            "baseline_mean_start": start,
            "baseline_mean_end": end,
            "baseline_mean_delta": delta,
            "baseline_mean_delta_pct": delta_pct,
            "baseline_mean_series": baseline_mean.tolist(),
            "key_waves": key_waves.tolist(),
            "key_var": key_var.tolist(),
            "change_points_index": change_points,
            "change_points_time": change_times,
            "time_labels": time_labels,
            "chem_cols_corr_pc1": correlations,
            "pca_explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
            "pca_scores": [[float(a), float(b)] for a, b in zip(pc1, pc2)],
            "reaction_progress": reaction_progress,
            "spectral_method": args.spectral_method,
            "trend_series": trend_series,
            "trend_candidates": trend_candidates,
            "trend_representatives": trend_representatives,
            "spectral_point_trends": spectral_point_trends,
            "spectral_representatives": spectral_representatives,
            "heatmap_waves": wave[wave_idx].tolist(),
            "heatmap_time_index": time_idx.tolist(),
            "heatmap_values": heatmap_values.tolist(),
            "instrument_analysis": instrument_analysis,
        }
        write_partial_summary(partial_summary_file, "assemble_summary", summary)
        summary = sanitize_for_json(summary)
        with open(os.path.join(args.out_dir, "analysis_summary.json"), "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=2, allow_nan=False)
        pd.DataFrame(trends).to_csv(os.path.join(args.out_dir, "material_trends.csv"), index=False, encoding="utf-8-sig")

        lines = []
        lines.append("# 滴定光谱分析报告")
        lines.append("")
        lines.append("## 荧光干扰趋势")
        lines.append(f"基线方法：{baseline_method}")
        lines.append(f"基线均值趋势斜率：{slope:.6g}，R²：{r2:.3f}")
        lines.append(f"基线均值起止：{start:.4f} → {end:.4f}，变化 {delta:.4f} ({delta_pct:.2f}%)")
        lines.append("")
        lines.append("## 关键波段（去干扰后）")
        lines.append("关键位点（按方差降序）：" + ", ".join([str(int(w)) for w in key_waves]))
        lines.append("")
        lines.append("## 关键时间点（谱形突变）")
        for i, t in zip(change_points, change_times):
            lines.append(f"索引 {i}，时间 {t}")
        lines.append("")
        lines.append("## 物质变化趋势")
        if trends:
            for item in trends:
                direction = item["direction"]
                corr = item["corr_pc1"]
                category = item.get("category", "-")
                behavior = item.get("behavior", "-")
                hint = "与主谱变化同向" if corr > 0 else "与主谱变化反向" if corr < 0 else "与主谱变化弱相关"
                delta_pct_val = item.get("delta_pct")
                delta_pct_str = f"{delta_pct_val:.2f}%" if isinstance(delta_pct_val, (int, float)) else "N/A"
                lines.append(
                    f"{item['name']}：{direction}，类别 {category}，行为 {behavior}，"
                    f"起止 {item['start']:.4f}→{item['end']:.4f}，"
                    f"Δ {item['delta']:.4f} ({delta_pct_str})，{hint} (corr={corr:.3f})；"
                    f"判定原因：{item.get('reason', '-')}"
                )
        else:
            lines.append("未检测到“摩尔比”列。")

        lines.append("")
        lines.append("## 光谱仪参数与评估上限")
        upper = instrument_analysis.get("reaction_accuracy_upper_bound", {})
        modes = upper.get("modes", {})
        cons = modes.get("conservative", {})
        opt = modes.get("optimistic", {})
        lines.append(
            f"保守估计上限：{cons.get('value_pct', 0.0):.2f}%"
            f"（区间 {cons.get('range_low_pct', 0.0):.2f}% ~ {cons.get('range_high_pct', 0.0):.2f}%）；"
            f"乐观估计上限：{opt.get('value_pct', 0.0):.2f}%"
            f"（区间 {opt.get('range_low_pct', 0.0):.2f}% ~ {opt.get('range_high_pct', 0.0):.2f}%）"
        )
        lines.append(f"说明：{upper.get('basis', '-')}")
        lines.append("")
        lines.append(f"## 代表性光谱趋势（方法: {args.spectral_method}）")
        if spectral_representatives:
            for key in ("反应物", "产物", "中间加入物质", "中间生成物", "杂质", "变化最大"):
                rep = spectral_representatives.get(key)
                if not rep:
                    continue
                lines.append(
                    f"{key}代表：{rep['name']}，"
                    f"行为 {rep['behavior']}，起止 {rep['start']:.4f}→{rep['end']:.4f}，"
                    f"Δ {rep['delta']:.4f}，置信度 {rep['confidence']:.2f}；"
                    f"原因：{rep['reason']}"
                )
        else:
            lines.append("未提取到代表性光谱点。")

        with open(os.path.join(args.out_dir, "report.md"), "w", encoding="utf-8") as f:
            f.write("\n".join(lines))

        write_progress(progress_file, "done", "completed", "基础分析完成", total_steps, total_steps)
        print("Baseline trend slope", slope, "R2", r2)
        print("Key waves", key_waves)
        print("Change points", change_points)
    except Exception as exc:
        write_progress(
            progress_file,
            "error",
            "failed",
            f"基础分析失败: {str(exc)}",
            0,
            total_steps,
        )
        raise


if __name__ == "__main__":
    main()
