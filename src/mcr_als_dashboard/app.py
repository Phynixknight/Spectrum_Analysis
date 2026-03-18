#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Flask backend for titration dashboard."""
import json
import os
import subprocess
import tempfile
import threading
import uuid
from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

PACKAGE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = PROJECT_ROOT / "runs"
ANALYZE_SCRIPT = PACKAGE_DIR / "analyze_titration.py"

app = Flask(
    __name__,
    static_folder=str(PROJECT_ROOT / "web" / "static"),
    template_folder=str(PROJECT_ROOT / "web" / "static"),
)
UPLOAD_DIR = RUNS_DIR / "uploads"
SPECTRAL_JOB_DIR = RUNS_DIR / "spectral_jobs"
PROGRESS_DIR = RUNS_DIR / "progress_jobs"
SPECTRAL_JOBS = {}
SPECTRAL_LOCK = threading.Lock()

def sanitize_for_json(obj):
    if isinstance(obj, float):
        if obj != obj or obj == float("inf") or obj == float("-inf"):
            return None
        return obj
    if isinstance(obj, list):
        return [sanitize_for_json(v) for v in obj]
    if isinstance(obj, dict):
        return {k: sanitize_for_json(v) for k, v in obj.items()}
    return obj


@app.route("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


def build_analyze_cmd(
    csv_path: Path,
    out_dir: Path,
    baseline_method: str,
    percentile: str,
    win: str,
    sigma: str,
    als_lam: str,
    als_p: str,
    als_niter: str,
    als_downsample: str,
    spectral_method: str,
    spectral_quick_top: int = 0,
    progress_file: Path = None,
    partial_summary_file: Path = None,
):
    cmd = [
        "python",
        str(ANALYZE_SCRIPT),
        "--csv",
        str(csv_path),
        "--baseline-method",
        baseline_method,
        "--percentile",
        str(percentile),
        "--win",
        str(win),
        "--sigma",
        str(sigma),
        "--als-lam",
        str(als_lam),
        "--als-p",
        str(als_p),
        "--als-niter",
        str(als_niter),
        "--als-downsample",
        str(als_downsample),
        "--spectral-method",
        spectral_method,
        "--out-dir",
        str(out_dir),
    ]
    if spectral_quick_top > 0:
        cmd.extend(["--spectral-quick-top", str(int(spectral_quick_top))])
    if progress_file:
        cmd.extend(["--progress-file", str(progress_file)])
    if partial_summary_file:
        cmd.extend(["--partial-summary-file", str(partial_summary_file)])
    return cmd


def write_progress_snapshot(progress_file: Path, payload: dict):
    progress_file.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_file, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def run_spectral_job(job_id: str, params: dict):
    out_dir = SPECTRAL_JOB_DIR / job_id
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = build_analyze_cmd(
        csv_path=params["csv_path"],
        out_dir=out_dir,
        baseline_method=params["baseline_method"],
        percentile=params["percentile"],
        win=params["win"],
        sigma=params["sigma"],
        als_lam=params["als_lam"],
        als_p=params["als_p"],
        als_niter=params["als_niter"],
        als_downsample=params["als_downsample"],
        spectral_method=params["spectral_method"],
        spectral_quick_top=0,
    )
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        summary_path = out_dir / "analysis_summary.json"
        with open(summary_path, "r", encoding="utf-8") as fsum:
            full_summary = json.load(fsum)
        payload = {
            "spectral_method": full_summary.get("spectral_method"),
            "spectral_point_trends": full_summary.get("spectral_point_trends", []),
            "spectral_representatives": full_summary.get("spectral_representatives", {}),
            "spectral_async_pending": False,
            "spectral_target_method": params.get("spectral_method"),
        }
        with SPECTRAL_LOCK:
            SPECTRAL_JOBS[job_id] = {"status": "done", "payload": sanitize_for_json(payload)}
    except subprocess.CalledProcessError as exc:
        with SPECTRAL_LOCK:
            SPECTRAL_JOBS[job_id] = {
                "status": "error",
                "error": exc.stderr.strip() or exc.stdout.strip() or "spectral job failed",
            }
    finally:
        try:
            csv_path = params.get("csv_path")
            if csv_path and csv_path.exists():
                csv_path.unlink()
        except Exception:
            pass


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "missing file"}), 400

    f = request.files["file"]
    if not f.filename:
        return jsonify({"error": "empty filename"}), 400

    baseline_method = request.form.get("baseline_method", "percentile")
    percentile = request.form.get("percentile", "10")
    win = request.form.get("win", "201")
    sigma = request.form.get("sigma", "30")
    als_lam = request.form.get("als_lam", "1e6")
    als_p = request.form.get("als_p", "0.01")
    als_niter = request.form.get("als_niter", "10")
    als_downsample = request.form.get("als_downsample", "5")
    spectral_method = request.form.get("spectral_method", "hybrid")
    base_job_id = request.form.get("base_job_id", "").strip() or uuid.uuid4().hex[:12]
    progress_file = PROGRESS_DIR / f"{base_job_id}.json"
    partial_summary_file = PROGRESS_DIR / f"{base_job_id}_partial.json"
    write_progress_snapshot(progress_file, {
        "status": "running",
        "step": "queued",
        "message": "任务已提交，等待开始",
        "done": 0,
        "total": 7,
    })
    write_progress_snapshot(partial_summary_file, {"updated_at_step": "queued", "summary": {}})

    with tempfile.TemporaryDirectory() as tmpdir:
        csv_path = Path(tmpdir) / "upload.csv"
        f.save(csv_path)

        # quick pass: use fastest method and return one representative trend first
        quick_cmd = build_analyze_cmd(
            csv_path=csv_path,
            out_dir=RUNS_DIR,
            baseline_method=baseline_method,
            percentile=percentile,
            win=win,
            sigma=sigma,
            als_lam=als_lam,
            als_p=als_p,
            als_niter=als_niter,
            als_downsample=als_downsample,
            spectral_method="pca",
            spectral_quick_top=1,
            progress_file=progress_file,
            partial_summary_file=partial_summary_file,
        )

        try:
            subprocess.run(
                quick_cmd,
                capture_output=True,
                text=True,
                check=True,
            )
        except subprocess.CalledProcessError as exc:
            write_progress_snapshot(progress_file, {
                "status": "error",
                "step": "failed",
                "message": "基础分析失败",
                "done": 0,
                "total": 7,
            })
            return jsonify({
                "error": "analysis failed",
                "details": exc.stderr.strip() or exc.stdout.strip()
            }), 500

        # copy upload for async spectral job
        UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
        job_id = uuid.uuid4().hex[:12]
        upload_copy = UPLOAD_DIR / f"{job_id}.csv"
        upload_copy.write_bytes(csv_path.read_bytes())

    with SPECTRAL_LOCK:
        SPECTRAL_JOBS[job_id] = {"status": "running"}

    thread = threading.Thread(
        target=run_spectral_job,
        args=(job_id, {
            "csv_path": upload_copy,
            "baseline_method": baseline_method,
            "percentile": percentile,
            "win": win,
            "sigma": sigma,
            "als_lam": als_lam,
            "als_p": als_p,
            "als_niter": als_niter,
            "als_downsample": als_downsample,
            "spectral_method": spectral_method,
        }),
        daemon=True,
    )
    thread.start()

    summary_path = RUNS_DIR / "analysis_summary.json"
    trends_path = RUNS_DIR / "material_trends.csv"

    if not summary_path.exists():
        return jsonify({"error": "analysis_summary.json not found"}), 500

    with open(summary_path, "r", encoding="utf-8") as fsum:
        summary = json.load(fsum)

    trends = []
    if trends_path.exists():
        import pandas as pd

        trends_df = pd.read_csv(trends_path, encoding="utf-8-sig")
        trends = trends_df.to_dict(orient="records")

    summary = sanitize_for_json(summary)
    trends = sanitize_for_json(trends)
    summary["spectral_async_pending"] = True
    summary["spectral_target_method"] = spectral_method

    return jsonify({
        "summary": summary,
        "trends": trends,
        "spectral_job_id": job_id,
        "base_job_id": base_job_id,
        "spectral_async": True,
        "spectral_target_method": spectral_method,
    })


@app.route("/spectral/<job_id>", methods=["GET"])
def spectral_status(job_id: str):
    with SPECTRAL_LOCK:
        job = SPECTRAL_JOBS.get(job_id)
    if not job:
        return jsonify({"error": "job not found"}), 404
    if job["status"] == "done":
        return jsonify({"status": "done", "payload": job.get("payload", {})})
    if job["status"] == "error":
        return jsonify({"status": "error", "error": job.get("error", "spectral job failed")}), 500
    return jsonify({"status": "running"})


@app.route("/analyze_progress/<job_id>", methods=["GET"])
def analyze_progress(job_id: str):
    progress_file = PROGRESS_DIR / f"{job_id}.json"
    if not progress_file.exists():
        return jsonify({
            "status": "running",
            "step": "queued",
            "message": "任务已提交，等待开始",
            "done": 0,
            "total": 7,
        })
    try:
        with open(progress_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return jsonify({
            "status": "running",
            "step": "queued",
            "message": "任务进行中",
            "done": 0,
            "total": 7,
        })
    return jsonify(sanitize_for_json(payload))


@app.route("/analyze_partial/<job_id>", methods=["GET"])
def analyze_partial(job_id: str):
    partial_summary_file = PROGRESS_DIR / f"{job_id}_partial.json"
    if not partial_summary_file.exists():
        return jsonify({"updated_at_step": "queued", "summary": {}})
    try:
        with open(partial_summary_file, "r", encoding="utf-8") as f:
            payload = json.load(f)
    except Exception:
        return jsonify({"updated_at_step": "queued", "summary": {}})
    return jsonify(sanitize_for_json(payload))


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5050, debug=True)
