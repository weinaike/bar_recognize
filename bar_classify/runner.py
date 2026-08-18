"""批跑调度：manifest 读取、并发执行、增量保存与汇总统计。"""

import csv
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from threading import Lock

from .classify import ClassifyError, classify_galaxy

DEFAULT_WORKERS = 10


def load_manifest(manifest_path: Path) -> list[dict]:
    """读取 manifest.tsv，仅保留渲染成功的行。"""
    rows = []
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            # skip(existing) 表示 PNG 已由先前渲染生成，同样可用于分类
            if row.get("galaxy_id") and row.get("status") in ("success", "skip(existing)"):
                rows.append(row)
    return rows


def resolve_png(row: dict, manifest_path: Path) -> Path:
    """解析 manifest 的 png 列：绝对路径原样使用，相对路径相对 manifest 所在目录。"""
    png = Path(row["png"])
    if not png.is_absolute():
        png = manifest_path.parent / png
    return png


def load_existing(output_path: str, force: bool) -> tuple[list[dict], set[str]]:
    """读取已有结果用于增量续跑；返回 (成功记录列表, 已完成 galaxy_id 集合)。"""
    if force or not Path(output_path).exists():
        return [], set()
    with open(output_path, "r", encoding="utf-8") as f:
        results = json.load(f)
    done = {r["galaxy_id"] for r in results if r.get("status") == "success"}
    return [r for r in results if r["galaxy_id"] in done], done


def save_results(results: list[dict], path: str):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(results, f, ensure_ascii=False, indent=2)


def process_row(provider, prompts: dict[str, str], idx_row: tuple[int, dict],
                manifest_path: Path, mode: str, total: int, delay: float) -> dict:
    """处理单个星系（工作线程内执行）。"""
    from . import parsing  # 局部导入避免循环依赖

    i, row = idx_row
    galaxy_id = row["galaxy_id"]
    gt = row.get("has_bar", "").strip().lower() == "yes"
    prefix = f"[{i+1}/{total}] {galaxy_id}"
    png = resolve_png(row, manifest_path)
    if not png.exists():
        print(f"{prefix} — [跳过] PNG 不存在: {png}")
        return {"galaxy_id": galaxy_id, "status": "skipped",
                "reason": f"png not found: {png}", "gt_has_bar": gt}

    print(f"{prefix} — 处理中...")
    try:
        outcome = classify_galaxy(provider, png, prompts, mode=mode, delay=delay)
    except ClassifyError as e:
        return {"galaxy_id": galaxy_id, "status": "error", "reason": str(e),
                "gt_has_bar": gt, "png_path": str(png), "mode": mode,
                "transcript": e.transcript}

    verdict = parsing.parse_bar_verdict(outcome["vlm_raw"])
    if verdict is None:
        return {"galaxy_id": galaxy_id, "status": "error",
                "reason": "unparseable response",
                "gt_has_bar": gt, "png_path": str(png), "mode": mode,
                "morphology_description": outcome["morphology_description"],
                "vlm_raw": outcome["vlm_raw"],
                "transcript": outcome["transcript"]}

    return {
        "galaxy_id": galaxy_id,
        "status": "success",
        "png_path": str(png),
        "gt_has_bar": gt,
        "mode": mode,
        "morphology_description": outcome["morphology_description"],
        "vlm_contains_bar": verdict["contains_bar"],
        "confidence": verdict["confidence"],
        "bar_pa_deg": verdict["bar_pa_deg"],
        "reasoning": verdict["reasoning"],
        "match_gt": verdict["contains_bar"] == gt,
        "vlm_raw": outcome["vlm_raw"],
        "stage_note": outcome["stage_note"],
        "transcript": outcome["transcript"],
    }


def run_batch(provider, prompts: dict[str, str], rows: list[dict],
              manifest_path: Path, output_path: str, mode: str,
              workers: int, delay: float, done: set[str], force: bool) -> list[dict]:
    """并发调度 workers 线程，主线程串行落盘（结果按完成顺序增量保存）。"""
    results: list[dict] = load_existing(output_path, force)[0]
    pending = [(i, row) for i, row in enumerate(rows)
               if force or row["galaxy_id"] not in done]
    save_lock = Lock()

    def on_done(rec: dict):
        results.append(rec)
        with save_lock:
            save_results(results, output_path)
        if rec.get("status") == "success":
            print(f"  ✓ [{rec['galaxy_id']}] bar={rec['vlm_contains_bar']} "
                  f"({rec['confidence']}) gt={rec['gt_has_bar']} "
                  f"{'MATCH' if rec['match_gt'] else 'MISMATCH'}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(process_row, provider, prompts, item,
                               manifest_path, mode, len(rows), delay)
                   for item in pending]
        for fut in as_completed(futures):
            on_done(fut.result())
    return results


def summarize(results: list[dict], output_path: str):
    """输出与 has_bar 真值的混淆矩阵与 mismatch 清单。"""
    ok = [r for r in results if r.get("status") == "success"]
    tp = sum(1 for r in ok if r["vlm_contains_bar"] and r["gt_has_bar"])
    tn = sum(1 for r in ok if not r["vlm_contains_bar"] and not r["gt_has_bar"])
    fp = sum(1 for r in ok if r["vlm_contains_bar"] and not r["gt_has_bar"])
    fn = sum(1 for r in ok if not r["vlm_contains_bar"] and r["gt_has_bar"])
    acc = (tp + tn) / len(ok) if ok else 0.0
    print(f"\n{'='*60}")
    print(f"成功: {len(ok)}  失败: {sum(1 for r in results if r.get('status') == 'error')}"
          f"  跳过: {sum(1 for r in results if r.get('status') == 'skipped')}")
    print(f"accuracy = {acc:.3f}  ({tp+tn}/{len(ok)})")
    print("混淆矩阵 (行=真值, 列=预测):")
    print(f"{'':>14}{'预测: bar':>12}{'预测: no-bar':>14}")
    print(f"{'真值: bar':>14}{tp:>12}{fn:>14}")
    print(f"{'真值: no-bar':>14}{fp:>12}{tn:>14}")
    prec = tp / (tp + fp) if tp + fp else float('nan')
    rec = tp / (tp + fn) if tp + fn else float('nan')
    print(f"precision(bar) = {prec:.3f}  recall(bar) = {rec:.3f}")
    mism = [r["galaxy_id"] for r in ok if not r["match_gt"]]
    print(f"mismatch ({len(mism)}): {', '.join(mism) if mism else '(none)'}")
    print(f"结果已保存到: {output_path}")
