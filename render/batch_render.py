#!/usr/bin/env python3
"""批量渲染 bar_labels.tsv 涉及星系的原图中心 ZOOM 图。

对每条记录（galaxy_dir 相对于 fits_data/，has_bar 标签）：
  1. 解析 <galaxy_dir>/galfit.feedme 定位图像/掩膜/拟合区域与初始成分；
  2. 按 run_galfit.py 的 ZOOM 约定定心（目标星系簇）并取实测半光半径 R_e,obs；
  3. 先掩蔽非目标源：连通域检测分离伴星系/前景星，凡与目标不连通且峰值
     ≥5σ 的源并入掩膜（目标星系成为画面唯一主体，vmax 不再被伴星系拉高）；
  4. 渲染 render_original.py 第二张子图风格（asinh、vmax=99.99th pctl）的中心
     放大，全宽 5×R_e（半宽 = max(2.5×R_e, 12px)，上限 1/4 场短边）；
  5. 输出 images_data/<galaxy_id>_original_zoom.png 与汇总清单 manifest.tsv
     （companions_masked 列记录每星系被遮蔽的伴源数）。

用法：
  python3 batch_render.py [--labels ../fits_data/bar_labels.tsv]
                          [--fits-root ../fits_data] [--out ../images_data]
                          [--force]
"""

import argparse
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from render_lib import render_center_zoom  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="../fits_data/bar_labels.tsv",
                    help="bar_labels.tsv 路径（默认 ../fits_data/bar_labels.tsv）")
    ap.add_argument("--fits-root", default="../fits_data",
                    help="galaxy_dir 的根目录（默认 ../fits_data）")
    ap.add_argument("--out", default="../images_data",
                    help="输出目录（默认 ../images_data）")
    ap.add_argument("--force", action="store_true",
                    help="已存在的 PNG 也重新渲染")
    args = ap.parse_args()

    labels_path = Path(args.labels).resolve()
    fits_root = Path(args.fits_root).resolve()
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    with open(labels_path, newline="") as f:
        reader = csv.DictReader(f, delimiter="\t")
        for row in reader:
            if row.get("galaxy_dir"):
                rows.append(row)

    print(f"labels: {labels_path} ({len(rows)} galaxies)")
    manifest_lines = ["galaxy_id\tgalaxy_dir\thas_bar\tzoom_half_px\tre_obs_px\tre_fit_px"
                      "\tcompanions_masked\tstatus\tpng"]

    ok = fail = skip = 0
    for i, row in enumerate(rows, 1):
        galaxy_dir_rel = row["galaxy_dir"]
        has_bar = row.get("has_bar", "")
        galaxy_id = Path(galaxy_dir_rel).name
        galaxy_dir = fits_root / galaxy_dir_rel
        png = out_dir / f"{galaxy_id}_original_zoom.png"
        png_rel = png.relative_to(out_dir)  # manifest 与 PNG 同目录，记录相对路径

        if png.exists() and not args.force:
            skip += 1
            manifest_lines.append(
                f"{galaxy_id}\t{galaxy_dir_rel}\t{has_bar}\t\t\t\t\tskip(existing)\t{png_rel}")
            continue

        res = render_center_zoom(str(galaxy_dir), str(png))
        if res["status"] == "success":
            ok += 1
            manifest_lines.append(
                f"{galaxy_id}\t{galaxy_dir_rel}\t{has_bar}\t{res['half_width_px']:.1f}"
                f"\t{res['re_obs']:.1f}\t{res['re_fit']:.1f}\t{res['companions_masked']}"
                f"\t{res['status']}\t{png_rel}")
            print(f"[{i}/{len(rows)}] OK   {galaxy_id} (half={res['half_width_px']:.1f}px, "
                  f"Re_obs={res['re_obs']:.1f}px, masked={res['companions_masked']})")
        else:
            fail += 1
            manifest_lines.append(
                f"{galaxy_id}\t{galaxy_dir_rel}\t{has_bar}\t\t\t\t{res['status']}\t{res.get('error','')}")
            print(f"[{i}/{len(rows)}] FAIL {galaxy_id}: {res.get('error')}")

    manifest_path = out_dir / "manifest.tsv"
    with open(manifest_path, "w", newline="") as f:
        f.write("\n".join(manifest_lines) + "\n")

    print(f"\ndone: {ok} rendered, {skip} skipped(existing), {fail} failed")
    print(f"manifest: {manifest_path}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
