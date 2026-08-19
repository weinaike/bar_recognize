#!/usr/bin/env python3
"""生成全部星系中心 ZOOM 的平铺一览图（contact sheet）。

每个星系按 render_center_zoom 完全相同的定心/尺寸约定（峰吸附 + 半宽
max(2.5×R_e,obs, 20px)，上限 1/4 场短边）裁出 zoom 区域，逐格独立做与第二张
子图一致的 asinh 拉伸（vmax=99.99th pctl），无标题、无坐标轴，紧凑平铺成
一张大图。格序即 manifest.tsv 顺序（gadotti-org → gadotti-80-org → kilogas）。
has_bar=yes 的子图四周描红色边框，便于快速目检标签与图像是否一致。

默认 12x12 格、单格 128px、无格间距，总图恰为 1536x1536。

用法：
  python3 make_overview.py [--labels ../fits_data/bar_labels.tsv]
                           [--fits-root ../fits_data]
                           [--out ../images_data/zoom_overview.png]
                           [--cols 12] [--tile 128] [--gap 0]
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.visualization import simple_norm
from matplotlib import colormaps

sys.path.insert(0, str(Path(__file__).parent))
from render_lib import (  # noqa: E402
    parse_feedme, parse_components, zoom_geometry, companion_mask,
)

GREYS_R = colormaps['Greys_r']


def stretch_tile(sci: np.ndarray, mask: np.ndarray,
                 vmax_percentile: float = 99.99,
                 asinh_mult: float = 2.0) -> np.ndarray:
    """单格 asinh 拉伸（与 render_original.py 第二张子图同参：vmax=99.99th pctl）。

    掩膜像素与单图 render_asinh_panel 的 overlay 一致涂黑（该 overlay 为
    alpha=1.0 的纯黑），即原 mask.fit 与伴星系掩蔽区域在格子里不可见。

    Args:
        vmax_percentile: vmax 取值百分位（99.99 对应第二张子图，99.999 更高对比）。
        asinh_mult: asinh_a 系数；默认 2.0 与子图一致，调小（如 0.5）压暗
            天光/中间调、拉大观感动态范围。

    Returns:
        (tile, tile, 3) uint8 RGB。
    """
    good = np.isfinite(sci) & (mask == 0)
    if int(good.sum()) < 10:
        return np.zeros((*sci.shape, 3), dtype=np.uint8)
    _, median, std = sigma_clipped_stats(sci[good])
    vmin = median - 1 * std
    vmax = np.percentile(sci[good], vmax_percentile)
    if vmax - vmin <= 0:
        vmax = vmin + 1e-10
    asinh_a = min(0.5, std / (vmax - vmin) * asinh_mult)
    norm = simple_norm(sci, 'asinh', vmin=vmin, vmax=vmax, asinh_a=asinh_a)
    rgb = GREYS_R(norm(np.nan_to_num(sci, nan=vmin)))[..., :3]
    rgb = (rgb * 255).astype(np.uint8)
    rgb[mask > 0] = (0, 0, 0)
    return rgb


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--labels", default="../fits_data/bar_labels.tsv")
    ap.add_argument("--fits-root", default="../fits_data")
    ap.add_argument("--out", default=None,
                    help="输出 PNG（默认 zoom_overview_p<pctl>.png，如 zoom_overview_p99.99.png）")
    ap.add_argument("--vmax-pctl", type=float, default=99.99,
                    help="单格 asinh 拉伸 vmax 百分位（默认 99.99；99.999 为高对比版）")
    ap.add_argument("--asinh-mult", type=float, default=2.0,
                    help="asinh_a 系数（默认 2.0 与子图一致；调小如 0.5 压暗天光、拉大动态范围）")
    ap.add_argument("--cols", type=int, default=12, help="每行列数（默认 12）")
    ap.add_argument("--rows", type=int, default=12,
                    help="固定行数（默认 12；星系不足时补空格，保证 12x12=1536x1536）")
    ap.add_argument("--tile", type=int, default=128, help="单格边长 px（默认 128）")
    ap.add_argument("--gap", type=int, default=0, help="格间距 px（默认 0，总图 1536x1536）")
    ap.add_argument("--frame", type=int, default=1,
                    help="has_bar=yes 子图红框线宽 px（0 关闭；默认 1）")
    args = ap.parse_args()

    labels_path = Path(args.labels).resolve()
    fits_root = Path(args.fits_root).resolve()
    out = (Path(args.out).resolve() if args.out
           else Path(__file__).resolve().parent.parent / "images_data" /
           f"zoom_overview_p{args.vmax_pctl:g}.png")
    rows = [r for r in csv.DictReader(open(labels_path), delimiter="\t") if r.get("galaxy_dir")]

    n = len(rows)
    cols = args.cols
    nrows = max(args.rows, (n + cols - 1) // cols)
    t, g = args.tile, args.gap
    W = cols * t + (cols + 1) * g
    H = nrows * t + (nrows + 1) * g
    sheet = np.full((H, W, 3), 136, dtype=np.uint8)  # 中灰底做格分隔

    ok = fail = 0
    for i, row in enumerate(rows):
        gd = fits_root / row["galaxy_dir"]
        try:
            params = parse_feedme(str(gd / "galfit.feedme"))
            sci_full = fits.getdata(params["input"])
            mask_full = np.zeros_like(sci_full, int)
            if params["mask"] and Path(params["mask"]).exists():
                mask_full = fits.getdata(params["mask"]).astype(int)
            fr = params["fit_region"]
            if fr:
                xmin, xmax, ymin, ymax = fr
                sci = sci_full[ymin - 1:ymax, xmin - 1:xmax]
                mask = mask_full[ymin - 1:ymax, xmin - 1:xmax]
            else:
                xmin, xmax = 1, sci_full.shape[1]; ymin, ymax = 1, sci_full.shape[0]
                sci, mask = sci_full, mask_full
            cx, cy, half, *_ = zoom_geometry(
                parse_components(str(gd / "galfit.feedme")), fr, sci, mask)
            # 与 render_center_zoom 一致：先遮非目标伴星系/前景星
            companion, _ = companion_mask(sci, mask, cx - xmin, cy - ymin)
            mask = (mask > 0) | companion
            # 与 render_center_zoom 相同的裁剪（1-indexed inclusive）
            zx0, zx1 = max(xmin, cx - half), min(xmax, cx + half)
            zy0, zy1 = max(ymin, cy - half), min(ymax, cy + half)
            ix0, ix1 = int(round(zx0 - xmin)), int(round(zx1 - xmin))
            iy0, iy1 = int(round(zy0 - ymin)), int(round(zy1 - ymin))
            zoom = sci[iy0:iy1 + 1, ix0:ix1 + 1]
            zmask = mask[iy0:iy1 + 1, ix0:ix1 + 1]

            rgb = stretch_tile(zoom, zmask, vmax_percentile=args.vmax_pctl,
                               asinh_mult=args.asinh_mult)
            # 无插值重采样到 tile 大小（取整最近邻；zoom 框均 >=40px，缩放为主）
            yy = np.linspace(0, rgb.shape[0] - 1, t).round().astype(int)
            xx = np.linspace(0, rgb.shape[1] - 1, t).round().astype(int)
            tile = rgb[np.ix_(yy, xx)]

            r, c = divmod(i, cols)
            y0 = g + r * (t + g); x0 = g + c * (t + g)
            sheet[y0:y0 + t, x0:x0 + t] = tile
            if args.frame > 0 and row.get("has_bar", "").strip().lower() == "yes":
                f = args.frame
                sheet[y0:y0 + f, x0:x0 + t] = (255, 0, 0)          # 上
                sheet[y0 + t - f:y0 + t, x0:x0 + t] = (255, 0, 0)  # 下
                sheet[y0:y0 + t, x0:x0 + f] = (255, 0, 0)          # 左
                sheet[y0:y0 + t, x0 + t - f:x0 + t] = (255, 0, 0)  # 右
            ok += 1
        except Exception as e:
            fail += 1
            print(f"FAIL {row['galaxy_dir']}: {e}")

    out.parent.mkdir(parents=True, exist_ok=True)
    from PIL import Image
    Image.fromarray(sheet).save(out)
    print(f"tiled {ok}/{n} galaxies ({fail} failed, vmax={args.vmax_pctl:g}th pctl) "
          f"into {out} [{cols}x{nrows} grid, tile={t}px, {W}x{H}px, "
          f"red frame on has_bar=yes]")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
