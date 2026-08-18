"""原图渲染核心库 — 从 galaxy_morphology_mcp/src/tools/render_original.py 与
run_galfit.py 提取的自包含版本（去除了包内相对导入，逻辑保持一致）。

渲染方式与 render_original.py 的第二张子图相同：asinh 拉伸、vmax=99.99th
百分位、5σ 等照度线（lime）与 vmax（red）等值线、mask 半透明叠加。
放大框几何复用 run_galfit.py 的 ZOOM 约定：目标星系定心 + 实测半光半径，
半宽 = max(2.5×R_e, 下限)，上限 1/4 拟合区域短边（即全宽 5×R_e）。
"""

import os
import re
from typing import Any

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from astropy.io import fits
from astropy.stats import sigma_clipped_stats
from astropy.visualization import simple_norm
from scipy import ndimage
from scipy.ndimage import gaussian_filter

# expdisk param-4 is the exponential SCALE LENGTH h, not the effective radius; for a
# pure exponential the half-light (effective) radius Re = 1.678·h ≈ 1.68·h. sersic
# param-4 is already Re. Normalize both to Re so geometry is comparable across types.
EXPDISK_RE_FACTOR = 1.68

# Zoom-box geometry (mirrors run_galfit.py residual-zoom conventions)
ZOOM_HALF_MIN_PX = 20       # 放大框半宽下限：全宽至少 40×40 px，防止 Re 过小时框退化
ZOOM_RE_FACTOR = 2.5        # 半宽 = 2.5×Re，即全宽 5×Re
CENTER_CLUSTER_PX = 3.0     # 距场心同一目标簇的容差：同心多成分(盘+核+棒)归为一簇

# 中心峰吸附（数据驱动定心）：feedme 初始 x,y 可能是陈旧/手工估值，与图像中
# 中心星系的真实核球峰有数像素偏移。在目标簇中心 ±SNAP_RADIUS 的小窗内找
# 平滑去天光图的最亮像素并吸附过去；窗口远小于伴星系间距，不会跳到伴星系上。
SNAP_RADIUS_PX = 8          # 吸附搜索窗半径 [pix]
SNAP_MIN_SNR = 3.0          # 峰需超过 median + 3σ 才吸附，避免被噪声拉走

# 伴星系/前景星掩蔽（渲染前先遮掉非目标源，让目标星系成为画面唯一主体）：
# 平滑去天光图上做 2σ 阈值连通域检测，凡与目标星系不连通、且峰值足够亮
# （≥ COMPANION_MIN_SNR σ）的源视为非目标源，其连通域按伴星系典型尺度膨胀
# 后并入掩膜。目标源 = 与吸附后中心所在连通域；与中心合并/重叠的目标成分
# 因连通而自动保留。
COMPANION_THRESH_SIGMA = 2.0   # 源检测阈值 [σ]（偏低以抓低面亮度伴星系外沿）
COMPANION_MIN_SNR = 5.0        # 非目标源峰值下限 [σ]，低于此只算噪声不遮
COMPANION_DILATE_PX = 8        # 连通域外扩 [px]（近似 PSF 翼 + 检测阈值截断损失）


# ─────────────────────────── feedme 解析（源自 parse_feedme.py） ───────────────────────────

def parse_feedme(config_file: str) -> dict[str, Any]:
    """Parse a GALFIT feedme file to extract file paths and fitting region.

    Resolves relative paths to absolute paths based on the feedme file location.

    Returns dict with keys:
        input, output, sigma, psf, mask, constraint (str or ""),
        fit_region (tuple of (xmin, xmax, ymin, ymax) 1-indexed, or None).
    """
    paths: dict[str, Any] = {
        "input": "",
        "output": "",
        "sigma": "",
        "psf": "",
        "mask": "",
        "constraint": "",
        "fit_region": None,
    }

    config_file = os.path.abspath(config_file)
    with open(config_file) as f:
        content = f.read()

    patterns = {
        "input": r"^A\)\s*(.+?)\s*#",
        "output": r"^B\)\s*(.+?)\s*#",
        "sigma": r"^C\)\s*(.+?)\s*#",
        "psf": r"^D\)\s*(.+?)\s*#",
        "mask": r"^F\)\s*(.+?)\s*#",
        "constraint": r"^G\)\s*(.+?)\s*#",
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, content, re.MULTILINE)
        if match:
            value = match.group(1).strip()
            if value.lower() not in ("none", ""):
                value = value if os.path.isabs(value) else os.path.join(
                    os.path.dirname(config_file), value
                )
                paths[key] = value

    # Parse fitting region H) xmin xmax ymin ymax (1-indexed)
    match_h = re.search(
        r"^H\)\s*(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s*#", content, re.MULTILINE
    )
    if match_h:
        paths["fit_region"] = (
            int(match_h.group(1)),
            int(match_h.group(2)),
            int(match_h.group(3)),
            int(match_h.group(4)),
        )

    return paths


def parse_components(param_file: str) -> list[dict[str, Any]]:
    """Parse galaxy model components from a GALFIT feedme or output parameter file.

    Extracts non-sky components with their fitted parameter values. Only the
    fields needed here (type, x, y, mag, re) are consumed; full field set kept
    to stay drop-in compatible with the upstream parser.

    Returns list of dicts, each with keys:
        type (str): component type (sersic, expdisk, ferrer, edgedisk, psf, ...)
        x, y (float): center position in image pixel coords
        mag (float): integrated magnitude
        re (float): effective radius / scale length in pixels
        n (float or None): Sersic index (sersic only)
        ba (float): axis ratio b/a
        pa (float): position angle in degrees
    """
    components: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None

    with open(param_file, 'r') as f:
        for line in f:
            line = line.strip()

            # Detect component start
            m_type = re.match(r'^0\)\s+(\w+)', line)
            if m_type:
                comp_type = m_type.group(1).lower()
                if comp_type == 'sky':
                    current = None
                    continue
                current = {"type": comp_type, "x": 0.0, "y": 0.0, "mag": 0.0,
                           "re": 0.0, "n": None, "ba": 1.0, "pa": 0.0}
                components.append(current)
                continue

            if current is None:
                continue

            # Position: 1) x y ...
            m = re.match(r'^1\)\s+([+-]?\d+\.?\d*)\s+([+-]?\d+\.?\d*)', line)
            if m:
                current["x"] = float(m.group(1))
                current["y"] = float(m.group(2))
                continue

            # Magnitude: 3) mag ...
            m = re.match(r'^3\)\s+([+-]?\d+\.?\d*e?[+-]?\d*)', line, re.IGNORECASE)
            if m:
                current["mag"] = float(m.group(1))
                continue

            # Re / Rs / R_out: 4) value ...
            m = re.match(r'^4\)\s+([+-]?\d+\.?\d*e?[+-]?\d*)', line, re.IGNORECASE)
            if m:
                current["re"] = float(m.group(1))
                continue

            # Sersic n / Ferrer alpha / Edgedisk R_s: 5) value ...
            m = re.match(r'^5\)\s+([+-]?\d+\.?\d*e?[+-]?\d*)', line, re.IGNORECASE)
            if m:
                if current["type"] == "sersic":
                    current["n"] = float(m.group(1))
                elif current["type"] == "edgedisk":
                    current["re"] = float(m.group(1))  # R_s for edgedisk
                continue

            # Axis ratio b/a: 9) value ...
            m = re.match(r'^9\)\s+([+-]?\d+\.?\d*(?:e[+-]?\d+)?)', line, re.IGNORECASE)
            if m:
                current["ba"] = float(m.group(1))
                continue

            # Position angle: 10) value ...
            m = re.match(r'^10\)\s+([+-]?\d+\.?\d*(?:e[+-]?\d+)?)', line, re.IGNORECASE)
            if m:
                current["pa"] = float(m.group(1))
                continue

    return components


def effective_re(comp: dict) -> float:
    """Half-light (effective) radius [px] of a parsed component.

    GALFIT stores Re as param 4 for sersic but the scale length h for expdisk; convert
    the latter to Re (1.68·h) so geometry uses the true effective radius.
    """
    if comp.get("type") == "expdisk":
        return EXPDISK_RE_FACTOR * comp["re"]
    return comp["re"]


# ─────────────────────────── asinh 面板渲染（源自 render_original.py） ───────────────────────────

def render_asinh_panel(ax, sci, mask, region=None, nmin=1, show_isophotes=True,
                       show_mask=True, norm_params=None, components=None,
                       fit_region=None, vmax_percentile=99.5):
    """Render a single axes with asinh stretch, optional isophotes, and mask overlay.

    This is the shared rendering logic used by render_original (single panel).

    Args:
        ax: matplotlib Axes to draw on.
        sci: 2D science image array.
        mask: 2D mask array (0=good, >0=masked).
        region: [xmin, xmax, ymin, ymax] in 1-based pixels, or None.
        nmin: Number of std below median for vmin.
        show_isophotes: Whether to draw isophote contours.
        show_mask: Whether to overlay mask on the panel.
        norm_params: If provided, use these pre-computed values instead of computing
                     from sci. Dict with keys: vmin, vmax, asinh_a.
        components: List of component dicts to draw 2*Re ellipses.
        fit_region: (xmin, xmax, ymin, ymax) in 1-indexed pixels, for converting
                    component coords from full-image to cropped coords.
    """
    if norm_params is not None:
        vmin = norm_params["vmin"]
        vmax = norm_params["vmax"]
        asinh_a = norm_params["asinh_a"]
        std = norm_params.get("std", 1.0)
    else:
        mean, median, std = sigma_clipped_stats(sci, mask=mask)
        valid = sci[mask == 0]
        valid = valid[np.isfinite(valid)]
        vmin = median - nmin * std
        vmax = np.percentile(valid, vmax_percentile)
        data_range = vmax - vmin
        if data_range <= 0:
            data_range = 1e-10
        noise_fraction = std / data_range
        asinh_a = min(0.5, noise_fraction * 2.0)

    norm = simple_norm(sci, 'asinh', vmin=vmin, vmax=vmax, asinh_a=asinh_a)

    if region is not None:
        xmin_r, xmax_r, ymin_r, ymax_r = region
        ext = [xmin_r - 0.5, xmax_r + 0.5, ymin_r - 0.5, ymax_r + 0.5]
    else:
        ext = None
    ax.imshow(sci, norm=norm, origin="lower", cmap='Greys_r', extent=ext)

    if show_isophotes:
        sci_nomask = np.where(mask == 0, sci, 0.0)
        smoothed = gaussian_filter(sci_nomask, sigma=3)
        level_min = median + 5 * std
        level_max = vmax
        ax.contour(smoothed, levels=[level_min], origin="lower", extent=ext,
                   colors='lime', linewidths=0.2, alpha=0.8)
        ax.contour(smoothed, levels=[level_max], origin="lower", extent=ext,
                   colors='red', linewidths=0.2, alpha=0.8)

    # Mask overlay: semi-transparent black for masked regions
    if show_mask:
        mask_overlay = np.zeros((*mask.shape, 4))
        mask_overlay[mask > 0] = [0, 0, 0, 1.0]
        ax.imshow(mask_overlay, origin="lower", extent=ext)

    ax.tick_params(axis="both", which="major", direction="out", top=True, right=True,
                   labelsize=8, length=4, width=0.5)
    ax.tick_params(axis="both", which="minor", direction="out", top=True, right=True,
                   labelsize=8, length=4, width=0.5)

    return {"asinh_a": asinh_a, "vmin_sigma": vmin / std, "vmin": vmin, "vmax": vmax, "std": std}


# ─────────────────────────── 放大框几何（源自 run_galfit.py） ───────────────────────────

def observed_reff(data: np.ndarray, mask: np.ndarray,
                  ixc: float, iyc: float) -> float:
    """原图实测圆形半光半径 R_e,obs [pix]（掩膜内、去天光）。

    作为放大框尺寸的稳健基准：不依赖任一成分的拟合 Re，规避
    PSF(Re=0)/坍缩 bulge 把框压到下限，也与成分标签解耦。
    半光半径由「以拟合中心为圆心的圆形通量增长曲线」取半光得到；
    返回 0.0 表示无法测定（像素不足/总通量非正），调用方据此回落。
    """
    good = np.isfinite(data) & (mask == 0)
    if int(good.sum()) < 50:
        return 0.0
    try:
        sky = float(sigma_clipped_stats(data[good])[1])  # (mean, median, std)
    except Exception:
        return 0.0
    sci = np.where(good, data - sky, 0.0)
    yy, xx = np.indices(sci.shape)
    r = np.sqrt((xx - ixc) ** 2 + (yy - iyc) ** 2)
    rg, sg = r[good], sci[good]
    order = np.argsort(rg)
    rg, sg = rg[order], sg[order]
    cum = np.cumsum(sg)
    total = cum[-1]
    if not np.isfinite(total) or total <= 0:
        return 0.0
    return float(np.interp(total / 2.0, cum, rg))


def snap_to_peak(sci: np.ndarray, mask: np.ndarray, cx: float, cy: float,
                 radius: float = SNAP_RADIUS_PX, min_snr: float = SNAP_MIN_SNR):
    """把中心吸附到平滑去天光图的真实峰（数据驱动定心）。

    feedme 初始 x,y 可能是陈旧/手工估值，与图像中中心星系的真实核球峰有数像素
    偏移。在 (cx, cy)（0-indexed）±radius 的小窗内取平滑图最亮像素作为新中心；
    窗口远小于伴星系间距，只会在目标星系内部微调，不会跳到伴星系。

    峰必须超过 median + min_snr·σ 才吸附（否则返回原中心，避免低 SNR 下被
    噪声拉走）。掩膜像素不参与寻峰。

    Returns:
        (nx_c, ny_c, snapped)：新中心（0-indexed）、是否发生了吸附。
    """
    good = np.isfinite(sci) & (mask == 0)
    if int(good.sum()) < 50:
        return cx, cy, False
    median, std = sigma_clipped_stats(sci[good])[1:]
    smoothed = gaussian_filter(np.where(good, sci - median, 0.0), sigma=3)
    ny, nx = sci.shape
    x0 = max(0, int(cx - radius)); x1 = min(nx - 1, int(cx + radius))
    y0 = max(0, int(cy - radius)); y1 = min(ny - 1, int(cy + radius))
    if x1 <= x0 or y1 <= y0:
        return cx, cy, False
    win = np.where(good[y0:y1 + 1, x0:x1 + 1], smoothed[y0:y1 + 1, x0:x1 + 1], -np.inf)
    k = np.unravel_index(np.argmax(win), win.shape)
    if win[k] < min_snr * std or not np.isfinite(win[k]):
        return cx, cy, False
    return x0 + k[1], y0 + k[0], True


def companion_mask(sci: np.ndarray, mask: np.ndarray, cx: float, cy: float,
                   thresh_sigma: float = COMPANION_THRESH_SIGMA,
                   min_snr: float = COMPANION_MIN_SNR,
                   dilate_px: int = COMPANION_DILATE_PX) -> np.ndarray:
    """生成非目标源（伴星系/前景星）掩膜：凡与目标星系不连通的亮源全部遮蔽。

    检测在 σ=3 平滑、去天光、掩膜透传的图上做（与 snap_to_peak 同预处理），
    阈值 median + thresh_sigma·σ 取连通域；中心 (cx, cy)（0-indexed，拟合区域
    坐标）所在的连通域为目标星系（连同与其桥接的成分）保留，其余连通域峰值
    ≥ min_snr·σ 的视为非目标源，膨胀 dilate_px 后返回掩膜（0=保留, 1=遮蔽）。
    峰值不足的连通域是噪声，不遮，避免画面被大片噪声斑遮黑。

    Returns:
        (companion, n_src)：伴星系掩膜、被遮蔽的源数。
    """
    good = np.isfinite(sci) & (mask == 0)
    out = np.zeros(sci.shape, dtype=bool)
    if int(good.sum()) < 50:
        return out, 0
    try:
        median, std = sigma_clipped_stats(sci[good])[1:]
    except Exception:
        return out, 0
    if not np.isfinite(std) or std <= 0:
        return out, 0

    smoothed = gaussian_filter(np.where(good, sci - median, 0.0), sigma=3)
    det = good & (smoothed > thresh_sigma * std)
    if not det.any():
        return out, 0

    labels, nlab = ndimage.label(det)
    target = labels[int(round(cy)), int(round(cx))]
    # 中心本身未检出（如恰在掩膜/低面亮度区）时，退化保留检出源中最近者不遮
    if target == 0 and nlab > 0:
        yy, xx = np.indices(sci.shape)
        objs = ndimage.find_objects(labels)
        dists = [np.hypot((sl[1].start + sl[1].stop - 1) / 2 - cx,
                          (sl[0].start + sl[0].stop - 1) / 2 - cy)
                 for sl in objs if sl is not None]
        target = int(np.argmin(dists)) + 1

    n_src = 0
    for lab in range(1, nlab + 1):
        if lab == target:
            continue
        sel = labels == lab
        peak = smoothed[sel].max()
        if peak < min_snr * std:
            continue  # 噪声斑，不遮
        out |= sel
        n_src += 1
    if n_src and dilate_px > 0:
        out = ndimage.binary_dilation(out, iterations=dilate_px)
    return out, n_src


def zoom_geometry(components, fit_region, sci, mask):
    """计算中心 ZOOM 框几何，约定与 run_galfit.py 的残差放大图一致。

    选源：目标星系 = 距拟合区域几何中心最近者（伴星系虽亮但偏置，会被排除）；
          同心多成分（盘+核+棒，位置几乎重合）归为同一目标簇，取最亮为代表。
    定心：在簇中心 ±SNAP_RADIUS_PX 小窗内吸附到平滑去天光图的真实核球峰
          （数据驱动，规避 feedme 初始 x,y 的手工偏移）。
    尺寸：原图实测半光半径 R_e,obs（掩膜内、去天光、圆形增长曲线），规避
          PSF(Re=0)/坍缩 bulge 框过小；半宽 = max(2.5×R_e,obs, 下限)。
    上限：拟合区域短边的 1/4，保证放大图至少有 2 倍放大率。

    Args:
        components: parse_components 输出（feedme 初始参数即可）。
        fit_region: (xmin, xmax, ymin, ymax) 1-indexed，或 None（用图像整幅）。
        sci, mask: 拟合区域裁剪后的图像与掩膜（0=good）。

    Returns:
        (cx, cy, half, re_obs, re_fit)：中心（1-indexed 拟合区域坐标）、半宽、
        实测/拟合半光半径。
    """
    if fit_region is not None:
        xmin, xmax, ymin, ymax = fit_region
    else:
        ny, nx = sci.shape
        xmin, xmax, ymin, ymax = 1, nx, 1, ny

    ctr_x, ctr_y = (xmin + xmax) / 2, (ymin + ymax) / 2
    cands = [c for c in components or [] if c.get("type") != "sky"]
    if cands:
        d2 = lambda c: (c["x"] - ctr_x) ** 2 + (c["y"] - ctr_y) ** 2
        dmin = min(d2(c) for c in cands)
        central = [c for c in cands if d2(c) <= dmin + CENTER_CLUSTER_PX ** 2]
        main = min(central, key=lambda c: c.get("mag", 99))
        cx, cy = main["x"], main["y"]
        re_fit = effective_re(main)
    else:
        cx, cy = ctr_x, ctr_y
        re_fit = 0.0

    # 数据驱动定心：吸附到目标星系真实核球峰（仅小窗内微调）。
    # 迭代至不动点（窗口滑到峰平台后稳定），上限 5 轮，防低陡峭核球平台抖动。
    px, py = cx - xmin, cy - ymin
    for _ in range(5):
        nx_c, ny_c, _ = snap_to_peak(sci, mask, px, py)
        if np.hypot(nx_c - px, ny_c - py) < 0.6:
            px, py = nx_c, ny_c
            break
        px, py = nx_c, ny_c
    cx, cy = px + xmin, py + ymin

    re_obs = observed_reff(sci, mask, cx - xmin, cy - ymin) or re_fit
    half = max(ZOOM_RE_FACTOR * re_obs, ZOOM_HALF_MIN_PX)
    half = min(half, (xmax - xmin) / 4, (ymax - ymin) / 4)
    return cx, cy, half, re_obs, re_fit


# ─────────────────────────── 中心 ZOOM 渲染（本目录新增） ───────────────────────────

def render_center_zoom(galaxy_dir: str, output_path: str) -> dict[str, Any]:
    """渲染原图中心 ZOOM 子图：第二张图（vmax=99.99th pctl）的中心放大，全宽 5×R_e。

    面板风格与 render_original.py 第二张子图完全一致（asinh、Greys_r、5σ lime 与
    vmax red 等值线、mask 半透明叠加）；缩放与 run_galfit.py 的 RESIDUAL ZOOM 约定
    一致（目标星系定心 + 实测半光半径，半宽 = 2.5×R_e,obs，上限 1/4 场短边）。

    Args:
        galaxy_dir: 星系目录（含 galfit.feedme / image.fit(s) / mask.fit(s)）。
        output_path: 输出 PNG 路径。

    Returns:
        dict: status / message / 关键几何量（中心、半宽、R_e,obs、R_e,fit）。
    """
    galaxy_dir = os.path.abspath(galaxy_dir)
    feedme = os.path.join(galaxy_dir, "galfit.feedme")
    if not os.path.exists(feedme):
        return {"status": "failure", "error": f"feedme not found: {feedme}"}

    params = parse_feedme(feedme)
    if not params["input"] or not os.path.exists(params["input"]):
        return {"status": "failure", "error": f"Input image not found: {params['input']}"}

    sci_full = fits.getdata(params["input"])
    mask_full = np.zeros_like(sci_full, dtype=int)
    if params["mask"] and os.path.exists(params["mask"]):
        mask_full = fits.getdata(params["mask"]).astype(int)

    # Crop to ROI (1-indexed feedme region -> 0-indexed slice)
    if params["fit_region"] is not None:
        xmin, xmax, ymin, ymax = params["fit_region"]
        sci = sci_full[ymin - 1:ymax, xmin - 1:xmax]
        mask = mask_full[ymin - 1:ymax, xmin - 1:xmax]
        region = [xmin, xmax, ymin, ymax]
    else:
        sci, mask, region = sci_full, mask_full, None

    components = parse_components(feedme)
    cx, cy, half, re_obs, re_fit = zoom_geometry(components, params["fit_region"], sci, mask)

    # 先遮非目标源：伴星系/前景星全掩蔽，目标星系成为画面唯一主体，
    # vmax 百分位也不再被伴星系亮核拉高。
    companion, n_comp = companion_mask(sci, mask, cx - (xmin if params["fit_region"] else 1),
                                       cy - (ymin if params["fit_region"] else 1))
    mask = (mask > 0) | companion

    # Clip zoom box to the fit region (1-indexed inclusive)
    if region is not None:
        xmin, xmax, ymin, ymax = region
    else:
        ny, nx = sci.shape
        xmin, xmax, ymin, ymax = 1, nx, 1, ny
    zx0, zx1 = max(xmin, cx - half), min(xmax, cx + half)
    zy0, zy1 = max(ymin, cy - half), min(ymax, cy + half)
    # 0-indexed slice
    ix0, ix1 = int(round(zx0 - xmin)), int(round(zx1 - xmin))
    iy0, iy1 = int(round(zy0 - ymin)), int(round(zy1 - ymin))
    zoom = sci[iy0:iy1 + 1, ix0:ix1 + 1]
    zoom_mask = mask[iy0:iy1 + 1, ix0:ix1 + 1]
    zoom_region = [zx0, zx1, zy0, zy1]

    fig, ax = plt.subplots(figsize=(3.84, 3.84))
    info = render_asinh_panel(ax, zoom, zoom_mask, region=zoom_region,
                              vmax_percentile=99.99)
    re_obs_txt = f"{re_obs:.1f}" if re_obs else "n/a"
    re_fit_txt = f"{re_fit:.1f}" if re_fit else "n/a"
    masked_txt = f"; companions masked: {n_comp}" if n_comp else ""
    ax.set_title(
        f"vmax=99.99th pctl (center zoom, box width = "
        f"{2 * ZOOM_RE_FACTOR:.0f}$\\times R_e^{{obs}}$, capped at 1/2 field)\n"
        f"center=({cx:.1f}, {cy:.1f}); $R_e^{{obs}}$={re_obs_txt} px; "
        f"$R_e^{{fit}}$={re_fit_txt} px\n"
        f"asinh_a={info['asinh_a']:.4f}; vmin={info['vmin_sigma']:.1f}$\\sigma$"
        f"\nIsophotes: 5.0$\\sigma$ [lime]; vmax[red]; Shaded: Masked{masked_txt}",
        fontsize=6, pad=3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=100)
    plt.close(fig)

    return {
        "status": "success",
        "message": f"Center zoom rendered to {output_path}",
        "image_file": output_path,
        "center": (cx, cy),
        "half_width_px": half,
        "re_obs": re_obs,
        "re_fit": re_fit,
        "companions_masked": n_comp,
    }


if __name__ == '__main__':
    import sys
    res = render_center_zoom(sys.argv[1], sys.argv[2])
    print(res)
