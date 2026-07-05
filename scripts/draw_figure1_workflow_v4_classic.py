from __future__ import annotations

import json
import shutil
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patches
from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
ASSET_DIR = ROOT / "experiments" / "results" / "final_figure_assets" / "prompt_perturbation_example"
OUT = ROOT / "figures"


def set_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "font.size": 8,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
        }
    )


def read_assets():
    image = np.asarray(Image.open(ASSET_DIR / "raw_image.png").convert("RGB"))
    mask = np.asarray(Image.open(ASSET_DIR / "gt_mask.png").convert("L")) > 0
    meta = json.loads((ASSET_DIR / "prompt_boxes.json").read_text(encoding="utf-8"))
    return image, mask, meta


def crop_image(image, crop):
    x1, y1, x2, y2 = [int(round(v)) for v in crop]
    return image[y1:y2, x1:x2]


def crop_mask(mask, crop):
    x1, y1, x2, y2 = [int(round(v)) for v in crop]
    return mask[y1:y2, x1:x2]


def crop_box(box, crop):
    cx1, cy1, _, _ = crop
    x1, y1, x2, y2 = box
    return [x1 - cx1, y1 - cy1, x2 - cx1, y2 - cy1]


def overlay_mask(image, mask, color=(255, 64, 64), alpha=0.32):
    out = image.copy().astype(float)
    c = np.array(color, dtype=float)
    out[mask] = out[mask] * (1 - alpha) + c * alpha
    return np.clip(out, 0, 255).astype(np.uint8)


def draw_box(ax, box, color="#F2C94C", lw=1.6, ls="-"):
    x1, y1, x2, y2 = box
    ax.add_patch(
        patches.Rectangle(
            (x1, y1),
            x2 - x1,
            y2 - y1,
            fill=False,
            edgecolor=color,
            linewidth=lw,
            linestyle=ls,
        )
    )


def add_card(ax, xy, w, h, title, color, number):
    card = patches.FancyBboxPatch(
        xy,
        w,
        h,
        boxstyle="round,pad=0.006,rounding_size=0.010",
        edgecolor=color,
        facecolor="white",
        linewidth=1.0,
        transform=ax.transAxes,
        zorder=1,
    )
    ax.add_patch(card)
    ax.plot([xy[0], xy[0] + w], [xy[1] + h - 0.066, xy[1] + h - 0.066], color=color, lw=0.7, transform=ax.transAxes)
    circ = patches.Circle((xy[0] + 0.026, xy[1] + h - 0.032), 0.017, transform=ax.transAxes, fc=color, ec="none", zorder=3)
    ax.add_patch(circ)
    ax.text(xy[0] + 0.026, xy[1] + h - 0.032, str(number), ha="center", va="center", fontsize=8.2, weight="bold", color="white", transform=ax.transAxes, zorder=4)
    ax.text(xy[0] + w / 2 + 0.010, xy[1] + h - 0.032, title, ha="center", va="center", fontsize=8.5, weight="bold", color="#17233F", transform=ax.transAxes)


def img_ax(fig, rect, image, boxes=None, title=None):
    ax = fig.add_axes(rect)
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.55)
        sp.set_edgecolor("#333333")
    if boxes:
        for box, color, lw, ls in boxes:
            draw_box(ax, box, color, lw, ls)
    if title:
        ax.set_title(title, fontsize=6.5, pad=2, weight="bold")
    return ax


def mask_thumb(mask, crop, variant="ideal"):
    m = crop_mask(mask, crop)
    yy, xx = np.where(m)
    if len(xx) == 0:
        roi = m
    else:
        pad = 12
        y1, y2 = max(0, yy.min() - pad), min(m.shape[0], yy.max() + pad)
        x1, x2 = max(0, xx.min() - pad), min(m.shape[1], xx.max() + pad)
        roi = m[y1:y2, x1:x2]
    im = Image.fromarray((roi * 255).astype(np.uint8)).resize((72, 72), Image.Resampling.BILINEAR)
    arr = np.asarray(im) > 20
    if variant == "shift1":
        arr = np.roll(arr, shift=(2, 4), axis=(0, 1))
    elif variant == "shift2":
        arr = np.roll(arr, shift=(-3, -5), axis=(0, 1))
    elif variant == "scale_small":
        scaled = Image.fromarray((arr * 255).astype(np.uint8)).resize((60, 60), Image.Resampling.BILINEAR)
        arr = np.zeros((72, 72), bool)
        arr[6:66, 6:66] = np.asarray(scaled) > 20
    elif variant == "scale_large":
        scaled = Image.fromarray((arr * 255).astype(np.uint8)).resize((82, 82), Image.Resampling.BILINEAR)
        arr = np.asarray(scaled)[5:77, 5:77] > 20
    canvas = np.zeros((72, 72, 3), dtype=np.uint8)
    canvas[:] = 14
    canvas[arr] = 245
    return canvas


def small_chart(ax, kind):
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(False)
    if kind == "h1":
        x = np.array([0, 1])
        ax.bar(x - 0.15, [0.78, 0.56], width=0.26, color="#2B7BBA")
        ax.bar(x + 0.15, [0.66, 0.36], width=0.26, color="#F05A28")
        ax.annotate("", xy=(1.48, 0.56), xytext=(1.48, 0.36), arrowprops=dict(arrowstyle="<->", color="#F05A28", lw=0.9))
        ax.text(0, -0.08, "Clean", ha="center", fontsize=5.3)
        ax.text(1, -0.08, "Perturbed", ha="center", fontsize=5.3)
        ax.set_xlim(-0.5, 1.65)
        ax.set_ylim(0, 1)
    elif kind == "h2":
        t = np.linspace(0, 1, 80)
        ax.plot(t, 1 - np.exp(-3.4 * t), color="#6B4FA3", lw=1.4)
        ax.plot([0, 1], [0, 1], color="#AAAAAA", ls="--", lw=0.8)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
    else:
        t = np.linspace(0, 1, 80)
        ax.plot(t, 0.42 + 0.50 * (1 - np.exp(-3.1 * t)), color="#6B4FA3", lw=1.4)
        ax.set_xlim(0, 1)
        ax.set_ylim(0.35, 1.0)


def make_figure():
    set_style()
    OUT.mkdir(parents=True, exist_ok=True)
    image, mask, meta = read_assets()
    crop = meta["crop_region"]
    cimg = crop_image(image, crop)
    cmask = crop_mask(mask, crop)
    boxes = {k: crop_box(v, crop) for k, v in meta["boxes"].items()}
    overlay = overlay_mask(cimg, cmask)

    fig = plt.figure(figsize=(15.6, 9.0), dpi=300)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    ax.text(0.5, 0.972, "Overview of the Prompt-Perturbation Reliability Analysis", ha="center", va="top", fontsize=17, weight="bold", color="#0F1F3D", transform=ax.transAxes)

    cards = [
        ((0.016, 0.120), 0.175, 0.810, "Polyp segmentation\ndatasets", "#2F80ED", 1),
        ((0.205, 0.120), 0.225, 0.810, "Benchmark prompt and\ncontrolled perturbations", "#138A83", 2),
        ((0.444, 0.120), 0.160, 0.810, "Promptable\nsegmentation models", "#2F80ED", 3),
        ((0.618, 0.120), 0.160, 0.810, "Predicted masks and\noutput instability", "#F05A28", 4),
        ((0.792, 0.120), 0.192, 0.810, "Reliability analyses", "#6B4FA3", 5),
    ]
    for xy, w, h, title, color, number in cards:
        add_card(ax, xy, w, h, title, color, number)

    # Step 1.
    ds_text = "Kvasir-SEG (n=1000)\nCVC-ClinicDB (n=612)\nCVC-ColonDB (n=380)"
    ax.text(0.103, 0.815, ds_text, ha="center", va="top", fontsize=8.6, weight="bold", linespacing=1.55, color="#111111", transform=ax.transAxes)
    img_ax(fig, [0.041, 0.490, 0.125, 0.220], overlay, boxes=[(boxes["ideal_box"], "#F2C94C", 1.8, "-")])
    ax.text(0.103, 0.423, "GT mask used only for\nbenchmark prompt\nconstruction and evaluation", ha="center", va="top", fontsize=7.2, linespacing=1.25, color="#222222", transform=ax.transAxes)

    # Step 2.
    ax.text(0.318, 0.803, "Clean benchmark box", ha="center", va="center", fontsize=8.0, weight="bold", transform=ax.transAxes)
    img_ax(fig, [0.258, 0.620, 0.120, 0.145], cimg, boxes=[(boxes["ideal_box"], "#F2C94C", 1.8, "-")])
    ax.annotate("", xy=(0.318, 0.555), xytext=(0.318, 0.613), xycoords=ax.transAxes, arrowprops=dict(arrowstyle="-|>", color="#138A83", lw=1.1))
    box_panel = patches.FancyBboxPatch((0.222, 0.432), 0.191, 0.120, boxstyle="round,pad=0.006,rounding_size=0.008", ec="#138A83", fc="#F7FCFC", lw=0.8, transform=ax.transAxes)
    ax.add_patch(box_panel)
    ax.text(0.232, 0.535, "(a) Box-shift", fontsize=8.0, weight="bold", color="#138A83", transform=ax.transAxes)
    for i, key in enumerate(["shift_rho_005", "shift_rho_020"]):
        img_ax(fig, [0.235 + i * 0.079, 0.455, 0.060, 0.060], cimg, boxes=[(boxes["ideal_box"], "#F2C94C", 1.1, "-"), (boxes[key], "#F2994A", 1.2, "-")])
    ax.text(0.318, 0.440, "rho = 0.05, 0.10, 0.20", ha="center", fontsize=6.7, transform=ax.transAxes)
    scale_panel = patches.FancyBboxPatch((0.222, 0.250), 0.191, 0.120, boxstyle="round,pad=0.006,rounding_size=0.008", ec="#6B4FA3", fc="#FCFAFF", lw=0.8, transform=ax.transAxes)
    ax.add_patch(scale_panel)
    ax.text(0.232, 0.353, "(b) Box-scale", fontsize=8.0, weight="bold", color="#6B4FA3", transform=ax.transAxes)
    for i, key in enumerate(["scale_080", "scale_150"]):
        img_ax(fig, [0.235 + i * 0.079, 0.273, 0.060, 0.060], cimg, boxes=[(boxes["ideal_box"], "#F2C94C", 1.1, "-"), (boxes[key], "#6B4FA3", 1.2, "-")])
    ax.text(0.318, 0.258, "s = 0.8, 1.2, 1.5", ha="center", fontsize=6.7, transform=ax.transAxes)
    ax.text(0.232, 0.183, "Box-IoU proxy (supplementary)", fontsize=7.6, weight="bold", color="#159447", transform=ax.transAxes)
    ax.text(0.232, 0.159, "Simulated detector-like box mismatch", fontsize=6.7, color="#333333", transform=ax.transAxes)

    # Flow arrows.
    for x1, x2 in [(0.191, 0.205), (0.430, 0.444), (0.604, 0.618), (0.778, 0.792)]:
        ax.annotate("", xy=(x2, 0.515), xytext=(x1, 0.515), xycoords=ax.transAxes, arrowprops=dict(arrowstyle="-|>", color="#707070", lw=1.3))

    # Step 3.
    def model_card(y, text, dashed=False):
        rect = patches.FancyBboxPatch((0.469, y), 0.110, 0.135, boxstyle="round,pad=0.010,rounding_size=0.012", ec="#2F80ED" if not dashed else "#999999", fc="#FAFCFF", lw=1.0, ls="--" if dashed else "-", transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(0.524, y + 0.067, text, ha="center", va="center", fontsize=8.4, weight="bold" if not dashed else "normal", color="#17233F" if not dashed else "#555555", transform=ax.transAxes)
    model_card(0.650, "MobileSAM\n(Primary)")
    model_card(0.445, "SAM-B\n(Primary)")
    model_card(0.240, "MedSAM\n(H1-only\nsupplementary)", dashed=True)
    ax.plot([0.468, 0.579], [0.188, 0.188], color="#2F80ED", lw=1.6, transform=ax.transAxes)
    ax.plot([0.468, 0.579], [0.170, 0.170], color="#777777", lw=1.5, ls="--", transform=ax.transAxes)
    ax.text(0.524, 0.142, "solid: primary analyses\n dashed: H1-only", ha="center", fontsize=6.2, color="#333333", transform=ax.transAxes)

    # Step 4.
    ax.text(0.698, 0.792, "Same image, nearby\nperturbed prompts", ha="center", va="top", fontsize=8.0, weight="bold", color="#D9480F", transform=ax.transAxes)
    variants = ["ideal", "shift1", "shift2", "scale_small", "ideal", "scale_large", "shift1", "scale_small", "shift2"]
    labels = ["Ideal", "Shift .05", "Shift .10", "Shift .20", "Scale .80", "Scale 1.0", "Scale 1.2", "Scale 1.5", "Nearby"]
    for r in range(3):
        for c in range(3):
            idx = r * 3 + c
            iax = fig.add_axes([0.647 + c * 0.046, 0.565 - r * 0.085, 0.037, 0.055])
            iax.imshow(mask_thumb(mask, crop, variants[idx]))
            iax.set_xticks([])
            iax.set_yticks([])
            for sp in iax.spines.values():
                sp.set_visible(False)
            iax.set_title(labels[idx], fontsize=5.1, pad=1)
    ax.text(0.698, 0.345, "OIS = 1 - mean\npairwise Dice", ha="center", va="center", fontsize=9.2, weight="bold", bbox=dict(boxstyle="round,pad=0.42", fc="#FFF8F2", ec="#F05A28", lw=0.8), transform=ax.transAxes)
    ax.text(0.698, 0.245, "Higher OIS = less\nstable outputs", ha="center", va="center", fontsize=8.5, color="#D9480F", weight="bold", transform=ax.transAxes)
    ax.text(0.698, 0.165, "No GT required", ha="center", va="center", fontsize=8.2, color="#111111", weight="bold", transform=ax.transAxes)

    # Step 5.
    rel_x, rel_w = 0.812, 0.152
    y_cards = [0.662, 0.432, 0.202]
    titles = ["H1: Gap amplification", "H2: Failure-risk association", "H3: Selective rejection"]
    kinds = ["h1", "h2", "h3"]
    notes = [
        "Does clean-prompt Dice\nunderestimate perturbed gaps?",
        "Is higher OIS associated with\nDice-defined failure?",
        "Can OIS triage retain\nlower-risk predictions?",
    ]
    for y, title, kind, note in zip(y_cards, titles, kinds, notes):
        rect = patches.FancyBboxPatch((rel_x, y), rel_w, 0.178, boxstyle="round,pad=0.006,rounding_size=0.008", ec="#B7A4D6", fc="white", lw=0.8, transform=ax.transAxes)
        ax.add_patch(rect)
        ax.text(rel_x + rel_w / 2, y + 0.153, title, ha="center", va="center", fontsize=8.0, weight="bold", color="#5E3C99", transform=ax.transAxes)
        cax = fig.add_axes([rel_x + 0.018, y + 0.058, 0.075, 0.075])
        small_chart(cax, kind)
        ax.text(rel_x + 0.104, y + 0.091, note, ha="left", va="center", fontsize=5.9, color="#111111", transform=ax.transAxes)
    supp = patches.FancyBboxPatch((rel_x, 0.126), rel_w, 0.060, boxstyle="round,pad=0.006,rounding_size=0.008", ec="#B7A4D6", fc="#FBFAFF", lw=0.8, transform=ax.transAxes)
    ax.add_patch(supp)
    ax.text(rel_x + 0.008, 0.169, "Supplementary analyses:", ha="left", fontsize=7.1, weight="bold", color="#5E3C99", transform=ax.transAxes)
    ax.text(rel_x + 0.008, 0.143, "OIS baselines/ablation; threshold sensitivity;\nIoU robustness; MedSAM H1-only;\nBox-IoU proxy; latency audit", ha="left", va="center", fontsize=5.6, color="#222222", transform=ax.transAxes)

    bottom = patches.FancyBboxPatch((0.070, 0.045), 0.860, 0.044, boxstyle="round,pad=0.006,rounding_size=0.008", ec="#8D99A6", fc="white", lw=0.8, transform=ax.transAxes)
    ax.add_patch(bottom)
    ax.text(0.500, 0.067, "This study evaluates prompt-perturbation reliability and risk triage; it does not perform mask correction or clinical validation.", ha="center", va="center", fontsize=8.0, color="#17233F", transform=ax.transAxes)

    base = OUT / "figure1_prompt_perturbation_workflow_v4_classic"
    fig.savefig(base.with_suffix(".png"), dpi=600, bbox_inches="tight")
    fig.savefig(base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(base.with_suffix(".svg"), bbox_inches="tight")
    plt.close(fig)

    caption = (
        "图1 提示扰动可靠性分析总体流程。本文在 Kvasir-SEG、CVC-ClinicDB 和 CVC-ColonDB 三个公开息肉分割数据集上评估 SAM 家族模型在非理想框提示条件下的可靠性。"
        "首先由真实掩膜构造标准化理想框提示，并进一步生成受控的 box-shift 和 box-scale 扰动；随后使用 MobileSAM 和 SAM-B 作为主分析模型获得不同提示条件下的预测掩膜，MedSAM 仅作为 H1-only 补充基线；"
        "最后从模型间 Dice 差距放大、OIS 与 Dice-defined failure 的关联、以及基于 OIS 的选择性拒识三个层面进行可靠性分析。"
        "GT mask 仅用于 benchmark prompt 构造和事后 Dice/IoU 评价，不用于 OIS 计算、风险排序、提示修正或预测掩膜修改。"
        "本文关注可靠性评价和风险分流，不构成 mask correction、临床验证或部署就绪证据。\n"
    )
    (OUT / "figure1_caption.md").write_text(caption, encoding="utf-8")
    shutil.copy2(Path(__file__), OUT / Path(__file__).name)
    print(OUT)


if __name__ == "__main__":
    make_figure()
