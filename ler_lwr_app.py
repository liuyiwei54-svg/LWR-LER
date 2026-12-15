"""Interactive SEM LER/LWR and perpendicular BCP dot-array measurement tool.

The program intentionally reports standard deviation by default.  The user-selected
sigma multiplier only changes the displayed and exported multiplied metrics.
"""

from __future__ import annotations

import csv
import fcntl
import math
import re
import sys
import tempfile
import time
from datetime import datetime
from types import SimpleNamespace
import tkinter as tk
import tkinter.font as tkfont
from dataclasses import dataclass, field, replace
from pathlib import Path
from tkinter import colorchooser, filedialog, messagebox, scrolledtext, ttk

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageTk

from auto_line_detection import detect_line_candidates
from line_diagnostics import (
    DEFAULT_SOURCE_LABEL,
    SourceSnapshot,
    build_line_diagnostics_ui,
    diagnostic_csv_rows,
    live_still_same,
    row_focus_region,
)
from projection_tilt import ProjectionTiltResult, refine_projection_tilt
from line_localization import (
    LocalizationStats,
    PairLocalizationStats,
    fit_additive_background,
    localization_stats,
    localize_bright_band_edge,
    localize_transition_edge,
    missing_row_indices,
    pair_localization_stats,
    transition_row_position,
    valid_row_threshold,
)
from periodic_line_detection import BrightBandCandidate, bright_band_position, bright_band_search_bounds, detect_bright_bands, select_periodic_pairs
from roughness_psd import (
    RepeatScanSpectrum, RoughnessSpectrum, fit_psd_model, repeat_scan_model_comparison,
    repeat_scan_spectrum, roughness_spectrum,
)

VENDOR_DIRECTORY = Path(__file__).with_name("vendor")
if VENDOR_DIRECTORY.exists():
    sys.path.insert(0, str(VENDOR_DIRECTORY))

try:
    from tkinterdnd2 import DND_FILES, TkinterDnD

    AppBase = TkinterDnD.Tk
    DND_AVAILABLE = True
except ImportError:
    AppBase = tk.Tk
    DND_FILES = "DND_Files"
    DND_AVAILABLE = False


APP_VERSION = "6.3.0"

MAX_VIEW_WIDTH = 980
MAX_VIEW_HEIGHT = 620
ZOOM_MIN = 0.25
ZOOM_MAX = 3.0
ZOOM_STEP = 0.10
MIN_ROI_WIDTH = 24
MIN_ROI_HEIGHT = 80
MIN_ERA_ROI_WIDTH = 12
MIN_BRIGHT_BAND_ROI_WIDTH = 5
MIN_ERA_ROI_HEIGHT = 80
ROI_HANDLE_SIZE = 5
ROI_HANDLE_HIT = 10
# 主图下方「灰度曲线」面板的曲线模式：平均灰度差 ΔI，或平均灰度 I（默认平均灰度）。
# 仅影响新打开/首次构建面板的默认选择；重复构建保留已有合法选择。
GRAY_DIFFERENCE_MODE_INTENSITY = "平均灰度"
GRAY_DIFFERENCE_MODE_DIFFERENCE = "平均灰度差"
GRAY_DIFFERENCE_MODE_LABELS = (GRAY_DIFFERENCE_MODE_INTENSITY, GRAY_DIFFERENCE_MODE_DIFFERENCE)
ANNOTATION_HANDLE_HIT = 10
ANNOTATION_COLORS = {
    "length": "#ffde59",
    "rectangle": "#ff6b6b",
    "circle": "#a78bfa",
    "hexagon": "#38bdf8",
}
MAX_UNDO_STEPS = 30
OUTLIER_LEVELS = {
    "严格（8 px）": 8.0,
    "标准（12 px，默认）": 12.0,
    "宽松（16 px）": 16.0,
}
DEFAULT_OUTLIER_LEVEL = "标准（12 px，默认）"
LOCK_PATH = Path(tempfile.gettempdir()) / "sem_ler_lwr_app.lock"
INFO_BAR_SEARCH_START = 0.72
INFO_BAR_MIN_HEIGHT_PX = 24
GAUSSIAN_KERNEL_SIZES = (3, 4, 5, 7, 9, 11)
GAUSSIAN_SIGMA_SCALE_MIN = 0.4
GAUSSIAN_SIGMA_SCALE_MAX = 2.5
BLUR_METHOD_GAUSSIAN = "高斯模糊（默认）"
BLUR_METHOD_MEAN = "均值模糊"
# 背景校正：默认关闭，一阶平面默认，可选二阶曲面；拟合区域本版固定全工作图。
BACKGROUND_DEGREE_LABELS = {1: "一阶（平面）", 2: "二阶（曲面）"}
BACKGROUND_DEGREE_OPTIONS = (1, 2)
BACKGROUND_DEFAULT_DEGREE = 1
# 统一灰度剖面定位：实体亮/暗线走 ERA 差分质心多项式半高，周期槽/平台走亮带两独立局部基线半高。
# EDGE_DETECTOR_ERA 保留为旧容器字段兼容默认值；实际算法统一记为 LINE_LOCALIZATION_UNIFIED。
EDGE_DETECTOR_ERA = "ERA 多项式拟合"
LINE_LOCALIZATION_UNIFIED = "统一灰度剖面定位"
ERA_POLARITY_AUTO = "自动"
ERA_POLARITY_RISING = "上升沿（暗→亮）"
ERA_POLARITY_FALLING = "下降沿（亮→暗）"
ERA_POLARITIES = (ERA_POLARITY_AUTO, ERA_POLARITY_RISING, ERA_POLARITY_FALLING)
ERA_DEFAULT_POLYNOMIAL_DEGREE = 3
ERA_DIFFERENCE_POWER = 4
# Default polynomial degree for the unified localization core (bright-band flanks
# and transition fits).  Matches ``line_localization.DEFAULT_BRIGHT_BAND_DEGREE``.
DEFAULT_LOCALIZATION_DEGREE = 3
AUTO_LINE_BRIGHT = "亮线（暗背景）"
AUTO_LINE_DARK = "暗线（亮背景）"
AUTO_MODE_PERIODIC = "周期亮边（槽 / 平台）"
AUTO_MODE_SOLID = "实体亮线 / 暗线（原模式）"
PERIODIC_KIND_LABELS = {"槽": "trench", "平台": "platform"}
PERIODIC_POSITION_LABELS = {"亮带中心": "center", "亮带左侧": "left", "亮带右侧": "right"}


class LocalizationFailure(ValueError):
    """A single-edge localization that ran but could not reach the valid-row gate.

    Carries the full ``line_localization.EdgeLocalization`` record so callers
    (``run_era_analysis``) can keep the per-row primary/recovered/missing picture
    even when the whole side is excluded from pooled statistics.  A plain
    ``ValueError`` without a diagnostic record still signals an *early* input error
    (bad ROI, unsupported method/degree) that never produced a per-row pass.
    """

    def __init__(self, message: str, diagnostics: object | None = None) -> None:
        super().__init__(message)
        self.diagnostics = diagnostics


# Interval number labels use fixed screen-pixel rows so dense previews stay legible.
PERIODIC_LABEL_FONT_PX = -12
PERIODIC_LABEL_ROW_GAP_PX = 22
PERIODIC_LABEL_PAD_PX = 3
PERIODIC_LABEL_ROW_INSET_PX = 12
PERIODIC_LABEL_BG_FILL = "#18202b"
PERIODIC_LABEL_BG_PAD_PX = 1
# ERA sample ROI labels ("1L"/"1R") reuse the periodic label metrics: same fixed font,
# same two screen rows inside the ROI top, same dark plate. No second layout.
ERA_LABEL_ROW_GAP_PX = PERIODIC_LABEL_ROW_GAP_PX
ERA_LABEL_ROW_INSET_PX = PERIODIC_LABEL_ROW_INSET_PX
PERIODIC_LABEL_COLOR = "#ffe066"
# Owner tags: sample labels/plates follow the sample-ROI switch, interval numbers the preview switch.
ERA_LABEL_TAGS = ("era_roi", "era_roi_label")
ERA_LABEL_BACKGROUND_TAGS = ("era_roi", "era_roi_label_background")
CD_RAY_STEP_PX = 0.25
PITCH_DIRECTION_LABELS = ("水平（0°）", "+60°", "−60°")
PITCH_DIRECTION_ANGLES = (0.0, 60.0, 120.0)
PITCH_DIRECTION_TOLERANCE_DEGREES = 15.0
GRAIN_BOUNDARY_ORIENTATION_THRESHOLD_DEGREES = 8.0
MIN_GRAIN_DOTS = 3
GRAIN_OVERLAY_ALPHA = 72
GRAIN_OVERLAY_MAX_SIDE_PX = 360
CENTROID_LAYOUT_OUTLINE_COLOR = "#c638ff"
CENTROID_LAYOUT_ANCHOR_COLOR = "#ff3748"
GRAIN_OVERLAY_COLORS = np.asarray(
    (
        (239, 111, 108), (78, 161, 255), (255, 190, 80), (106, 203, 138),
        (181, 126, 220), (65, 196, 193), (240, 139, 190), (170, 185, 95),
    ),
    dtype=np.uint8,
)
TRIANGULATION_DISPLAY_ALL = "全部方向"
TRIANGULATION_DISPLAY_MODES = (TRIANGULATION_DISPLAY_ALL, "主方向", "主方向 +60°", "主方向 −60°")
BCP_LOCAL_PITCH_NEIGHBORS = 3
BCP_MUTUAL_NEIGHBORS = 6
BCP_MAX_LOCAL_LINK_FACTOR = 1.45
BCP_BLOCKING_CORRIDOR_FACTOR = 0.35
BCP_BLOCKING_PROJECTION_MARGIN = 0.12
MANUAL_BCP_SPLIT_LINE_WIDTH_PX = 3
DEFAULT_BCP_CONTOUR_COLOR = "#39ff8e"
DEFAULT_BCP_TRIANGULATION_COLOR = "#4db8ff"
DEFAULT_BCP_OVERLAY_LINE_WIDTH = "2"
DEFAULT_BCP_CENTROID_COLOR = "#ffe066"
DEFAULT_BCP_CENTROID_DIAMETER = "6"
DEFAULT_FIT_LEFT_COLOR = "#00e5ff"
DEFAULT_FIT_RIGHT_COLOR = "#ffb000"
DEFAULT_FIT_LINE_WIDTH = "2"
FFT_MIN_SIDE_PX = 16
FFT_VIEW_MAX_SIDE_PX = 360
FFT_COORDINATE_VIEW_SIZE = (360, 210)
FFT_WINDOW_HANN = "Hann 窗（推荐）"
FFT_WINDOW_NONE = "不加窗"
FFT_WINDOW_OPTIONS = (FFT_WINDOW_HANN, FFT_WINDOW_NONE)


class VerticalScrollFrame(ttk.Frame):
    """A two-axis scrollable frame for compact application windows."""

    def __init__(self, parent: tk.Misc, padding: int | tuple[int, int, int, int] = 0) -> None:
        super().__init__(parent)
        self.canvas = tk.Canvas(self, borderwidth=0, highlightthickness=0)
        self.vertical_scrollbar = ttk.Scrollbar(self, orient=tk.VERTICAL, command=self.canvas.yview)
        self.horizontal_scrollbar = ttk.Scrollbar(self, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.content = ttk.Frame(self.canvas, padding=padding)
        self.content_window = self.canvas.create_window((0, 0), window=self.content, anchor=tk.NW)
        self.canvas.configure(
            xscrollcommand=self.horizontal_scrollbar.set,
            yscrollcommand=self.vertical_scrollbar.set,
        )
        self.vertical_scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.horizontal_scrollbar.pack(side=tk.BOTTOM, fill=tk.X)
        self.canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.content.bind("<Configure>", self.update_scroll_region)
        self.canvas.bind("<Configure>", self.resize_content)

    def update_scroll_region(self, _event: tk.Event | None = None) -> None:
        required_width = max(self.canvas.winfo_width(), self.content.winfo_reqwidth())
        self.canvas.itemconfigure(self.content_window, width=required_width)
        self.canvas.configure(scrollregion=(0, 0, required_width, self.content.winfo_reqheight()))

    def resize_content(self, _event: tk.Event) -> None:
        self.update_scroll_region()

    def scroll_wheel(self, event: tk.Event) -> str:
        delta = getattr(event, "delta", 0)
        if delta:
            direction = -1 if delta > 0 else 1
        else:
            direction = -1 if getattr(event, "num", 0) == 4 else 1
        if event.state & 0x0001:
            self.canvas.xview_scroll(direction, "units")
        else:
            self.canvas.yview_scroll(direction, "units")
        return "break"


@dataclass
class AnalysisResult:
    rows_px: np.ndarray
    left_px: np.ndarray
    right_px: np.ndarray
    left_residual_nm: np.ndarray
    right_residual_nm: np.ndarray
    width_nm: np.ndarray
    width_residual_nm: np.ndarray
    mean_width_nm: float
    ler_left_sigma_nm: float
    ler_right_sigma_nm: float
    lwr_sigma_nm: float
    total_ler_sigma_nm: float
    edge_correlation: float
    pixel_size_nm: float
    rejected_rows: int
    edge_detector: str
    edge_kernel_size: int
    edge_diagonal_weight: float
    edge_axial_weight: float
    canny_high_threshold: float
    canny_threshold_ratio: float
    canny_low_threshold: float
    canny_normalization_scale: float
    localization_method: str = ""
    localization_threshold_fraction: float = 0.12
    localization_continuity_filter: bool = False


def line_localization_signature(result: AnalysisResult) -> tuple:
    """Comparable method identity for repeated scans, without unused NaN fields.

    统一灰度剖面定位后只有一种算法身份：实际方法（统一）或旧容器默认（ERA）。
    """
    return (result.localization_method or result.edge_detector,)


@dataclass(frozen=True)
class RepeatScanMeasurement:
    """一次重复扫描测量的不可变快照。

    除既有的 source/image/settings/row_origin/lines/line_methods 外，还连同
    打开 PSD 窗口时的实际处理元数据一起固化，供双图页对 A/B 做标定/处理/定位
    签名匹配，避免从 live 主窗口状态误取另一张图或另一种平滑的元数据。
    新增字段都在末尾并带默认值，向后兼容旧构造（如隔离/历史测试）。
    """

    source: Path
    image: np.ndarray
    settings: tuple
    row_origin: int
    lines: dict[str, AnalysisResult]
    line_methods: dict[str, tuple]
    preprocessing_signature: str = ""
    noise_context: str = "unknown"
    calibration_nm: float = float("nan")


@dataclass(frozen=True)
class PsdWindowContext:
    """`open_roughness_psd` 打开时刻捕获的不可变源/处理/标定上下文。

    科学来源要求 PSD 窗口一旦打开即固化为「A 图」快照：source、拟合图路径、
    处理签名、真实平滑 noise_context、像素标定与定位参数都不能随主窗口后续
    载入 B 图或改动平滑而漂移。model/repeat/CSV/文件名/summary 只读此快照，
    不得回到 live `self` 主窗口状态取值。
    """

    source_path: str
    fitted_image_path: str
    preprocessing_signature: str
    noise_context: str
    pixel_size_nm: float
    localization_signature: tuple
    line_localization_rows: tuple = ()


def psd_noise_context_from(gaussian_denoise: bool, blur_method: str) -> str:
    """纯函数：由实际平滑状态推导 PSD 模型噪声上下文（绝不硬设 white）。

    从 `LERLWRApp.psd_noise_context` 抽出的可测版本：均值/高斯平滑都压高频
    密度记为 smoothed，未启用平滑记为 unknown；白噪声只能由模型证据给出。
    """
    if gaussian_denoise:
        return "smoothed"
    return "unknown"


@dataclass(frozen=True)
class ProfileReviewContext:
    """`open_profile_review_window` 打开时刻捕获的不可变对照上下文。

    用于灰度/灰度差对照窗口。主窗口随后载入 B 图、改背景开关/阶数/极性/标定/异常
    门槛都不会改写已打开窗口的数据、标签、边位置或来源：窗口只读此冻结点快照，
    绝不回到 live ``self`` 取任何控件值或共享的可变列表。
    """

    source_label: str = ""
    image: np.ndarray | None = None
    samples: tuple = ()
    pixel_size_nm: float | None = None
    polarity: str = ERA_POLARITY_AUTO
    polynomial_degree: int = ERA_DEFAULT_POLYNOMIAL_DEGREE
    max_jump_px: float = 12.0
    background_enabled: bool = False
    background_degree: int = BACKGROUND_DEFAULT_DEGREE
    # 开窗时刻的主窗口处理参数（与 ``preprocess_image`` 默认值一致）；两路图只读这些值。
    normalize_enabled: bool = True
    denoise_enabled: bool = True
    kernel_size: int = 3
    sigma_scale: float = 1.0
    blur_method: str = BLUR_METHOD_GAUSSIAN


@dataclass(frozen=True)
class ProfileReviewSample:
    """One sample's frozen geometry + identity for the review window (order-preserving).

    Rules are captured value-copies at open time, so later lookups never touch the
    live ``host.era_line_samples`` list or any shared list of images.
    """

    index: int
    sample_id: int
    edge_profile_kind: str
    selection_source: str
    left_roi_bounds_px: tuple[int, int, int, int] | None
    right_roi_bounds_px: tuple[int, int, int, int] | None
    left_reference_band_px: tuple[float, float] | None
    right_reference_band_px: tuple[float, float] | None
    left_position_definition: str
    right_position_definition: str
    line_polarity: str | None


def profile_review_sample_snapshots(samples) -> tuple[ProfileReviewSample, ...]:
    """Copy sample geometry/identity into an order-preserving frozen tuple."""
    snapshots = []
    for index, sample in enumerate(samples, start=1):
        snapshots.append(ProfileReviewSample(
            index=index,
            sample_id=getattr(sample, "sample_id", index),
            edge_profile_kind=getattr(sample, "edge_profile_kind", "transition"),
            selection_source=getattr(sample, "selection_source", "manual"),
            left_roi_bounds_px=getattr(sample, "left_roi_bounds_px", None),
            right_roi_bounds_px=getattr(sample, "right_roi_bounds_px", None),
            left_reference_band_px=getattr(sample, "left_reference_band_px", None),
            right_reference_band_px=getattr(sample, "right_reference_band_px", None),
            left_position_definition=getattr(sample, "left_position_definition", "center"),
            right_position_definition=getattr(sample, "right_position_definition", "center"),
            line_polarity=getattr(sample, "line_polarity", None),
        ))
    return tuple(snapshots)


def profile_review_sample_row_span(snapshot: ProfileReviewSample, side: str) -> tuple[int, int] | None:
    """The global row span that a sample's side ROI covers, or None if absent."""
    bounds = getattr(snapshot, f"{side}_roi_bounds_px")
    if bounds is None:
        return None
    _left, top, _right, bottom = bounds
    return top, bottom


def profile_review_marker_for_row(
    row: int,
    image: np.ndarray,
    samples: list,
    pixel_size: float | None,
    *,
    polarity: str = ERA_POLARITY_AUTO,
    polynomial_degree: int = ERA_DEFAULT_POLYNOMIAL_DEGREE,
    max_jump_px: float = 12.0,
    selected_sample: int | None = None,
    selected_side: str | None = None,
) -> tuple[float | None, str]:
    """Pure read-only edge localization for one scanline (both sides, real plot lines).

    灰度对照窗口只读定位：按样本 index/side 遍历，仅当该行落在某个样本某侧的
    ROI 全局行范围内时对该侧调用真实 ``analyze_sample_edge``；无样本时视为全图
    ``row``（由调用方把 row 视为全图合法行）。返回 (工作图全局 x, 原因说明)，
    失败/该行无有效定位时返回 None 并说明原因，绝不画虚假定位点。

    ``selected_sample`` is the 0-based positional index into the ordered ``samples``
    sequence and ``selected_side`` is "left"/"right".  When both are provided, only
    that sample/side is localized (the chosen target), instead of the first sample
    whose ROI happens to cover ``row`` — two stacked samples sharing a top row must
    not collapse to the first.  When omitted, the historical first-match behaviour
    is preserved for callers that do not select a target.

    ``polynomial_degree``/``polarity``/``max_jump_px`` 是定位参数（快照冻结值），
    ``pixel_size`` 可为 None（未标定）：此时不调用需要 nm 标定的 ``analyze_sample_edge``，
    仅在无样本场景返回 None 并说明“未设置像素尺寸”，保留灰度的展示能力。
    """
    if image is None:
        return None, "无图像"
    if pixel_size is None:
        # 未标定时不做 nm 语义定位，但允许只看灰度；明确告知原因，不伪造点。
        return None, "未设置像素尺寸（仅可查看灰度）"
    height = image.shape[0]
    if not (0 <= row < height):
        return None, f"扫描行 {row} 超出图像范围 0..{height - 1}"

    def _localize_for(sample, side) -> tuple[float | None, str]:
        index = getattr(sample, "sample_id", None)
        bounds = getattr(sample, f"{side}_roi_bounds_px")
        if bounds is None:
            label = f"样本 {index} {'左' if side == 'left' else '右'}边" if index is not None else f"样本 {'左' if side == 'left' else '右'}边"
            return None, f"{label}：该侧无 ROI"
        left, top, right, bottom = bounds
        side_label = "左" if side == "left" else "右"
        try:
            if getattr(sample, "edge_profile_kind", "transition") == "bright_band":
                reference = getattr(sample, f"{side}_reference_band_px")
                if reference is None:
                    reference = reference_bright_band(image, bounds)
                edge = analyze_sample_edge(
                    image, bounds, pixel_size, LINE_LOCALIZATION_UNIFIED,
                    bright_band=True, definition=getattr(sample, f"{side}_position_definition", "center"),
                    max_jump=max_jump_px, reference_band=reference, degree=polynomial_degree,
                )
            else:
                edge_polarity = polarity
                line_polarity = getattr(sample, "line_polarity", None)
                if line_polarity is not None:
                    rising = (line_polarity == "bright") == (side == "left")
                    edge_polarity = ERA_POLARITY_RISING if rising else ERA_POLARITY_FALLING
                row_mask = (
                    automatic_era_row_mask(image, bounds, edge_polarity)
                    if getattr(sample, "selection_source", "manual") != "manual"
                    else None
                )
                edge = analyze_sample_edge(
                    image, bounds, pixel_size, LINE_LOCALIZATION_UNIFIED,
                    degree=polynomial_degree, polarity=edge_polarity,
                    max_jump=max_jump_px, row_mask=row_mask,
                )
            rows = np.asarray(edge.rows_px, dtype=float)
            positions = np.asarray(edge.edge_px, dtype=float)
            hit = np.where(rows == row)[0]
            label = f"样本 {index} {side_label}边" if index is not None else f"样本 {side_label}边"
            if len(hit) and np.isfinite(positions[hit[0]]):
                return float(positions[hit[0]]), label
            return None, f"{label}：该行无有效定位"
        except ValueError as exc:
            label = f"样本 {index} {side_label}边" if index is not None else f"样本 {side_label}边"
            return None, f"{label}定位异常：{exc}"

    # 目标选定路径：只对那个样本/侧别定位。
    if selected_sample is not None and selected_side is not None:
        if not (0 <= selected_sample < len(samples)):
            return None, f"目标样本位置 {selected_sample} 越界（0..{len(samples) - 1}）"
        return _localize_for(samples[selected_sample], selected_side)

    # 无目标选定：保留按 index/side 遍历首条命中的历史行为。
    for sample in samples:
        for side in ("left", "right"):
            bounds = getattr(sample, f"{side}_roi_bounds_px")
            if bounds is None:
                continue
            left, top, right, bottom = bounds
            if not (top <= row < bottom):
                continue
            return _localize_for(sample, side)
    return None, "该行不在任何样本 ROI 内"


def psd_preprocessing_signature_from(
    normalize: bool,
    gaussian_denoise: bool,
    blur_method: str,
    kernel_size: int,
    sigma_scale: float,
    background_degree: int | None = None,
) -> str:
    """纯函数：构造可扩展处理签名（当前：平滑 + 归一化 + 背景）。

    从 `LERLWRApp.psd_preprocessing_signature` 抽出的可测版本，输入全为标量，
    便于在 PSD 窗口打开时刻捕获后固化，而不依赖 live 主窗口控件状态。
    ``background_degree`` 为 1/2 时记录 ``background=plane:degree=N``；None 记录
    ``background=none``（历史占位语义，保持旧测试的 ``background=none`` 输出）。
    """
    parts = []
    if normalize:
        parts.append("normalize=on")
    if gaussian_denoise:
        method = "mean" if blur_method == BLUR_METHOD_MEAN else "gaussian"
        parts.append(f"smooth={method}:{kernel_size}x{kernel_size}:sigma={sigma_scale:.2f}")
    else:
        parts.append("smooth=off")
    if background_degree is None:
        parts.append("background=none")
    else:
        parts.append(f"background=plane:degree={background_degree}")
    return "; ".join(parts)


# 模型定义常量：与 roughness_psd.fit_psd_model 的实际实现一致（A 非负、B 正、
# C 非负；目标函数为拟合频段内线性 PSD 密度的残差平方和，无权重）。这里只做
# 记录，不参与任何数值计算；用户输入的「拟合 fmin/fmax」是频段选择，不是模型约束。
PSD_MODEL_CONSTRAINTS = "A>=0; B>0; C>=0"
PSD_MODEL_OBJECTIVE = "sum_squared_residuals_linear_psd"


def psd_export_stem(window_context: "PsdWindowContext") -> str:
    """纯函数：PSD 导出默认文件名的 stem，优先拟合图路径、否则源图路径。

    路径取自打开时刻固化的 `window_context` 快照（A 图），绝不回 live 主窗口
    状态取当前图像路径，因此主窗口后续载入 B 图不会改变 PSD 导出默认名。
    """
    path = window_context.fitted_image_path or window_context.source_path
    if path:
        stem = Path(path).stem
        if stem:
            return stem
    return "sem"


def psd_localization_signature_text(window_context: "PsdWindowContext") -> str:
    """纯函数：把不可变定位签名元组渲染成 CSV 可读字符串。"""
    return ";".join(str(part) for part in window_context.localization_signature)


def psd_line_localization_rows(
    result: "AnalysisResult | None",
    era_line_samples: list,
) -> list:
    """纯函数：PSD CSV 用的每线定位信息行（打开时刻固化，不回 live 取值）。

    非 ERA（「当前线条」）仅记录统一定位方法；ERA 逐样本记录 profile 类型、
    极性、左右位置定义、样本 id 与左右边缘的极性/多项式阶数，与主窗口每线
    定位段一致，供三页 PSD CSV 追溯实际定位参数。仅提取必要字段，不逐行输出
    轨迹。
    """
    if result is None:
        return []
    actual_method = result.localization_method or result.edge_detector
    rows = []
    if result.edge_detector != EDGE_DETECTOR_ERA:
        rows.append(("当前线条", actual_method, "", "", "", "", "", "", "", "", ""))
        return rows
    for index, sample in enumerate(era_line_samples, start=1):
        if sample.paired_result is None:
            continue
        left = sample.left_edge
        right = sample.right_edge
        rows.append(
            (
                f"线样本 {index}",
                actual_method,
                getattr(sample, "edge_profile_kind", ""),
                sample.line_polarity or "",
                sample.left_position_definition,
                sample.right_position_definition,
                getattr(sample, "sample_id", 0),
                getattr(left, "polarity", None) if left is not None else None,
                getattr(left, "polynomial_degree", None) if left is not None else None,
                getattr(right, "polarity", None) if right is not None else None,
                getattr(right, "polynomial_degree", None) if right is not None else None,
            )
        )
    return rows


_PSD_LINE_LOCALIZATION_HEADER = (
    "line",
    "localization_method",
    "edge_profile_kind",
    "line_polarity",
    "left_position_definition",
    "right_position_definition",
    "sample_id",
    "left_edge_polarity",
    "left_edge_polynomial_degree",
    "right_edge_polarity",
    "right_edge_polynomial_degree",
)


def write_psd_localization_block(writer, window_context: "PsdWindowContext") -> None:
    """纯辅助：三页 PSD CSV 共用的定位参数块（总体签名 + 每线定位信息）。"""
    writer.writerow(["localization_signature", psd_localization_signature_text(window_context)])
    rows = window_context.line_localization_rows
    if rows:
        writer.writerow([])
        writer.writerow(_PSD_LINE_LOCALIZATION_HEADER)
        writer.writerows(rows)


def repeat_scan_alignment_preview_rgb(
    common_rows: np.ndarray,
    first_residual_nm: np.ndarray,
    second_residual_nm: np.ndarray,
    *,
    offset: int = 0,
) -> np.ndarray:
    """纯函数：双图 A/B 残差随行轨迹的「图像逐行对齐」预览图（Pillow，不依赖
    matplotlib/SciPy/OpenCV）。

    与并入前的 `build_repeat_scan_psd_tab` 内联 A/B 覆盖一致：在共同行内按
    不连续处断开，绘制 A、B 两条残差轨迹（nm），以 Image A 行号为横轴，
    offset 仅进入标题，不参与拟合数据，也不改动 comparison/repeat 任何字段。
    返回 uint8 RGB ndarray，供 `fft_line_chart_rgb` 输出送入 Tk Label 显示。
    """
    rows = np.asarray(common_rows)
    first = np.asarray(first_residual_nm, dtype=float)
    second = np.asarray(second_residual_nm, dtype=float)
    cut_indices = np.flatnonzero(np.diff(rows) != 1) + 1
    positions = np.insert(rows, cut_indices, rows[cut_indices] - 0.5)
    first_broken = np.insert(first, cut_indices, np.nan)
    second_broken = np.insert(second, cut_indices, np.nan)
    return fft_line_chart_rgb(
        positions,
        (
            (first_broken, "A", "#66d7ea"),
            (second_broken, "B", "#ffb45e"),
        ),
        title=f"A / B（offset {offset:+d} px）",
        x_label="Image A row (px)",
        y_label="Residual (nm)",
        size=(680, 170),
        full_range=True,
    )


@dataclass
class SingleEdgeResult:
    """One independently fitted edge, expressed in working-image coordinates."""

    rows_px: np.ndarray
    edge_px: np.ndarray
    residual_nm: np.ndarray
    ler_sigma_nm: float
    rejected_rows: int
    roi_bounds_px: tuple[int, int, int, int]
    polarity: str
    polynomial_degree: int
    normalization_scale: float = float("nan")
    # Optional per-row localization diagnostics (``line_localization.EdgeLocalization``
    # or None).  Present only when the caller requested diagnostics; the metrology in
    # ``rows_px``/``edge_px``/``residual_nm`` is always built from the *valid* rows of
    # this diagnostic record so the two never disagree.
    diagnostics: object | None = None
    # ``extra_metadata`` carries the actual method identity / requested degree for CSV
    # text labels without disturbing the numeric metrology.  ``polynomial_degree`` is
    # retained for the transition path only.
    extra_metadata: dict = field(default_factory=dict)


def profile_scanline_intensity(image: np.ndarray, row: int) -> np.ndarray:
    """Extract one scanline's grayscale profile (float) for display.

    纯数据函数：仅切片取行并转 float，不做任何归一化/平滑，供灰度曲线与
    灰度差曲线两路共用，参数为工作图全局 row。
    """
    if image.ndim != 2:
        raise ValueError("图像必须是二维灰度数组。")
    height, width = image.shape
    if not (0 <= row < height):
        raise ValueError(f"扫描行 {row} 超出图像范围 0..{height - 1}。")
    return image[row, :].astype(float)


def profile_adjacent_difference(intensity: np.ndarray) -> np.ndarray:
    """The forward pixel difference ΔI = I[x+1] - I[x], with x at x + 0.5.

    纯数据函数：返回长度为 len(intensity) - 1 的数组；差值 x 轴坐标定义在
    半像素 x + 0.5，距离原定义不变（工作图全局 px）。
    """
    values = np.asarray(intensity, dtype=float)
    if values.ndim != 1 or len(values) < 2:
        raise ValueError("灰度差至少需要两个像素。")
    return np.diff(values)


def profile_difference_x_axis(intensity: np.ndarray, origin_x: float = 0.0) -> np.ndarray:
    """x 轴（半像素 x + 0.5）供灰度差曲线使用，工作图全局 px。"""
    count = max(0, len(np.asarray(intensity, dtype=float)) - 1)
    return np.arange(count, dtype=float) + 0.5 + origin_x


def profile_mean_intensity(image: np.ndarray, y_start: int, y_end: int) -> np.ndarray:
    """平均 profile：对 ``image[y_start:y_end, :]`` 取算术平均（float64）。

    ``y_start`` 为包含起点、``y_end`` 为不含终点，均严格落在 ``0..height``，
    且 ``y_end > y_start``。返回长度等于图像宽度的 float 数组，供灰度差/平均
    灰度曲线共用。与 ``profile_scanline_intensity``（单行）互为独立数据函数，
    粗定位/单行诊断的现有多行中位数逻辑保持不变。
    """
    if image.ndim != 2:
        raise ValueError("图像必须是二维灰度数组。")
    height, width = image.shape
    if not (0 <= y_start < y_end <= height):
        raise ValueError(f"平均范围 {y_start}..{y_end} 不在 0..{height} 内。")
    return np.mean(image[y_start:y_end, :], axis=0, dtype=np.float64)


@dataclass
class EraLineSample:
    """Editable left/right single-edge ROIs for one physical line."""

    left_roi_bounds_px: tuple[int, int, int, int] | None = None
    right_roi_bounds_px: tuple[int, int, int, int] | None = None
    left_edge: SingleEdgeResult | None = None
    right_edge: SingleEdgeResult | None = None
    paired_result: AnalysisResult | None = None
    selection_source: str = "manual"
    line_polarity: str | None = None
    recognition_support_fraction: float | None = None
    measurement_error: str | None = None
    edge_profile_kind: str = "transition"
    left_position_definition: str = "center"
    right_position_definition: str = "center"
    target_kind: str | None = None
    interval_index: int | None = None
    reference_interval: int | None = None
    reference_kind: str | None = None
    discovery_signature: tuple | None = None
    left_reference_band_px: tuple[float, float] | None = None
    right_reference_band_px: tuple[float, float] | None = None
    sample_id: int = 0
    pitch_next_id: int | None = None
    # Optional per-side ``line_localization.EdgeLocalization`` records captured when a
    # whole side failed to reach the valid-row threshold.  Storing them keeps the full
    # per-row primary/recovered/missing picture queryable even for a failed side that
    # never contributed to pooled statistics.  Cleared by invalidate_era_results and
    # restored by undo alongside the matching sample.
    left_diagnostics: object | None = None
    right_diagnostics: object | None = None


def profile_review_chart_rgb(
    raw_intensity: np.ndarray,
    corrected_intensity: np.ndarray,
    *,
    title: str = "",
    size: tuple[int, int] = FFT_COORDINATE_VIEW_SIZE,
    marker_x: float | None = None,
    markers: list[tuple[float, str]] | None = None,
) -> np.ndarray:
    """灰度叠加对照图（Pillow，纯函数）。

    上半张绘制未背景校正灰度曲线，下半张绘制背景校正灰度曲线（同一扫描行、
    同一套归一化/平滑配置，唯一差别是背景与否）。``marker_x`` 为单一显示标记
    （工作图全局 px，后向兼容）；``markers`` 为逐曲线标记列表 ``[(x, 颜色), ...]``，
    分别标出未校正与校正两路的真实定位位置。两者都只做显示标记，不进任何统计。
    返回 uint8 RGB ndarray。
    """
    view_width, view_height = size
    canvas = Image.new("RGB", size, "#181818")
    draw = ImageDraw.Draw(canvas)
    foreground = "#d9d9d9"
    grid = "#4a4a4a"
    split_y = view_height // 2

    raw = np.asarray(raw_intensity, dtype=float)
    corrected = np.asarray(corrected_intensity, dtype=float)
    raw_diff = profile_adjacent_difference(raw) if len(raw) >= 2 else np.array([], dtype=float)
    corrected_diff = profile_adjacent_difference(corrected) if len(corrected) >= 2 else np.array([], dtype=float)

    def render_pane(top: int, bottom: int, y_values, color, label, x_axis_values, y_label):
        draw.rectangle((0, top, view_width, bottom), fill="#181818")
        left, right = 46, view_width - 12
        inner_top, inner_bottom = top + 20, bottom - 30
        finite = y_values[np.isfinite(y_values)]
        if len(finite):
            low, high = np.percentile(finite, (1, 99))
        else:
            low, high = 0.0, 1.0
        if high <= low:
            high = low + 1.0
        x_low, x_high = float(x_axis_values[0]), float(x_axis_values[-1])
        if math.isclose(x_low, x_high):
            x_high = x_low + 1.0
        for fraction in (0.0, 0.5, 1.0):
            gx = round(left + (right - left) * fraction)
            gy = round(inner_top + (inner_bottom - inner_top) * fraction)
            draw.line((gx, inner_top, gx, inner_bottom), fill=grid)
            draw.line((left, gy, right, gy), fill=grid)
        draw.rectangle((left, inner_top, right, inner_bottom), outline=foreground)
        if marker_x is not None and x_low <= marker_x <= x_high:
            m = round(left + (right - left) * (marker_x - x_low) / (x_high - x_low))
            draw.line((m, inner_top, m, inner_bottom), fill="#ffb45e", width=2)
        points = []
        for idx, value in enumerate(y_values):
            if not np.isfinite(value):
                if len(points) >= 2:
                    draw.line(points, fill=color, width=2)
                points = []
                continue
            px = left + (float(x_axis_values[idx]) - x_low) * (right - left) / (x_high - x_low)
            py = inner_bottom - (float(value) - low) * (inner_bottom - inner_top) / (high - low)
            points.append((round(px), round(np.clip(py, inner_top, inner_bottom))))
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
        draw.text((left + 5, top + 2), label, fill=color)
        draw.text((4, inner_top - 1), y_label, fill=foreground)
        draw.text((left, inner_bottom + 2), f"{low:.2g}", fill="#aaaaaa")
        draw.text((left + 3, inner_top + 2), f"{high:.2g}", fill="#aaaaaa")
        draw.text((left, inner_bottom + 14), f"{x_low:.2g}", fill="#aaaaaa")
        draw.text((right - 30, inner_bottom + 14), f"{x_high:.2g}", fill="#aaaaaa")

    # 逐曲线标记（未校正→上半蓝、校正→下半黄），与 marker_x 单一标记不冲突。
    if markers:
        for series_index, (series_marker_x, series_color) in enumerate(markers):
            if series_marker_x is None:
                continue
            top = 0 if series_index == 0 else split_y
            bottom = split_y if series_index == 0 else view_height
            series_values = np.asarray(raw_intensity if series_index == 0 else corrected_intensity, dtype=float)
            if not len(series_values):
                continue
            x_low2 = 0.0
            x_high2 = float(len(series_values) - 1)
            if x_high2 <= x_low2:
                x_high2 = x_low2 + 1.0
            if x_low2 <= series_marker_x <= x_high2:
                left2, right2 = 46, view_width - 12
                inner_top2 = top + 20
                inner_bottom2 = bottom - 30
                m = round(left2 + (right2 - left2) * (series_marker_x - x_low2) / (x_high2 - x_low2))
                draw.line((m, inner_top2, m, inner_bottom2), fill=series_color, width=2)

    if len(raw):
        render_pane(0, split_y, raw, "#7fd4ff", "未校正灰度", np.arange(len(raw), dtype=float), "I")
        render_pane(split_y, view_height, corrected, "#ffd27f", "背景校正后灰度", np.arange(len(corrected), dtype=float), "I")
    if title:
        draw.text((4, 2), title, fill=foreground)

    # 灰度差曲线（ΔI）绘制为叠加在各自灰度图下方的第二张图，由调用方分别请求——
    # 这里额外导出便捷函数，保持本函数输出单一灰度对照图。
    return np.asarray(canvas, dtype=np.uint8)


def profile_difference_chart_rgb(
    raw_intensity: np.ndarray,
    corrected_intensity: np.ndarray,
    *,
    title: str = "",
    size: tuple[int, int] = FFT_COORDINATE_VIEW_SIZE,
    marker_x: float | None = None,
    markers: list[tuple[float, str]] | None = None,
) -> np.ndarray:
    """绘制两路邻像素差 ΔI = I[x+1] - I[x]（x 轴 x + 0.5），纯函数。

    ``markers`` 为逐曲线标记列表 ``[(x, 颜色), ...]``（第 0 项未校正、第 1 项校正），
    分别标出两路真实定位；``marker_x`` 为后向兼容的单一标记。
    """
    raw = np.asarray(raw_intensity, dtype=float)
    corrected = np.asarray(corrected_intensity, dtype=float)
    raw_diff = profile_adjacent_difference(raw) if len(raw) >= 2 else np.array([], dtype=float)
    corrected_diff = profile_adjacent_difference(corrected) if len(corrected) >= 2 else np.array([], dtype=float)
    raw_x = profile_difference_x_axis(raw)
    corrected_x = profile_difference_x_axis(corrected)
    x_values = raw_x if len(raw_x) >= len(corrected_x) else corrected_x
    aligned = np.arange(len(x_values), dtype=float)
    raw_aligned = np.full(len(aligned), np.nan)
    corrected_aligned = np.full(len(aligned), np.nan)
    raw_aligned[: len(raw_diff)] = raw_diff
    corrected_aligned[: len(corrected_diff)] = corrected_diff
    return _two_series_difference_chart_rgb(
        aligned + 0.5, raw_aligned, corrected_aligned,
        raw_label="未校正 ΔI", corrected_label="背景校正后 ΔI",
        title=title, size=size, marker_x=marker_x, markers=markers,
    )


def _two_series_difference_chart_rgb(
    x_values: np.ndarray,
    raw_values: np.ndarray,
    corrected_values: np.ndarray,
    *,
    raw_label: str,
    corrected_label: str,
    title: str,
    size: tuple[int, int],
    marker_x: float | None,
    markers: list[tuple[float, str]] | None = None,
) -> np.ndarray:
    view_width, view_height = size
    canvas = Image.new("RGB", size, "#181818")
    draw = ImageDraw.Draw(canvas)
    foreground = "#d9d9d9"
    grid = "#4a4a4a"
    left, right = 46, view_width - 12
    top, bottom = 22, view_height - 34
    all_values = np.concatenate([raw_values[np.isfinite(raw_values)], corrected_values[np.isfinite(corrected_values)]]) if len(x_values) else np.array([0.0])
    low, high = np.percentile(all_values, (1, 99)) if len(all_values) else (0.0, 1.0)
    if high <= low:
        high = low + 1.0
    x_low, x_high = float(x_values[0]), float(x_values[-1])
    if math.isclose(x_low, x_high):
        x_high = x_low + 1.0
    for fraction in (0.0, 0.5, 1.0):
        gx = round(left + (right - left) * fraction)
        gy = round(top + (bottom - top) * fraction)
        draw.line((gx, top, gx, bottom), fill=grid)
        draw.line((left, gy, right, gy), fill=grid)
    draw.rectangle((left, top, right, bottom), outline=foreground)
    if marker_x is not None and x_low <= marker_x <= x_high:
        m = round(left + (right - left) * (marker_x - x_low) / (x_high - x_low))
        draw.line((m, top, m, bottom), fill="#ffb45e", width=2)
    # 逐曲线标记（第 0 项未校正、第 1 项校正），与 marker_x 单一标记并存。
    if markers:
        for series_index, (series_marker_x, series_color) in enumerate(markers):
            if series_marker_x is None:
                continue
            if x_low <= series_marker_x <= x_high:
                m = round(left + (right - left) * (series_marker_x - x_low) / (x_high - x_low))
                draw.line((m, top, m, bottom), fill=series_color, width=2)
    for series_index, (values, label, color) in enumerate(((raw_values, raw_label, "#7fd4ff"), (corrected_values, corrected_label, "#ffd27f"))):
        points = []
        for idx, value in enumerate(values):
            if not np.isfinite(value):
                if len(points) >= 2:
                    draw.line(points, fill=color, width=2)
                points = []
                continue
            px = left + (float(x_values[idx]) - x_low) * (right - left) / (x_high - x_low)
            py = bottom - (float(value) - low) * (bottom - top) / (high - low)
            points.append((round(px), round(np.clip(py, top, bottom))))
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
        draw.text((left + 5, top + 4 + series_index * 12), label, fill=color)
    draw.text((right - 20, bottom + 3), "x (px)", fill=foreground)
    draw.text((4, top - 1), "ΔI", fill=foreground)
    draw.text((left, bottom + 3), f"{x_values[0]:.2g}", fill="#aaaaaa")
    draw.text((right - 31, bottom + 3), f"{x_values[-1]:.2g}", fill="#aaaaaa")
    draw.text((left + 3, bottom - 10), f"{low:.2g}", fill="#aaaaaa")
    draw.text((left + 3, top + 2), f"{high:.2g}", fill="#aaaaaa")
    draw.text((left, 5), title, fill=foreground)
    return np.asarray(canvas, dtype=np.uint8)


@dataclass
class LinePitchPair:
    first_index: int
    second_index: int
    rows_px: np.ndarray
    values_nm: np.ndarray
    centers_px: np.ndarray

    @property
    def mean_nm(self) -> float:
        return float(np.mean(self.values_nm))

    @property
    def local_sigma_nm(self) -> float:
        return float(np.std(self.values_nm, ddof=1))


def line_pitch_pairs(samples: list[EraLineSample]) -> list[LinePitchPair]:
    """Use only explicitly confirmed immediate neighbours, retaining failed slots."""
    if any(s.left_roi_bounds_px is None and s.right_roi_bounds_px is None for s in samples):
        return []  # An unlocated missing slot cannot safely be placed in spatial order.
    def position(item):
        bounds = [b for b in (item[1].left_roi_bounds_px, item[1].right_roi_bounds_px) if b is not None]
        return np.mean([(b[0] + b[2]) / 2 for b in bounds]) if bounds else float("inf")
    ordered = sorted(enumerate(samples, 1), key=position)
    pairs = []
    for (i, first), (j, second) in zip(ordered, ordered[1:]):
        if not first.sample_id or first.pitch_next_id != second.sample_id or first.target_kind != second.target_kind:
            continue
        if first.edge_profile_kind != second.edge_profile_kind or first.line_polarity != second.line_polarity:
            continue
        if first.interval_index is not None or second.interval_index is not None:
            if first.interval_index is None or second.interval_index is None or second.interval_index - first.interval_index != 2:
                continue
        elif first.selection_source != "manual" and second.selection_source != "manual" and second.sample_id - first.sample_id != 1:
            continue
        a, b = first.paired_result, second.paired_result
        if a is None or b is None or not math.isclose(a.pixel_size_nm, b.pixel_size_nm):
            continue
        rows, ai, bi = np.intersect1d(a.rows_px, b.rows_px, return_indices=True)
        ca, cb = (a.left_px[ai] + a.right_px[ai]) / 2, (b.left_px[bi] + b.right_px[bi]) / 2
        valid = cb > ca
        if np.count_nonzero(valid) < 30:
            continue
        pairs.append(LinePitchPair(i, j, rows[valid], (cb[valid] - ca[valid]) * a.pixel_size_nm,
                                  np.column_stack((ca[valid], cb[valid]))))
    return pairs


def line_pitch_annotations(samples: list[EraLineSample]):
    for pair in line_pitch_pairs(samples):
        row = len(pair.rows_px) // 2
        left, right = pair.centers_px[row]
        y = float(pair.rows_px[row])
        yield ((float(left), y), (float(right), y)), f"P{pair.first_index}-{pair.second_index} {pair.mean_nm:.3f} nm"


@dataclass(frozen=True)
class PeriodicLineSettings:
    reference_interval: int = 1
    reference_kind: str = "trench"
    target_kind: str = "trench"
    left_definition: str = "center"
    right_definition: str = "center"


@dataclass
class EraAggregateResult:
    """Pooled roughness statistics after independently measuring several lines."""

    line_count: int
    point_count: int
    mean_width_nm: float
    ler_left_sigma_nm: float
    ler_right_sigma_nm: float
    lwr_sigma_nm: float
    total_ler_sigma_nm: float
    edge_correlation: float


@dataclass
class FFTAnalysisResult:
    """Centered two-dimensional FFT values for one working-image region.

    Frequency axes use cycles/nm when a positive calibration is available;
    otherwise they use cycles/pixel.  Intensity is the unnormalised power
    spectrum, retained so the CSV is quantitative rather than display-only.
    """

    frequencies_x: np.ndarray
    frequencies_y: np.ndarray
    magnitude: np.ndarray
    intensity: np.ndarray
    phase_radians: np.ndarray
    source_image: np.ndarray
    reconstruction_coefficients: np.ndarray
    frequency_keep_mask: np.ndarray
    spectrum_display: np.ndarray
    phase_display: np.ndarray
    reconstructed_image: np.ndarray | None
    reconstruction_display: np.ndarray | None
    roi_bounds_px: tuple[int, int, int, int]
    source_shape_px: tuple[int, int]
    coordinate_unit: str
    window_name: str


@dataclass
class BCPAnalysisResult:
    """Detected perpendicular BCP dots and grain-boundary segments in image pixels."""

    centers_px: np.ndarray
    equivalent_diameters_px: np.ndarray
    major_axes_px: np.ndarray
    minor_axes_px: np.ndarray
    angles_degrees: np.ndarray
    areas_px: np.ndarray
    contour_segments_px: list[np.ndarray]
    components_px: list[np.ndarray]
    directional_cds_px: np.ndarray
    cd_means_px: np.ndarray
    triangulation_segments_px: np.ndarray
    pitch_values_by_direction_px: dict[str, np.ndarray]
    boundary_segments_px: np.ndarray
    boundary_dot_indices: np.ndarray
    lattice_spacing_px: float
    pixel_size_nm: float


@dataclass
class MeasurementAnnotation:
    """One editable general-purpose measurement drawn in working-image pixels."""

    kind: str
    bounds_px: tuple[float, float, float, float]
    color: str | None = None


@dataclass
class EditorState:
    roi_canvas: tuple[float, float, float, float] | None
    annotations: list[MeasurementAnnotation]
    active_annotation_index: int | None
    rotation_degrees: float
    normalize_enabled: bool
    gaussian_denoise_enabled: bool
    gaussian_kernel_size: str
    gaussian_sigma_scale: float
    blur_method: str
    bcp_dog_enabled: bool
    result: AnalysisResult | None
    analysis_origin: tuple[int, int] | None
    bcp_result: BCPAnalysisResult | None
    bcp_metrics_finalized: bool
    era_line_samples: list[EraLineSample]
    era_aggregate_result: EraAggregateResult | None
    show_era_rois: bool
    export_roi_bounds_px: tuple[int, int, int, int] | None = None
    line_parameters: tuple = ()
    background_enabled: bool = False
    background_degree: int = BACKGROUND_DEFAULT_DEGREE


def read_sem_pixel_size_nm(image: Image.Image) -> float | None:
    """Read FEI/Thermo Fisher SEM pixel width from TIFF private metadata.

    Verios TIFF files store their acquisition metadata in TIFF tag 34682.  The
    `PixelWidth` field is expressed in metres, unlike the generic TIFF DPI tags.
    """
    metadata = str(getattr(image, "tag_v2", {}).get(34682, ""))
    matched = re.search(r"(?m)^PixelWidth=([0-9.eE+-]+)\s*$", metadata)
    if not matched:
        return None
    pixel_size_nm = float(matched.group(1)) * 1e9
    return pixel_size_nm if 0 < pixel_size_nm < 1e5 else None


def format_tiff_metadata(image: Image.Image, source_path: Path) -> str:
    """Build a metadata view for TIFF and ordinary image formats."""
    tags = getattr(image, "tag_v2", {})
    lines = [
        f"文件：{source_path}",
        f"格式：{image.format or '未知'}",
        f"像素：{image.width} × {image.height}",
        f"颜色模式：{image.mode}",
        f"压缩：{image.info.get('compression', '未知')}",
        "",
        "[通用 TIFF 信息]",
    ]
    tag_names = {
        256: "ImageWidth",
        257: "ImageLength",
        258: "BitsPerSample",
        259: "Compression",
        262: "PhotometricInterpretation",
        282: "XResolution",
        283: "YResolution",
        296: "ResolutionUnit",
        305: "Software",
        306: "DateTime",
    }
    for tag_id, name in tag_names.items():
        if tag_id in tags:
            lines.append(f"{name} = {tags[tag_id]}")

    sem_metadata = str(tags.get(34682, "")).strip()
    if sem_metadata:
        lines.extend(["", "[SEM 采集元数据（原始）]", sem_metadata])
    else:
        lines.extend(["", "[SEM 采集元数据]", "该图像不含 FEI/Thermo Fisher 的 SEM 像素尺寸元数据。"])
        if image.info:
            lines.append("")
            lines.append("[图像文件元数据]")
            for key, value in image.info.items():
                summary = f"{len(value)} bytes" if isinstance(value, bytes) else str(value)
                lines.append(f"{key} = {summary}")
    return "\n".join(lines)


def normalize_intensity(image: np.ndarray) -> np.ndarray:
    """Apply 1%–99% intensity normalization without changing the source image."""
    low, high = np.percentile(image.astype(float), (1.0, 99.0))
    if high <= low:
        return np.zeros(image.shape, dtype=np.uint8)
    return np.clip((image - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def grayscale_image_uint8(image: Image.Image) -> np.ndarray:
    """Convert an imported image to visible 8-bit grayscale without clipping 16-bit data."""
    pixels = np.asarray(image)
    if pixels.ndim == 2:
        return pixels.copy() if pixels.dtype == np.uint8 else normalize_intensity(pixels)
    return np.asarray(image.convert("L"))


def gaussian_kernel(size: int, sigma_scale: float = 1.0) -> np.ndarray:
    """Return a normalized Gaussian kernel, preserving binomial weights at default strength."""
    if size not in GAUSSIAN_KERNEL_SIZES:
        raise ValueError("高斯卷积核仅支持 3×3、4×4、5×5、7×7、9×9 或 11×11。")
    row = np.array([math.comb(size - 1, index) for index in range(size)], dtype=float)
    if math.isclose(sigma_scale, 1.0, abs_tol=1e-9):
        kernel = np.outer(row, row)
        return kernel / kernel.sum()
    base_sigma = 0.5 + 0.175 * (size - 1)
    sigma = base_sigma * float(np.clip(sigma_scale, GAUSSIAN_SIGMA_SCALE_MIN, GAUSSIAN_SIGMA_SCALE_MAX))
    positions = np.arange(size, dtype=float) - (size - 1) / 2
    row = np.exp(-(positions**2) / (2 * sigma**2))
    kernel = np.outer(row, row)
    return kernel / kernel.sum()


def gaussian_kernel_preview(size: int, sigma_scale: float = 1.0) -> str:
    """Format the selected integer convolution weights for the compact UI preview."""
    if math.isclose(sigma_scale, 1.0, abs_tol=1e-9):
        row = [math.comb(size - 1, index) for index in range(size)]
        denominator = sum(row) ** 2
        lines = ["  ".join(f"{left * right:>2}" for right in row) for left in row]
        return f"{size}×{size} 核（标准 ÷{denominator}）\n" + "\n".join(lines)
    kernel = gaussian_kernel(size, sigma_scale)
    lines = ["  ".join(f"{weight:.3f}" for weight in row) for row in kernel]
    return f"{size}×{size} 核（σ×{sigma_scale:.2f}）\n" + "\n".join(lines)


def mean_kernel_preview(size: int) -> str:
    """Format an equal-weight mean-blur kernel for the compact UI preview."""
    value = 1.0 / (size * size)
    lines = ["  ".join(f"{value:.3f}" for _column in range(size)) for _row in range(size)]
    return f"{size}×{size} 均值核（每项 ÷{size * size}）\n" + "\n".join(lines)


def gaussian_convolve(image: np.ndarray, size: int, sigma_scale: float = 1.0) -> np.ndarray:
    """Apply an edge-preserving-size two-dimensional Gaussian convolution."""
    top_pad, bottom_pad = size // 2, size - 1 - size // 2
    padded = np.pad(image.astype(float), ((top_pad, bottom_pad), (top_pad, bottom_pad)), mode="edge")
    convolved = np.zeros(image.shape, dtype=float)
    for row, weights in enumerate(gaussian_kernel(size, sigma_scale)):
        for column, weight in enumerate(weights):
            convolved += weight * padded[row : row + image.shape[0], column : column + image.shape[1]]
    return np.clip(convolved, 0, 255).astype(np.uint8)


def mean_convolve(image: np.ndarray, size: int) -> np.ndarray:
    """Apply an equal-weight mean blur with the selected square kernel size."""
    top_pad, bottom_pad = size // 2, size - 1 - size // 2
    padded = np.pad(image.astype(float), ((top_pad, bottom_pad), (top_pad, bottom_pad)), mode="edge")
    integral = np.pad(padded, ((1, 0), (1, 0))).cumsum(axis=0).cumsum(axis=1)
    summed = integral[size:, size:] - integral[:-size, size:] - integral[size:, :-size] + integral[:-size, :-size]
    return np.clip(summed / (size * size), 0, 255).astype(np.uint8)


def preprocess_image(
    image: np.ndarray,
    normalize: bool = True,
    gaussian_denoise: bool = True,
    gaussian_size: int = 3,
    gaussian_sigma_scale: float = 1.0,
    blur_method: str = BLUR_METHOD_GAUSSIAN,
    *,
    background_degree: int | None = None,
) -> np.ndarray:
    """Build the selected display and measurement image from raw grayscale data.

    ``background_degree`` (1 or 2) enables the low-order additive background fit
    before normalization; ``None`` (the default) disables it, preserving the
    historical byte-identical ``preprocess_image`` behaviour for legacy callers.
    The background is fitted once from the raw working pixels and never
    accumulated onto a previously corrected image.
    """
    if background_degree is not None:
        image = fit_additive_background(image, degree=background_degree).corrected_image
    processed = normalize_intensity(image) if normalize else image.copy()
    if not gaussian_denoise:
        if background_degree is not None and processed.dtype != np.uint8:
            # A background-corrected non-normalized image is still floating point;
            # clip/downcast once so the final processed image is always uint8.
            return np.clip(processed, 0, 255).astype(np.uint8)
        return processed
    if blur_method == BLUR_METHOD_MEAN:
        return mean_convolve(processed, gaussian_size)
    return gaussian_convolve(processed, gaussian_size, gaussian_sigma_scale)


def normalize_and_denoise(image: np.ndarray) -> np.ndarray:
    """Keep the former public helper available with the new 3×3 default."""
    return preprocess_image(image, normalize=True, gaussian_denoise=True, gaussian_size=3)

def fft_display_intensity(power: np.ndarray) -> np.ndarray:
    """Render a power spectrum for viewing without altering its saved values."""
    log_power = np.log1p(power.astype(float))
    low, high = np.percentile(log_power, (1.0, 99.8))
    if high <= low:
        return np.zeros(power.shape, dtype=np.uint8)
    return np.clip((log_power - low) * 255.0 / (high - low), 0, 255).astype(np.uint8)


def fft_phase_rgb(phase_radians: np.ndarray) -> np.ndarray:
    """Use a cyclic hue scale so -π and +π meet without a false discontinuity."""
    hue = (phase_radians.astype(float) + math.pi) / (2 * math.pi)
    hue = np.mod(hue, 1.0)
    sector = hue * 6.0
    chroma = np.full(phase_radians.shape, 0.88)
    secondary = chroma * (1.0 - np.abs(np.mod(sector, 2.0) - 1.0))
    zeros = np.zeros_like(chroma)
    red = np.select(
        (sector < 1, sector < 2, sector < 3, sector < 4, sector < 5),
        (chroma, secondary, zeros, zeros, secondary),
        default=chroma,
    )
    green = np.select(
        (sector < 1, sector < 2, sector < 3, sector < 4, sector < 5),
        (secondary, chroma, chroma, secondary, zeros),
        default=zeros,
    )
    blue = np.select(
        (sector < 1, sector < 2, sector < 3, sector < 4, sector < 5),
        (zeros, zeros, secondary, chroma, chroma),
        default=secondary,
    )
    base = 0.10
    return np.dstack((red + base, green + base, blue + base)).clip(0, 1)


def fft_line_chart_rgb(
    x_values: np.ndarray,
    series: tuple[tuple[np.ndarray, str, str], ...],
    *,
    title: str,
    x_label: str,
    y_label: str,
    size: tuple[int, int] = FFT_COORDINATE_VIEW_SIZE,
    full_range: bool = False,
    marker_x: float | None = None,
) -> np.ndarray:
    """Draw a compact coordinate line chart using only Pillow."""
    view_width, view_height = size
    canvas = Image.new("RGB", size, "#181818")
    draw = ImageDraw.Draw(canvas)
    foreground = "#d9d9d9"
    grid = "#4a4a4a"
    left, top, right, bottom = 43, 24, view_width - 12, view_height - 34
    all_values = np.concatenate([values.ravel() for values, _label, _color in series])
    percentiles = (0, 100) if full_range else (1, 99)
    low, high = np.percentile(all_values[np.isfinite(all_values)], percentiles)
    if high <= low:
        high = low + 1.0
    x_low, x_high = float(x_values[0]), float(x_values[-1])
    if math.isclose(x_low, x_high):
        x_high = x_low + 1.0
    for fraction in (0.0, 0.5, 1.0):
        x = round(left + (right - left) * fraction)
        y = round(top + (bottom - top) * fraction)
        draw.line((x, top, x, bottom), fill=grid)
        draw.line((left, y, right, y), fill=grid)
    draw.rectangle((left, top, right, bottom), outline=foreground)
    if marker_x is not None and x_low <= marker_x <= x_high:
        marker = round(left + (right - left) * (marker_x - x_low) / (x_high - x_low))
        draw.line((marker, top, marker, bottom), fill="#ffb45e", width=2)
    for series_index, (values, label, color) in enumerate(series):
        points = []
        for index, value in enumerate(values):
            if not np.isfinite(value):
                if len(points) >= 2:
                    draw.line(points, fill=color, width=2)
                points = []
                continue
            x = left + (float(x_values[index]) - x_low) * (right - left) / (x_high - x_low)
            y = bottom - (float(value) - low) * (bottom - top) / (high - low)
            points.append((round(x), round(np.clip(y, top, bottom))))
        if len(points) >= 2:
            draw.line(points, fill=color, width=2)
        draw.text((left + 5, top + 4 + series_index * 12), label, fill=color)
    if full_range:
        draw.text(((left + right) // 2, bottom + 3), x_label, fill=foreground)
        draw.text((left + 80, 5), y_label, fill=foreground)
    else:
        draw.text((right - 20, bottom + 3), x_label, fill=foreground)
        draw.text((4, top - 1), y_label, fill=foreground)
    draw.text((left, bottom + 3), f"{x_values[0]:.2g}", fill="#aaaaaa")
    draw.text((right - 31, bottom + 3), f"{x_values[-1]:.2g}", fill="#aaaaaa")
    draw.text((left + 3, bottom - 10), f"{low:.2g}", fill="#aaaaaa")
    draw.text((left + 3, top + 2), f"{high:.2g}", fill="#aaaaaa")
    draw.text((left, 5), title, fill=foreground)
    return np.asarray(canvas, dtype=np.uint8)


def fft_3d_spectrum_rgb(
    intensity: np.ndarray,
    keep_mask: np.ndarray,
    *,
    size: tuple[int, int] = FFT_COORDINATE_VIEW_SIZE,
) -> np.ndarray:
    """Render a perspective wireframe of the 2D frequency power spectrum."""
    width, height = size
    canvas = Image.new("RGB", size, "#181818")
    draw = ImageDraw.Draw(canvas)
    foreground = "#d9d9d9"
    grid = "#4a4a4a"
    log_intensity = np.log1p(intensity.astype(float)).copy()
    log_intensity[~keep_mask] = 0.0
    low, high = np.percentile(log_intensity, (5.0, 99.0))
    if high <= low:
        high = low + 1.0

    origin = (48, height - 31)
    x_end = (width - 22, height - 31)
    y_end = (111, 46)
    z_end = (48, 18)
    draw.line((origin, x_end), fill=foreground, width=1)
    draw.line((origin, y_end), fill=foreground, width=1)
    draw.line((origin, z_end), fill=foreground, width=1)
    for fraction in (0.25, 0.5, 0.75, 1.0):
        draw.line(
            (origin[0] + (x_end[0] - origin[0]) * fraction, origin[1], y_end[0] + (x_end[0] - origin[0]) * fraction, y_end[1]),
            fill=grid,
        )
    palette = ("#56d3ff", "#ffcd57", "#7ce38b", "#ee8ccd", "#b995ff", "#ff906b")
    row_indices = np.linspace(0, intensity.shape[0] - 1, 13, dtype=int)
    column_indices = np.linspace(0, intensity.shape[1] - 1, min(64, intensity.shape[1]), dtype=int)
    for row_order, row in enumerate(row_indices):
        points = []
        y_fraction = row_order / max(1, len(row_indices) - 1)
        for column_order, column in enumerate(column_indices):
            x_fraction = column_order / max(1, len(column_indices) - 1)
            z_fraction = np.clip((log_intensity[row, column] - low) / (high - low), 0.0, 1.0)
            x = origin[0] + (x_end[0] - origin[0]) * x_fraction + (y_end[0] - origin[0]) * y_fraction
            y = origin[1] + (y_end[1] - origin[1]) * y_fraction - (origin[1] - z_end[1]) * z_fraction
            points.append((round(x), round(y)))
        draw.line(points, fill=palette[row_order % len(palette)], width=1)
    draw.text((width - 28, height - 25), "fx", fill=foreground)
    draw.text((y_end[0] - 8, y_end[1] - 15), "fy", fill=foreground)
    draw.text((z_end[0] - 25, z_end[1] - 4), "log I", fill=foreground)
    draw.text((52, 4), "三维频谱曲面", fill=foreground)
    return np.asarray(canvas, dtype=np.uint8)


def analyze_fft_2d(
    image: np.ndarray,
    pixel_size_nm: float | None = None,
    window_name: str = FFT_WINDOW_HANN,
    roi_bounds_px: tuple[int, int, int, int] | None = None,
) -> FFTAnalysisResult:
    """Calculate a centered FFT, retaining its physical coordinate axes and phase."""
    if image.ndim != 2:
        raise ValueError("二维 FFT 只支持灰度图像。")
    height, width = image.shape
    if height < FFT_MIN_SIDE_PX or width < FFT_MIN_SIDE_PX:
        raise ValueError(f"FFT 区域至少需要 {FFT_MIN_SIDE_PX} × {FFT_MIN_SIDE_PX} px。")
    reconstruction_coefficients = np.fft.fftshift(np.fft.fft2(image.astype(float)))
    source = image.astype(float)
    source -= np.mean(source)
    if window_name == FFT_WINDOW_HANN:
        window = np.outer(np.hanning(height), np.hanning(width))
        source *= window
    elif window_name != FFT_WINDOW_NONE:
        raise ValueError("未知的 FFT 窗函数。")
    shifted = np.fft.fftshift(np.fft.fft2(source))
    magnitude = np.abs(shifted)
    intensity = magnitude**2
    phase = np.angle(shifted)
    spacing = pixel_size_nm if pixel_size_nm is not None and pixel_size_nm > 0 else 1.0
    coordinate_unit = "cycles/nm" if pixel_size_nm is not None and pixel_size_nm > 0 else "cycles/pixel"
    frequencies_x = np.fft.fftshift(np.fft.fftfreq(width, d=spacing))
    frequencies_y = np.fft.fftshift(np.fft.fftfreq(height, d=spacing))
    phase_rgb = (fft_phase_rgb(phase) * 255.0).round().clip(0, 255).astype(np.uint8)
    return FFTAnalysisResult(
        frequencies_x=frequencies_x,
        frequencies_y=frequencies_y,
        magnitude=magnitude,
        intensity=intensity,
        phase_radians=phase,
        source_image=image.copy(),
        reconstruction_coefficients=reconstruction_coefficients,
        frequency_keep_mask=np.ones(image.shape, dtype=bool),
        spectrum_display=fft_display_intensity(intensity),
        phase_display=phase_rgb,
        reconstructed_image=None,
        reconstruction_display=None,
        roi_bounds_px=roi_bounds_px or (0, 0, width, height),
        source_shape_px=(height, width),
        coordinate_unit=coordinate_unit,
        window_name=window_name,
    )


def fft_conjugate_index(index: int, length: int) -> int:
    """Return the fftshifted index for the negative of one frequency bin."""
    return (-index) % length if length % 2 == 0 else (length - 1 - index) % length


def inverse_masked_fft(result: FFTAnalysisResult) -> np.ndarray:
    """Invert the unwindowed source FFT after a conjugate-symmetric mask is applied."""
    filtered = result.reconstruction_coefficients * result.frequency_keep_mask
    reconstructed = np.fft.ifft2(np.fft.ifftshift(filtered))
    return reconstructed.real


def fft_reconstruction_display(image: np.ndarray) -> np.ndarray:
    """Return a PNG-ready view while retaining float reconstruction values separately."""
    return np.clip(np.rint(image), 0, 255).astype(np.uint8)


def remove_bottom_information_bar(image: np.ndarray) -> tuple[np.ndarray, int]:
    """Crop a sustained dark SEM instrument-information bar from the image bottom."""
    height = image.shape[0]
    start = int(height * INFO_BAR_SEARCH_START)
    if height - start < INFO_BAR_MIN_HEIGHT_PX:
        return image, 0
    row_means = image.astype(float).mean(axis=1)
    for row in range(start, height - INFO_BAR_MIN_HEIGHT_PX):
        preceding = row_means[max(0, row - 40) : row]
        following = row_means[row : row + INFO_BAR_MIN_HEIGHT_PX]
        if len(preceding) and np.median(following) < np.median(preceding) - 25.0:
            return image[:row].copy(), height - row
    return image, 0


def rotate_grayscale_image(image: np.ndarray, angle_degrees: float) -> np.ndarray:
    """Rotate a grayscale image without changing its pixel dimensions."""
    fill = int(np.median(image))
    rotated = Image.fromarray(image).rotate(
        angle_degrees,
        resample=Image.Resampling.BICUBIC,
        expand=False,
        fillcolor=fill,
    )
    return np.asarray(rotated)


def rotate_points_about_center(
    points: list[tuple[float, float]],
    angle_degrees: float,
    width: int,
    height: int,
) -> list[tuple[float, float]]:
    """Rotate image-coordinate points the same way PIL rotates same-size images."""
    if not points or abs(angle_degrees) < 1e-12:
        return points
    angle = math.radians(angle_degrees)
    cos_a = math.cos(angle)
    sin_a = math.sin(angle)
    center_x = (width - 1) / 2
    center_y = (height - 1) / 2
    rotated_points = []
    for x, y in points:
        dx = x - center_x
        dy = y - center_y
        rotated_points.append((center_x + dx * cos_a + dy * sin_a, center_y - dx * sin_a + dy * cos_a))
    return rotated_points


def estimate_line_tilt_degrees(image: np.ndarray) -> float:
    """Estimate the signed deviation of the dominant line direction from vertical.

    The local image gradient is normal to a line edge.  The structure tensor
    aggregates all strong gradients in an ROI, producing a robust orientation
    modulo 180° even though the two line edges have opposite contrast signs.
    """
    image_float = image.astype(float)
    gradient_y, gradient_x = np.gradient(image_float)
    tensor_xx = float(np.sum(gradient_x * gradient_x))
    tensor_yy = float(np.sum(gradient_y * gradient_y))
    tensor_xy = float(np.sum(gradient_x * gradient_y))
    if tensor_xx + tensor_yy < 1e-9:
        raise ValueError("选区对比度不足，无法识别线条倾角。")
    normal_angle = 0.5 * math.atan2(2 * tensor_xy, tensor_xx - tensor_yy)
    return math.degrees(normal_angle)


def find_structure_tensor_rotation(image: np.ndarray) -> float:
    """Coarse structure-tensor rotation estimate to vertical (original algorithm).

    Kept verbatim as the first stage: a 1° coarse search (on a <=360 px preview)
    around ±45°, then a 0.1° fine search around the coarse best.  Its resolution
    (±0.1°) is what the projection refinement starts from; it is not accuracy.
    """
    height, width = image.shape
    scale = min(1.0, 360.0 / max(height, width))
    if scale < 1.0:
        preview = np.asarray(
            Image.fromarray(image).resize((round(width * scale), round(height * scale)), Image.Resampling.BILINEAR)
        )
    else:
        preview = image

    def score(candidate_image: np.ndarray, angle: float) -> float:
        rotated = rotate_grayscale_image(candidate_image, angle)
        border = max(4, int(min(rotated.shape) * 0.08))
        interior = rotated[border:-border, border:-border]
        return abs(estimate_line_tilt_degrees(interior))

    coarse_angles = np.arange(-45.0, 46.0, 1.0)
    coarse_best = min(coarse_angles, key=lambda angle: score(preview, angle))
    fine_angles = np.arange(coarse_best - 3.0, coarse_best + 3.01, 0.1)
    return float(min(fine_angles, key=lambda angle: score(image, angle)))


def estimate_rotation_to_vertical(image: np.ndarray) -> ProjectionTiltResult:
    """Two-stage rotation estimate: coarse structure tensor, then projection refine.

    The coarse angle comes from :func:`find_structure_tensor_rotation`; the
    real :func:`refine_projection_tilt` (from ``projection_tilt``) then searches
    a small residual around it.  ``correction_degrees`` is the refinement when
    it accepts, and the coarse angle unchanged (with the concrete reason) when
    it refuses.  No contrast in the ROI still raises a friendly ``ValueError``.
    """
    initial = find_structure_tensor_rotation(image)
    return refine_projection_tilt(image, initial)


def describe_tilt_estimate(estimate: ProjectionTiltResult) -> str:
    """One-line, UI-facing summary of a two-stage tilt estimate.

    A refined estimate is only described by its angles, never by the search
    step or a claimed accuracy.  A refused estimate keeps the coarse angle and
    states the concrete reason.
    """
    initial = f"{estimate.initial_degrees:+.3f}"
    if estimate.refined:
        return (f"初估 {initial}° → 精修 {estimate.correction_degrees:+.3f}°"
                f"（{estimate.peak_count} 条亮带）")
    return f"保留初估 {initial}°：{estimate.reason}"


def find_rotation_to_vertical(image: np.ndarray) -> float:
    """Public float wrapper: rotation (degrees) that makes the ROI direction vertical."""
    return float(estimate_rotation_to_vertical(image).correction_degrees)


def row_boxes_overlap(box: tuple[float, float, float, float],
                      others: list[tuple[float, float, float, float]], gap: float) -> bool:
    """True when a real 2D text bbox overlaps (with ``gap`` px) any already occupied text bbox."""
    left, top, right, bottom = box
    return any(not (right < other_left - gap or left > other_right + gap
                    or bottom < other_top - gap or top > other_bottom + gap)
               for other_left, other_top, other_right, other_bottom in others)


def acquire_single_instance_lock():
    """Return an exclusive lock handle, or None when another app is active."""
    handle = open(LOCK_PATH, "w", encoding="utf-8")
    try:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close()
        return None
    return handle


def show_already_running_message() -> None:
    """Show a concise macOS dialog without creating a persistent second window."""
    root = tk.Tk()
    root.withdraw()
    messagebox.showinfo("SEM LER / LWR", "测量窗口已打开；请使用现有窗口。")
    root.destroy()


def rolling_median(trace: np.ndarray, window: int = 9) -> np.ndarray:
    """Return a short local-median baseline without an extra SciPy dependency."""
    radius = window // 2
    padded = np.pad(trace, (radius, radius), mode="edge")
    return np.array([np.median(padded[index : index + window]) for index in range(len(trace))])


def replace_outliers(trace: np.ndarray, max_jump_px: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    """Replace isolated trace failures without smoothing genuine roughness."""
    observed = np.isfinite(trace)
    if not observed.any():
        return np.zeros_like(trace), np.zeros(trace.shape, dtype=bool)
    indices = np.arange(len(trace))
    filled = np.interp(indices, indices[observed], trace[observed])
    baseline = rolling_median(filled, window=9)
    valid = observed & (np.abs(filled - baseline) <= max_jump_px)
    repaired = filled.copy()
    repaired[~valid] = baseline[~valid]
    return repaired, valid


def analyze_roi(
    image: np.ndarray,
    pixel_size_nm: float,
    max_jump_px: float = 12.0,
    detector: str = EDGE_DETECTOR_ERA,
    **_ignored: object,
) -> AnalysisResult:
    """Calculate standard RMS LER and LWR for one vertical SEM line via unified localization.

    Discovery finds one physical line and its two single-edge ROIs automatically, then
    each edge is fitted with the unified grayscale-profile (ERA) method and paired on
    common global rows.  A linear baseline is removed from each edge (LER), while only
    the average width is removed from the width trace (LWR).  This follows the
    NIST/CD-SEM convention: LER uses N-2 degrees of freedom and LWR uses N-1.
    """
    if pixel_size_nm <= 0:
        raise ValueError("像素尺寸必须大于 0 nm/pixel。")
    height, width = image.shape
    if width < MIN_ROI_WIDTH or height < MIN_ROI_HEIGHT:
        raise ValueError("分析区域过小；请至少包含 80 个沿线方向的像素。")

    sample = _discover_single_line_sample(image)
    left_edge = analyze_single_edge_era(
        image, sample.left_roi_bounds_px, pixel_size_nm,
        ERA_DEFAULT_POLYNOMIAL_DEGREE, ERA_POLARITY_AUTO, max_jump_px,
    )
    right_edge = analyze_single_edge_era(
        image, sample.right_roi_bounds_px, pixel_size_nm,
        ERA_DEFAULT_POLYNOMIAL_DEGREE, ERA_POLARITY_AUTO, max_jump_px,
    )
    result = pair_single_edges(left_edge, right_edge, pixel_size_nm)
    result.localization_method = LINE_LOCALIZATION_UNIFIED
    return result


def _discover_single_line_sample(image: np.ndarray) -> EraLineSample:
    """Discover one bright or dark line and return its editable single-edge ROIs."""
    samples = automatic_era_line_samples(image, bright_lines=True)
    if not samples:
        samples = automatic_era_line_samples(image, bright_lines=False)
    if not samples:
        raise ValueError("未识别到可分析的线条；请确认图像包含一条近竖直的亮/暗线。")
    return samples[0]


def automatic_era_line_samples(
    image: np.ndarray,
    bright_lines: bool = True,
    origin_px: tuple[int, int] = (0, 0),
) -> list[EraLineSample]:
    """Turn detected line bands into editable single-edge ROIs in working coordinates."""
    samples = []
    offset_x, offset_y = origin_px
    for candidate in detect_line_candidates(image, bright_lines, MIN_ERA_ROI_WIDTH, MIN_ERA_ROI_HEIGHT):
        bounds = [
            (left + offset_x, top + offset_y, right + offset_x, bottom + offset_y)
            for left, top, right, bottom in (candidate.left_roi_bounds_px, candidate.right_roi_bounds_px)
        ]
        samples.append(EraLineSample(
            left_roi_bounds_px=bounds[0],
            right_roi_bounds_px=bounds[1],
            selection_source="automatic",
            line_polarity="bright" if bright_lines else "dark",
            recognition_support_fraction=candidate.support_fraction,
        ))
    return samples


def periodic_line_samples(
    image: np.ndarray,
    settings: PeriodicLineSettings,
    origin_px: tuple[int, int] = (0, 0),
    bands: list[BrightBandCandidate] | None = None,
) -> list[EraLineSample]:
    """Pair adjacent bright boundaries according to a user-labeled periodic interval."""
    if settings.left_definition not in PERIODIC_POSITION_LABELS.values() or settings.right_definition not in PERIODIC_POSITION_LABELS.values():
        raise ValueError("亮带取点只能选择中心、左侧或右侧。")
    bands = detect_bright_bands(image) if bands is None else bands
    pairs = select_periodic_pairs(bands, settings.reference_interval, settings.reference_kind, settings.target_kind)
    offset_x, offset_y = origin_px
    samples = []
    for first, second in pairs:
        bounds = [
            (left + offset_x, top + offset_y, right + offset_x, bottom + offset_y)
            for left, top, right, bottom in (bands[first].roi_bounds_px, bands[second].roi_bounds_px)
        ]
        samples.append(EraLineSample(
            left_roi_bounds_px=bounds[0], right_roi_bounds_px=bounds[1],
            selection_source="automatic", edge_profile_kind="bright_band",
            recognition_support_fraction=min(bands[first].support_fraction, bands[second].support_fraction),
            left_position_definition=settings.left_definition,
            right_position_definition=settings.right_definition,
            target_kind=settings.target_kind, interval_index=first + 1,
            reference_interval=settings.reference_interval, reference_kind=settings.reference_kind,
            left_reference_band_px=(bands[first].left_half_px + offset_x, bands[first].right_half_px + offset_x),
            right_reference_band_px=(bands[second].left_half_px + offset_x, bands[second].right_half_px + offset_x),
        ))
    return samples


def reference_bright_band(image: np.ndarray, bounds: tuple[int, int, int, int]) -> tuple[float, float]:
    """Resolve a deliberately adjusted band once, before fitting any scanline."""
    left, top, right, bottom = bounds
    profile = np.median(image[top:bottom, left:right].astype(float), axis=0)
    reference = (bright_band_position(profile, "left") + left, bright_band_position(profile, "right") + left)
    if not all(math.isfinite(value) for value in reference):
        raise ValueError("选区未包含一条完整、明确的亮带；请调整选区。")
    return reference


def analyze_bright_band_edge(
    image: np.ndarray,
    roi_bounds_px: tuple[int, int, int, int],
    pixel_size_nm: float,
    definition: str = "center",
    max_jump_px: float = 12.0,
    reference_band_px: tuple[float, float] | None = None,
    degree: int | None = None,
) -> SingleEdgeResult:
    """Measure a bright boundary at its left/right half-height or their midpoint.

    Final localization now goes through ``line_localization.localize_bright_band_edge``:
    each flank is its own local-dark-baseline polynomial half-height (degree
    2/3/4, default 3), with independent left/right/center definitions and the
    bounded neighbor-guided recovery pass.  The legacy adjacent-pixel linear
    ``bright_band_position`` is retained only as the coarse discovery/reference
    helper, never as final localization.

    ``degree`` is the user-selected 2/3/4 flank polynomial degree; when omitted,
    ``degree`` falls back to the default (``era_polynomial_degree_default()``)
    to keep direct legacy callers working unchanged.
    """
    if not math.isfinite(pixel_size_nm) or pixel_size_nm <= 0:
        raise ValueError("像素尺寸必须为大于 0 的有限数值。")
    if definition not in PERIODIC_POSITION_LABELS.values():
        raise ValueError("亮带取点只能选择中心、左侧或右侧。")
    if degree is None:
        degree = era_polynomial_degree_default()
    if int(degree) not in (2, 3, 4):
        raise ValueError("统一拟合仅支持 2、3 或 4 次多项式。")
    degree = int(degree)
    left, top, right, bottom = roi_bounds_px
    if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
        raise ValueError("亮带 ROI 超出图像范围。")
    region = image[top:bottom, left:right]
    if region.shape[0] < MIN_ERA_ROI_HEIGHT or region.shape[1] < MIN_BRIGHT_BAND_ROI_WIDTH:
        raise ValueError("亮带 ROI 至少需要 5 px 宽、80 px 高，并包含两侧局部暗背景。")
    if reference_band_px is None:
        reference_band_px = reference_bright_band(image, roi_bounds_px)
    reference_local = (reference_band_px[0] - left, reference_band_px[1] - left)
    diag = localize_bright_band_edge(
        region, roi_bounds_px, definition, reference_local,
        max_jump_px=max_jump_px, polynomial_degree=degree,
    )
    return _single_edge_result_from_diag(diag, left, top, pixel_size_nm, f"bright_band_{definition}")


def era_polynomial_degree_default() -> int:
    """Module-level default bright-band/transition degree used by the localization
    core.  ``analyze_sample_edge`` still routes the user-selected degree through
    its ``degree`` argument, so this is a fallback for direct callers."""
    return DEFAULT_LOCALIZATION_DEGREE


def _single_edge_result_from_diag(
    diag: object,
    left: int,
    top: int,
    pixel_size_nm: float,
    polarity_label: str,
) -> SingleEdgeResult:
    """Build a ``SingleEdgeResult`` strictly from a localization diag's valid rows.

    Global x is the local final position + ROI left, global y is the local row +
    ROI top.  The valid-row gate (``valid_row_threshold``) is enforced here so a
    side that falls short raises ``LocalizationFailure`` carrying the full diag
    instead of silently producing a short metrology trace.
    """
    valid_local_rows = diag.valid_local_rows()
    valid_positions = diag.valid_positions()
    if len(valid_local_rows) < valid_row_threshold(diag.height):
        raise LocalizationFailure(
            "有效拟合点不足（首轮 + 恢复后仍低于门限）；请检查是否完整包含单条边及其过渡。",
            diagnostics=diag,
        )
    rows = valid_local_rows + top
    positions = valid_positions + left
    baseline = np.polyval(np.polyfit(rows, positions, 1), rows)
    residuals = (positions - baseline) * pixel_size_nm
    return SingleEdgeResult(
        rows_px=rows,
        edge_px=positions,
        residual_nm=residuals,
        ler_sigma_nm=math.sqrt(float(np.dot(residuals, residuals)) / (len(rows) - 2)),
        rejected_rows=int(diag.height - len(valid_local_rows)),
        roi_bounds_px=tuple(diag.roi_bounds_px),
        polarity=polarity_label,
        polynomial_degree=int(diag.fit_degree),
        diagnostics=diag,
        extra_metadata={"fit_degree": int(diag.fit_degree), "definition": diag.position_definition},
    )


def single_edge_segments(edge: SingleEdgeResult, split_missing_rows: bool = False) -> list[np.ndarray]:
    """Keep rejected periodic scanlines visibly absent from canvas and exports."""
    points = np.column_stack((edge.edge_px, edge.rows_px))
    cuts = np.flatnonzero(np.diff(edge.rows_px) > 1) + 1 if split_missing_rows else []
    return [segment for segment in np.split(points, cuts) if len(segment) >= 2]


def analyze_sample_edge(
    image: np.ndarray, bounds: tuple[int, int, int, int], pixel_size: float,
    method: str = EDGE_DETECTOR_ERA, *, bright_band: bool = False, definition: str = "center",
    reference_band: tuple[float, float] | None = None, degree: int = 3,
    polarity: str = ERA_POLARITY_AUTO, max_jump: float = 12.0,
    row_mask: np.ndarray | None = None, **_legacy: object,
) -> SingleEdgeResult:
    """Locate a directed trajectory strictly inside one confirmed edge rectangle.

    统一灰度剖面定位：实体亮/暗线走 ERA 差分质心多项式半高（analyze_single_edge_era），
    周期槽/平台走亮带两独立局部基线半高拟合（analyze_bright_band_edge）。旧检测器
    （Scharr/Canny/拉普拉斯/独立半高插值）已移除，传入旧方法字符串一律拒绝。
    """
    if not math.isfinite(pixel_size) or pixel_size <= 0:
        raise ValueError("像素尺寸必须为大于 0 的有限数值。")
    if method not in (EDGE_DETECTOR_ERA, LINE_LOCALIZATION_UNIFIED):
        raise ValueError("线条定位已统一为灰度剖面定位；不再支持 Scharr、Canny、拉普拉斯或独立半高插值。")
    if degree not in (2, 3, 4):
        raise ValueError("统一拟合仅支持 2、3 或 4 次多项式。")
    if bright_band and definition not in PERIODIC_POSITION_LABELS.values():
        raise ValueError("亮带取点只能选择中心、左侧或右侧。")
    if bright_band:
        return analyze_bright_band_edge(
            image, bounds, pixel_size, definition, max_jump, reference_band, degree,
        )
    return analyze_single_edge_era(image, bounds, pixel_size, degree, polarity, max_jump, row_mask)


def automatic_era_row_mask(
    image: np.ndarray,
    roi_bounds_px: tuple[int, int, int, int],
    polarity: str,
) -> np.ndarray:
    """Exclude contrast-free rows from automatic fits without filtering measurement pixels."""
    left, top, right, bottom = roi_bounds_px
    region = image[top:bottom, left:right].astype(float)
    flank = max(2, min(8, region.shape[1] // 4))
    sign = 1 if polarity == ERA_POLARITY_RISING else -1
    contrast = sign * (np.median(region[:, -flank:], axis=1) - np.median(region[:, :flank], axis=1))
    typical_contrast = max(0.0, float(np.percentile(contrast, 75)))
    noise = np.median(np.abs(np.diff(region, axis=1)), axis=1) / 0.9538725524
    return contrast > np.maximum(3.0 * noise, max(1e-9, 0.2 * typical_contrast))


def era_polarity_sign(image: np.ndarray, polarity: str) -> tuple[int, str]:
    """Resolve the expected intensity transition of one manually selected edge ROI."""
    if polarity == ERA_POLARITY_RISING:
        return 1, polarity
    if polarity == ERA_POLARITY_FALLING:
        return -1, polarity
    profile_difference = np.diff(np.median(image.astype(float), axis=0))
    if not len(profile_difference) or np.max(np.abs(profile_difference)) <= 1e-12:
        raise ValueError("单边 ROI 的灰度变化不足，无法判断边缘方向。")
    sign = 1 if abs(float(np.max(profile_difference))) >= abs(float(np.min(profile_difference))) else -1
    return sign, ERA_POLARITY_RISING if sign > 0 else ERA_POLARITY_FALLING


def era_edge_position(
    profile: np.ndarray,
    reference_x: float,
    polarity_sign: int,
    polynomial_degree: int,
) -> float:
    """Fit one scanline transition and return its normalized 0.5 crossing in pixels.

    Thin compatibility wrapper over the unified core
    ``line_localization.transition_row_position`` so the legacy single-edge helper
    shares the exact same gates (noise/low-contrast/ambiguous-double-step) and fit
    as ``analyze_single_edge_era``.  Returns ``float("nan")`` for any non-ok reason,
    preserving the old None-free scalar contract.
    """
    position, _reason = transition_row_position(
        profile, reference_x, polarity_sign, polynomial_degree
    )
    return position


def analyze_single_edge_era(
    image: np.ndarray,
    roi_bounds_px: tuple[int, int, int, int],
    pixel_size_nm: float,
    polynomial_degree: int = ERA_DEFAULT_POLYNOMIAL_DEGREE,
    polarity: str = ERA_POLARITY_AUTO,
    max_jump_px: float = 12.0,
    valid_rows_mask: np.ndarray | None = None,
) -> SingleEdgeResult:
    """Independently locate one SEM edge with an ERA-style profile fit.

    The input image is already the application's selected preprocessed image.  This
    method deliberately applies no additional spatial filter or image smoothing.
    """
    if pixel_size_nm <= 0:
        raise ValueError("像素尺寸必须大于 0 nm/pixel。")
    if polynomial_degree not in (2, 3, 4):
        raise ValueError("单边拟合仅支持 2、3 或 4 次多项式。")
    left, top, right, bottom = roi_bounds_px
    roi = image[top:bottom, left:right]
    height, width = roi.shape
    if width < MIN_ERA_ROI_WIDTH or height < MIN_ERA_ROI_HEIGHT:
        raise ValueError("单边 ROI 过小；请至少包含 80 个沿线方向像素和约 12 px 横向灰度过渡区域。")
    if valid_rows_mask is None:
        valid_rows_mask = np.ones(height, dtype=bool)
    if not isinstance(valid_rows_mask, np.ndarray) or valid_rows_mask.shape != (height,) or valid_rows_mask.dtype != np.bool_:
        raise ValueError("有效行掩膜必须与单边 ROI 的高度一致，且为布尔数组。")
    if not valid_rows_mask.any():
        raise ValueError("单边 ROI 没有具有足够亮暗对比的扫描行。")
    polarity_sign, resolved_polarity = era_polarity_sign(roi, polarity)
    reference_difference = polarity_sign * np.diff(np.median(roi[valid_rows_mask].astype(float), axis=0))
    reference_x = float(np.argmax(reference_difference) + 0.5)
    diag = localize_transition_edge(
        roi, roi_bounds_px, reference_x, polarity_sign, polynomial_degree,
        resolved_polarity, max_jump_px=max_jump_px, row_mask=valid_rows_mask,
    )
    return _single_edge_result_from_diag(diag, left, top, pixel_size_nm, resolved_polarity)


def pair_single_edges(left_edge: SingleEdgeResult, right_edge: SingleEdgeResult, pixel_size_nm: float) -> AnalysisResult:
    """Pair only user-supplied left/right traces on their common global scanlines."""
    left_values = {int(row): value for row, value in zip(left_edge.rows_px, left_edge.edge_px)}
    right_values = {int(row): value for row, value in zip(right_edge.rows_px, right_edge.edge_px)}
    rows = np.array(sorted(set(left_values).intersection(right_values)), dtype=float)
    left = np.array([left_values[int(row)] for row in rows], dtype=float)
    right = np.array([right_values[int(row)] for row in rows], dtype=float)
    valid = right > left
    rows, left, right = rows[valid], left[valid], right[valid]
    if len(rows) < 30:
        raise ValueError("左右单边 ROI 的共同有效行不足；请检查两边是否属于同一根线。")
    left_fit = np.polyval(np.polyfit(rows, left, 1), rows)
    right_fit = np.polyval(np.polyfit(rows, right, 1), rows)
    left_residual_nm = (left - left_fit) * pixel_size_nm
    right_residual_nm = (right - right_fit) * pixel_size_nm
    width_nm = (right - left) * pixel_size_nm
    width_residual_nm = width_nm - np.mean(width_nm)
    count = len(rows)
    left_sigma = math.sqrt(float(np.dot(left_residual_nm, left_residual_nm)) / (count - 2))
    right_sigma = math.sqrt(float(np.dot(right_residual_nm, right_residual_nm)) / (count - 2))
    lwr_sigma = math.sqrt(float(np.dot(width_residual_nm, width_residual_nm)) / (count - 1))
    correlation = float(np.corrcoef(left_residual_nm, right_residual_nm)[0, 1]) if left_sigma > 0 and right_sigma > 0 else float("nan")
    return AnalysisResult(
        rows_px=rows,
        left_px=left,
        right_px=right,
        left_residual_nm=left_residual_nm,
        right_residual_nm=right_residual_nm,
        width_nm=width_nm,
        width_residual_nm=width_residual_nm,
        mean_width_nm=float(np.mean(width_nm)),
        ler_left_sigma_nm=left_sigma,
        ler_right_sigma_nm=right_sigma,
        lwr_sigma_nm=lwr_sigma,
        total_ler_sigma_nm=math.hypot(left_sigma, right_sigma),
        edge_correlation=correlation,
        pixel_size_nm=pixel_size_nm,
        rejected_rows=left_edge.rejected_rows + right_edge.rejected_rows + int((~valid).sum()),
        edge_detector=EDGE_DETECTOR_ERA,
        edge_kernel_size=0,
        edge_diagonal_weight=float("nan"),
        edge_axial_weight=float("nan"),
        canny_high_threshold=float("nan"),
        canny_threshold_ratio=float("nan"),
        canny_low_threshold=float("nan"),
        canny_normalization_scale=float("nan"),
    )


def aggregate_era_line_results(results: list[AnalysisResult]) -> EraAggregateResult:
    """Pool independently detrended line residuals without averaging sigmas."""
    if not results:
        raise ValueError("请至少完成一根线的左右单边 ROI。")
    left_rss = sum(float(np.dot(result.left_residual_nm, result.left_residual_nm)) for result in results)
    right_rss = sum(float(np.dot(result.right_residual_nm, result.right_residual_nm)) for result in results)
    width_rss = sum(float(np.dot(result.width_residual_nm, result.width_residual_nm)) for result in results)
    left_dof = sum(len(result.rows_px) - 2 for result in results)
    right_dof = sum(len(result.rows_px) - 2 for result in results)
    width_dof = sum(len(result.rows_px) - 1 for result in results)
    left_sigma = math.sqrt(left_rss / left_dof)
    right_sigma = math.sqrt(right_rss / right_dof)
    lwr_sigma = math.sqrt(width_rss / width_dof)
    left_residuals = np.concatenate([result.left_residual_nm for result in results])
    right_residuals = np.concatenate([result.right_residual_nm for result in results])
    correlation = float(np.corrcoef(left_residuals, right_residuals)[0, 1]) if left_sigma > 0 and right_sigma > 0 else float("nan")
    return EraAggregateResult(
        line_count=len(results),
        point_count=sum(len(result.rows_px) for result in results),
        mean_width_nm=float(np.mean([result.mean_width_nm for result in results])),
        ler_left_sigma_nm=left_sigma,
        ler_right_sigma_nm=right_sigma,
        lwr_sigma_nm=lwr_sigma,
        total_ler_sigma_nm=math.hypot(left_sigma, right_sigma),
        edge_correlation=correlation,
    )


def connected_pixel_components(mask: np.ndarray, connectivity: int = 8) -> list[np.ndarray]:
    """Return binary connected components without adding a SciPy dependency."""
    if connectivity not in (4, 8):
        raise ValueError("连通性只能为 4 或 8。")
    height, width = mask.shape
    visited = np.zeros(mask.shape, dtype=bool)
    components = []
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0)) if connectivity == 4 else (
        (-1, -1), (-1, 0), (-1, 1),
        (0, -1), (0, 1),
        (1, -1), (1, 0), (1, 1),
    )
    for start_y, start_x in zip(*np.nonzero(mask)):
        if visited[start_y, start_x]:
            continue
        stack = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        points = []
        while stack:
            y, x = stack.pop()
            points.append((y, x))
            for offset_y, offset_x in offsets:
                neighbor_y, neighbor_x = y + offset_y, x + offset_x
                if (
                    0 <= neighbor_y < height
                    and 0 <= neighbor_x < width
                    and mask[neighbor_y, neighbor_x]
                    and not visited[neighbor_y, neighbor_x]
                ):
                    visited[neighbor_y, neighbor_x] = True
                    stack.append((neighbor_y, neighbor_x))
        components.append(np.asarray(points, dtype=float))
    return components


def lattice_support_score(dots: list[tuple[float, float, float, float, float, float, float]]) -> float:
    """Score whether candidate centers form a repeated point lattice rather than edge noise."""
    if len(dots) < 4:
        return 0.0
    centers = np.asarray(dots, dtype=float)[:, :2]
    nearest = []
    for index, center in enumerate(centers):
        distances = np.hypot(*(centers - center).T)
        distances[index] = np.inf
        nearest.append(float(np.min(distances)))
    spacing = float(np.median(nearest))
    if spacing <= 0:
        return 0.0
    support = 0
    for index, center in enumerate(centers):
        distances = np.hypot(*(centers - center).T)
        support += int(np.count_nonzero((distances >= spacing * 0.55) & (distances <= spacing * 1.6)) >= 2)
    return support / (1.0 + float(np.std(nearest) / spacing))


def reference_bcp_polarity(image: np.ndarray, references: list[tuple[float, float, float]]) -> float:
    """Infer whether manually marked BCP dots appear bright or dark."""
    contrasts = []
    for center_x, center_y, radius in references:
        top, bottom = max(0, int(center_y - radius)), min(image.shape[0], int(center_y + radius + 1))
        left, right = max(0, int(center_x - radius)), min(image.shape[1], int(center_x + radius + 1))
        yy, xx = np.indices((bottom - top, right - left), dtype=float)
        distances = np.hypot(xx + left - center_x, yy + top - center_y)
        core = image[top:bottom, left:right][distances <= radius * 0.35]
        ring = image[top:bottom, left:right][(distances >= radius * 0.65) & (distances <= radius)]
        if len(core) and len(ring):
            contrasts.append(float(np.mean(core, dtype=float) - np.mean(ring, dtype=float)))
    return 1.0 if not contrasts or np.median(contrasts) >= 0 else -1.0


def bcp_response(
    image: np.ndarray,
    polarity: float,
    diameter_px: float,
    use_dog_contrast: bool = True,
) -> np.ndarray:
    """Return either the optional DoG contrast response or the original intensity."""
    if not use_dog_contrast:
        return polarity * image.astype(float)
    small_radius = float(np.clip(diameter_px * 0.08, 1.0, 3.0))
    large_radius = float(np.clip(diameter_px * 0.65, 4.0, max(12, min(image.shape) / 50)))
    small = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=small_radius)), dtype=float)
    large = np.asarray(Image.fromarray(image).filter(ImageFilter.GaussianBlur(radius=large_radius)), dtype=float)
    return polarity * (small - large)


def bcp_reference_diameter(references: list[tuple[float, float, float]], expected_diameter_px: float | None) -> float:
    """Choose the explicit expected diameter, otherwise the median manual-circle diameter."""
    if expected_diameter_px is not None:
        return expected_diameter_px
    if references:
        return float(np.median([radius * 2 for _x, _y, radius in references]))
    raise ValueError("自动识别需要输入圆柱大致直径，或至少标示 3 个样本圆柱。")


def bcp_minimum_component_area(
    references: list[tuple[float, float, float]],
    area_fraction: float,
    diameter_px: float,
) -> float:
    """Convert the user-selected sample-area fraction to a pixel-area threshold."""
    if area_fraction <= 0:
        return 0.0
    return float(area_fraction * bcp_reference_area(references, diameter_px))


def bcp_reference_area(references: list[tuple[float, float, float]], diameter_px: float) -> float:
    """Return the manual-sample or expected-cylinder reference area in pixels."""
    sample_areas = [math.pi * radius**2 for _x, _y, radius in references]
    return float(np.median(sample_areas)) if sample_areas else math.pi * (diameter_px / 2) ** 2


def fill_bcp_internal_holes(mask: np.ndarray, maximum_hole_area_px: float) -> np.ndarray:
    """Fill small background islands enclosed by a foreground BCP region."""
    if maximum_hole_area_px <= 0:
        return mask
    filled = mask.copy()
    height, width = mask.shape
    for hole in connected_pixel_components(~mask, connectivity=4):
        rows, columns = hole.astype(int).T
        touches_image_edge = (
            np.any(rows == 0) or np.any(rows == height - 1)
            or np.any(columns == 0) or np.any(columns == width - 1)
        )
        if not touches_image_edge and len(hole) <= maximum_hole_area_px:
            filled[rows, columns] = True
    return filled


def retain_bcp_components(mask: np.ndarray, minimum_area_px: float) -> np.ndarray:
    """Keep only 8-connected binary foreground components meeting the area limit."""
    if minimum_area_px <= 0:
        return mask
    retained = np.zeros_like(mask, dtype=bool)
    for component in connected_pixel_components(mask):
        if len(component) >= minimum_area_px:
            rows, columns = component.astype(int).T
            retained[rows, columns] = True
    return retained


def adaptive_bcp_foreground(
    response: np.ndarray,
    horizontal_sections: int,
    vertical_sections: int,
) -> tuple[np.ndarray, float]:
    """Threshold every user-defined two-dimensional image section independently."""
    section_width = max(1, math.ceil(response.shape[1] / horizontal_sections))
    section_height = max(1, math.ceil(response.shape[0] / vertical_sections))
    foreground = np.zeros(response.shape, dtype=bool)
    thresholds = []
    for top in range(0, response.shape[0], section_height):
        for left in range(0, response.shape[1], section_width):
            section = response[top : top + section_height, left : left + section_width]
            baseline = float(np.median(section))
            high = float(np.percentile(section, 95))
            threshold = baseline + 0.28 * max(high - baseline, 0.0)
            foreground[top : top + section.shape[0], left : left + section.shape[1]] = section >= threshold
            thresholds.append(threshold)
    return foreground, float(np.median(thresholds))


def global_bcp_foreground(response: np.ndarray) -> tuple[np.ndarray, float]:
    """Build one whole-image foreground mask when local splitting is disabled."""
    baseline = float(np.median(response))
    high = float(np.percentile(response, 95))
    threshold = baseline + 0.28 * max(high - baseline, 0.0)
    return response >= threshold, threshold


def bcp_foreground(
    response: np.ndarray,
    horizontal_sections: int,
    vertical_sections: int,
    use_local_segmentation: bool,
) -> tuple[np.ndarray, float]:
    """Choose the optional local or global binary segmentation path."""
    if use_local_segmentation:
        return adaptive_bcp_foreground(response, horizontal_sections, vertical_sections)
    return global_bcp_foreground(response)


def fit_bcp_component(component: np.ndarray) -> tuple[float, float, float, float, float, float, float] | None:
    """Fit binary connected-component geometry without using internal intensity peaks."""
    if len(component) < 6:
        return None
    y, x = component[:, 0], component[:, 1]
    center_x, center_y = float(np.mean(x)), float(np.mean(y))
    dx, dy = x - center_x, y - center_y
    covariance = np.array([
        [float(np.mean(dx * dx)), float(np.mean(dx * dy))],
        [float(np.mean(dx * dy)), float(np.mean(dy * dy))],
    ])
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    minor_axis, major_axis = 4.0 * np.sqrt(np.maximum(eigenvalues, 0.0))
    if minor_axis < 2.0 or major_axis / minor_axis > 3.0:
        return None
    angle = math.degrees(math.atan2(eigenvectors[1, 1], eigenvectors[0, 1]))
    area = float(len(component))
    return center_x, center_y, 2.0 * math.sqrt(area / math.pi), major_axis, minor_axis, angle, area


def component_contour_segments(component: np.ndarray) -> np.ndarray:
    """Trace the pixel-edge contour of one binary connected component."""
    pixels = {tuple(point.astype(int)) for point in component}
    segments = []
    for y, x in pixels:
        if (y - 1, x) not in pixels:
            segments.append((x - 0.5, y - 0.5, x + 0.5, y - 0.5))
        if (y + 1, x) not in pixels:
            segments.append((x - 0.5, y + 0.5, x + 0.5, y + 0.5))
        if (y, x - 1) not in pixels:
            segments.append((x - 0.5, y - 0.5, x - 0.5, y + 0.5))
        if (y, x + 1) not in pixels:
            segments.append((x + 0.5, y - 0.5, x + 0.5, y + 0.5))
    return np.asarray(segments, dtype=float).reshape(-1, 4)


def bcp_dots_from_foreground(
    foreground: np.ndarray,
    diameter_px: float,
    minimum_area_px: float,
) -> tuple[list[tuple[float, float, float, float, float, float, float]], list[np.ndarray], list[np.ndarray]]:
    """Fit every eligible connected foreground component and trace its contour."""
    lower, upper = diameter_px * 0.4, diameter_px * 1.8
    dots, contours, components = [], [], []
    for component in connected_pixel_components(foreground):
        dot = fit_bcp_component(component)
        if dot is not None and minimum_area_px <= dot[6] and lower <= dot[2] <= upper:
            dots.append(dot)
            contours.append(component_contour_segments(component))
            components.append(component)
    return dots, contours, components


def connected_component_bcp_dots(
    response: np.ndarray,
    diameter_px: float,
    minimum_area_px: float,
    maximum_hole_area_px: float,
    local_horizontal_sections: int,
    local_vertical_sections: int,
    use_local_segmentation: bool,
) -> tuple[list[tuple[float, float, float, float, float, float, float]], list[np.ndarray], list[np.ndarray]]:
    """Identify one cylinder per binary connected region and trace its contour."""
    foreground, _threshold = bcp_foreground(
        response,
        local_horizontal_sections,
        local_vertical_sections,
        use_local_segmentation,
    )
    foreground = fill_bcp_internal_holes(foreground, maximum_hole_area_px)
    foreground = retain_bcp_components(foreground, minimum_area_px)
    return bcp_dots_from_foreground(foreground, diameter_px, minimum_area_px)


def bcp_candidate_contrast_score(
    image: np.ndarray,
    dots: list[tuple[float, float, float, float, float, float, float]],
    polarity: float,
    diameter_px: float,
) -> float:
    """Score whether candidate centers have the requested bright or dark core contrast."""
    radius = diameter_px / 2
    contrasts = []
    for center_x, center_y, *_values in dots:
        top, bottom = max(0, int(center_y - radius)), min(image.shape[0], int(center_y + radius + 1))
        left, right = max(0, int(center_x - radius)), min(image.shape[1], int(center_x + radius + 1))
        yy, xx = np.indices((bottom - top, right - left), dtype=float)
        distances = np.hypot(xx + left - center_x, yy + top - center_y)
        core = image[top:bottom, left:right][distances <= radius * 0.35]
        ring = image[top:bottom, left:right][(distances >= radius * 0.65) & (distances <= radius)]
        if len(core) and len(ring):
            contrasts.append(polarity * float(np.mean(core) - np.mean(ring)))
    return max(0.0, float(np.median(contrasts))) if contrasts else 0.0


def automatic_bcp_polarity(
    image: np.ndarray,
    diameter_px: float,
    minimum_area_px: float,
    maximum_hole_area_px: float,
    local_horizontal_sections: int,
    local_vertical_sections: int,
    use_local_segmentation: bool,
    use_dog_contrast: bool = True,
) -> float:
    """Choose polarity from the selected binary-region and contour-detection result."""
    scores = {}
    for polarity in (1.0, -1.0):
        response = bcp_response(image, polarity, diameter_px, use_dog_contrast)
        dots, _contours, _components = connected_component_bcp_dots(
            response,
            diameter_px,
            minimum_area_px,
            maximum_hole_area_px,
            local_horizontal_sections,
            local_vertical_sections,
            use_local_segmentation,
        )
        scores[polarity] = bcp_candidate_contrast_score(image, dots, polarity, diameter_px) * lattice_support_score(dots)
    return max(scores, key=scores.get)


def connected_region_bcp_dots(
    image: np.ndarray,
    references: list[tuple[float, float, float]],
    expected_diameter_px: float | None,
    min_area_fraction: float,
    internal_hole_fraction: float,
    local_horizontal_sections: int,
    local_vertical_sections: int,
    use_local_segmentation: bool,
    use_dog_contrast: bool = True,
) -> tuple[list[tuple[float, float, float, float, float, float, float]], list[np.ndarray], list[np.ndarray]]:
    """Detect BCP dots from thresholded connected regions and their contours."""
    diameter = bcp_reference_diameter(references, expected_diameter_px)
    minimum_area_px = bcp_minimum_component_area(references, min_area_fraction, diameter)
    maximum_hole_area_px = internal_hole_fraction * bcp_reference_area(references, diameter)
    polarity = reference_bcp_polarity(image, references) if references else automatic_bcp_polarity(
        image,
        diameter,
        minimum_area_px,
        maximum_hole_area_px,
        local_horizontal_sections,
        local_vertical_sections,
        use_local_segmentation,
        use_dog_contrast,
    )
    response = bcp_response(image, polarity, diameter, use_dog_contrast)
    return connected_component_bcp_dots(
        response,
        diameter,
        minimum_area_px,
        maximum_hole_area_px,
        local_horizontal_sections,
        local_vertical_sections,
        use_local_segmentation,
    )


def polygon_pixel_mask(shape: tuple[int, int], polygon_px: list[tuple[float, float]]) -> np.ndarray:
    """Rasterize an image-coordinate polygon into a boolean inclusion mask."""
    mask = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(mask).polygon([(round(x), round(y)) for x, y in polygon_px], fill=1)
    return np.asarray(mask, dtype=bool)


def line_pixel_mask(
    shape: tuple[int, int],
    start_px: tuple[float, float],
    end_px: tuple[float, float],
    width_px: int = MANUAL_BCP_SPLIT_LINE_WIDTH_PX,
) -> np.ndarray:
    """Rasterize a user-drawn cut line into a foreground-pixel removal mask."""
    mask = Image.new("1", (shape[1], shape[0]), 0)
    ImageDraw.Draw(mask).line([start_px, end_px], fill=1, width=width_px)
    return np.asarray(mask, dtype=bool)


def polygon_bcp_foreground(response: np.ndarray, selection_mask: np.ndarray) -> np.ndarray:
    """Threshold the response using only pixels inside a manually drawn polygon."""
    values = response[selection_mask]
    if not len(values):
        raise ValueError("局部补漏区域没有有效像素。")
    baseline = float(np.median(values))
    high = float(np.percentile(values, 99))
    threshold = baseline + 0.28 * max(high - baseline, 0.0)
    return (response >= threshold) & selection_mask


def component_intersects_mask(component: np.ndarray, mask: np.ndarray) -> bool:
    """Return whether a component has any actual foreground pixel inside a mask."""
    rows, columns = component.astype(int).T
    return bool(np.any(mask[rows, columns]))


def components_share_pixels(first: np.ndarray, second: np.ndarray) -> bool:
    """Test overlap from component pixels, never from fitted centers or peak locations."""
    smaller, larger = (first, second) if len(first) <= len(second) else (second, first)
    larger_pixels = {tuple(point.astype(int)) for point in larger}
    return any(tuple(point.astype(int)) in larger_pixels for point in smaller)


def local_bcp_completion_candidates(
    image: np.ndarray,
    selection_mask: np.ndarray,
    references: list[tuple[float, float, float]],
    expected_diameter_px: float | None,
    min_area_fraction: float,
    internal_hole_fraction: float,
    use_dog_contrast: bool,
) -> tuple[list[tuple[float, float, float, float, float, float, float]], list[np.ndarray], list[np.ndarray]]:
    """Find contour candidates from one manually selected local threshold region."""
    diameter = bcp_reference_diameter(references, expected_diameter_px)
    minimum_area_px = bcp_minimum_component_area(references, min_area_fraction, diameter)
    maximum_hole_area_px = internal_hole_fraction * bcp_reference_area(references, diameter)
    polarity = reference_bcp_polarity(image, references) if references else automatic_bcp_polarity(
        image, diameter, minimum_area_px, maximum_hole_area_px, 1, 1, False, use_dog_contrast
    )
    foreground = polygon_bcp_foreground(bcp_response(image, polarity, diameter, use_dog_contrast), selection_mask)
    foreground = fill_bcp_internal_holes(foreground, maximum_hole_area_px)
    foreground = retain_bcp_components(foreground, minimum_area_px)
    return bcp_dots_from_foreground(foreground, diameter, minimum_area_px)


def bcp_result_dimension_scale(result: BCPAnalysisResult) -> float:
    """Recover the existing result's manual-reference calibration scale."""
    if not result.components_px:
        return 1.0
    raw_diameters = np.asarray([2.0 * math.sqrt(len(component) / math.pi) for component in result.components_px])
    valid = raw_diameters > 0
    return float(np.median(result.equivalent_diameters_px[valid] / raw_diameters[valid])) if np.any(valid) else 1.0


def bcp_layout_diameter_px(result: BCPAnalysisResult) -> float:
    """Return the measured mean CD as the displayed virtual-cylinder diameter."""
    return float(np.mean(result.cd_means_px))


def split_bcp_component(
    result: BCPAnalysisResult,
    cut_mask: np.ndarray,
    minimum_area_px: float,
) -> tuple[BCPAnalysisResult, int]:
    """Replace one manually cut connected region with its valid disconnected pieces."""
    touched = [index for index, component in enumerate(result.components_px) if component_intersects_mask(component, cut_mask)]
    if len(touched) != 1:
        raise ValueError("分割线应只穿过一个粘连轮廓。")
    component_index = touched[0]
    component = result.components_px[component_index]
    rows, columns = component.astype(int).T
    remaining = np.zeros(cut_mask.shape, dtype=bool)
    keep = ~cut_mask[rows, columns]
    remaining[rows[keep], columns[keep]] = True
    pieces = [piece for piece in connected_pixel_components(remaining) if len(piece) >= minimum_area_px]
    dots = [fit_bcp_component(piece) for piece in pieces]
    valid = [(dot, piece) for dot, piece in zip(dots, pieces) if dot is not None]
    if len(valid) < 2:
        raise ValueError("分割后没有得到至少两个有效区域；请让分割线完整穿过两柱的粘连处。")
    split_dots, split_components = zip(*valid)
    return replace_bcp_component(result, component_index, list(split_dots), list(split_components))


def replace_bcp_component(
    result: BCPAnalysisResult,
    component_index: int,
    split_dots: list[tuple[float, float, float, float, float, float, float]],
    split_components: list[np.ndarray],
) -> tuple[BCPAnalysisResult, int]:
    """Rebuild result geometry after replacing one component with manual split pieces."""
    keep = np.arange(len(result.components_px)) != component_index
    scale = bcp_result_dimension_scale(result)
    dots = np.asarray(split_dots, dtype=float)
    dots[:, 2:5] *= scale
    dots[:, 6] *= scale**2
    directional_cds = np.asarray([component_directional_cds(component) for component in split_components]) * scale
    centers = np.vstack((result.centers_px[keep], dots[:, :2]))
    _orientations, spacing, _neighbors = local_hexagonal_orientations(centers)
    updated = BCPAnalysisResult(
        centers_px=centers,
        equivalent_diameters_px=np.concatenate((result.equivalent_diameters_px[keep], dots[:, 2])),
        major_axes_px=np.concatenate((result.major_axes_px[keep], dots[:, 3])),
        minor_axes_px=np.concatenate((result.minor_axes_px[keep], dots[:, 4])),
        angles_degrees=np.concatenate((result.angles_degrees[keep], dots[:, 5])),
        areas_px=np.concatenate((result.areas_px[keep], dots[:, 6])),
        contour_segments_px=[contour for index, contour in enumerate(result.contour_segments_px) if keep[index]] + [component_contour_segments(component) for component in split_components],
        components_px=[component for index, component in enumerate(result.components_px) if keep[index]] + split_components,
        directional_cds_px=np.vstack((result.directional_cds_px[keep], directional_cds)),
        cd_means_px=np.concatenate((result.cd_means_px[keep], np.mean(directional_cds, axis=1))),
        triangulation_segments_px=result.triangulation_segments_px,
        pitch_values_by_direction_px=result.pitch_values_by_direction_px,
        boundary_segments_px=result.boundary_segments_px,
        boundary_dot_indices=result.boundary_dot_indices,
        lattice_spacing_px=spacing,
        pixel_size_nm=result.pixel_size_nm,
    )
    return updated, len(split_components)


def append_bcp_completion(
    result: BCPAnalysisResult,
    candidates: tuple[list[tuple[float, float, float, float, float, float, float]], list[np.ndarray], list[np.ndarray]],
    selection_mask: np.ndarray,
) -> tuple[BCPAnalysisResult, int]:
    """Add local components without moving, replacing, or re-deduplicating old ones."""
    dots, contours, components = candidates
    accepted = [
        index for index, component in enumerate(components)
        if component_intersects_mask(component, selection_mask)
        and not any(components_share_pixels(component, existing) for existing in result.components_px)
    ]
    if not accepted:
        return result, 0
    dot_array = np.asarray([dots[index] for index in accepted], dtype=float)
    scale = bcp_result_dimension_scale(result)
    dot_array[:, 2:5] *= scale
    dot_array[:, 6] *= scale**2
    directional_cds = np.asarray([component_directional_cds(components[index]) for index in accepted]) * scale
    centers = np.vstack((result.centers_px, dot_array[:, :2]))
    _orientations, spacing, _neighbors = local_hexagonal_orientations(centers)
    updated = BCPAnalysisResult(
        centers_px=centers,
        equivalent_diameters_px=np.concatenate((result.equivalent_diameters_px, dot_array[:, 2])),
        major_axes_px=np.concatenate((result.major_axes_px, dot_array[:, 3])),
        minor_axes_px=np.concatenate((result.minor_axes_px, dot_array[:, 4])),
        angles_degrees=np.concatenate((result.angles_degrees, dot_array[:, 5])),
        areas_px=np.concatenate((result.areas_px, dot_array[:, 6])),
        contour_segments_px=result.contour_segments_px + [contours[index] for index in accepted],
        components_px=result.components_px + [components[index] for index in accepted],
        directional_cds_px=np.vstack((result.directional_cds_px, directional_cds)),
        cd_means_px=np.concatenate((result.cd_means_px, np.mean(directional_cds, axis=1))),
        triangulation_segments_px=result.triangulation_segments_px,
        pitch_values_by_direction_px=result.pitch_values_by_direction_px,
        boundary_segments_px=result.boundary_segments_px,
        boundary_dot_indices=result.boundary_dot_indices,
        lattice_spacing_px=spacing,
        pixel_size_nm=result.pixel_size_nm,
    )
    return updated, len(accepted)


def local_hexagonal_orientations(centers_px: np.ndarray) -> tuple[np.ndarray, float, list[np.ndarray]]:
    """Estimate local BCP lattice orientation modulo 60 degrees from nearby dots."""
    count = len(centers_px)
    nearest_distances = np.empty(count, dtype=float)
    for index, center in enumerate(centers_px):
        distances = np.hypot(*(centers_px - center).T)
        distances[index] = np.inf
        nearest_distances[index] = np.min(distances)
    spacing = float(np.median(nearest_distances))
    neighbor_radius = spacing * 1.45
    orientations = np.full(count, np.nan)
    neighbors: list[np.ndarray] = []
    for index, center in enumerate(centers_px):
        offsets = centers_px - center
        distances = np.hypot(offsets[:, 0], offsets[:, 1])
        nearby = np.flatnonzero((distances > 0) & (distances <= neighbor_radius))
        neighbors.append(nearby)
        if len(nearby) < 3:
            continue
        bond_angles = np.arctan2(offsets[nearby, 1], offsets[nearby, 0])
        order = np.mean(np.exp(6j * bond_angles))
        if abs(order) >= 0.45:
            orientations[index] = math.degrees(np.angle(order) / 6.0) % 60.0
    return orientations, spacing, neighbors


def hexagonal_angle_difference(first: float, second: float) -> float:
    """Return the smallest orientation difference for a sixfold-symmetric lattice."""
    return abs((first - second + 30.0) % 60.0 - 30.0)


def component_ray_origin(component: np.ndarray) -> tuple[float, float]:
    """Return the binary centroid, or the nearest foreground pixel when it lies outside."""
    center_x, center_y = float(np.mean(component[:, 1])), float(np.mean(component[:, 0]))
    pixels = {tuple(point.astype(int)) for point in component}
    if (int(math.floor(center_y + 0.5)), int(math.floor(center_x + 0.5))) in pixels:
        return center_x, center_y
    distances = (component[:, 1] - center_x) ** 2 + (component[:, 0] - center_y) ** 2
    row, column = component[int(np.argmin(distances))]
    return float(column), float(row)


def ray_exit_distance(component: np.ndarray, origin: tuple[float, float], angle_degrees: float) -> float:
    """Measure one binary-region radius by ray marching until the foreground ends."""
    pixels = {tuple(point.astype(int)) for point in component}
    angle = math.radians(angle_degrees)
    step_x, step_y = math.cos(angle) * CD_RAY_STEP_PX, math.sin(angle) * CD_RAY_STEP_PX
    max_distance = math.hypot(np.ptp(component[:, 1]), np.ptp(component[:, 0])) + 4.0
    distance = 0.0
    while distance <= max_distance:
        x = origin[0] + step_x * (distance / CD_RAY_STEP_PX)
        y = origin[1] + step_y * (distance / CD_RAY_STEP_PX)
        if (int(math.floor(y + 0.5)), int(math.floor(x + 0.5))) not in pixels:
            return max(0.0, distance - CD_RAY_STEP_PX / 2)
        distance += CD_RAY_STEP_PX
    return max_distance


def component_directional_cds(component: np.ndarray) -> np.ndarray:
    """Measure CD on the horizontal, +60°, and −60° axes through the region centroid."""
    origin = component_ray_origin(component)
    return np.asarray([
        ray_exit_distance(component, origin, angle) + ray_exit_distance(component, origin, angle + 180.0)
        for angle in (0.0, 60.0, 120.0)
    ])


def circumcircle(points: np.ndarray, triangle: tuple[int, int, int]) -> tuple[float, float, float] | None:
    """Return a triangle circumcircle as center x/y and squared radius."""
    first, second, third = points[list(triangle)]
    ax, ay = first
    bx, by = second
    cx, cy = third
    denominator = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by))
    if abs(denominator) < 1e-10:
        return None
    a2, b2, c2 = ax * ax + ay * ay, bx * bx + by * by, cx * cx + cy * cy
    center_x = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / denominator
    center_y = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / denominator
    return center_x, center_y, (center_x - ax) ** 2 + (center_y - ay) ** 2


def delaunay_edge_indices(points: np.ndarray) -> np.ndarray:
    """Build Delaunay neighbor edges with Bowyer-Watson triangulation."""
    if len(points) < 3:
        return np.empty((0, 2), dtype=int)
    lower, upper = np.min(points, axis=0), np.max(points, axis=0)
    center, span = (lower + upper) / 2, max(float(np.max(upper - lower)), 1.0)
    supertriangle = np.asarray([
        (center[0] - 20 * span, center[1] - 10 * span),
        (center[0], center[1] + 20 * span),
        (center[0] + 20 * span, center[1] - 10 * span),
    ])
    all_points = np.vstack((points, supertriangle))
    triangles = [(len(points), len(points) + 1, len(points) + 2)]
    for point_index, point in enumerate(points):
        bad = []
        for triangle in triangles:
            circle = circumcircle(all_points, triangle)
            if circle is not None and (point[0] - circle[0]) ** 2 + (point[1] - circle[1]) ** 2 <= circle[2] * (1 + 1e-10):
                bad.append(triangle)
        boundary: dict[tuple[int, int], int] = {}
        for triangle in bad:
            for edge in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0])):
                edge = tuple(sorted(edge))
                boundary[edge] = boundary.get(edge, 0) + 1
        triangles = [triangle for triangle in triangles if triangle not in bad]
        triangles.extend((first, second, point_index) for (first, second), count in boundary.items() if count == 1)
    edges = {
        tuple(sorted(edge))
        for triangle in triangles
        if all(index < len(points) for index in triangle)
        for edge in ((triangle[0], triangle[1]), (triangle[1], triangle[2]), (triangle[2], triangle[0]))
    }
    return np.asarray(sorted(edges), dtype=int).reshape(-1, 2)


def nearest_center_indices(centers_px: np.ndarray, count: int) -> list[np.ndarray]:
    """Return each center's closest other-center indices."""
    neighbors = []
    for index, center in enumerate(centers_px):
        distances = np.hypot(*(centers_px - center).T)
        distances[index] = np.inf
        neighbors.append(np.argsort(distances)[:min(count, len(centers_px) - 1)])
    return neighbors


def local_pitch_estimates(centers_px: np.ndarray) -> np.ndarray:
    """Estimate local Pitch from each center's nearest lattice neighbors."""
    nearby = nearest_center_indices(centers_px, BCP_LOCAL_PITCH_NEIGHBORS)
    pitches = []
    for index, indices in enumerate(nearby):
        distances = np.hypot(*(centers_px[indices] - centers_px[index]).T)
        pitches.append(float(np.median(distances)) if len(distances) else float("nan"))
    return np.asarray(pitches, dtype=float)


def link_has_intermediate_center(
    centers_px: np.ndarray,
    first: int,
    second: int,
    local_pitch: float,
) -> bool:
    """Reject a link when another pillar center lies in its physical corridor."""
    start, end = centers_px[first], centers_px[second]
    vector = end - start
    squared_length = float(np.dot(vector, vector))
    if squared_length == 0:
        return True
    offsets = centers_px - start
    projection = offsets @ vector / squared_length
    perpendicular = np.abs(offsets[:, 0] * vector[1] - offsets[:, 1] * vector[0]) / math.sqrt(squared_length)
    between = (projection >= BCP_BLOCKING_PROJECTION_MARGIN) & (projection <= 1.0 - BCP_BLOCKING_PROJECTION_MARGIN)
    between[first] = False
    between[second] = False
    return bool(np.any(between & (perpendicular <= local_pitch * BCP_BLOCKING_CORRIDOR_FACTOR)))


def retain_local_bcp_edges(centers_px: np.ndarray, candidate_edges: np.ndarray) -> np.ndarray:
    """Keep only mutually local, unblocked Delaunay links for BCP metrology."""
    local_pitches = local_pitch_estimates(centers_px)
    mutual_neighbors = nearest_center_indices(centers_px, BCP_MUTUAL_NEIGHBORS)
    retained = []
    for first, second in candidate_edges:
        local_pitch = float(np.median((local_pitches[first], local_pitches[second])))
        length = float(np.hypot(*(centers_px[second] - centers_px[first])))
        if not np.isfinite(local_pitch) or length > local_pitch * BCP_MAX_LOCAL_LINK_FACTOR:
            continue
        if second not in mutual_neighbors[first] or first not in mutual_neighbors[second]:
            continue
        if link_has_intermediate_center(centers_px, int(first), int(second), local_pitch):
            continue
        retained.append((int(first), int(second)))
    return np.asarray(retained, dtype=int).reshape(-1, 2)


def triangulation_primary_axis_degrees(segments_px: np.ndarray) -> float:
    """Infer the first of the three sixfold axes from retained neighbor links."""
    if not len(segments_px):
        return 0.0
    offsets = segments_px[:, 2:4] - segments_px[:, :2]
    angles = np.arctan2(offsets[:, 1], offsets[:, 0])
    order = np.mean(np.exp(6j * angles))
    return math.degrees(np.angle(order) / 6.0) % 60.0 if abs(order) > 1e-10 else 0.0


def filter_triangulation_display_segments(
    segments_px: np.ndarray,
    display_mode: str,
    primary_axis_degrees: float | None = None,
) -> np.ndarray:
    """Return all links or only one automatically aligned hexagonal direction."""
    if display_mode == TRIANGULATION_DISPLAY_ALL or not len(segments_px):
        return segments_px
    try:
        direction_index = TRIANGULATION_DISPLAY_MODES.index(display_mode) - 1
    except ValueError:
        return segments_px
    primary_axis = triangulation_primary_axis_degrees(segments_px) if primary_axis_degrees is None else primary_axis_degrees
    target_axis = (primary_axis + 60.0 * direction_index) % 180.0
    offsets = segments_px[:, 2:4] - segments_px[:, :2]
    angles = np.degrees(np.arctan2(offsets[:, 1], offsets[:, 0])) % 180.0
    differences = np.abs((angles - target_axis + 90.0) % 180.0 - 90.0)
    return segments_px[differences <= PITCH_DIRECTION_TOLERANCE_DEGREES]


def pitch_values_by_direction(centers_px: np.ndarray, edges: np.ndarray) -> dict[str, np.ndarray]:
    """Group Delaunay edge lengths into the three hexagonal lattice directions."""
    grouped = {label: [] for label in PITCH_DIRECTION_LABELS}
    for first, second in edges:
        offset = centers_px[second] - centers_px[first]
        angle = math.degrees(math.atan2(offset[1], offset[0])) % 180.0
        differences = [abs((angle - reference + 90.0) % 180.0 - 90.0) for reference in PITCH_DIRECTION_ANGLES]
        direction = int(np.argmin(differences))
        if differences[direction] <= PITCH_DIRECTION_TOLERANCE_DEGREES:
            grouped[PITCH_DIRECTION_LABELS[direction]].append(float(np.hypot(*offset)))
    return {label: np.asarray(values, dtype=float) for label, values in grouped.items()}


def bcp_grain_labels(centers_px: np.ndarray) -> np.ndarray:
    """Group locally connected pillars whose sixfold orientations agree."""
    count = len(centers_px)
    labels = np.full(count, -1, dtype=int)
    if count < MIN_GRAIN_DOTS:
        return labels
    edges = retain_local_bcp_edges(centers_px, delaunay_edge_indices(centers_px))
    orientations, _spacing, _neighbors = local_hexagonal_orientations(centers_px)
    parents = np.arange(count)

    def root(index: int) -> int:
        while parents[index] != index:
            parents[index] = parents[parents[index]]
            index = int(parents[index])
        return index

    for first, second in edges:
        if not (np.isfinite(orientations[first]) and np.isfinite(orientations[second])):
            continue
        if hexagonal_angle_difference(orientations[first], orientations[second]) < GRAIN_BOUNDARY_ORIENTATION_THRESHOLD_DEGREES:
            root_first, root_second = root(int(first)), root(int(second))
            if root_first != root_second:
                parents[root_second] = root_first
    groups: dict[int, list[int]] = {}
    for index in np.flatnonzero(np.isfinite(orientations)):
        groups.setdefault(root(int(index)), []).append(int(index))
    for label, members in enumerate(group for group in groups.values() if len(group) >= MIN_GRAIN_DOTS):
        labels[members] = label
    return labels


def bcp_grain_overlay_image(
    centers_px: np.ndarray,
    grain_labels: np.ndarray,
    width: int,
    height: int,
    display_size: tuple[int, int],
) -> Image.Image | None:
    """Create a transparent nearest-pillar tessellation colored by grain label."""
    valid = grain_labels >= 0
    if not np.any(valid):
        return None
    stride = max(1, math.ceil(max(width, height) / GRAIN_OVERLAY_MAX_SIDE_PX))
    x_coordinates = np.arange(math.ceil(width / stride)) * stride + stride / 2
    y_coordinates = np.arange(math.ceil(height / stride)) * stride + stride / 2
    grid_x, grid_y = np.meshgrid(x_coordinates, y_coordinates)
    closest_distance = np.full(grid_x.shape, np.inf)
    closest_label = np.full(grid_x.shape, -1, dtype=int)
    for (center_x, center_y), label in zip(centers_px, grain_labels):
        distance = (grid_x - center_x) ** 2 + (grid_y - center_y) ** 2
        replace = distance < closest_distance
        closest_distance[replace] = distance[replace]
        closest_label[replace] = label
    rgba = np.zeros((*closest_label.shape, 4), dtype=np.uint8)
    mask = closest_label >= 0
    rgba[mask, :3] = GRAIN_OVERLAY_COLORS[closest_label[mask] % len(GRAIN_OVERLAY_COLORS)]
    rgba[mask, 3] = GRAIN_OVERLAY_ALPHA
    return Image.fromarray(rgba, "RGBA").resize(display_size, Image.Resampling.NEAREST)


def central_bcp_centroid(centers_px: np.ndarray, width: int, height: int) -> np.ndarray:
    """Return the detected centroid closest to the image center."""
    image_center = np.array((width / 2, height / 2), dtype=float)
    return centers_px[np.argmin(np.sum((centers_px - image_center) ** 2, axis=1))]


def color_with_alpha(color: str, alpha: int = 235) -> tuple[int, int, int, int]:
    """Convert a Tk color selected by the user into an RGBA overlay color."""
    red, green, blue = (int(color[index : index + 2], 16) for index in (1, 3, 5))
    return red, green, blue, alpha


def centroid_layout_overlay_image(
    centers_px: np.ndarray,
    anchor_px: np.ndarray,
    diameter_px: float,
    width: int,
    height: int,
    display_size: tuple[int, int],
    outline_color: str = CENTROID_LAYOUT_OUTLINE_COLOR,
    outline_width: int = 1,
    anchor_color: str = CENTROID_LAYOUT_ANCHOR_COLOR,
) -> Image.Image | None:
    """Render equal-size virtual cylinders centered on the detected centroids."""
    if not len(centers_px):
        return None
    display_width, display_height = display_size
    scale_x, scale_y = display_width / width, display_height / height
    radius = diameter_px * min(scale_x, scale_y) / 2
    if not np.isfinite(radius) or radius <= 0:
        return None
    overlay = Image.new("RGBA", display_size)
    draw = ImageDraw.Draw(overlay)
    for x, y in centers_px:
        x, y = x * scale_x, y * scale_y
        draw.ellipse((x - radius, y - radius, x + radius, y + radius), outline=color_with_alpha(outline_color), width=outline_width)
    anchor_x, anchor_y = anchor_px[0] * scale_x, anchor_px[1] * scale_y
    draw.ellipse((anchor_x - 4, anchor_y - 4, anchor_x + 4, anchor_y + 4), fill=color_with_alpha(anchor_color), outline=(255, 245, 245, 255), width=1)
    return overlay


def bcp_lattice_geometry(centers_px: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, np.ndarray, float]:
    """Return physically local Delaunay segments, Pitch, and grain candidates."""
    edges = retain_local_bcp_edges(centers_px, delaunay_edge_indices(centers_px))
    segments = np.asarray([(*centers_px[first], *centers_px[second]) for first, second in edges], dtype=float).reshape(-1, 4)
    orientations, spacing, _neighbors = local_hexagonal_orientations(centers_px)
    boundary_segments, boundary_indices = [], set()
    for first, second in edges:
        if (
            np.isfinite(orientations[first])
            and np.isfinite(orientations[second])
            and hexagonal_angle_difference(orientations[first], orientations[second])
            >= GRAIN_BOUNDARY_ORIENTATION_THRESHOLD_DEGREES
        ):
            boundary_segments.append((*centers_px[first], *centers_px[second]))
            boundary_indices.update((int(first), int(second)))
    return (
        segments,
        pitch_values_by_direction(centers_px, edges),
        np.asarray(boundary_segments, dtype=float).reshape(-1, 4),
        np.asarray(sorted(boundary_indices), dtype=int),
        spacing,
    )


def mean_and_standard_error(values: np.ndarray) -> tuple[float, float]:
    """Return a sample mean and its standard error."""
    if not len(values):
        return float("nan"), float("nan")
    if len(values) == 1:
        return float(values[0]), 0.0
    return float(np.mean(values)), float(np.std(values, ddof=1) / math.sqrt(len(values)))


def mean_and_sigma_spread(values: np.ndarray, sigma_multiplier: float) -> tuple[float, float]:
    """Return a sample mean and a user-selected multiple of sample sigma."""
    if not len(values):
        return float("nan"), float("nan")
    return float(np.mean(values)), float(np.std(values, ddof=1) * sigma_multiplier) if len(values) > 1 else 0.0


def all_directional_pitch_values(pitch_values_by_direction_px: dict[str, np.ndarray]) -> np.ndarray:
    """Combine retained Pitch edges from all three lattice directions."""
    return np.concatenate([pitch_values_by_direction_px[label] for label in PITCH_DIRECTION_LABELS])


def bcp_calibration_scale(dot_array: np.ndarray, references: list[tuple[float, float, float]]) -> float:
    """Infer the manual-reference dimensional scale without changing point positions."""
    ratios = []
    for center_x, center_y, radius in references:
        distances = np.hypot(dot_array[:, 0] - center_x, dot_array[:, 1] - center_y)
        nearest = int(np.argmin(distances))
        if distances[nearest] <= radius:
            ratios.append(radius * 2 / dot_array[nearest, 2])
    return float(np.median(ratios)) if ratios else 1.0


def calibrate_bcp_dimensions(
    dot_array: np.ndarray,
    references: list[tuple[float, float, float]],
) -> np.ndarray:
    """Use manually marked dot diameters to calibrate the fitted intensity-core size."""
    scale = bcp_calibration_scale(dot_array, references)
    calibrated = dot_array.copy()
    calibrated[:, 2:5] *= scale
    calibrated[:, 6] *= scale**2
    return calibrated


def analyze_bcp_dots(
    image: np.ndarray,
    pixel_size_nm: float | None,
    references: list[tuple[float, float, float]] | None = None,
    expected_diameter_px: float | None = None,
    min_area_fraction: float = 0.25,
    local_horizontal_sections: int = 4,
    local_vertical_sections: int = 4,
    use_local_segmentation: bool = True,
    use_dog_contrast: bool = True,
    internal_hole_fraction: float = 0.12,
) -> BCPAnalysisResult:
    """Detect perpendicular BCP dots, fit their dimensions, and mark grain boundaries."""
    if min(image.shape) < 32:
        raise ValueError("图像过小，无法识别 BCP 点阵。")
    references = references or []
    dots, contour_segments, components = connected_region_bcp_dots(
        image,
        references,
        expected_diameter_px,
        min_area_fraction,
        internal_hole_fraction,
        local_horizontal_sections,
        local_vertical_sections,
        use_local_segmentation,
        use_dog_contrast,
    )
    if len(dots) < 4:
        raise ValueError("识别到的 BCP 点太少；请使用对比度更清晰的俯视图，或关闭预处理后重试。")
    dot_array = np.asarray(dots, dtype=float)
    calibration_scale = bcp_calibration_scale(dot_array, references)
    dot_array = calibrate_bcp_dimensions(dot_array, references)
    centers = dot_array[:, :2]
    directional_cds = np.asarray([component_directional_cds(component) for component in components]) * calibration_scale
    triangulation_segments, directional_pitches, boundary_segments, boundary_indices, spacing = bcp_lattice_geometry(centers)
    return BCPAnalysisResult(
        centers_px=centers,
        equivalent_diameters_px=dot_array[:, 2],
        major_axes_px=dot_array[:, 3],
        minor_axes_px=dot_array[:, 4],
        angles_degrees=dot_array[:, 5],
        areas_px=dot_array[:, 6],
        contour_segments_px=contour_segments,
        components_px=components,
        directional_cds_px=directional_cds,
        cd_means_px=np.mean(directional_cds, axis=1),
        triangulation_segments_px=triangulation_segments,
        pitch_values_by_direction_px=directional_pitches,
        boundary_segments_px=boundary_segments,
        boundary_dot_indices=boundary_indices,
        lattice_spacing_px=spacing,
        pixel_size_nm=pixel_size_nm if pixel_size_nm and pixel_size_nm > 0 else float("nan"),
    )


def finalize_bcp_measurements(result: BCPAnalysisResult) -> BCPAnalysisResult:
    """Calculate CD, Delaunay Pitch, and grain candidates after recognition is complete."""
    scale = bcp_result_dimension_scale(result)
    directional_cds = np.asarray([component_directional_cds(component) for component in result.components_px]) * scale
    triangulation_segments, directional_pitches, boundary_segments, boundary_indices, spacing = bcp_lattice_geometry(result.centers_px)
    return BCPAnalysisResult(
        centers_px=result.centers_px,
        equivalent_diameters_px=result.equivalent_diameters_px,
        major_axes_px=result.major_axes_px,
        minor_axes_px=result.minor_axes_px,
        angles_degrees=result.angles_degrees,
        areas_px=result.areas_px,
        contour_segments_px=result.contour_segments_px,
        components_px=result.components_px,
        directional_cds_px=directional_cds,
        cd_means_px=np.mean(directional_cds, axis=1),
        triangulation_segments_px=triangulation_segments,
        pitch_values_by_direction_px=directional_pitches,
        boundary_segments_px=boundary_segments,
        boundary_dot_indices=boundary_indices,
        lattice_spacing_px=spacing,
        pixel_size_nm=result.pixel_size_nm,
    )


class LERLWRApp(AppBase):
    def __init__(self) -> None:
        super().__init__()
        self.title("SEM measure")
        self.minsize(1100, 600)
        self.image_path: Path | None = None
        self.original_image: np.ndarray | None = None
        self.raw_image: np.ndarray | None = None
        self.processed_image: np.ndarray | None = None
        self.bcp_preview_image: np.ndarray | None = None
        self.display_image: ImageTk.PhotoImage | None = None
        self.base_scale = 1.0
        self.display_scale = 1.0
        self.zoom_factor = 1.0
        self.roi_canvas: tuple[float, float, float, float] | None = None
        self.export_roi_bounds_px: tuple[int, int, int, int] | None = None
        self.roi_rectangle: int | None = None
        self.drag_start: tuple[float, float] | None = None
        self.roi_drag_mode: str | None = None
        self.roi_drag_anchor: tuple[float, float] | None = None
        self.roi_start_bounds: tuple[float, float, float, float] | None = None
        self.roi_was_changed = False
        self.fft_roi_canvas: tuple[float, float, float, float] | None = None
        self.fft_roi_drag_start: tuple[float, float] | None = None
        self.fft_roi_mode = False
        self.fft_result: FFTAnalysisResult | None = None
        self.fft_dialog: tk.Toplevel | None = None
        self.fft_spectrum_photo: ImageTk.PhotoImage | None = None
        self.fft_phase_photo: ImageTk.PhotoImage | None = None
        self.fft_reconstruction_photo: ImageTk.PhotoImage | None = None
        self.fft_frequency_plot_photo: ImageTk.PhotoImage | None = None
        self.fft_time_plot_photo: ImageTk.PhotoImage | None = None
        self.fft_3d_plot_photo: ImageTk.PhotoImage | None = None
        self.fft_spectrum_canvas: tk.Canvas | None = None
        self.fft_phase_canvas: tk.Canvas | None = None
        self.fft_reconstruction_canvas: tk.Canvas | None = None
        self.fft_frequency_plot_canvas: tk.Canvas | None = None
        self.fft_time_plot_canvas: tk.Canvas | None = None
        self.fft_3d_plot_canvas: tk.Canvas | None = None
        self.fft_frequency_plot_frame: ttk.LabelFrame | None = None
        self.fft_time_plot_frame: ttk.LabelFrame | None = None
        self.fft_3d_plot_frame: ttk.LabelFrame | None = None
        self.fft_frequency_plot_button: ttk.Button | None = None
        self.fft_time_plot_button: ttk.Button | None = None
        self.fft_3d_plot_button: ttk.Button | None = None
        self.fft_frequency_plot_visible = False
        self.fft_time_plot_visible = False
        self.fft_3d_plot_visible = False
        self.fft_spectrum_zoom = 1.0
        self.fft_phase_zoom = 1.0
        self.fft_reconstruction_zoom = 1.0
        self.fft_pan_canvas: tk.Canvas | None = None
        self.fft_mask_mode = False
        self.fft_mask_start: tuple[tk.Canvas, float, float] | None = None
        self.fft_fine_mask_mode: bool | None = None
        self.fft_fine_mask_last_bin: tuple[int, int] | None = None
        self.fft_fine_mask_changed = False
        self.detected_edge_mask: np.ndarray | None = None
        self.detected_edge_origin: tuple[int, int] = (0, 0)
        self.detected_edge_overlay: ImageTk.PhotoImage | None = None
        self.annotations: list[MeasurementAnnotation] = []
        self.active_annotation_index: int | None = None
        self.annotation_drag_mode: str | None = None
        self.annotation_drag_anchor: tuple[float, float] | None = None
        self.annotation_start_bounds: tuple[float, float, float, float] | None = None
        self.annotation_was_changed = False
        self.annotation_selection_start: tuple[float, float] | None = None
        self.annotation_selection_bounds: tuple[float, float, float, float] | None = None
        self.annotation_selection_rectangle: int | None = None
        self.undo_history: list[EditorState] = []
        self.pending_undo_state: EditorState | None = None
        self.space_held = False
        self.panning = False
        self.result: AnalysisResult | None = None
        self.analysis_origin: tuple[int, int] | None = None
        self.era_line_samples: list[EraLineSample] = []
        self.era_aggregate_result: EraAggregateResult | None = None
        self.era_active_sample_index: int | None = None
        self.era_pending_roi_target: tuple[int, str] | None = None
        self.show_era_rois = True
        self.periodic_bands = []
        self.periodic_origin_px = (0, 0)
        self.periodic_label_rows: dict[int, list[int]] = {1: [], 2: []}
        # Real 2D text bboxes per screen row, shared by periodic interval numbers and
        # ERA sample ROI labels so the two families never cover each other.
        self.label_row_boxes: dict[int, list[tuple[float, float, float, float]]] = {1: [], 2: []}
        # ERA sample ROI tags ("1L"/"1R") keep their own accepted items for redraw/cleanup.
        self.era_roi_label_rows: dict[int, list[int]] = {1: [], 2: []}
        self.periodic_preview_signature = None
        self.era_sample_listbox: tk.Listbox | None = None
        self.bcp_result: BCPAnalysisResult | None = None
        self.bcp_metrics_finalized = False
        self.bcp_reference_circles: list[tuple[float, float, float]] = []
        self.bcp_reference_start: tuple[float, float] | None = None
        self.bcp_reference_preview_radius = 0.0
        self.bcp_reference_mode = False
        self.bcp_reference_active_index: int | None = None
        self.bcp_reference_drag_mode: str | None = None
        self.bcp_reference_drag_anchor: tuple[float, float] | None = None
        self.bcp_reference_start_circle: tuple[float, float, float] | None = None
        self.bcp_completion_mode = False
        self.bcp_completion_drawing = False
        self.bcp_completion_polygon_px: list[tuple[float, float]] = []
        self.bcp_completion_polygons_px: list[list[tuple[float, float]]] = []
        self.bcp_split_mode = False
        self.bcp_split_drawing = False
        self.bcp_split_start_px: tuple[float, float] | None = None
        self.bcp_split_end_px: tuple[float, float] | None = None
        self.bcp_dialog: tk.Toplevel | None = None
        self.bcp_dialog_scroll: VerticalScrollFrame | None = None
        self.fit_style_dialog: tk.Toplevel | None = None
        self.ler_lwr_dialog: tk.Toplevel | None = None
        self.ler_lwr_dialog_scroll: VerticalScrollFrame | None = None
        self.ler_lwr_roi_mode = False
        self.lcdu_cd_samples_nm: list[float] = []
        self.era_lcdu_cd_samples_nm: list[float] = []
        self.lcdu_sample_listbox: tk.Listbox | None = None
        self.metadata_text = "尚未导入 TIFF 文件。"
        self.rotation_degrees = 0.0
        self.info_bar_crop_height_px = 0

        self.pixel_size_var = tk.StringVar(value="")
        self.metadata_var = tk.StringVar(value="尚未读取 TIFF 元数据")
        self.normalize_var = tk.BooleanVar(value=True)
        self.gaussian_denoise_var = tk.BooleanVar(value=True)
        self.blur_method_var = tk.StringVar(value=BLUR_METHOD_GAUSSIAN)
        self.gaussian_kernel_size_var = tk.StringVar(value="3 × 3")
        self.gaussian_sigma_scale_var = tk.DoubleVar(value=1.0)
        self.gaussian_sigma_text_var = tk.StringVar(value="1.00（标准）")
        self.gaussian_kernel_preview_var = tk.StringVar(value=gaussian_kernel_preview(3, 1.0))
        self.edge_detector_var = tk.StringVar(value=EDGE_DETECTOR_ERA)
        self.era_polarity_var = tk.StringVar(value=ERA_POLARITY_AUTO)
        self.era_polynomial_degree_var = tk.StringVar(value=str(ERA_DEFAULT_POLYNOMIAL_DEGREE))
        self.auto_line_polarity_var = tk.StringVar(value=AUTO_LINE_BRIGHT)
        self.auto_line_use_roi_var = tk.BooleanVar(value=False)
        self.auto_line_mode_var = tk.StringVar(value=AUTO_MODE_PERIODIC)
        self.periodic_preview_visible_var = tk.BooleanVar(value=True)
        self.periodic_reference_interval_var = tk.StringVar(value="1")
        self.periodic_reference_kind_var = tk.StringVar(value="请选择")
        self.periodic_target_kind_var = tk.StringVar(value="槽")
        self.periodic_left_position_var = tk.StringVar(value="亮带中心")
        self.periodic_right_position_var = tk.StringVar(value="亮带中心")
        self.bcp_use_dog_var = tk.BooleanVar(value=False)
        self.background_enabled_var = tk.BooleanVar(value=False)
        self.background_degree_var = tk.StringVar(value=str(BACKGROUND_DEFAULT_DEGREE))
        # Last *applied* background configuration.  The Tk control variables
        # change before the callback fires, so undo must snapshot the previous
        # applied config (not the freshly-written flag) for it to restore the
        # actual pre-change state.  Also captures the degree chosen while the
        # switch is still off, so an off→on toggle applies that remembered
        # degree rather than resetting to the "off" placeholder degree.
        self._background_last_applied = (False, BACKGROUND_DEFAULT_DEGREE)
        self.fft_window_var = tk.StringVar(value=FFT_WINDOW_HANN)
        self.fft_query_var = tk.StringVar(value="尚未计算二维 FFT。")
        self.fft_delete_fx_var = tk.StringVar(value="")
        self.fft_delete_fy_var = tk.StringVar(value="")
        self.fft_mask_brush_radius_var = tk.IntVar(value=0)
        self.sigma_multiplier_var = tk.DoubleVar(value=3.0)
        self.outlier_level_var = tk.StringVar(value=DEFAULT_OUTLIER_LEVEL)
        self.lcdu_summary_var = tk.StringVar(value="LCDU 样本：0 条线")
        self.rotation_var = tk.StringVar(value="0.000")
        self.pitch_confirm_var = tk.BooleanVar(value=False)
        self.measurement_tool_var = tk.StringVar(value="框选标注")
        self.measurement_color = ANNOTATION_COLORS["length"]
        self.zoom_slider_var = tk.DoubleVar(value=1.0)
        self.zoom_percent_var = tk.StringVar(value="100")
        self.recognition_duration_var = tk.StringVar(value="识别耗时：—")
        self.status_var = tk.StringVar(value="打开 SEM 图像后，可框选线条分析，或直接识别整图 BCP 点阵。")
        self.result_var = tk.StringVar(value="尚未分析")
        self.bcp_reference_var = tk.StringVar(value="当前没有手动样本。")
        self.bcp_expected_diameter_var = tk.StringVar(value="")
        self.bcp_expected_unit_var = tk.StringVar(value="nm")
        self.bcp_min_area_fraction_var = tk.StringVar(value="0.25")
        self.bcp_internal_hole_fraction_var = tk.StringVar(value="0.12")
        self.bcp_horizontal_sections_var = tk.StringVar(value="4")
        self.bcp_vertical_sections_var = tk.StringVar(value="4")
        self.bcp_use_local_segmentation_var = tk.BooleanVar(value=True)
        self.bcp_line_display_var = tk.StringVar(value=TRIANGULATION_DISPLAY_ALL)
        self.bcp_triangulation_overlay_var = tk.BooleanVar(value=True)
        self.bcp_grain_overlay_var = tk.BooleanVar(value=True)
        self.bcp_centroid_layout_overlay_var = tk.BooleanVar(value=False)
        self.fit_line_width_var = tk.StringVar(value=DEFAULT_FIT_LINE_WIDTH)
        self.bcp_reference_display_var = tk.BooleanVar(value=False)
        self.bcp_contour_width_var = tk.StringVar(value=DEFAULT_BCP_OVERLAY_LINE_WIDTH)
        self.bcp_triangulation_width_var = tk.StringVar(value=DEFAULT_BCP_OVERLAY_LINE_WIDTH)
        self.bcp_centroid_diameter_var = tk.StringVar(value=DEFAULT_BCP_CENTROID_DIAMETER)
        self.bcp_centroid_layout_width_var = tk.StringVar(value=DEFAULT_BCP_OVERLAY_LINE_WIDTH)
        self.bcp_contour_color = DEFAULT_BCP_CONTOUR_COLOR
        self.bcp_triangulation_color = DEFAULT_BCP_TRIANGULATION_COLOR
        self.bcp_centroid_color = DEFAULT_BCP_CENTROID_COLOR
        self.bcp_centroid_layout_color = CENTROID_LAYOUT_OUTLINE_COLOR
        self.bcp_centroid_anchor_color = CENTROID_LAYOUT_ANCHOR_COLOR
        self.fit_left_color = DEFAULT_FIT_LEFT_COLOR
        self.fit_right_color = DEFAULT_FIT_RIGHT_COLOR
        self.grain_overlay_image: ImageTk.PhotoImage | None = None
        self.centroid_layout_overlay_image: ImageTk.PhotoImage | None = None
        # Inline gray-difference (ΔI) curve panel beneath the main SEM canvas.
        # ``gray_difference_y_start`` / ``gray_difference_y_end`` hold the working-image
        # global inclusive/exclusive row range over which the arithmetic mean profile
        # is taken; ``None`` means "not applied yet" and is resolved to the full image
        # height on the first image load.  Display-only: changing this range never
        # mutates image/ROI/sample/results/undo/PSD/FFT/BCP/export state.
        self.gray_difference_y_start: int | None = None
        self.gray_difference_y_end: int | None = None
        self.gray_difference_photo: ImageTk.PhotoImage | None = None
        self.gray_difference_canvas: tk.Canvas | None = None
        self.gray_difference_start_entry_var: tk.StringVar | None = None
        self.gray_difference_end_entry_var: tk.StringVar | None = None
        self.gray_difference_status_var: tk.StringVar | None = None
        # 曲线模式：``平均灰度``（I）或 ``平均灰度差``（ΔI）；下拉切换，默认平均灰度。
        self.gray_difference_mode_var: tk.StringVar | None = None
        # 仅显示层的“非法范围”状态：置位后 update_gray_difference_curve 只清画布、
        # 保留错误提示，直到范围有效或新图/处理源改变时复位。
        self.gray_difference_error: str | None = None
        self._gray_diff_redraw_pending = False
        # 缓存：按（processed_image 对象 id, y_start, y_end）缓存平均 profile，
        # 避免平移/缩放/重绘时反复做整图平均；源或范围变化时失效重算。
        self._gray_diff_cache_key: tuple[int, int, int] | None = None
        self._gray_diff_cached_mean: np.ndarray | None = None
        # 持有缓存对应的源数组引用，防止 ``id()`` 在旧数组被回收后被新对象复用
        # 而返回过期平均；仅是一条引用，不做拷贝、不改图像。
        self._gray_diff_cache_source: np.ndarray | None = None
        self._gray_diff_after_token: str | None = None

        self._build_ui()
        for variable in (self.edge_detector_var, self.era_polarity_var, self.era_polynomial_degree_var,
                         self.outlier_level_var):
            variable.trace_add("write", self.invalidate_line_parameters)
        self.bind("<FocusIn>", self.keep_ler_lwr_dialog_above_main, add="+")
        self.bind_all("<MouseWheel>", self.scroll_active_window, add="+")
        self.bind_all("<Button-4>", self.scroll_active_window, add="+")
        self.bind_all("<Button-5>", self.scroll_active_window, add="+")
        self.bind_all("<Shift-MouseWheel>", self.scroll_active_window, add="+")
        self.bind_all("<Shift-Button-4>", self.scroll_active_window, add="+")
        self.bind_all("<Shift-Button-5>", self.scroll_active_window, add="+")
        self.pixel_size_var.trace_add("write", self.refresh_annotation_labels)

    def _build_ui(self) -> None:
        self.main_scroll = VerticalScrollFrame(self)
        self.main_scroll.pack(fill=tk.BOTH, expand=True)
        body = self.main_scroll.content

        controls = ttk.Frame(body, padding=10)
        controls.pack(side=tk.TOP, fill=tk.X)
        file_menu = tk.Menu(controls, tearoff=False)
        file_menu.add_command(label="打开 SEM 图像", command=self.open_image)
        file_menu.add_command(label="查看 TIFF 元数据", command=self.show_metadata)
        file_menu.add_separator()
        outlier_menu = tk.Menu(file_menu, tearoff=False)
        for label in OUTLIER_LEVELS:
            outlier_menu.add_radiobutton(
                label=label,
                variable=self.outlier_level_var,
                value=label,
                command=self.change_outlier_level,
            )
        file_menu.add_cascade(label="异常点剔除", menu=outlier_menu)
        file_menu.add_separator()
        file_menu.add_command(label="拟合线条样式", command=self.open_fit_line_style_dialog)
        file_menu.add_command(label="导出 CSV", command=self.export_csv)
        file_menu.add_command(label="导出处理后图片", command=self.export_processed_image)
        file_menu.add_command(label="导出标注/拟合图片", command=self.export_annotated_image)
        file_menu.add_command(label="导出拟合图片并查看 PSD", command=lambda: self.export_annotated_image(show_psd=True))
        file_menu.add_command(label="查看粗糙度 PSD", command=self.open_roughness_psd)
        ttk.Menubutton(controls, text="菜单 ▾", menu=file_menu).grid(row=0, column=0, padx=(0, 8))
        ttk.Label(controls, text="像素尺寸 (nm/pixel):").grid(row=0, column=1, sticky="e")
        ttk.Entry(controls, textvariable=self.pixel_size_var, width=10).grid(row=0, column=2, padx=(4, 12))
        ttk.Label(controls, textvariable=self.metadata_var, foreground="#426b2d").grid(row=0, column=3, padx=(0, 12), sticky="w")
        self.image_processing_button = ttk.Button(controls, text="图像处理 ▸", command=self.toggle_image_processing_panel)
        self.image_processing_button.grid(row=0, column=4, padx=(0, 12))
        self.analysis_tools_button = ttk.Button(controls, text="分析功能 ▸", command=self.toggle_analysis_tools_panel)
        self.analysis_tools_button.grid(row=0, column=5, padx=(0, 12))

        multiplier = ttk.LabelFrame(controls, text="显示/导出倍数", padding=(8, 2))
        multiplier.grid(row=0, column=6, padx=(8, 0), sticky="ew")
        ttk.Scale(
            multiplier,
            from_=0.5,
            to=6.0,
            orient=tk.HORIZONTAL,
            variable=self.sigma_multiplier_var,
            command=lambda _value: self.update_displayed_results(),
            length=180,
        ).grid(row=0, column=0, padx=(0, 8))
        ttk.Label(multiplier, textvariable=self.sigma_multiplier_var, width=4).grid(row=0, column=1)

        self.image_processing_panel = ttk.LabelFrame(body, text="图像处理", padding=(10, 6))
        self.image_processing_panel_visible = False

        # 预处理行：归一化/平滑/模糊方法与核/σ/BCP DoG/权重矩阵整行独立全宽。
        # 之前的这些控件直接 pack 到 image_processing_panel 的 LEFT，被排在同 parent
        # 的 TOP（背景行）与 BOTTOM（倾角校正行）之后，只剩狭窄 cavity，可能整行裁掉。
        # 现在全部移入这条 TOP fillX 的 preprocessing_row，作为独立一行。
        preprocessing_row = ttk.Frame(self.image_processing_panel)
        preprocessing_row.pack(side=tk.TOP, fill=tk.X, pady=(0, 2))
        ttk.Checkbutton(
            preprocessing_row,
            text="归一化（1%–99%）",
            variable=self.normalize_var,
            command=self.refresh_image_preprocessing,
        ).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Checkbutton(
            preprocessing_row,
            text="启用平滑",
            variable=self.gaussian_denoise_var,
            command=self.refresh_image_preprocessing,
        ).pack(side=tk.LEFT, padx=(0, 5))
        blur_selector = ttk.Combobox(
            preprocessing_row,
            textvariable=self.blur_method_var,
            state="readonly",
            values=(BLUR_METHOD_GAUSSIAN, BLUR_METHOD_MEAN),
            width=15,
        )
        blur_selector.pack(side=tk.LEFT, padx=(0, 5))
        blur_selector.bind("<<ComboboxSelected>>", self.refresh_image_preprocessing)
        kernel_selector = ttk.Combobox(
            preprocessing_row,
            textvariable=self.gaussian_kernel_size_var,
            state="readonly",
            values=tuple(f"{size} × {size}" for size in GAUSSIAN_KERNEL_SIZES),
            width=7,
        )
        kernel_selector.pack(side=tk.LEFT, padx=(0, 18))
        kernel_selector.bind("<<ComboboxSelected>>", self.refresh_image_preprocessing)
        sigma_controls = ttk.Frame(preprocessing_row)
        sigma_controls.pack(side=tk.LEFT, padx=(0, 18))
        ttk.Label(sigma_controls, text="σ（相对默认）：").pack(side=tk.LEFT)
        ttk.Scale(
            sigma_controls,
            from_=GAUSSIAN_SIGMA_SCALE_MIN,
            to=GAUSSIAN_SIGMA_SCALE_MAX,
            orient=tk.HORIZONTAL,
            variable=self.gaussian_sigma_scale_var,
            command=self.refresh_image_preprocessing,
            length=95,
        ).pack(side=tk.LEFT, padx=(3, 5))
        ttk.Label(sigma_controls, textvariable=self.gaussian_sigma_text_var, width=10).pack(side=tk.LEFT)
        ttk.Checkbutton(
            preprocessing_row,
            text="BCP DoG 对比增强（显示/识别）",
            variable=self.bcp_use_dog_var,
            command=self.refresh_bcp_contrast,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(
            preprocessing_row,
            text="默认关闭；DoG 过强时可取消勾选，改以原始亮暗强度分割。",
            foreground="#666666",
        ).pack(side=tk.LEFT)
        ttk.Label(
            preprocessing_row,
            textvariable=self.gaussian_kernel_preview_var,
            justify=tk.LEFT,
            font=("Menlo", 9),
        ).pack(side=tk.RIGHT, padx=(18, 0))

        # 背景校正：独立一行（TOP fillX），默认关闭，一阶平面默认，可选二阶曲面。
        background_row = ttk.Frame(self.image_processing_panel)
        background_row.pack(side=tk.TOP, fill=tk.X, pady=(4, 0))
        ttk.Checkbutton(
            background_row,
            text="全图低阶背景校正",
            variable=self.background_enabled_var,
            command=self.background_config_changed,
        ).pack(side=tk.LEFT)
        degree_selector = ttk.Combobox(
            background_row,
            textvariable=self.background_degree_var,
            state="readonly",
            values=tuple(str(degree) for degree in BACKGROUND_DEGREE_OPTIONS),
            width=3,
        )
        degree_selector.pack(side=tk.LEFT, padx=(4, 2))
        degree_selector.bind("<<ComboboxSelected>>", self.background_config_changed)
        ttk.Label(
            background_row,
            text="阶（平面 / 曲面）",
            foreground="#666666",
        ).pack(side=tk.LEFT, padx=(2, 10))
        ttk.Button(
            background_row,
            text="查看灰度 / 灰度差对照",
            command=self.open_profile_review_window,
        ).pack(side=tk.LEFT)
        ttk.Button(
            background_row,
            text="逐行定位诊断",
            command=self.open_line_diagnostics_window,
        ).pack(side=tk.LEFT, padx=(6, 0))
        ttk.Label(
            background_row,
            text="背景作用范围：线条 / FFT / BCP 共用同一处理后图像（DoG 仍仅 BCP）。",
            foreground="#666666",
        ).pack(side=tk.LEFT, padx=(10, 0))

        # 倾角校正底行（BOTTOM fillX），与预处理行 / 背景行互不挤压。
        alignment = ttk.Frame(self.image_processing_panel, padding=(0, 8, 0, 0))
        alignment.pack(side=tk.BOTTOM, fill=tk.X)
        ttk.Label(alignment, text="倾角校正（先于找框）：").pack(side=tk.LEFT)
        ttk.Button(alignment, text="估计倾角 / 预览微调", command=self.auto_align_roi).pack(side=tk.LEFT, padx=6)
        ttk.Button(alignment, text="恢复原始角度", command=self.reset_rotation).pack(side=tk.LEFT)
        ttk.Label(alignment, text="有绿色框时仅用框内估计；应用旋转后重新找框。", foreground="#666666").pack(side=tk.LEFT, padx=8)

        self.analysis_tools_panel = ttk.LabelFrame(body, text="分析功能", padding=(10, 6))
        self.analysis_tools_panel_visible = False
        ttk.Button(self.analysis_tools_panel, text="line", command=self.open_ler_lwr_dialog).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(self.analysis_tools_panel, text="dots", command=self.open_bcp_recognition_dialog).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(self.analysis_tools_panel, text="二维 FFT 频谱 / 相位", command=self.open_fft_dialog).pack(side=tk.LEFT)
        ttk.Label(self.analysis_tools_panel, text="各项分析均在独立窗口中设置与操作。", foreground="#666666").pack(side=tk.LEFT, padx=(12, 0))

        content = ttk.PanedWindow(body, orient=tk.HORIZONTAL)
        self.main_content = content
        content.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        image_frame = ttk.LabelFrame(content, text="图像工作区", padding=5)
        result_frame = ttk.LabelFrame(content, text="分析结果 / 操作提示", padding=8)
        content.add(image_frame, weight=5)
        content.add(result_frame, weight=1)

        image_workspace = ttk.Frame(image_frame)
        image_workspace.pack(fill=tk.BOTH, expand=True)
        left_toolbar = ttk.Frame(image_workspace)
        left_toolbar.pack(side=tk.LEFT, fill=tk.Y, padx=(0, 6))
        selection_toolbar = ttk.LabelFrame(left_toolbar, text="标注选择", padding=(6, 8))
        selection_toolbar.pack(fill=tk.X, pady=(0, 6))
        ttk.Radiobutton(
            selection_toolbar,
            text="框选标注",
            value="框选标注",
            variable=self.measurement_tool_var,
            command=self.change_measurement_tool,
        ).pack(anchor="w", pady=3)
        annotation_toolbar = ttk.LabelFrame(left_toolbar, text="通用标注", padding=(6, 8))
        annotation_toolbar.pack(fill=tk.X)
        for label in ("长度", "矩形", "圆形", "正六边形"):
            ttk.Radiobutton(
                annotation_toolbar,
                text=label,
                value=label,
                variable=self.measurement_tool_var,
                command=self.change_measurement_tool,
            ).pack(anchor="w", pady=3)
        self.color_button = tk.Button(annotation_toolbar, text="长度线颜色", command=self.choose_measurement_color, relief=tk.GROOVE)
        self.color_button.pack(fill=tk.X, pady=(9, 0))
        self.update_measurement_color_button()

        canvas_frame = ttk.Frame(image_workspace)
        canvas_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        # Vertical split: SEM canvas on top, inline gray-difference (ΔI) curve below.
        # Both are separate widgets; the curve is never drawn into the SEM canvas.
        image_pane = self._build_gray_difference_split(canvas_frame, self.build_gray_difference_panel)
        self.canvas = tk.Canvas(image_pane, background="#202020", highlightthickness=0, width=780, height=400, takefocus=True)
        self.image_vertical_scrollbar = ttk.Scrollbar(image_pane, orient=tk.VERTICAL, command=self.canvas.yview)
        self.image_horizontal_scrollbar = ttk.Scrollbar(image_pane, orient=tk.HORIZONTAL, command=self.canvas.xview)
        self.canvas.configure(
            xscrollcommand=self._gray_difference_xscroll,
            yscrollcommand=self.image_vertical_scrollbar.set,
        )
        self.canvas.grid(row=0, column=0, sticky="nsew")
        self.image_vertical_scrollbar.grid(row=0, column=1, sticky="ns")
        self.image_horizontal_scrollbar.grid(row=1, column=0, sticky="ew")
        image_pane.columnconfigure(0, weight=1)
        image_pane.rowconfigure(0, weight=1)

        # 缩放 / 旋转 / 标注管理工具栏：主 SEM 画布下方、灰度曲线面板上方，横向整条。
        zoom_controls = ttk.Frame(image_pane, padding=(4, 6))
        zoom_controls.grid(row=2, column=0, columnspan=2, sticky="ew")
        ttk.Button(zoom_controls, text="−", width=3, command=lambda: self.step_zoom(-ZOOM_STEP)).pack(side=tk.LEFT)
        ttk.Scale(
            zoom_controls,
            from_=ZOOM_MIN,
            to=ZOOM_MAX,
            orient=tk.HORIZONTAL,
            variable=self.zoom_slider_var,
            command=self.zoom_from_slider,
            length=150,
        ).pack(side=tk.LEFT, padx=6)
        ttk.Button(zoom_controls, text="+", width=3, command=lambda: self.step_zoom(ZOOM_STEP)).pack(side=tk.LEFT)
        ttk.Label(zoom_controls, text="缩放").pack(side=tk.LEFT, padx=(8, 3))
        zoom_entry = ttk.Entry(zoom_controls, textvariable=self.zoom_percent_var, width=5)
        zoom_entry.pack(side=tk.LEFT)
        zoom_entry.bind("<Return>", self.apply_zoom_percent_value)
        zoom_entry.bind("<FocusOut>", self.apply_zoom_percent_value)
        ttk.Label(zoom_controls, text="%").pack(side=tk.LEFT, padx=(2, 0))
        ttk.Label(zoom_controls, textvariable=self.recognition_duration_var).pack(side=tk.LEFT, padx=(12, 0))

        ttk.Separator(zoom_controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=12)
        ttk.Label(zoom_controls, text="旋转").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(zoom_controls, text="−1°", width=5, command=lambda: self.rotate_manually(-1.0)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(zoom_controls, text="−0.1°", width=6, command=lambda: self.rotate_manually(-0.1)).pack(side=tk.LEFT, padx=(0, 6))
        rotation_entry = ttk.Entry(zoom_controls, textvariable=self.rotation_var, width=8)
        rotation_entry.pack(side=tk.LEFT, padx=(0, 3))
        rotation_entry.bind("<Return>", lambda _event: self.apply_manual_rotation_value())
        ttk.Label(zoom_controls, text="°").pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(zoom_controls, text="应用", command=self.apply_manual_rotation_value).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(zoom_controls, text="+0.1°", width=6, command=lambda: self.rotate_manually(0.1)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(zoom_controls, text="+1°", width=5, command=lambda: self.rotate_manually(1.0)).pack(side=tk.LEFT)

        ttk.Separator(zoom_controls, orient=tk.VERTICAL).pack(side=tk.LEFT, fill=tk.Y, padx=12)
        ttk.Label(zoom_controls, text="标注管理").pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(zoom_controls, text="删除标注", command=self.delete_active_annotation).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(zoom_controls, text="清空标注", command=self.clear_annotations).pack(side=tk.LEFT)

        # 主 SEM canvas 尺寸变化时，灰度差曲线的物理对齐坐标也变 → 合并调度重绘。
        self.canvas.bind("<Configure>", lambda _event: self._schedule_gray_difference_redraw(), add="+")
        self.canvas.bind("<ButtonPress-1>", self.start_canvas_action)
        self.canvas.bind("<B1-Motion>", self.move_canvas_action)
        self.canvas.bind("<ButtonRelease-1>", self.finish_canvas_action)
        self.canvas.bind("<MouseWheel>", self.zoom_with_space_wheel)
        self.canvas.bind("<Button-4>", self.zoom_with_space_wheel)
        self.canvas.bind("<Button-5>", self.zoom_with_space_wheel)
        self.canvas.bind("<Enter>", lambda _event: self.canvas.focus_set())
        self.canvas.bind("<Motion>", self.update_canvas_cursor)
        self.canvas.bind("<Motion>", self.periodic_hover_motion, add="+")
        self.canvas.bind("<BackSpace>", self.clear_selection)
        self.canvas.bind("<Delete>", self.clear_selection)
        self.bind_all("<KeyPress-space>", self.start_pan_mode)
        self.bind_all("<KeyRelease-space>", self.end_pan_mode)
        self.bind_all("<Command-z>", self.undo_last_action)
        self.bind_all("<Control-z>", self.undo_last_action)
        if DND_AVAILABLE:
            self.drop_target_register(DND_FILES)
            self.dnd_bind("<<Drop>>", self.drop_file)
            self.canvas.drop_target_register(DND_FILES)
            self.canvas.dnd_bind("<<Drop>>", self.drop_file)

        ttk.Label(
            result_frame,
            textvariable=self.result_var,
            justify=tk.LEFT,
            wraplength=260,
            font=("Menlo", 10),
        ).pack(anchor="nw", fill=tk.X, pady=(0, 12))
        lcdu_controls = ttk.LabelFrame(result_frame, text="多线 LCDU", padding=(8, 6))
        lcdu_controls.pack(fill=tk.X, pady=(0, 12))
        self.build_lcdu_controls(lcdu_controls)
        hint = (
            "操作提示\n"
            "1. 点击导入，或从 Finder 直接拖入 TIFF。\n"
            "2. TIFF 会自动读取 SEM 像素尺寸。\n"
            "3. 展开“分析功能”后，可进入 LER/LWR 或 BCP 的设置窗口。\n"
            "4. 测量结果会同步显示在这里；默认输出 3σ，顶部滑块可改为 kσ。\n\n"
            "通用测量：在左侧工具列选择长度、矩形、圆形或正六边形后拖动创建。\n"
            "点击已有图形可移动或调整；尺寸会按 nm/pixel 自动标注。\n"
            "未填写像素尺寸时，通用测量暂以 px 显示。\n\n"
            "底部缩放：拖动滑块、点 − / +，或直接输入百分比后按回车。\n"
            "按住空格 + 鼠标滚轮：以鼠标位置缩放。\n"
            "按住空格 + 左键拖动：平移图像。\n\n"
            "窗口内容：鼠标滚轮上下滚动；按住 Shift + 滚轮可左右滚动。\n\n"
            "“框选标注”会临时框住并选中已有标注，松开鼠标后选择框自动消失。\n"
            "选中通用标注时 Backspace 删除标注。\n\n"
            "“图像处理”可独立切换归一化、可调高斯卷积和 BCP DoG 对比增强。\n"
            "取消 DoG 后，BCP 将以原始亮暗强度进行分割。\n\n"
            "LER/LWR 假设线条沿竖直方向；ROI 在测量窗口中选择，结果会保留在主窗口。"
            "\n\nBCP 点阵：点击“dots”，先标示至少 3 个代表圆柱，再识别整图点位；绿色线为二值连通区域轮廓，蓝线为 Delaunay 三角网，红线为依据局部六重对称取向变化推断的晶界。"
        )
        ttk.Label(result_frame, text=hint, justify=tk.LEFT, wraplength=210).pack(anchor="nw")
        ttk.Label(body, textvariable=self.status_var, anchor="w", padding=(12, 6)).pack(side=tk.BOTTOM, fill=tk.X)

    def open_image(self) -> None:
        filename = filedialog.askopenfilename(
            title="选择 SEM 图像",
            filetypes=[("常用图像", "*.tif *.tiff *.png *.jpg *.jpeg *.bmp *.gif"), ("所有文件", "*.*")],
        )
        if not filename:
            return
        self.load_image(Path(filename))

    def drop_file(self, event: tk.Event) -> str:
        paths = self.tk.splitlist(event.data)
        if not paths:
            return "break"
        if len(paths) > 1:
            self.status_var.set("一次拖入多个文件；已加载第一个文件。")
        self.load_image(Path(paths[0]))
        return "break"

    def load_image(self, path: Path) -> None:
        if self.image_path is not None and path != self.image_path:
            replace = messagebox.askyesno(
                "替换当前图像？",
                "当前窗口已加载一张 SEM 图。导入新图会替换当前结果，不会新开窗口。\n\n是否继续？",
            )
            if not replace:
                return
        try:
            with Image.open(path) as source:
                metadata_pixel_size = read_sem_pixel_size_nm(source)
                self.metadata_text = format_tiff_metadata(source, path)
                image = grayscale_image_uint8(source)
                self.original_image, self.info_bar_crop_height_px = remove_bottom_information_bar(image)
        except (OSError, ValueError) as exc:
            messagebox.showerror("无法读取", f"无法读取图像：\n{exc}")
            return
        self.image_path = path
        self.undo_history.clear()
        self.pending_undo_state = None
        self.rotation_degrees = 0.0
        self.rotation_var.set(f"{self.rotation_degrees:.3f}")
        if hasattr(self, "_background_last_applied"):
            # 载入新图后，背景控件与上次实际应用配置重新对齐（载入不触发
            # record_undo_state，直接同步缓存即可）。
            self._background_last_applied = (self.background_enabled(), self._background_degree_selected())
        self.reset_zoom_control()
        self.rebuild_working_images()
        if metadata_pixel_size is None:
            self.pixel_size_var.set("")
            self.metadata_var.set("无 SEM 像素尺寸；请手动输入")
            self.bcp_expected_unit_var.set("px")
        else:
            self.pixel_size_var.set(f"{metadata_pixel_size:.8g}")
            self.metadata_var.set(f"TIFF 元数据：{metadata_pixel_size:.6g} nm/pixel")
            self.bcp_expected_unit_var.set("nm")
        self.result = None
        self.analysis_origin = None
        self.bcp_result = None
        self.clear_fft_analysis(clear_roi=True)
        self.recognition_duration_var.set("识别耗时：—")
        self.clear_bcp_completion_selection(redraw=False)
        self.discard_bcp_reference_circles()
        self.lcdu_cd_samples_nm.clear()
        self.update_lcdu_summary_text()
        self.roi_canvas = None
        self.export_roi_bounds_px = None
        self.clear_era_line_samples(redraw=False)
        self.clear_auto_line_candidates(redraw=False)
        self.annotations.clear()
        self.active_annotation_index = None
        # 新图重置灰度差曲线到整幅高度，并清除旧的非法范围显示状态/排队重绘；
        # 下一帧 draw_image 会按实际尺寸约束并重绘合法范围。
        self.gray_difference_y_start = None
        self.gray_difference_y_end = None
        self.invalidate_gray_difference_cache()
        self._cancel_gray_difference_redraw()
        self.gray_difference_error = None
        status_var = getattr(self, "gray_difference_status_var", None)
        if status_var is not None:
            status_var.set("")
        self.draw_image(reset_view=True)
        self.result_var.set("打开 LER/LWR 测量窗口，可自动找线并测量，或手动选择单边 ROI。")
        crop_note = f"；已自动裁掉底部信息栏 {self.info_bar_crop_height_px} px" if self.info_bar_crop_height_px else ""
        self.status_var.set(
            f"已打开：{self.image_path.name}  ({self.raw_image.shape[1]} × {self.raw_image.shape[0]} px)；"
            f"当前图像处理：{self.preprocessing_description()}{crop_note}"
        )

    def snapshot_editor_state(self) -> EditorState:
        annotations = [MeasurementAnnotation(item.kind, item.bounds_px, item.color) for item in self.annotations]
        return EditorState(
            None if self.era_pending_roi_target is not None else self.roi_canvas,
            annotations,
            self.active_annotation_index,
            self.rotation_degrees,
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.gaussian_kernel_size_var.get(),
            self.gaussian_sigma_scale_var.get(),
            self.blur_method_var.get(),
            self.bcp_use_dog_var.get(),
            self.result,
            self.analysis_origin,
            self.bcp_result,
            self.bcp_metrics_finalized,
            [replace(sample) for sample in self.era_line_samples],
            self.era_aggregate_result,
            self.show_era_rois,
            getattr(self, "export_roi_bounds_px", None),
            tuple((name, getattr(self, name).get()) for name in (
                "edge_detector_var",
                "era_polarity_var", "era_polynomial_degree_var", "outlier_level_var") if hasattr(self, name)),
            background_enabled=self.background_enabled(),
            background_degree=self._background_degree_selected(),
        )

    def record_undo_state(self) -> None:
        if self.raw_image is None:
            return
        self.undo_history.append(self.snapshot_editor_state())
        del self.undo_history[:-MAX_UNDO_STEPS]

    def begin_undoable_edit(self) -> None:
        self.pending_undo_state = self.snapshot_editor_state() if self.raw_image is not None else None

    def commit_undoable_edit(self) -> None:
        if self.pending_undo_state is not None:
            self.undo_history.append(self.pending_undo_state)
            del self.undo_history[:-MAX_UNDO_STEPS]
        self.pending_undo_state = None

    def undo_last_action(self, _event: tk.Event | None = None) -> str:
        if not self.undo_history:
            self.status_var.set("没有可撤销的操作。")
            return "break"
        state = self.undo_history.pop()
        self.clear_periodic_preview()
        self.roi_canvas = state.roi_canvas
        self.export_roi_bounds_px = state.export_roi_bounds_px
        self.annotations = [MeasurementAnnotation(item.kind, item.bounds_px, item.color) for item in state.annotations]
        self.active_annotation_index = state.active_annotation_index
        self.rotation_degrees = state.rotation_degrees
        self.rotation_var.set(f"{self.rotation_degrees:.3f}")
        self.normalize_var.set(state.normalize_enabled)
        self.gaussian_denoise_var.set(state.gaussian_denoise_enabled)
        self.gaussian_kernel_size_var.set(state.gaussian_kernel_size)
        self.gaussian_sigma_scale_var.set(state.gaussian_sigma_scale)
        self.blur_method_var.set(state.blur_method)
        self.bcp_use_dog_var.set(state.bcp_dog_enabled)
        if hasattr(self, "background_enabled_var"):
            self.background_enabled_var.set(state.background_enabled)
        if hasattr(self, "background_degree_var"):
            self.background_degree_var.set(str(state.background_degree))
        if hasattr(self, "_background_last_applied"):
            # 撤销后以快照里保存的（改变前）实际配置为准，供下一次背景切换
            # 判断是否真是变化，以及作为再撤销时的上一配置。
            self._background_last_applied = (state.background_enabled, state.background_degree)
        self.update_gaussian_kernel_preview()
        self._restoring_line_parameters = True
        for name, value in state.line_parameters:
            getattr(self, name).set(value)
        self._restoring_line_parameters = False
        self.result = state.result
        self.analysis_origin = state.analysis_origin
        self.bcp_result = state.bcp_result
        self.bcp_metrics_finalized = state.bcp_metrics_finalized
        self.era_line_samples = [replace(sample) for sample in state.era_line_samples]
        self.era_aggregate_result = state.era_aggregate_result
        self.era_lcdu_cd_samples_nm = [
            sample.paired_result.mean_width_nm for sample in self.era_line_samples
            if sample.paired_result is not None
        ] if self.era_aggregate_result is not None else []
        self.era_active_sample_index = 0 if self.era_line_samples else None
        self.era_pending_roi_target = None
        self.show_era_rois = state.show_era_rois
        if hasattr(self, "pitch_confirm_var"):
            self.pitch_confirm_var.set(any(sample.pitch_next_id is not None for sample in self.era_line_samples))
        periodic_sample = next((sample for sample in self.era_line_samples if sample.edge_profile_kind == "bright_band"), None)
        if periodic_sample is not None:
            self.periodic_preview_signature = periodic_sample.discovery_signature
            self.auto_line_mode_var.set(AUTO_MODE_PERIODIC)
            self.periodic_reference_interval_var.set(str(periodic_sample.reference_interval))
            self.periodic_reference_kind_var.set(next(label for label, value in PERIODIC_KIND_LABELS.items() if value == periodic_sample.reference_kind))
            self.periodic_target_kind_var.set(next(label for label, value in PERIODIC_KIND_LABELS.items() if value == periodic_sample.target_kind))
            self.periodic_left_position_var.set(next(label for label, value in PERIODIC_POSITION_LABELS.items() if value == periodic_sample.left_position_definition))
            self.periodic_right_position_var.set(next(label for label, value in PERIODIC_POSITION_LABELS.items() if value == periodic_sample.right_position_definition))
        self.refresh_era_sample_list()
        self.update_lcdu_summary_text()
        self.rebuild_working_images()
        self.clear_fft_analysis(clear_roi=True)
        self.draw_image()
        if self.result is not None:
            self.update_result_text()
        elif self.bcp_result is not None:
            self.update_bcp_result_text()
        else:
            self.result_var.set("已撤销上一步操作。")
        self.status_var.set("已撤销上一步操作。")
        return "break"

    def rebuild_working_images(self) -> None:
        if self.original_image is None:
            return
        self.raw_image = rotate_grayscale_image(self.original_image, self.rotation_degrees)
        self.processed_image = preprocess_image(
            self.raw_image,
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.gaussian_kernel_size(),
            self.gaussian_sigma_scale(),
            self.blur_method_var.get(),
            background_degree=self.background_degree(),
        )
        self.rebuild_bcp_preview()
        # 处理源变化：平均 profile 缓存失效（源对象 id 相应变化，缓存键自动失配），
        # 并立即按新范围重绘；行范围保持整幅默认或已有合法范围。
        self.invalidate_gray_difference_cache()
        self.update_gray_difference_curve()

    def bcp_preview_diameter_px(self) -> float:
        """Choose a stable DoG preview scale without requiring BCP dialog input."""
        if self.bcp_reference_circles:
            return float(np.median([radius * 2 for _x, _y, radius in self.bcp_reference_circles]))
        try:
            diameter = float(self.bcp_expected_diameter_var.get())
        except ValueError:
            diameter = 0.0
        if diameter > 0:
            if self.bcp_expected_unit_var.get() == "px":
                return diameter
            pixel_size = self.measurement_pixel_size()
            if pixel_size is not None:
                return diameter / pixel_size
        if self.processed_image is None:
            return 12.0
        return float(np.clip(min(self.processed_image.shape) / 30, 8.0, 48.0))

    def rebuild_bcp_preview(self) -> None:
        """Create the optional DoG canvas preview without changing analysis input."""
        self.bcp_preview_image = None
        if self.processed_image is None or not self.bcp_use_dog_var.get():
            return
        response = bcp_response(self.processed_image, 1.0, self.bcp_preview_diameter_px())
        self.bcp_preview_image = normalize_intensity(response)

    def auto_align_roi(self) -> None:
        try:
            if self.era_pending_roi_target is not None:
                raise ValueError("请先完成单边框编辑；倾角估计使用总体 ROI 或全图。")
            roi, _, _, _ = self.selected_ler_lwr_region()
            estimate = estimate_rotation_to_vertical(roi)
            correction = float(estimate.correction_degrees)
            window = tk.Toplevel(self)
            window.title("倾角预览 / 微调")
            window.transient(self)
            angle_var = tk.StringVar(value=f"{self.rotation_degrees + correction:.3f}")
            preview = ttk.Label(window)
            preview.pack(padx=12, pady=12)
            ttk.Label(window, text=describe_tilt_estimate(estimate),
                      anchor=tk.W, justify=tk.LEFT).pack(fill=tk.X, padx=12)
            row = ttk.Frame(window, padding=12)
            row.pack(fill=tk.X)
            ttk.Label(row, text="累计角度（°）：").pack(side=tk.LEFT)
            entry = ttk.Entry(row, textvariable=angle_var, width=9)
            entry.pack(side=tk.LEFT)

            def redraw(*_args):
                try:
                    angle = float(angle_var.get())
                    if not math.isfinite(angle):
                        return
                    # A thumbnail preview only; metrology pixels and all ROIs stay untouched.
                    thumbnail = Image.fromarray(self.processed_image)
                    thumbnail.thumbnail((620, 480))
                    thumbnail = thumbnail.rotate(angle - self.rotation_degrees, resample=Image.Resampling.BILINEAR)
                    preview.image = ImageTk.PhotoImage(thumbnail)
                    preview.configure(image=preview.image)
                except ValueError:
                    pass

            def apply():
                try:
                    self.set_rotation_degrees(float(angle_var.get()))
                    window.destroy()
                except ValueError as exc:
                    messagebox.showwarning("角度无效", str(exc), parent=window)

            def adjust(delta):
                try:
                    angle_var.set(f"{float(angle_var.get()) + delta:.3f}")
                except ValueError:
                    messagebox.showwarning("角度无效", "请输入有效角度后微调。", parent=window)

            for delta in (-0.1, 0.1):
                ttk.Button(row, text=f"{delta:+.1f}°", command=lambda d=delta: adjust(d)).pack(side=tk.LEFT, padx=4)
            ttk.Button(row, text="应用倾角校正", command=apply).pack(side=tk.LEFT, padx=8)
            ttk.Button(row, text="取消", command=window.destroy).pack(side=tk.LEFT)
            angle_var.trace_add("write", redraw)
            redraw()
        except ValueError as exc:
            messagebox.showwarning("无法校正倾角", str(exc))

    def reset_rotation(self) -> None:
        if self.original_image is None or abs(self.rotation_degrees) < 1e-12:
            return
        self.record_undo_state()
        self.rotation_degrees = 0.0
        self.rotation_var.set(f"{self.rotation_degrees:.3f}")
        if hasattr(self, "_background_last_applied"):
            self._background_last_applied = (self.background_enabled(), self._background_degree_selected())
        self.reset_zoom_control()
        self.rebuild_working_images()
        self.result = None
        self.analysis_origin = None
        self.bcp_result = None
        self.clear_fft_analysis(clear_roi=True)
        self.clear_bcp_completion_selection(redraw=False)
        self.discard_bcp_reference_circles()
        self.roi_canvas = None
        self.export_roi_bounds_px = None
        self.clear_era_line_samples(redraw=False)
        self.clear_auto_line_candidates(redraw=False)
        self.clear_annotations(redraw=False, record_history=False)
        self.draw_image(reset_view=True)
        self.result_var.set("已恢复原始图像方向；请重新框选 ROI，或直接使用整图重新识别 / 分析。")
        self.status_var.set("已重置倾角校正。")

    def rotate_manually(self, delta_degrees: float) -> None:
        self.set_rotation_degrees(self.rotation_degrees + delta_degrees)

    def apply_manual_rotation_value(self) -> None:
        try:
            angle = float(self.rotation_var.get())
        except ValueError:
            messagebox.showwarning("角度无效", "请输入数字角度，例如 1.5 或 -0.3。")
            self.rotation_var.set(f"{self.rotation_degrees:.3f}")
            return
        self.set_rotation_degrees(angle)

    def set_rotation_degrees(self, angle_degrees: float) -> None:
        if not math.isfinite(angle_degrees):
            raise ValueError("旋转角度必须为有限数值。")
        if self.original_image is None:
            self.rotation_var.set(f"{self.rotation_degrees:.3f}")
            return
        if math.isclose(angle_degrees, self.rotation_degrees, abs_tol=1e-9):
            self.rotation_var.set(f"{self.rotation_degrees:.3f}")
            return
        self.record_undo_state()
        view_center = self.current_view_center()
        self.rotation_degrees = angle_degrees
        self.rotation_var.set(f"{self.rotation_degrees:.3f}")
        if hasattr(self, "_background_last_applied"):
            # 旋转不改变背景开关/阶数本身，只重建工作图；对齐缓存以保持
            # 后续背景切换的上一配置判断一致。
            self._background_last_applied = (self.background_enabled(), self._background_degree_selected())
        self.rebuild_working_images()
        self.result = None
        self.analysis_origin = None
        self.bcp_result = None
        self.clear_fft_analysis(clear_roi=True)
        self.clear_bcp_completion_selection(redraw=False)
        self.discard_bcp_reference_circles()
        self.roi_canvas = None
        self.export_roi_bounds_px = None
        self.clear_era_line_samples(redraw=False)
        self.clear_auto_line_candidates(redraw=False)
        self.clear_annotations(redraw=False, record_history=False)
        self.draw_image()
        self.restore_view_center(view_center)
        self.result_var.set("图像角度已手动调整；请重新框选 ROI，或直接使用整图重新识别 / 分析。")
        self.status_var.set(f"当前累计旋转角度：{self.rotation_degrees:+.3f}°。")

    def show_metadata(self) -> None:
        window = tk.Toplevel(self)
        window.title("TIFF / SEM 元数据")
        window.geometry("820x650")
        viewer = scrolledtext.ScrolledText(window, wrap=tk.WORD, font=("Menlo", 11))
        viewer.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        viewer.insert("1.0", self.metadata_text)
        viewer.configure(state=tk.DISABLED)

    def toggle_image_processing_panel(self) -> None:
        if self.image_processing_panel_visible:
            self.image_processing_panel.pack_forget()
            self.image_processing_button.configure(text="图像处理 ▸")
        else:
            self.image_processing_panel.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 6), before=self.main_content)
            self.image_processing_button.configure(text="图像处理 ▾")
        self.image_processing_panel_visible = not self.image_processing_panel_visible

    def toggle_analysis_tools_panel(self) -> None:
        if self.analysis_tools_panel_visible:
            self.analysis_tools_panel.pack_forget()
            self.analysis_tools_button.configure(text="分析功能 ▸")
        else:
            self.analysis_tools_panel.pack(side=tk.TOP, fill=tk.X, padx=10, pady=(0, 6), before=self.main_content)
            self.analysis_tools_button.configure(text="分析功能 ▾")
        self.analysis_tools_panel_visible = not self.analysis_tools_panel_visible

    def open_fft_dialog(self) -> None:
        """Open the non-modal 2D FFT viewer and controls."""
        if self.processed_image is None:
            messagebox.showinfo("请先打开图像", "请先打开一张 SEM 图像，再进行二维 FFT。")
            return
        if self.fft_dialog is not None and self.fft_dialog.winfo_exists():
            self.fft_dialog.deiconify()
            self.fft_dialog.lift()
            return
        dialog = tk.Toplevel(self)
        self.fft_dialog = dialog
        dialog.title("二维 FFT：频谱、相位、时域与三维图")
        dialog_height = min(920, max(680, self.winfo_screenheight() - 100))
        dialog.geometry(f"1280x{dialog_height}")
        dialog.minsize(920, 640)
        # Keep this viewer independent of the main window so it can stay on a
        # different display instead of being hidden with its owner.
        dialog.protocol("WM_DELETE_WINDOW", self.close_fft_dialog)
        content = ttk.Frame(dialog, padding=12)
        content.pack(fill=tk.BOTH, expand=True)
        controls = ttk.LabelFrame(content, text="分析区域与输出", padding=(10, 7))
        controls.pack(fill=tk.X)
        ttk.Button(controls, text="框选 FFT 区域", command=self.enable_fft_roi_mode).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(controls, text="使用整张图", command=self.use_full_image_for_fft).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Label(controls, text="边界窗：").pack(side=tk.LEFT)
        ttk.Combobox(
            controls,
            textvariable=self.fft_window_var,
            values=FFT_WINDOW_OPTIONS,
            state="readonly",
            width=16,
        ).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(controls, text="计算 / 刷新", command=self.calculate_fft).pack(side=tk.LEFT, padx=(0, 12))
        ttk.Button(controls, text="导出 PNG + CSV", command=self.export_fft_results).pack(side=tk.LEFT)
        edit_controls = ttk.Frame(content)
        edit_controls.pack(fill=tk.X, pady=(7, 0))
        ttk.Button(edit_controls, text="遮掩频率（在图上拖动）", command=self.enable_fft_mask_mode).pack(side=tk.LEFT, padx=(0, 6))
        ttk.Button(edit_controls, text="恢复全部频率", command=self.reset_fft_frequency_mask).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Label(edit_controls, text="精确删除：fx").pack(side=tk.LEFT)
        ttk.Entry(edit_controls, textvariable=self.fft_delete_fx_var, width=10).pack(side=tk.LEFT, padx=(3, 5))
        ttk.Label(edit_controls, text="fy").pack(side=tk.LEFT)
        ttk.Entry(edit_controls, textvariable=self.fft_delete_fy_var, width=10).pack(side=tk.LEFT, padx=(3, 6))
        ttk.Button(edit_controls, text="删除该频率点", command=self.delete_fft_frequency_by_coordinate).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(edit_controls, text="恢复该频率点", command=self.restore_fft_frequency_by_coordinate).pack(side=tk.LEFT, padx=(0, 14))
        ttk.Button(edit_controls, text="逆变换重建", command=self.reconstruct_fft_image).pack(side=tk.LEFT)
        fine_mask_controls = ttk.Frame(content)
        fine_mask_controls.pack(fill=tk.X, pady=(5, 0))
        ttk.Label(fine_mask_controls, text="精细笔刷半径（频率格）：").pack(side=tk.LEFT)
        tk.Spinbox(fine_mask_controls, from_=0, to=12, textvariable=self.fft_mask_brush_radius_var, width=4).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(fine_mask_controls, text="精细遮掩笔刷", command=lambda: self.enable_fft_fine_mask_mode(False)).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Button(fine_mask_controls, text="精细恢复笔刷", command=lambda: self.enable_fft_fine_mask_mode(True)).pack(side=tk.LEFT)
        ttk.Label(
            content,
            text="默认使用当前预处理灰度图；未框选时自动处理整图。细笔刷半径 0 表示单个频率格；所有遮掩与恢复均会同步处理共轭频率。",
            foreground="#555555",
        ).pack(anchor="w", pady=(7, 5))
        images = tk.PanedWindow(
            content,
            orient=tk.HORIZONTAL,
            sashrelief=tk.RAISED,
            sashwidth=8,
            showhandle=True,
            background="#b8b8b8",
        )
        images.pack(fill=tk.BOTH, expand=True)
        spectrum_column = tk.PanedWindow(
            images, orient=tk.VERTICAL, sashrelief=tk.RAISED, sashwidth=7, showhandle=True, background="#b8b8b8"
        )
        phase_column = tk.PanedWindow(
            images, orient=tk.VERTICAL, sashrelief=tk.RAISED, sashwidth=7, showhandle=True, background="#b8b8b8"
        )
        reconstruction_column = tk.PanedWindow(
            images, orient=tk.VERTICAL, sashrelief=tk.RAISED, sashwidth=7, showhandle=True, background="#b8b8b8"
        )
        images.add(spectrum_column, minsize=280)
        images.add(phase_column, minsize=280)
        images.add(reconstruction_column, minsize=280)
        spectrum_frame = ttk.LabelFrame(spectrum_column, text="对数功率频谱（中心 = 零频）", padding=6)
        spectrum_column.add(spectrum_frame, minsize=220)
        self.fft_frequency_plot_frame = ttk.LabelFrame(spectrum_column, text="频域图像（fx / log I）", padding=4)
        phase_frame = ttk.LabelFrame(phase_column, text="相位图（循环色相，−π 至 +π）", padding=6)
        phase_column.add(phase_frame, minsize=220)
        self.fft_3d_plot_frame = ttk.LabelFrame(phase_column, text="三维图像（fx / fy / log I）", padding=4)
        reconstruction_frame = ttk.LabelFrame(reconstruction_column, text="逆变换重建图", padding=6)
        reconstruction_column.add(reconstruction_frame, minsize=220)
        self.fft_time_plot_frame = ttk.LabelFrame(reconstruction_column, text="时域图像（空间 x / 强度）", padding=4)
        spectrum_image_controls = ttk.Frame(spectrum_frame)
        spectrum_image_controls.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(spectrum_image_controls, text="缩小", command=lambda: self.zoom_fft_image_view("spectrum", 0.8)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(spectrum_image_controls, text="放大", command=lambda: self.zoom_fft_image_view("spectrum", 1.25)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(spectrum_image_controls, text="适合窗口", command=lambda: self.reset_fft_image_view_zoom("spectrum")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(spectrum_image_controls, text="拖动", command=lambda: self.enable_fft_pan_mode(self.fft_spectrum_canvas, "频谱图")).pack(side=tk.LEFT)
        self.fft_frequency_plot_button = ttk.Button(spectrum_image_controls, text="频域图 ▸", command=lambda: self.toggle_fft_plot("frequency"))
        self.fft_frequency_plot_button.pack(side=tk.LEFT, padx=(7, 0))
        spectrum_view = ttk.Frame(spectrum_frame)
        spectrum_view.pack(fill=tk.BOTH, expand=True)
        spectrum_x_scroll = ttk.Scrollbar(spectrum_view, orient=tk.HORIZONTAL)
        spectrum_y_scroll = ttk.Scrollbar(spectrum_view, orient=tk.VERTICAL)
        self.fft_spectrum_canvas = tk.Canvas(
            spectrum_view,
            background="#202020",
            width=FFT_VIEW_MAX_SIDE_PX,
            height=FFT_VIEW_MAX_SIDE_PX,
            highlightthickness=0,
            xscrollcommand=spectrum_x_scroll.set,
            yscrollcommand=spectrum_y_scroll.set,
        )
        spectrum_x_scroll.configure(command=self.fft_spectrum_canvas.xview)
        spectrum_y_scroll.configure(command=self.fft_spectrum_canvas.yview)
        spectrum_x_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        spectrum_y_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.fft_spectrum_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        phase_image_controls = ttk.Frame(phase_frame)
        phase_image_controls.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(phase_image_controls, text="缩小", command=lambda: self.zoom_fft_image_view("phase", 0.8)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(phase_image_controls, text="放大", command=lambda: self.zoom_fft_image_view("phase", 1.25)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(phase_image_controls, text="适合窗口", command=lambda: self.reset_fft_image_view_zoom("phase")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(phase_image_controls, text="拖动", command=lambda: self.enable_fft_pan_mode(self.fft_phase_canvas, "相位图")).pack(side=tk.LEFT)
        self.fft_3d_plot_button = ttk.Button(phase_image_controls, text="三维图 ▸", command=lambda: self.toggle_fft_plot("3d"))
        self.fft_3d_plot_button.pack(side=tk.LEFT, padx=(7, 0))
        phase_view = ttk.Frame(phase_frame)
        phase_view.pack(fill=tk.BOTH, expand=True)
        phase_x_scroll = ttk.Scrollbar(phase_view, orient=tk.HORIZONTAL)
        phase_y_scroll = ttk.Scrollbar(phase_view, orient=tk.VERTICAL)
        self.fft_phase_canvas = tk.Canvas(
            phase_view,
            background="#202020",
            width=FFT_VIEW_MAX_SIDE_PX,
            height=FFT_VIEW_MAX_SIDE_PX,
            highlightthickness=0,
            xscrollcommand=phase_x_scroll.set,
            yscrollcommand=phase_y_scroll.set,
        )
        phase_x_scroll.configure(command=self.fft_phase_canvas.xview)
        phase_y_scroll.configure(command=self.fft_phase_canvas.yview)
        phase_x_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        phase_y_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.fft_phase_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        reconstruction_image_controls = ttk.Frame(reconstruction_frame)
        reconstruction_image_controls.pack(fill=tk.X, pady=(0, 5))
        ttk.Button(reconstruction_image_controls, text="缩小", command=lambda: self.zoom_fft_image_view("reconstruction", 0.8)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(reconstruction_image_controls, text="放大", command=lambda: self.zoom_fft_image_view("reconstruction", 1.25)).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(reconstruction_image_controls, text="适合窗口", command=lambda: self.reset_fft_image_view_zoom("reconstruction")).pack(side=tk.LEFT, padx=(0, 4))
        ttk.Button(reconstruction_image_controls, text="拖动", command=lambda: self.enable_fft_pan_mode(self.fft_reconstruction_canvas, "重建图")).pack(side=tk.LEFT)
        self.fft_time_plot_button = ttk.Button(reconstruction_image_controls, text="时域图 ▸", command=lambda: self.toggle_fft_plot("time"))
        self.fft_time_plot_button.pack(side=tk.LEFT, padx=(7, 0))
        reconstruction_view = ttk.Frame(reconstruction_frame)
        reconstruction_view.pack(fill=tk.BOTH, expand=True)
        reconstruction_x_scroll = ttk.Scrollbar(reconstruction_view, orient=tk.HORIZONTAL)
        reconstruction_y_scroll = ttk.Scrollbar(reconstruction_view, orient=tk.VERTICAL)
        self.fft_reconstruction_canvas = tk.Canvas(
            reconstruction_view,
            background="#202020",
            width=FFT_VIEW_MAX_SIDE_PX,
            height=FFT_VIEW_MAX_SIDE_PX,
            highlightthickness=0,
            xscrollcommand=reconstruction_x_scroll.set,
            yscrollcommand=reconstruction_y_scroll.set,
        )
        reconstruction_x_scroll.configure(command=self.fft_reconstruction_canvas.xview)
        reconstruction_y_scroll.configure(command=self.fft_reconstruction_canvas.yview)
        reconstruction_x_scroll.pack(side=tk.BOTTOM, fill=tk.X)
        reconstruction_y_scroll.pack(side=tk.RIGHT, fill=tk.Y)
        self.fft_reconstruction_canvas.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        self.fft_frequency_plot_canvas = tk.Canvas(
            self.fft_frequency_plot_frame,
            background="#181818",
            width=FFT_COORDINATE_VIEW_SIZE[0],
            height=FFT_COORDINATE_VIEW_SIZE[1],
            highlightthickness=0,
        )
        self.fft_frequency_plot_canvas.pack(fill=tk.X)
        self.fft_time_plot_canvas = tk.Canvas(
            self.fft_time_plot_frame,
            background="#181818",
            width=FFT_COORDINATE_VIEW_SIZE[0],
            height=FFT_COORDINATE_VIEW_SIZE[1],
            highlightthickness=0,
        )
        self.fft_time_plot_canvas.pack(fill=tk.X)
        self.fft_3d_plot_canvas = tk.Canvas(
            self.fft_3d_plot_frame,
            background="#181818",
            width=FFT_COORDINATE_VIEW_SIZE[0],
            height=FFT_COORDINATE_VIEW_SIZE[1],
            highlightthickness=0,
        )
        self.fft_3d_plot_canvas.pack(fill=tk.X)
        for canvas in (self.fft_spectrum_canvas, self.fft_phase_canvas):
            canvas.bind("<ButtonPress-1>", self.start_fft_canvas_action)
            canvas.bind("<B1-Motion>", self.move_fft_canvas_action)
            canvas.bind("<ButtonRelease-1>", self.finish_fft_canvas_action)
        self.fft_reconstruction_canvas.bind("<ButtonPress-1>", self.start_fft_reconstruction_action)
        self.fft_reconstruction_canvas.bind("<B1-Motion>", self.move_fft_reconstruction_action)
        self.fft_reconstruction_canvas.bind("<ButtonRelease-1>", self.finish_fft_reconstruction_action)
        ttk.Label(content, textvariable=self.fft_query_var, font=("Menlo", 11), justify=tk.LEFT).pack(anchor="w", pady=(8, 0))
        if self.fft_result is not None:
            self.render_fft_result()
        else:
            self.fft_query_var.set("请在主图拖动框选区域，或直接点“计算 / 刷新”分析整图。")

    def toggle_fft_plot(self, plot_name: str) -> None:
        """Expand or collapse one of the optional frequency/time/3D displays."""
        if plot_name == "frequency":
            visible_attribute = "fft_frequency_plot_visible"
            frame = self.fft_frequency_plot_frame
            button = self.fft_frequency_plot_button
            label = "频域图"
        elif plot_name == "time":
            visible_attribute = "fft_time_plot_visible"
            frame = self.fft_time_plot_frame
            button = self.fft_time_plot_button
            label = "时域图"
        else:
            visible_attribute = "fft_3d_plot_visible"
            frame = self.fft_3d_plot_frame
            button = self.fft_3d_plot_button
            label = "三维图"
        visible = not getattr(self, visible_attribute)
        setattr(self, visible_attribute, visible)
        if frame is not None:
            if visible:
                frame.master.add(frame, minsize=150)
            else:
                frame.master.forget(frame)
        if button is not None:
            button.configure(text=f"{label} {'▾' if visible else '▸'}")
        if visible and self.fft_result is not None:
            self.render_fft_result()

    def close_fft_dialog(self) -> None:
        if self.fft_dialog is not None and self.fft_dialog.winfo_exists():
            self.fft_dialog.destroy()
        self.fft_dialog = None
        self.fft_spectrum_canvas = None
        self.fft_phase_canvas = None
        self.fft_reconstruction_canvas = None
        self.fft_frequency_plot_canvas = None
        self.fft_time_plot_canvas = None
        self.fft_3d_plot_canvas = None
        self.fft_frequency_plot_frame = None
        self.fft_time_plot_frame = None
        self.fft_3d_plot_frame = None
        self.fft_frequency_plot_button = None
        self.fft_time_plot_button = None
        self.fft_3d_plot_button = None
        self.fft_frequency_plot_visible = False
        self.fft_time_plot_visible = False
        self.fft_3d_plot_visible = False
        self.fft_spectrum_photo = None
        self.fft_phase_photo = None
        self.fft_reconstruction_photo = None
        self.fft_frequency_plot_photo = None
        self.fft_time_plot_photo = None
        self.fft_3d_plot_photo = None

    def clear_fft_analysis(self, clear_roi: bool = True) -> None:
        """Invalidate FFT values whenever their working-image coordinates change."""
        self.fft_result = None
        self.fft_roi_mode = False
        self.fft_roi_drag_start = None
        self.fft_mask_mode = False
        self.fft_mask_start = None
        self.fft_fine_mask_mode = None
        self.fft_fine_mask_last_bin = None
        self.fft_fine_mask_changed = False
        self.fft_pan_canvas = None
        self.fft_spectrum_zoom = 1.0
        self.fft_phase_zoom = 1.0
        self.fft_reconstruction_zoom = 1.0
        if clear_roi:
            self.fft_roi_canvas = None
        if self.raw_image is not None:
            self.draw_fft_roi()
        self.clear_fft_viewer()
        if self.fft_dialog is not None and self.fft_dialog.winfo_exists():
            self.fft_query_var.set("当前图像或预处理已改变；请重新选择 FFT 区域并计算。")

    def clear_fft_viewer(self) -> None:
        for canvas in (
            self.fft_spectrum_canvas,
            self.fft_phase_canvas,
            self.fft_reconstruction_canvas,
            self.fft_frequency_plot_canvas,
            self.fft_time_plot_canvas,
            self.fft_3d_plot_canvas,
        ):
            if canvas is not None and canvas.winfo_exists():
                canvas.delete("all")
        self.fft_spectrum_photo = None
        self.fft_phase_photo = None
        self.fft_reconstruction_photo = None
        self.fft_frequency_plot_photo = None
        self.fft_time_plot_photo = None
        self.fft_3d_plot_photo = None

    def enable_fft_roi_mode(self) -> None:
        if self.raw_image is None:
            return
        self.fft_result = None
        self.clear_fft_viewer()
        self.fft_mask_mode = False
        self.fft_fine_mask_mode = None
        self.fft_roi_mode = True
        self.ler_lwr_roi_mode = False
        self.status_var.set("FFT 框选已启用：请在主图拖动鼠标选择区域（最小 16 × 16 px）。")
        self.draw_fft_roi()
        self.focus_set()

    def use_full_image_for_fft(self) -> None:
        self.fft_result = None
        self.clear_fft_viewer()
        self.fft_mask_mode = False
        self.fft_fine_mask_mode = None
        self.fft_roi_canvas = None
        self.fft_roi_mode = False
        self.draw_fft_roi()
        self.fft_query_var.set("已选择整张当前预处理图；点击“计算 / 刷新”执行二维 FFT。")
        self.status_var.set("二维 FFT 将使用整张当前预处理图。")

    def draw_fft_roi(self) -> None:
        self.canvas.delete("fft_roi")
        if self.fft_roi_canvas is None:
            return
        x0, y0, x1, y1 = self.normalized_roi(self.fft_roi_canvas)
        self.fft_roi_canvas = (x0, y0, x1, y1)
        self.canvas.create_rectangle(x0, y0, x1, y1, outline="#ff9f1c", width=2, dash=(6, 3), tags="fft_roi")
        self.canvas.create_text(x0 + 5, y0 + 10, anchor=tk.W, text="FFT", fill="#ffb347", font=("Menlo", 10, "bold"), tags="fft_roi")

    def start_fft_roi(self, event: tk.Event) -> None:
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self.fft_roi_drag_start = (x, y)
        self.fft_roi_canvas = (x, y, x, y)
        self.draw_fft_roi()

    def move_fft_roi(self, event: tk.Event) -> None:
        if self.fft_roi_drag_start is None:
            return
        x0, y0 = self.fft_roi_drag_start
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        self.fft_roi_canvas = self.normalized_roi((x0, y0, x, y))
        self.draw_fft_roi()

    def finish_fft_roi(self, event: tk.Event) -> None:
        self.move_fft_roi(event)
        self.fft_roi_drag_start = None
        self.fft_roi_mode = False
        if self.fft_roi_canvas is None:
            return
        x0, y0, x1, y1 = self.fft_roi_canvas
        width = (x1 - x0) / self.display_scale
        height = (y1 - y0) / self.display_scale
        if width < FFT_MIN_SIDE_PX or height < FFT_MIN_SIDE_PX:
            self.fft_roi_canvas = None
            self.draw_fft_roi()
            self.status_var.set(f"FFT 选区过小；请至少框选 {FFT_MIN_SIDE_PX} × {FFT_MIN_SIDE_PX} px。")
            return
        self.fft_query_var.set(f"FFT 选区：{round(width)} × {round(height)} px；点击“计算 / 刷新”开始。")
        self.status_var.set("FFT 选区已确定；可在二维 FFT 窗口点击“计算 / 刷新”。")

    def selected_fft_region(self) -> tuple[np.ndarray, tuple[int, int, int, int]]:
        if self.processed_image is None:
            raise ValueError("图像未准备完成。")
        if self.fft_roi_canvas is None:
            height, width = self.processed_image.shape
            return self.processed_image, (0, 0, width, height)
        x0, y0, x1, y1 = self.fft_roi_canvas
        left = max(0, math.floor(x0 / self.display_scale))
        top = max(0, math.floor(y0 / self.display_scale))
        right = min(self.processed_image.shape[1], math.ceil(x1 / self.display_scale))
        bottom = min(self.processed_image.shape[0], math.ceil(y1 / self.display_scale))
        if right - left < FFT_MIN_SIDE_PX or bottom - top < FFT_MIN_SIDE_PX:
            raise ValueError(f"FFT 选区至少需要 {FFT_MIN_SIDE_PX} × {FFT_MIN_SIDE_PX} px。")
        return self.processed_image[top:bottom, left:right], (left, top, right, bottom)

    def calculate_fft(self) -> None:
        try:
            region, bounds = self.selected_fft_region()
            self.fft_result = analyze_fft_2d(
                region,
                pixel_size_nm=self.measurement_pixel_size(),
                window_name=self.fft_window_var.get(),
                roi_bounds_px=bounds,
            )
        except ValueError as exc:
            messagebox.showwarning("无法计算二维 FFT", str(exc), parent=self.fft_dialog or self)
            return
        self.fft_spectrum_zoom = 1.0
        self.fft_phase_zoom = 1.0
        self.fft_reconstruction_zoom = 1.0
        self.fft_pan_canvas = None
        self.render_fft_result()
        scope = "整图" if self.fft_roi_canvas is None else f"选区 {bounds[2] - bounds[0]} × {bounds[3] - bounds[1]} px"
        self.status_var.set(f"已计算二维 FFT（{scope}，{self.fft_window_var.get()}）。")

    def render_fft_result(self) -> None:
        if (
            self.fft_result is None
            or self.fft_spectrum_canvas is None
            or self.fft_phase_canvas is None
            or self.fft_reconstruction_canvas is None
            or self.fft_frequency_plot_canvas is None
            or self.fft_time_plot_canvas is None
            or self.fft_3d_plot_canvas is None
        ):
            return
        result = self.fft_result
        height, width = result.source_shape_px
        base_scale = min(1.0, FFT_VIEW_MAX_SIDE_PX / max(width, height))
        spectrum_scale = base_scale * self.fft_spectrum_zoom
        phase_scale = base_scale * self.fft_phase_zoom
        spectrum_size = (max(1, round(width * spectrum_scale)), max(1, round(height * spectrum_scale)))
        phase_size = (max(1, round(width * phase_scale)), max(1, round(height * phase_scale)))
        spectrum_display = result.spectrum_display.copy()
        phase_display = result.phase_display.copy()
        spectrum_display[~result.frequency_keep_mask] = 0
        phase_display[~result.frequency_keep_mask] = 0
        spectrum_image = Image.fromarray(spectrum_display).resize(spectrum_size, Image.Resampling.NEAREST)
        phase_image = Image.fromarray(phase_display, "RGB").resize(phase_size, Image.Resampling.NEAREST)
        self.fft_spectrum_photo = ImageTk.PhotoImage(spectrum_image)
        self.fft_phase_photo = ImageTk.PhotoImage(phase_image)
        if result.reconstruction_display is None:
            reconstruction_display = np.zeros(result.source_shape_px, dtype=np.uint8)
        else:
            reconstruction_display = result.reconstruction_display
        reconstruction_scale = base_scale * self.fft_reconstruction_zoom
        reconstruction_size = (max(1, round(width * reconstruction_scale)), max(1, round(height * reconstruction_scale)))
        reconstruction_image = Image.fromarray(reconstruction_display).resize(reconstruction_size, Image.Resampling.NEAREST)
        self.fft_reconstruction_photo = ImageTk.PhotoImage(reconstruction_image)
        for canvas, photo, image_size in (
            (self.fft_spectrum_canvas, self.fft_spectrum_photo, spectrum_size),
            (self.fft_phase_canvas, self.fft_phase_photo, phase_size),
        ):
            canvas.configure(scrollregion=(0, 0, *image_size))
            canvas.delete("all")
            canvas.create_image(0, 0, image=photo, anchor=tk.NW)
        self.fft_reconstruction_canvas.configure(scrollregion=(0, 0, *reconstruction_size))
        self.fft_reconstruction_canvas.delete("all")
        self.fft_reconstruction_canvas.create_image(0, 0, image=self.fft_reconstruction_photo, anchor=tk.NW)
        if self.fft_frequency_plot_visible:
            zero_row = int(np.argmin(np.abs(result.frequencies_y)))
            frequency_trace = np.log1p(result.intensity[zero_row]).copy()
            frequency_trace[~result.frequency_keep_mask[zero_row]] = 0.0
            frequency_plot = fft_line_chart_rgb(
                result.frequencies_x,
                ((frequency_trace, "功率剖面（fy = 0）", "#56d3ff"),),
                title="频域图像：零纵向频率剖面",
                x_label="fx",
                y_label="log I",
            )
            self.fft_frequency_plot_photo = ImageTk.PhotoImage(Image.fromarray(frequency_plot))
            self.fft_frequency_plot_canvas.configure(width=FFT_COORDINATE_VIEW_SIZE[0], height=FFT_COORDINATE_VIEW_SIZE[1])
            self.fft_frequency_plot_canvas.delete("all")
            self.fft_frequency_plot_canvas.create_image(0, 0, image=self.fft_frequency_plot_photo, anchor=tk.NW)
        else:
            self.fft_frequency_plot_canvas.delete("all")
            self.fft_frequency_plot_photo = None
        if self.fft_time_plot_visible:
            center_row = result.source_shape_px[0] // 2
            source_trace = result.source_image[center_row].astype(float)
            reconstructed = result.reconstructed_image if result.reconstructed_image is not None else result.source_image.astype(float)
            reconstructed_trace = reconstructed[center_row].astype(float)
            time_plot = fft_line_chart_rgb(
                np.arange(result.source_shape_px[1], dtype=float),
                (
                    (source_trace, "原图", "#b9b9b9"),
                    (reconstructed_trace, "当前重构", "#56d3ff"),
                ),
                title="时域图像：中心水平剖面",
                x_label="x",
                y_label="强度",
            )
            self.fft_time_plot_photo = ImageTk.PhotoImage(Image.fromarray(time_plot))
            self.fft_time_plot_canvas.configure(width=FFT_COORDINATE_VIEW_SIZE[0], height=FFT_COORDINATE_VIEW_SIZE[1])
            self.fft_time_plot_canvas.delete("all")
            self.fft_time_plot_canvas.create_image(0, 0, image=self.fft_time_plot_photo, anchor=tk.NW)
        else:
            self.fft_time_plot_canvas.delete("all")
            self.fft_time_plot_photo = None
        if self.fft_3d_plot_visible:
            spectrum_3d = fft_3d_spectrum_rgb(result.intensity, result.frequency_keep_mask)
            self.fft_3d_plot_photo = ImageTk.PhotoImage(Image.fromarray(spectrum_3d))
            self.fft_3d_plot_canvas.configure(width=FFT_COORDINATE_VIEW_SIZE[0], height=FFT_COORDINATE_VIEW_SIZE[1])
            self.fft_3d_plot_canvas.delete("all")
            self.fft_3d_plot_canvas.create_image(0, 0, image=self.fft_3d_plot_photo, anchor=tk.NW)
        else:
            self.fft_3d_plot_canvas.delete("all")
            self.fft_3d_plot_photo = None
        left, top, right, bottom = result.roi_bounds_px
        self.fft_query_var.set(
            f"FFT 已完成：源区域 x={left}…{right}, y={top}…{bottom} px；"
            f"坐标单位 {result.coordinate_unit}。点击图像查询一个频率点；黑色位置表示已遮掩频率。"
        )

    def query_fft_coordinate(self, event: tk.Event) -> None:
        if self.fft_result is None:
            return
        result = self.fft_result
        x = int(np.clip(self.fft_source_coordinate(event.widget.canvasx(event.x), event.widget), 0, result.source_shape_px[1] - 1))
        y = int(np.clip(self.fft_source_coordinate(event.widget.canvasy(event.y), event.widget), 0, result.source_shape_px[0] - 1))
        self.fft_delete_fx_var.set(f"{result.frequencies_x[x]:.8g}")
        self.fft_delete_fy_var.set(f"{result.frequencies_y[y]:.8g}")
        mask_text = "保留" if result.frequency_keep_mask[y, x] else "已遮掩"
        self.fft_query_var.set(
            f"频率坐标：fx={result.frequencies_x[x]:.6g}, fy={result.frequencies_y[y]:.6g} {result.coordinate_unit}    "
            f"强度={result.intensity[y, x]:.6g}    幅值={result.magnitude[y, x]:.6g}    相位={result.phase_radians[y, x]:+.6f} rad    当前：{mask_text}"
        )

    def fft_source_coordinate(self, coordinate: float, canvas: tk.Canvas) -> float:
        scale = self.fft_image_view_scale(canvas)
        return 0.0 if scale <= 0 else coordinate / scale

    def fft_image_view_scale(self, canvas: tk.Canvas) -> float:
        if self.fft_result is None:
            return 1.0
        height, width = self.fft_result.source_shape_px
        base_scale = min(1.0, FFT_VIEW_MAX_SIDE_PX / max(width, height))
        if canvas is self.fft_spectrum_canvas:
            return base_scale * self.fft_spectrum_zoom
        if canvas is self.fft_phase_canvas:
            return base_scale * self.fft_phase_zoom
        return base_scale * self.fft_reconstruction_zoom

    def fft_image_view_parts(self, view_name: str) -> tuple[str, tk.Canvas | None, str]:
        if view_name == "spectrum":
            return "fft_spectrum_zoom", self.fft_spectrum_canvas, "频谱图"
        if view_name == "phase":
            return "fft_phase_zoom", self.fft_phase_canvas, "相位图"
        return "fft_reconstruction_zoom", self.fft_reconstruction_canvas, "重建图"

    def zoom_fft_image_view(self, view_name: str, factor: float) -> None:
        """Scale one FFT image pane without changing either of the other views."""
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先计算二维 FFT，再放大图像。", parent=self.fft_dialog or self)
            return
        attribute, _canvas, label = self.fft_image_view_parts(view_name)
        zoom = float(np.clip(getattr(self, attribute) * factor, 0.5, 12.0))
        if math.isclose(zoom, getattr(self, attribute)):
            return
        setattr(self, attribute, zoom)
        self.render_fft_result()
        self.fft_query_var.set(f"{label}缩放：{zoom * 100:.0f}%（其他两张图不受影响）。")

    def reset_fft_image_view_zoom(self, view_name: str) -> None:
        if self.fft_result is None:
            return
        attribute, canvas, label = self.fft_image_view_parts(view_name)
        setattr(self, attribute, 1.0)
        self.render_fft_result()
        if canvas is not None and canvas.winfo_exists():
            canvas.xview_moveto(0.0)
            canvas.yview_moveto(0.0)
        self.fft_query_var.set(f"{label}已恢复为适合窗口大小。")

    def enable_fft_pan_mode(self, canvas: tk.Canvas | None, label: str) -> None:
        if self.fft_result is None or canvas is None:
            messagebox.showinfo("请先计算 FFT", "请先计算二维 FFT，再拖动图像。", parent=self.fft_dialog or self)
            return
        self.fft_mask_mode = False
        self.fft_mask_start = None
        self.fft_pan_canvas = canvas
        self.fft_fine_mask_mode = None
        canvas.focus_set()
        self.fft_query_var.set(f"{label}拖动模式：在该图上按住左键拖动平移；松开后自动返回普通操作。")

    def enable_fft_mask_mode(self) -> None:
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先点击“计算 / 刷新”，再遮掩频率。", parent=self.fft_dialog or self)
            return
        self.fft_pan_canvas = None
        self.fft_fine_mask_mode = None
        self.fft_mask_mode = True
        self.fft_query_var.set("频率遮掩模式：请在频谱图或相位图上拖动矩形。程序会同步遮掩其共轭镜像频率。")

    def enable_fft_fine_mask_mode(self, keep_frequency: bool) -> None:
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先点击“计算 / 刷新”，再使用精细笔刷。", parent=self.fft_dialog or self)
            return
        self.fft_pan_canvas = None
        self.fft_mask_mode = False
        self.fft_mask_start = None
        self.fft_fine_mask_mode = keep_frequency
        self.fft_fine_mask_last_bin = None
        self.fft_fine_mask_changed = False
        action = "恢复" if keep_frequency else "遮掩"
        self.fft_query_var.set(f"精细{action}笔刷：在频谱图或相位图拖动一次；半径 {self.fft_mask_brush_radius()} 格，0 表示单格。")

    def start_fft_canvas_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            event.widget.scan_mark(event.x, event.y)
            return
        if self.fft_fine_mask_mode is not None:
            self.paint_fft_fine_mask(event)
            return
        if not self.fft_mask_mode:
            self.query_fft_coordinate(event)
            return
        canvas = event.widget
        x, y = canvas.canvasx(event.x), canvas.canvasy(event.y)
        self.fft_mask_start = (canvas, x, y)
        canvas.delete("fft_mask_preview")
        canvas.create_rectangle(x, y, x, y, outline="#ff4d4f", width=2, dash=(4, 2), tags="fft_mask_preview")

    def move_fft_canvas_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            event.widget.scan_dragto(event.x, event.y, gain=1)
            return
        if self.fft_fine_mask_mode is not None:
            self.paint_fft_fine_mask(event)
            return
        if self.fft_mask_start is None:
            return
        canvas, start_x, start_y = self.fft_mask_start
        if event.widget is not canvas:
            return
        canvas.coords("fft_mask_preview", start_x, start_y, canvas.canvasx(event.x), canvas.canvasy(event.y))

    def finish_fft_canvas_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            self.fft_pan_canvas = None
            self.fft_query_var.set("图像已平移；可继续点击读取坐标，或选择“遮掩频率”进行框选。")
            return
        if self.fft_fine_mask_mode is not None:
            event.widget.delete("fft_brush_preview")
            changed = self.fft_fine_mask_changed
            self.fft_fine_mask_mode = None
            self.fft_fine_mask_last_bin = None
            self.fft_fine_mask_changed = False
            if changed:
                self.reconstruct_fft_image()
            return
        if self.fft_mask_start is None or self.fft_result is None:
            return
        canvas, start_x, start_y = self.fft_mask_start
        if event.widget is not canvas:
            return
        end_x, end_y = canvas.canvasx(event.x), canvas.canvasy(event.y)
        canvas.delete("fft_mask_preview")
        self.fft_mask_start = None
        self.fft_mask_mode = False
        result = self.fft_result
        x0, x1 = sorted((self.fft_source_coordinate(start_x, canvas), self.fft_source_coordinate(end_x, canvas)))
        y0, y1 = sorted((self.fft_source_coordinate(start_y, canvas), self.fft_source_coordinate(end_y, canvas)))
        left = int(np.clip(math.floor(x0), 0, result.source_shape_px[1] - 1))
        right = int(np.clip(math.ceil(x1), 0, result.source_shape_px[1] - 1))
        top = int(np.clip(math.floor(y0), 0, result.source_shape_px[0] - 1))
        bottom = int(np.clip(math.ceil(y1), 0, result.source_shape_px[0] - 1))
        self.apply_fft_mask_bounds(left, top, right, bottom)

    def start_fft_reconstruction_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            event.widget.scan_mark(event.x, event.y)

    def move_fft_reconstruction_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            event.widget.scan_dragto(event.x, event.y, gain=1)

    def finish_fft_reconstruction_action(self, event: tk.Event) -> None:
        if event.widget is self.fft_pan_canvas:
            self.fft_pan_canvas = None
            self.fft_query_var.set("重建图已平移；可继续使用上方控制缩放或再次选择“拖动”。")

    def paint_fft_fine_mask(self, event: tk.Event) -> None:
        """Apply one small symmetric brush stamp without reconstructing per motion event."""
        if self.fft_result is None or self.fft_fine_mask_mode is None:
            return
        result = self.fft_result
        canvas = event.widget
        column = int(np.clip(self.fft_source_coordinate(canvas.canvasx(event.x), canvas), 0, result.source_shape_px[1] - 1))
        row = int(np.clip(self.fft_source_coordinate(canvas.canvasy(event.y), canvas), 0, result.source_shape_px[0] - 1))
        if (row, column) == self.fft_fine_mask_last_bin:
            return
        radius = self.fft_mask_brush_radius()
        left, right = column - radius, column + radius
        top, bottom = row - radius, row + radius
        self.set_fft_mask_bounds(left, top, right, bottom, keep_frequency=self.fft_fine_mask_mode)
        self.fft_fine_mask_last_bin = (row, column)
        self.fft_fine_mask_changed = True
        scale = self.fft_image_view_scale(canvas)
        canvas.delete("fft_brush_preview")
        canvas.create_rectangle(
            left * scale,
            top * scale,
            (right + 1) * scale,
            (bottom + 1) * scale,
            outline="#5ad8ff" if self.fft_fine_mask_mode else "#ff4d4f",
            width=2,
            dash=(3, 2),
            tags="fft_brush_preview",
        )

    def fft_mask_brush_radius(self) -> int:
        try:
            return int(np.clip(self.fft_mask_brush_radius_var.get(), 0, 12))
        except tk.TclError:
            return 0

    def apply_fft_mask_bounds(self, left: int, top: int, right: int, bottom: int) -> None:
        """Delete a frequency rectangle and its conjugate mirror before reconstruction."""
        self.set_fft_mask_bounds(left, top, right, bottom, keep_frequency=False)
        self.reconstruct_fft_image()

    def set_fft_mask_bounds(self, left: int, top: int, right: int, bottom: int, *, keep_frequency: bool) -> None:
        """Change a frequency rectangle and its conjugate mirror, without reconstruction."""
        if self.fft_result is None:
            return
        result = self.fft_result
        height, width = result.source_shape_px
        left, right = sorted((int(np.clip(left, 0, width - 1)), int(np.clip(right, 0, width - 1))))
        top, bottom = sorted((int(np.clip(top, 0, height - 1)), int(np.clip(bottom, 0, height - 1))))
        selected_y = np.arange(top, bottom + 1)
        selected_x = np.arange(left, right + 1)
        result.frequency_keep_mask[np.ix_(selected_y, selected_x)] = keep_frequency
        mirror_y = np.asarray([fft_conjugate_index(index, height) for index in selected_y])
        mirror_x = np.asarray([fft_conjugate_index(index, width) for index in selected_x])
        result.frequency_keep_mask[np.ix_(mirror_y, mirror_x)] = keep_frequency

    def delete_fft_frequency_by_coordinate(self) -> None:
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先计算二维 FFT。", parent=self.fft_dialog or self)
            return
        try:
            frequency_x = float(self.fft_delete_fx_var.get())
            frequency_y = float(self.fft_delete_fy_var.get())
        except ValueError:
            messagebox.showwarning("频率坐标无效", "请输入数字 fx 和 fy；也可以先点击频谱图自动填入。", parent=self.fft_dialog or self)
            return
        result = self.fft_result
        column = int(np.argmin(np.abs(result.frequencies_x - frequency_x)))
        row = int(np.argmin(np.abs(result.frequencies_y - frequency_y)))
        self.apply_fft_mask_bounds(column, row, column, row)

    def restore_fft_frequency_by_coordinate(self) -> None:
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先计算二维 FFT。", parent=self.fft_dialog or self)
            return
        try:
            frequency_x = float(self.fft_delete_fx_var.get())
            frequency_y = float(self.fft_delete_fy_var.get())
        except ValueError:
            messagebox.showwarning("频率坐标无效", "请输入数字 fx 和 fy；也可以先点击频谱图自动填入。", parent=self.fft_dialog or self)
            return
        result = self.fft_result
        column = int(np.argmin(np.abs(result.frequencies_x - frequency_x)))
        row = int(np.argmin(np.abs(result.frequencies_y - frequency_y)))
        self.set_fft_mask_bounds(column, row, column, row, keep_frequency=True)
        self.reconstruct_fft_image()

    def reset_fft_frequency_mask(self) -> None:
        if self.fft_result is None:
            return
        self.fft_result.frequency_keep_mask.fill(True)
        self.reconstruct_fft_image()

    def reconstruct_fft_image(self) -> None:
        if self.fft_result is None:
            messagebox.showinfo("请先计算 FFT", "请先计算二维 FFT。", parent=self.fft_dialog or self)
            return
        result = self.fft_result
        result.reconstructed_image = inverse_masked_fft(result)
        result.reconstruction_display = fft_reconstruction_display(result.reconstructed_image)
        self.render_fft_result()
        removed = int(result.frequency_keep_mask.size - np.count_nonzero(result.frequency_keep_mask))
        self.fft_query_var.set(f"已完成逆变换重建：已遮掩 {removed} / {result.frequency_keep_mask.size} 个频率栅格（包含自动同步的共轭频率）。")
        self.status_var.set("二维 FFT 频率遮掩已逆变换为重建图；可导出 PNG 与 CSV。")

    def export_fft_results(self) -> None:
        if self.fft_result is None:
            messagebox.showinfo("暂无 FFT 结果", "请先计算二维 FFT。", parent=self.fft_dialog or self)
            return
        initial = f"{self.image_path.stem if self.image_path else 'sem'}_fft"
        target = filedialog.asksaveasfilename(
            title="保存二维 FFT 坐标数据",
            defaultextension=".csv",
            initialfile=f"{initial}_coordinates.csv",
            filetypes=[("CSV 文件", "*.csv")],
            parent=self.fft_dialog or self,
        )
        if not target:
            return
        csv_path = Path(target)
        spectrum_path = csv_path.with_name(f"{csv_path.stem}_spectrum.png")
        phase_path = csv_path.with_name(f"{csv_path.stem}_phase.png")
        reconstruction_path = csv_path.with_name(f"{csv_path.stem}_reconstruction.png")
        result = self.fft_result
        if result.reconstruction_display is None:
            self.reconstruct_fft_image()
        try:
            with open(csv_path, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["source", str(self.image_path) if self.image_path else ""])
                writer.writerow(["fft_window", result.window_name])
                writer.writerow(["coordinate_unit", result.coordinate_unit])
                writer.writerow(["roi_left_px", result.roi_bounds_px[0]])
                writer.writerow(["roi_top_px", result.roi_bounds_px[1]])
                writer.writerow(["roi_right_px", result.roi_bounds_px[2]])
                writer.writerow(["roi_bottom_px", result.roi_bounds_px[3]])
                writer.writerow(["masked_frequency_bin_count", int(result.frequency_keep_mask.size - np.count_nonzero(result.frequency_keep_mask))])
                writer.writerow([])
                writer.writerow(["frequency_x", "frequency_y", "magnitude", "intensity", "phase_radians", "mask_kept"])
                for row_index, frequency_y in enumerate(result.frequencies_y):
                    for column_index, frequency_x in enumerate(result.frequencies_x):
                        writer.writerow([
                            frequency_x,
                            frequency_y,
                            result.magnitude[row_index, column_index],
                            result.intensity[row_index, column_index],
                            result.phase_radians[row_index, column_index],
                            result.frequency_keep_mask[row_index, column_index],
                        ])
            spectrum_display = result.spectrum_display.copy()
            phase_display = result.phase_display.copy()
            spectrum_display[~result.frequency_keep_mask] = 0
            phase_display[~result.frequency_keep_mask] = 0
            Image.fromarray(spectrum_display).save(spectrum_path, "PNG")
            Image.fromarray(phase_display, "RGB").save(phase_path, "PNG")
            if result.reconstruction_display is not None:
                Image.fromarray(result.reconstruction_display).save(reconstruction_path, "PNG")
        except OSError as exc:
            messagebox.showerror("FFT 导出失败", str(exc), parent=self.fft_dialog or self)
            return
        self.status_var.set(f"已导出 FFT：{csv_path.name}、{spectrum_path.name}、{phase_path.name}、{reconstruction_path.name}")
        messagebox.showinfo("FFT 已导出", f"已保存：\n{csv_path}\n{spectrum_path}\n{phase_path}\n{reconstruction_path}", parent=self.fft_dialog or self)

    def gaussian_kernel_size(self) -> int:
        return int(self.gaussian_kernel_size_var.get().split()[0])

    def gaussian_sigma_scale(self) -> float:
        return float(np.clip(self.gaussian_sigma_scale_var.get(), GAUSSIAN_SIGMA_SCALE_MIN, GAUSSIAN_SIGMA_SCALE_MAX))

    def background_enabled(self) -> bool:
        """Whether the low-order additive background correction is active."""
        var = getattr(self, "background_enabled_var", None)
        return bool(var.get()) if var is not None else False

    def background_degree(self) -> int | None:
        """Resolve the current background fit degree, or None when disabled.

        Uses ``getattr`` so headless/mock states without the background widgets
        default to disabled (never mis-read as enabled by an auto-attribute).
        """
        var = getattr(self, "background_enabled_var", None)
        if var is None or not var.get():
            return None
        degree_var = getattr(self, "background_degree_var", None)
        if degree_var is None:
            return BACKGROUND_DEFAULT_DEGREE
        try:
            degree = int(degree_var.get())
        except (ValueError, TypeError):
            return BACKGROUND_DEFAULT_DEGREE
        return degree if degree in BACKGROUND_DEGREE_OPTIONS else BACKGROUND_DEFAULT_DEGREE

    def _background_degree_selected(self) -> int:
        """The background degree the user *selected*, even when disabled.

        ``background_degree()`` returns ``None`` when the switch is off; undo
        snapshots must instead remember the degree chosen in that disabled state
        (not collapse it to the placeholder default), so re-enabling applies the
        remembered degree.  Falls back to the default only on a truly invalid /
        missing selection.
        """
        degree_var = getattr(self, "background_degree_var", None)
        if degree_var is None:
            return BACKGROUND_DEFAULT_DEGREE
        try:
            degree = int(degree_var.get())
        except (ValueError, TypeError):
            return BACKGROUND_DEFAULT_DEGREE
        return degree if degree in BACKGROUND_DEGREE_OPTIONS else BACKGROUND_DEFAULT_DEGREE

    def update_gaussian_kernel_preview(self) -> None:
        sigma_scale = self.gaussian_sigma_scale()
        sigma_text = "1.00（标准）" if math.isclose(sigma_scale, 1.0, abs_tol=0.005) else f"{sigma_scale:.2f}"
        self.gaussian_sigma_text_var.set(sigma_text)
        preview = mean_kernel_preview(self.gaussian_kernel_size()) if self.blur_method_var.get() == BLUR_METHOD_MEAN else gaussian_kernel_preview(self.gaussian_kernel_size(), sigma_scale)
        self.gaussian_kernel_preview_var.set(preview)

    def preprocessing_description(self) -> str:
        parts = []
        if self.background_enabled():
            # 只有真正应用时才声明；关闭状态下只保留候选阶数，不冒充已启用。
            parts.append(f"背景校正（{self._background_degree_selected()} 阶）")
        if self.normalize_var.get():
            parts.append("归一化")
        if self.gaussian_denoise_var.get():
            if self.blur_method_var.get() == BLUR_METHOD_MEAN:
                parts.append(f"{self.gaussian_kernel_size_var.get()} 均值模糊")
            else:
                parts.append(f"{self.gaussian_kernel_size_var.get()} 高斯模糊（σ×{self.gaussian_sigma_scale():.2f}）")
        if self.bcp_use_dog_var.get():
            parts.append("BCP DoG 预览")
        return " + ".join(parts) if parts else "原始灰度图"

    def refresh_image_preprocessing(self, _event: object = None) -> None:
        if self.raw_image is None:
            self.update_gaussian_kernel_preview()
            return
        self.update_gaussian_kernel_preview()
        self.result = None
        self.analysis_origin = None
        self.clear_era_line_samples(redraw=False)
        self.bcp_result = None
        self.clear_fft_analysis(clear_roi=True)
        self.clear_bcp_completion_selection(redraw=False)
        self.clear_auto_line_candidates(redraw=False)
        self.rebuild_working_images()
        self.draw_image()
        self.result_var.set("处理方式已切换；请重新开始分析。")
        self.status_var.set(f"当前使用：{self.preprocessing_description()}")

    def _background_config_resolved(self) -> tuple[bool, int]:
        """Resolve the *current* background switch + degree the user has selected.

        开关关闭时仍返回用户上次在这个关闭状态下选定的 degree（而非丢弃成
        占位 degree），这样再次打开开关时会应用记住的阶数；关闭状态下调整
        预览阶数只改变这个候选，不会把现有测量伪装成另一背景的产物。
        """
        enabled = self.background_enabled()
        degree = self._background_degree_selected()
        return enabled, degree

    def background_config_changed(self, _event: object = None) -> None:
        """背景开关 / 阶数切换：清全部缓存结果但保留几何样本，支持撤销。

        与 normalize/blur 的 ``refresh_image_preprocessing`` 不同——那条路径清空
        几何样本；背景校正只改变平滑/归一化之前的低阶可加背景拟合，切换背景
        必须真正保留 ``EraLineSample`` 的几何、样本 ID、左右 ROI、参考亮带、
        位置定义、overall export crop 以及周期参考关系，只清 edge/paired/error/
        聚合/LCDU/BCP/FFT 缓存并重建 ``processed_image``。切换背景前先记录撤销，
        且记录的是*改变前*的实际配置（``_background_last_applied``），不是刚写入
        的新 flag。
        """
        if self.raw_image is None:
            self.update_gaussian_kernel_preview()
            return
        new_config = self._background_config_resolved()
        previous_enabled, previous_degree = self._background_last_applied
        new_enabled, new_degree = new_config
        # 实际应用的处理只有在“开关状态改变”，或“开启且阶数改变”时才变化。
        # 关闭状态下仅改动候选 degree 不改变 processed_image（background_degree()
        # 在 off 时返回 None），因此必须既不清结果、也不记录撤销，否则会把现有
        # 测量伪装成另一个背景的产物。此时只记住新的候选阶数即可。
        applied_changed = (new_enabled != previous_enabled) or (new_enabled and new_degree != previous_degree)
        if not applied_changed:
            self._background_last_applied = new_config  # 记住 off 状态下的候选阶数
            self.update_gaussian_kernel_preview()
            return
        # 用改变前的配置做撤销快照：短暂把控件置回旧值，快照后再还原控件，
        # 使 record_undo_state 捕获的是旧配置而非刚写入的新 flag。
        saved_enabled = self.background_enabled_var.get()
        saved_degree = self.background_degree_var.get()
        self.background_enabled_var.set(previous_enabled)
        self.background_degree_var.set(str(previous_degree))
        try:
            self.record_undo_state()
        finally:
            self.background_enabled_var.set(saved_enabled)
            self.background_degree_var.set(saved_degree)
        # 提交改变后的配置。
        self._background_last_applied = new_config
        self.update_gaussian_kernel_preview()
        # 保留几何样本，只清全部缓存结果。
        self.invalidate_era_results()
        self.result = None
        self.analysis_origin = None
        self.bcp_result = None
        self.clear_fft_analysis(clear_roi=True)
        self.clear_bcp_completion_selection(redraw=False)
        self.clear_auto_line_candidates(redraw=False)
        self.rebuild_working_images()
        self.draw_image()
        self.result_var.set("背景校正已切换；线样本几何保留，请重新测量。")
        self.status_var.set(f"当前使用：{self.preprocessing_description()}")

    def refresh_bcp_contrast(self) -> None:
        if self.raw_image is None:
            return
        self.bcp_result = None
        self.clear_bcp_completion_selection(redraw=False)
        self.rebuild_bcp_preview()
        self.draw_image()
        mode = "DoG 对比增强" if self.bcp_use_dog_var.get() else "原始亮暗强度"
        self.result_var.set("BCP 对比方式已切换；画布预览已刷新，请重新点击“开始识别”。")
        self.status_var.set(f"画布已切换为：{mode}；LER/LWR 分析输入不变。")

    def _build_gray_difference_split(self, canvas_frame: ttk.Frame, build_panel) -> ttk.Frame:
        """Build the vertical SEM-canvas / gray-difference paned layout.

        在 ``canvas_frame`` 内创建一个垂直 ``ttk.PanedWindow``：上方为 SEM canvas
        宿主 ``image_pane``，下方为「灰度曲线」``LabelFrame``（通过 ``build_panel``
        填装曲线控件）。两个 pane 是彼此分离的 widget，曲线绝不画进 SEM canvas。

        返回 ``image_pane``（SEM canvas 的父容器），供调用方继续挂载画布与滚动条。
        初始尺寸通过 child widget 的请求尺寸（
        ``canvas_split.sashpos`` 仅在真实布局完成后按请求大小设置一次）表达，
        绝不调用 ``ttk.PanedWindow.panes(...)`` 带参数——捆绑 Tk 的签名仅
        ``panes(self)``（查询），带与会直接 ``TypeError``。
        """
        canvas_split = ttk.PanedWindow(canvas_frame, orient=tk.VERTICAL)
        canvas_split.pack(fill=tk.BOTH, expand=True)
        image_pane = ttk.Frame(canvas_split, width=780, height=400)
        difference_pane = ttk.LabelFrame(canvas_split, text="灰度曲线", padding=(4, 4), width=780, height=220)
        canvas_split.add(image_pane, weight=5)
        canvas_split.add(difference_pane, weight=2)
        image_pane.pack_propagate(False)
        difference_pane.pack_propagate(False)
        build_panel(difference_pane)
        return image_pane

    def build_gray_difference_panel(self, parent: ttk.LabelFrame) -> None:
        """Build the inline gray-difference (ΔI) curve panel widget.

        一个单独的 ``ttk.LabelFrame``（不画进 SEM canvas，也不作为任何注释/导出
        图片的一部分）。含一行紧凑控件：曲线模式下拉（``平均灰度`` / ``平均灰度差``，
        默认平均灰度）、平均行范围起/止 y 输入框 + 应用（支持 Return），以及一个只读的
        曲线 Canvas。每次只画一种曲线，切换时整幅重绘（清旧曲线，不叠加）。曲线数据
        只读，不改变图像/ROI/样本/结果/undo。默认平均范围=整幅处理图高度，载图后
        立即绘制，无需点击。重复构建时保留已有模式选择。
        """
        control_row = ttk.Frame(parent)
        control_row.pack(side=tk.TOP, fill=tk.X, pady=(0, 2))
        ttk.Label(control_row, text="曲线").pack(side=tk.LEFT)
        selected_mode = getattr(self, "gray_difference_mode_var", None)
        current_mode = selected_mode.get() if selected_mode is not None else ""
        if current_mode not in GRAY_DIFFERENCE_MODE_LABELS:
            current_mode = GRAY_DIFFERENCE_MODE_INTENSITY
        # 每次只显示一种曲线：平均灰度 I（默认）或平均灰度差 ΔI；重复构建保留已有合法选择。
        self.gray_difference_mode_var = tk.StringVar(parent, value=current_mode)
        mode_selector = ttk.Combobox(
            control_row,
            textvariable=self.gray_difference_mode_var,
            state="readonly",
            values=GRAY_DIFFERENCE_MODE_LABELS,
            width=12,
        )
        mode_selector.pack(side=tk.LEFT, padx=(6, 14))
        mode_selector.bind("<<ComboboxSelected>>", self.gray_difference_mode_changed)
        ttk.Label(control_row, text="平均行范围 y").pack(side=tk.LEFT)
        self.gray_difference_start_entry_var = tk.StringVar(parent, value="")
        start_entry = ttk.Entry(control_row, textvariable=self.gray_difference_start_entry_var, width=6)
        start_entry.pack(side=tk.LEFT, padx=(6, 2))
        ttk.Label(control_row, text="≤ y <").pack(side=tk.LEFT)
        self.gray_difference_end_entry_var = tk.StringVar(parent, value="")
        end_entry = ttk.Entry(control_row, textvariable=self.gray_difference_end_entry_var, width=6)
        end_entry.pack(side=tk.LEFT, padx=(6, 2))
        apply_button = ttk.Button(control_row, text="应用", command=self.gray_difference_view_range)
        apply_button.pack(side=tk.LEFT, padx=(2, 0))
        for widget in (start_entry, end_entry):
            widget.bind("<Return>", self.gray_difference_view_range)
        self.gray_difference_status_var = tk.StringVar(parent, value="未载入图像。")
        self.gray_difference_canvas = tk.Canvas(parent, background="#181818", highlightthickness=0, height=160)
        self.gray_difference_canvas.pack(side=tk.TOP, fill=tk.BOTH, expand=True)
        self.gray_difference_canvas.bind("<Configure>", lambda _event: self._schedule_gray_difference_redraw())
        ttk.Label(parent, textvariable=self.gray_difference_status_var).pack(side=tk.TOP, fill=tk.X, pady=(2, 0))
        # 首绘空状态，之后随载图/处理/尺寸变化刷新。
        self.update_gray_difference_curve()

    def gray_difference_resolved_range(self) -> tuple[int, int] | None:
        """Resolve the mean row range, defaulting to the full image height.

        返回 ``(y_start, y_end)``（包含/不含），仅在没有处理图时返回 ``None``。
        """
        image = getattr(self, "processed_image", None)
        if image is None:
            return None
        height = image.shape[0]
        if height < 1:
            return None
        y_start = self.gray_difference_y_start
        y_end = self.gray_difference_y_end
        if y_start is None or y_end is None:
            # 空则整幅高度。
            y_start, y_end = 0, height
            self.gray_difference_y_start, self.gray_difference_y_end = 0, height
        else:
            y_start = int(np.clip(y_start, 0, height - 1))
            y_end = int(np.clip(y_end, y_start + 1, height))
            self.gray_difference_y_start, self.gray_difference_y_end = y_start, y_end
        return y_start, y_end

    def gray_difference_cached_mean(self, y_start: int, y_end: int) -> np.ndarray:
        """Return the cached (or freshly computed) mean profile for ``y_start:y_end``.

        缓存键为 ``(id(processed_image), y_start, y_end)``；同时持有源数组引用
        ``_gray_diff_cache_source`` 并用 ``is`` 校验同一对象，避免源数组被回收后
        ``id()`` 被新数组复用而返回过期平均。源或范围变化时自动重算；平移/缩放只改
        视口坐标，不触发整图平均重算。只读：不做任何图像赋值。
        """
        image = self.processed_image
        key = (id(image), int(y_start), int(y_end))
        cached = getattr(self, "_gray_diff_cached_mean", None)
        if (cached is not None
                and getattr(self, "_gray_diff_cache_key", None) == key
                and getattr(self, "_gray_diff_cache_source", None) is image):
            return cached
        self._gray_diff_cached_mean = profile_mean_intensity(image, y_start, y_end)
        self._gray_diff_cache_key = key
        self._gray_diff_cache_source = image
        return self._gray_diff_cached_mean

    def invalidate_gray_difference_cache(self) -> None:
        """Drop the cached mean profile (source image or its processing changed)."""
        self._gray_diff_cache_key = None
        self._gray_diff_cached_mean = None
        self._gray_diff_cache_source = None

    @staticmethod
    def gray_difference_widget_root_x(widget: object) -> float | None:
        """Absolute screen x of a widget's left edge via the real Tk API.

        使用 ``winfo_rootx()``（Tk Canvas 没有 ``rootx`` 属性，那是 canvas 的 *坐标*
        方法 ``canvasx`` 之外的另一套 API）；取不到（未布局、已销毁、fake 未实现）
        时返回 ``None``，调用方据此安全退出，不把异常吞成错误对齐。
        """
        getter = getattr(widget, "winfo_rootx", None)
        if getter is None:
            return None
        try:
            return float(getter())
        except (tk.TclError, TypeError, ValueError):
            return None

    def _gray_difference_main_root_x(self) -> float | None:
        """主 SEM canvas 左边界在当前屏幕坐标系中的绝对 x 坐标。

        返回 ``None`` 表示主 canvas 尚未布局（未映射或 ``winfo_rootx`` 不可用）；图表
        据此把数据点画到与主图相同的水平屏幕坐标。
        """
        main = getattr(self, "canvas", None)
        if main is None:
            return None
        try:
            if not main.winfo_ismapped():
                return None
        except (tk.TclError, AttributeError):
            pass
        return self.gray_difference_widget_root_x(main)

    @staticmethod
    def gray_difference_nice_tick_step(scale: float, target_px: float = 100.0) -> int:
        """Pick a 1/2/5×10^k image-pixel tick step whose screen spacing ≈ ``target_px``."""
        if scale <= 0:
            return 1
        raw = max(1.0, float(target_px) / float(scale))
        exponent = int(np.floor(np.log10(raw)))
        base = 10.0 ** exponent
        for factor in (1.0, 2.0, 5.0, 10.0):
            step = factor * base
            if step >= raw:
                return max(1, int(round(step)))
        return max(1, int(round(10.0 * base)))

    @staticmethod
    def gray_difference_mode_value(var: object) -> str:
        """Return the selected curve mode label, defaulting to 平均灰度.

        ``var`` 可为 Tk ``StringVar`` / fake / ``None``。未配置 modevar 的旧 headless
        fixture 及任何非法/空值一律安全默认为 ``平均灰度``（I）；合法选择原样返回。
        """
        if var is None:
            return GRAY_DIFFERENCE_MODE_INTENSITY
        try:
            value = var.get()
        except Exception:
            return GRAY_DIFFERENCE_MODE_INTENSITY
        return value if value in GRAY_DIFFERENCE_MODE_LABELS else GRAY_DIFFERENCE_MODE_INTENSITY

    def gray_difference_mode(self) -> str:
        """当前曲线模式（``平均灰度`` / ``平均灰度差``），缺失时默认 ``平均灰度``。"""
        resolver = getattr(self, "gray_difference_mode_value", None)
        if resolver is None:
            resolver = type(self).gray_difference_mode_value
        return resolver(getattr(self, "gray_difference_mode_var", None))

    def gray_difference_mode_changed(self, _event: object = None) -> None:
        """``<<ComboboxSelected>>`` 回调：按新模式整幅重绘（清旧曲线，不叠加）。

        只切显示模式：同样的 y 范围、同样的缓存平均剖面，不重新做整图平均；不改变
        图像/ROI/样本/结果/undo，也不触碰 BCP DoG 预览。
        """
        self._cancel_gray_difference_redraw()
        self.update_gray_difference_curve()

    def update_gray_difference_curve(self) -> None:
        """Redraw the inline mean curve (平均灰度 I or 平均灰度差 ΔI) from the real image.

        只读、纯显示：先对 ``processed_image`` 所选 y 范围做算术平均（float64，缓存），
        再按模式取 ``I``（默认；x = 工作图列 0..width-1）或 ``ΔI = I[x+1] - I[x]``
        （x = idx + 0.5），用原生 Canvas 画线与刻度，使横轴在任意缩放/水平滚动/空格拖动/重设大小
        时都与上方 SEM 图像素物理对齐（图像外空白保留为空白，不拉伸到面板全宽）。每次
        只画一种曲线，切换模式即整幅重绘。

        屏幕 x 变换（与 ``draw_image`` 的图像 NW 锚点一致）::

            screen_x(x_img) = x_img * display_scale - main.canvasx(0)
                              + main.winfo_rootx() - graph.winfo_rootx()

        数据点 x 图像右边界在 ``x = width``（不是 width+0.5）。顶部保留一行刻度文字带、
        底部预留纵向单位标注带，两者都不改变水平映射（不设左侧数据边距）。不碰 BCP
        DoG 预览、不拟合背景、不改任何测量状态。
        """
        canvas = getattr(self, "gray_difference_canvas", None)
        if canvas is None:
            return
        wig = canvas.winfo_width()
        vig = canvas.winfo_height()
        if wig <= 2:
            # 尚未布局完成：不在此自排，也不调度 after_idle——等真实 <Configure>
            # 事件（回调里合并调度）再画。
            return
        image = getattr(self, "processed_image", None)
        start_var = getattr(self, "gray_difference_start_entry_var", None)
        end_var = getattr(self, "gray_difference_end_entry_var", None)
        status_var = getattr(self, "gray_difference_status_var", None)
        # 非法范围（display-only 错误态）：只清画布并保留错误文字。
        error = getattr(self, "gray_difference_error", None)
        if error is not None:
            canvas.delete("all")
            self.gray_difference_photo = None
            if status_var is not None:
                status_var.set(error)
            return
        if image is None or image.size == 0 or image.ndim != 2:
            canvas.delete("all")
            self.gray_difference_photo = None
            if start_var is not None:
                start_var.set("")
            if end_var is not None:
                end_var.set("")
            if status_var is not None:
                status_var.set("未载入图像。")
            return
        height, width = image.shape
        mode = self.gray_difference_mode()
        is_difference = mode == GRAY_DIFFERENCE_MODE_DIFFERENCE
        unit = "ΔI" if is_difference else "I"
        axis_note = ("x 为列间中点 x+0.5，ΔI = I[x+1] − I[x]。" if is_difference
                     else "x 为工作图列坐标 0..宽度−1，I 为行平均灰度。")
        if is_difference and width < 2:
            canvas.delete("all")
            self.gray_difference_photo = None
            if status_var is not None:
                status_var.set("图像过窄（宽度 1 px），无法计算灰度差。")
            return
        resolved = self.gray_difference_resolved_range()
        if resolved is None:
            canvas.delete("all")
            self.gray_difference_photo = None
            return
        y_start, y_end = resolved
        try:
            mean_profile = self.gray_difference_cached_mean(y_start, y_end)
        except ValueError as exc:
            canvas.delete("all")
            self.gray_difference_photo = None
            if status_var is not None:
                status_var.set(str(exc))
            return
        mean_profile = np.asarray(mean_profile, dtype=float).ravel()
        if len(mean_profile) != width:
            canvas.delete("all")
            self.gray_difference_photo = None
            if status_var is not None:
                status_var.set("平均剖面长度与图像宽度不一致，暂不绘制。")
            return
        if is_difference:
            # 平均剖面至少 2 列时差分长度 = width − 1；单列已在上面显式报“过窄”。
            try:
                values = np.asarray(profile_adjacent_difference(mean_profile), dtype=float)
            except ValueError:
                canvas.delete("all")
                self.gray_difference_photo = None
                if status_var is not None:
                    status_var.set("图像过窄（宽度 1 px），无法计算灰度差。")
                return
            n = len(values)
            sample_x = lambda idx: idx + 0.5  # noqa: E731 - 半像素列间中点
        else:
            values = mean_profile
            n = len(values)
            sample_x = lambda idx: float(idx)  # noqa: E731 - 整列坐标

        self.gray_difference_photo = None
        # 图像右边界固定为工作图 x = width（不因灰度模式少画右界竖线）；两种模式都把
        # 最右一列/最后一个半像素点画到该边界内侧。
        image_right_img = float(width)
        caption = (
            f"{mode}｜平均行 {y_start}..{y_end}（共 {y_end - y_start} 行 / 全高 {height}），"
            f"分辨率 {width} px，{unit} 点数 {n}。{axis_note}"
        )

        canvas.delete("all")
        self.gray_difference_photo = None
        # ---- 物理对齐坐标 -------------------------------------------------
        main = getattr(self, "canvas", None)
        try:
            scale = float(getattr(self, "display_scale", 0.0) or 0.0)
        except (TypeError, ValueError):
            scale = 0.0
        main_root_x = self._gray_difference_main_root_x()
        graph_root_x = self.gray_difference_widget_root_x(canvas)
        if main is None or scale <= 0 or main_root_x is None or graph_root_x is None:
            # 主图/图表尚未完成布局：坐标未知，宁可不画也不假装对齐。
            if status_var is not None:
                status_var.set(caption + " 主图未布局，暂不绘制曲线。")
            return
        try:
            main_canvasx_zero = float(main.canvasx(0))
        except (tk.TclError, AttributeError, TypeError, ValueError):
            main_canvasx_zero = 0.0
        origin = main_root_x - graph_root_x - main_canvasx_zero

        def screen_x(x_img: float) -> float:
            return origin + float(x_img) * scale

        # 仅绘制落在面板可见视口内的部分；不设左侧数据边距。
        left_edge, right_edge = 0.0, float(wig)
        # 图像右边界固定为工作图 x = width（刻度/零轴右锚点）；灰度模式最右数据列
        # 仍是 width − 1，不把 width−1 写死成边界。
        image_right = screen_x(image_right_img)
        zero_x0 = screen_x(0.0)
        zero_x1 = image_right

        # ---- 纵向带：顶部刻度文字、底部单位标注 ------------------------
        tick_band = 14.0
        unit_band = 12.0
        top = tick_band + 4.0
        bottom = max(top + 1.0, float(vig) - unit_band - 2.0)
        if bottom - top < 6.0:
            # 视口过矮：只画曲线，不画刻度文字，避免重叠。
            tick_band = 0.0
            top = 2.0
            bottom = max(top + 1.0, float(vig) - 2.0)
        y_span = max(1.0, bottom - top)

        low = float(np.nanmin(values)) if n else 0.0
        high = float(np.nanmax(values)) if n else 0.0
        if not np.isfinite(low) or not np.isfinite(high):
            low, high = (-1.0, 1.0) if is_difference else (0.0, 255.0)
        if high <= low:
            pad = 1.0 if high == low else (high - low) * 0.05
            low -= pad
            high += pad
        else:
            pad = (high - low) * 0.05
            low -= pad
            high += pad
        if not (np.isfinite(low) and np.isfinite(high)) or high <= low:
            low, high = (-1.0, 1.0) if is_difference else (0.0, 255.0)

        def data_y(value: float) -> float:
            return bottom - (float(value) - low) * y_span / max(1e-12, high - low)

        # ---- 刻度：水平位置（工作图 px）与纵向 I / ΔI -------------------
        if tick_band > 0.0 and scale > 0.0:
            step = self.gray_difference_nice_tick_step(scale)
            first_tick = int(np.ceil(max(0.0, (left_edge - origin) / scale) / step) * step)
            tick = first_tick
            label_y = tick_band - 2.0
            while tick <= width and screen_x(tick) <= right_edge + 0.5:
                tx = screen_x(tick)
                if tx >= left_edge - 0.5:
                    canvas.create_line(tx, top - 3.0, tx, bottom, fill="#2c2c2c")
                    canvas.create_text(tx, label_y,
                                       text=f"{int(tick)}",
                                       fill="#a0a0a0", anchor=tk.S, font=("Helvetica", 8))
                tick += step
            # 纵向单位：最大值/最小值/零轴标签放在右端（不占左侧数据边距）。
            label_x = min(right_edge - 2.0, max(left_edge + 2.0, image_right - 2.0))
            canvas.create_text(label_x, top + 1.0, text=f"{unit} {high:+.2f}",
                               fill="#a0a0a0", anchor=tk.NE, font=("Helvetica", 8))
            canvas.create_text(label_x, bottom - 1.0, text=f"{unit} {low:+.2f}",
                               fill="#a0a0a0", anchor=tk.SE, font=("Helvetica", 8))
            if low <= 0.0 <= high:
                canvas.create_text(label_x, data_y(0.0) - 1.0, text=f"{unit} 0",
                                   fill="#808080", anchor=tk.SE, font=("Helvetica", 8))

        # ---- 零轴（水平虚线；灰度 mode 仅在纵轴含 0 时出现）------------
        show_zero_axis = is_difference or (low <= 0.0 <= high)
        if show_zero_axis and zero_x1 > zero_x0 and zero_x0 <= right_edge and zero_x1 >= left_edge:
            canvas.create_line(max(zero_x0, left_edge), data_y(0.0),
                               min(zero_x1, right_edge), data_y(0.0),
                               fill="#555555", dash=(2, 2))

        # ---- 曲线：按可见片段断开，不跨空白处连线 ----------------------
        curve_fill = "#7fd4ff"

        def draw_curve_run(points: list[float]) -> None:
            # 单点（灰度模式单列图）也要画出，不当空段丢弃：Tk create_line 至少要
            # 4 个坐标（两个点），一点时用 level-1 原子图元 create_oval 画实心小点。
            if len(points) >= 4:
                canvas.create_line(*points, fill=curve_fill, width=1)
            elif len(points) == 2:
                px, py = points
                canvas.create_oval(px - 1.0, py - 1.0, px + 1.0, py + 1.0,
                                   fill=curve_fill, outline=curve_fill, width=1)

        segment: list[float] = []
        for idx in range(n):
            sx = screen_x(sample_x(idx))
            if sx < left_edge - 1.0 or sx > right_edge + 1.0:
                draw_curve_run(segment)
                segment = []
                continue
            segment.extend((min(max(sx, left_edge), right_edge), data_y(float(values[idx]))))
        draw_curve_run(segment)

        # 图像右边界竖线：标记“图像以外横向空白仍为空白”。
        if left_edge <= image_right <= right_edge:
            canvas.create_line(image_right, top, image_right, bottom, fill="#3a3a3a")

        if start_var is not None:
            start_var.set(str(y_start))
        if end_var is not None:
            end_var.set(str(y_end))
        if status_var is not None:
            status_var.set(caption)


    def _gray_difference_xscroll(self, first: float, last: float) -> None:
        """主 SEM canvas 的 ``xscrollcommand`` 包装：保留滚条 ``set`` 并合并调度曲线重绘。

        水平滚动改变主图 ``canvasx(0)``，进而移动灰度差曲线的数据屏幕坐标，所以
        每次滚动都要在 idle 里合并重绘（去重，避免事件递归）；垂直滚动不影响对齐，
        但仍会触发主 canvas 的 Configure，已由独立的 <Configure> 调度覆盖。
        """
        scrollbar = getattr(self, "image_horizontal_scrollbar", None)
        if scrollbar is not None and hasattr(scrollbar, "set"):
            scrollbar.set(first, last)
        self._schedule_gray_difference_redraw()

    def _schedule_gray_difference_redraw(self) -> None:
        """Coalesce a pending inline-curve redraw onto ``after_idle`` exactly once."""
        if getattr(self, "_gray_diff_redraw_pending", False):
            return
        self._gray_diff_redraw_pending = True

        def _run() -> None:
            self._gray_diff_redraw_pending = False
            self._gray_diff_after_token = None
            self.update_gray_difference_curve()

        try:
            token = self.after_idle(_run)
        except Exception:
            self._gray_diff_redraw_pending = False
            return
        # 记录回调句柄，供取消（无效输入清空后不当即被 Configure 盖回）。
        self._gray_diff_after_token = token

    def _cancel_gray_difference_redraw(self) -> None:
        """Drop any queued idle redraw so a subsequent manual state change wins."""
        if getattr(self, "_gray_diff_redraw_pending", False):
            self._gray_diff_redraw_pending = False
            token = getattr(self, "_gray_diff_after_token", None)
            self._gray_diff_after_token = None
            if token is not None:
                try:
                    self.after_cancel(token)
                except Exception:
                    pass

    def _clear_gray_difference(self, reason: str) -> None:
        """Clear the curve and caption the failure reason (never leaves stale art)."""
        canvas = getattr(self, "gray_difference_canvas", None)
        if canvas is not None:
            canvas.delete("all")
            self.gray_difference_photo = None
        status_var = getattr(self, "gray_difference_status_var", None)
        if status_var is not None:
            status_var.set(reason)

    def gray_difference_view_range(self, _event: object = None) -> None:
        """Apply a user-entered y range and refresh only the curve (display-only).

        起/止均为严格整数（不接受 ``"1.5"``、``"2.0"``、``inf``/``nan`` 等）；起包含、
        止不含，需满足 ``0 <= start < end <= height``。任一为空则回退到整幅高度；
        非法输入清空旧曲线并标明原因，不抛未处理异常，也不偷偷改成别的范围。
        """
        if getattr(self, "processed_image", None) is None:
            return
        height = self.processed_image.shape[0]
        start_var = getattr(self, "gray_difference_start_entry_var", None)
        end_var = getattr(self, "gray_difference_end_entry_var", None)
        raw_start = start_var.get().strip() if start_var is not None else ""
        raw_end = end_var.get().strip() if end_var is not None else ""
        # 空输入（两者皆空）→ 整幅高度，并清除残留错误态。
        if not raw_start and not raw_end:
            self.gray_difference_error = None
            self.gray_difference_y_start = None
            self.gray_difference_y_end = None
            self.update_gray_difference_curve()
            return
        # 单边为空无法构成范围 → 报错，不偷偷补默认。
        if not raw_start or not raw_end:
            self._cancel_gray_difference_redraw()
            self.gray_difference_error = "平均范围需同时填写起始与结束 y（或两者留空=整幅）。"
            self._clear_gray_difference(self.gray_difference_error)
            return

        def parse_int(raw: str) -> int | None:
            try:
                return int(raw, 10)
            except ValueError:
                return None

        start = parse_int(raw_start)
        end = parse_int(raw_end)
        if start is None or end is None:
            bad = raw_start if start is None else raw_end
            self._cancel_gray_difference_redraw()
            self.gray_difference_error = f"无效范围“{bad}”，请输入 0..{height} 的整数。"
            self._clear_gray_difference(self.gray_difference_error)
            return
        if not (0 <= start < end <= height):
            self._cancel_gray_difference_redraw()
            self.gray_difference_error = (
                f"范围“{raw_start}..{raw_end}”不满足 0 ≤ start < end ≤ {height}。"
            )
            self._clear_gray_difference(self.gray_difference_error)
            return
        # 有效输入：恢复显示合法范围。
        self.gray_difference_error = None
        self.gray_difference_y_start = start
        self.gray_difference_y_end = end
        self.update_gray_difference_curve()

    def draw_image(self, reset_view: bool = False) -> None:
        if self.raw_image is None:
            self.update_gray_difference_curve()
            return
        image = self.bcp_preview_image if self.bcp_use_dog_var.get() else self.processed_image
        if image is None:
            return
        height, width = image.shape
        old_scale = self.display_scale
        roi_image_coordinates = None
        if self.roi_canvas is not None and old_scale > 0:
            roi_image_coordinates = tuple(value / old_scale for value in self.roi_canvas)
        fft_roi_image_coordinates = None
        if self.fft_roi_canvas is not None and old_scale > 0:
            fft_roi_image_coordinates = tuple(value / old_scale for value in self.fft_roi_canvas)
        self.base_scale = min(MAX_VIEW_WIDTH / width, MAX_VIEW_HEIGHT / height, 1.0)
        self.display_scale = self.base_scale * self.zoom_factor
        display_size = (max(1, round(width * self.display_scale)), max(1, round(height * self.display_scale)))
        preview = Image.fromarray(image).resize(display_size, Image.Resampling.LANCZOS)
        self.display_image = ImageTk.PhotoImage(preview)
        self.canvas.configure(scrollregion=(0, 0, *display_size))
        self.canvas.delete("all")
        self.canvas.create_image(0, 0, image=self.display_image, anchor=tk.NW)
        if roi_image_coordinates is not None:
            self.roi_canvas = tuple(value * self.display_scale for value in roi_image_coordinates)
        else:
            self.roi_rectangle = None
        if fft_roi_image_coordinates is not None:
            self.fft_roi_canvas = tuple(value * self.display_scale for value in fft_roi_image_coordinates)
        self.draw_roi()
        self.draw_fft_roi()
        self.render_analysis_overlay()
        self.render_bcp_overlay()
        self.draw_bcp_completion_polygon()
        self.draw_bcp_manual_split()
        self.draw_bcp_reference_circles()
        self.draw_annotations()
        if reset_view:
            self.canvas.xview_moveto(0)
            self.canvas.yview_moveto(0)
        self.update_gray_difference_curve()

    def display_bounds(self) -> tuple[float, float]:
        if self.raw_image is None:
            return 0.0, 0.0
        return self.raw_image.shape[1] * self.display_scale, self.raw_image.shape[0] * self.display_scale

    def normalized_roi(self, bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        display_width, display_height = self.display_bounds()
        x0, y0, x1, y1 = bounds
        x0 = float(np.clip(x0, 0, display_width))
        x1 = float(np.clip(x1, 0, display_width))
        y0 = float(np.clip(y0, 0, display_height))
        y1 = float(np.clip(y1, 0, display_height))
        return min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)

    def draw_roi(self) -> None:
        self.canvas.delete("roi")
        self.roi_rectangle = None
        if self.roi_canvas is None:
            self.draw_era_rois()
            return
        self.roi_canvas = self.normalized_roi(self.roi_canvas)
        x0, y0, x1, y1 = self.roi_canvas
        self.roi_rectangle = self.canvas.create_rectangle(x0, y0, x1, y1, outline="#00ff66", width=2, tags=("roi",))
        handles = self.roi_handle_positions()
        for name, (x, y) in handles.items():
            fill = "#00ff66" if name != "move" else "#1aff8c"
            self.canvas.create_rectangle(
                x - ROI_HANDLE_SIZE,
                y - ROI_HANDLE_SIZE,
                x + ROI_HANDLE_SIZE,
                y + ROI_HANDLE_SIZE,
                fill=fill,
                outline="white",
                tags=("roi", f"roi_handle_{name}"),
            )
        self.draw_era_rois()

    def era_roi_label_entries(self) -> list[tuple[str, tuple[int, int, int, int], str]]:
        """Return ``(label, global ROI bounds px, colour)`` for every stored left/right ROI."""
        entries = []
        for index, sample in enumerate(self.era_line_samples, start=1):
            for side, bounds, color in (
                ("L", sample.left_roi_bounds_px, self.fit_left_color),
                ("R", sample.right_roi_bounds_px, self.fit_right_color),
            ):
                if bounds is None:
                    continue
                entries.append((f"{index}{side}", tuple(bounds), color))
        return entries

    def era_label_precedence(self, key: tuple) -> tuple:
        """Sort key: the active sample's two labels come first, the rest follow in order."""
        index = int(key[1][:-1]) - 1
        return (index != self.era_active_sample_index, index, key[1][-1])

    def era_label_row_anchors(self, bounds: tuple[int, int, int, int], scale: float) -> dict[int, float]:
        """Fixed screen-pixel rows counted from this ROI's own top, clipped to its height."""
        top, bottom = bounds[1] * scale, bounds[3] * scale
        anchors = {}
        for row, inset in ((1, ERA_LABEL_ROW_INSET_PX), (2, ERA_LABEL_ROW_INSET_PX + ERA_LABEL_ROW_GAP_PX)):
            y = top + inset
            if y <= bottom:
                anchors[row] = y
        return anchors

    def draw_era_rois(self) -> None:
        """Show stored single-edge ROIs; explicit selection enables editing.

        Two phases: every ROI rectangle and yellow reference band is drawn first, then the
        sample labels, so a later ROI edge can never be drawn over already placed text.
        """
        self.canvas.delete("era_roi")
        self.canvas.delete("era_roi_label_background")
        self.canvas.delete("era_band_reference")
        self.era_roi_label_rows = {1: [], 2: []}
        if not self.show_era_rois or not self.era_line_samples:
            self.draw_periodic_preview()
            return
        scale = self.display_scale
        references = []
        for sample in self.era_line_samples:
            for bounds, color, reference in (
                (sample.left_roi_bounds_px, self.fit_left_color, sample.left_reference_band_px),
                (sample.right_roi_bounds_px, self.fit_right_color, sample.right_reference_band_px),
            ):
                if bounds is None:
                    continue
                # The rectangle must be the ROI that is actually measured, not a
                # narrow band drawn in its place.
                left, top, right, bottom = bounds
                self.canvas.create_rectangle(
                    left * scale,
                    top * scale,
                    right * scale,
                    bottom * scale,
                    outline=color,
                    width=2,
                    dash=(5, 3),
                    tags="era_roi",
                )
                if (sample.edge_profile_kind == "bright_band" and reference is not None
                        and self.periodic_preview_visible_var.get()):
                    references.append((reference, top, bottom))
        for (band_left, band_right), top, bottom in references:
            self.canvas.create_rectangle(
                band_left * scale,
                top * scale,
                band_right * scale,
                bottom * scale,
                outline="#ffe066",
                width=1,
                dash=(2, 2),
                tags="era_band_reference",
            )
        self.draw_periodic_preview()
        self.draw_era_roi_labels()

    def draw_era_roi_labels(self) -> None:
        """Place ``1L``/``1R`` tags next to their own ROI, never moving the ROI itself.

        The horizontal span is the union of every drawn ROI (never one narrow ROI's own
        width), so a short tag can still be shifted sideways instead of being dropped.
        """
        entries = self.era_roi_label_entries()
        if not entries:
            return
        scale = self.display_scale
        left = math.floor(min(bounds[0] for _, bounds, _ in entries) * scale)
        right = math.ceil(max(bounds[2] for _, bounds, _ in entries) * scale)
        ordered = sorted(enumerate(entries), key=lambda pair: self.era_label_precedence((pair[0], pair[1][0])))
        for _, (label, roi, color) in ordered:
            anchors = self.era_label_row_anchors(roi, scale)
            if not anchors:
                continue
            bounds = (left, roi[1] * scale, right, roi[3] * scale)
            self.place_roi_label(label, (roi[0] + roi[2]) / 2 * scale, anchors, bounds, color=color)

    def roi_handle_positions(self) -> dict[str, tuple[float, float]]:
        if self.roi_canvas is None:
            return {}
        x0, y0, x1, y1 = self.roi_canvas
        mid_x = (x0 + x1) / 2
        mid_y = (y0 + y1) / 2
        return {
            "nw": (x0, y0),
            "n": (mid_x, y0),
            "ne": (x1, y0),
            "w": (x0, mid_y),
            "move": (mid_x, mid_y),
            "e": (x1, mid_y),
            "sw": (x0, y1),
            "s": (mid_x, y1),
            "se": (x1, y1),
        }

    def roi_hit_test(self, x: float, y: float) -> str | None:
        if self.roi_canvas is None:
            return None
        x0, y0, x1, y1 = self.roi_canvas
        for name, (handle_x, handle_y) in self.roi_handle_positions().items():
            if abs(x - handle_x) <= ROI_HANDLE_HIT and abs(y - handle_y) <= ROI_HANDLE_HIT:
                return name
        if x0 <= x <= x1 and y0 <= y <= y1:
            return "move"
        return None

    def update_canvas_cursor(self, event: tk.Event) -> None:
        if self.fft_roi_mode:
            self.canvas.configure(cursor="crosshair")
            return
        if self.bcp_completion_mode:
            self.canvas.configure(cursor="pencil")
            return
        if self.bcp_reference_mode:
            self.canvas.configure(cursor="crosshair")
            return
        if self.space_held:
            self.canvas.configure(cursor="fleur")
            return
        if self.ler_lwr_roi_mode:
            hit = self.roi_hit_test(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
            self.canvas.configure(cursor="fleur" if hit == "move" else "crosshair")
            return
        if self.measurement_tool_var.get() == "框选标注":
            self.canvas.configure(cursor="crosshair")
            return
        if self.annotation_at(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)) is not None:
            self.canvas.configure(cursor="fleur")
            return
        hit = self.roi_hit_test(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        cursors = {
            "nw": "crosshair",
            "se": "crosshair",
            "ne": "crosshair",
            "sw": "crosshair",
            "n": "sb_v_double_arrow",
            "s": "sb_v_double_arrow",
            "w": "sb_h_double_arrow",
            "e": "sb_h_double_arrow",
            "move": "fleur",
        }
        self.canvas.configure(cursor=cursors.get(hit, ""))

    def change_measurement_tool(self, _event: tk.Event | None = None) -> None:
        tool = self.measurement_tool_var.get()
        self.ler_lwr_roi_mode = False
        if tool == "框选标注":
            self.status_var.set("当前工具：框选标注。拖动可临时框选已有标注，松开鼠标后选择框自动消失。")
        else:
            self.status_var.set(f"当前工具：{tool}。拖动可创建；点击已有标注可移动或调整。")

    def change_outlier_level(self, _event: tk.Event | None = None) -> None:
        if self.result is None:
            self.status_var.set(f"异常点剔除：{self.outlier_level_var.get()}。请点击“分析选区”应用。")
            return
        self.result = None
        self.analysis_origin = None
        self.clear_auto_line_candidates(redraw=False)
        self.draw_image()
        self.result_var.set("剔除档位已更改；请重新点击“分析选区”。")
        self.status_var.set("已更改异常点剔除设置，旧分析结果已清除。")

    def update_measurement_color_button(self) -> None:
        self.color_button.configure(background=self.measurement_color, activebackground=self.measurement_color)

    def choose_measurement_color(self) -> None:
        color = colorchooser.askcolor(color=self.measurement_color, parent=self, title="选择测量线颜色")[1]
        if color is None:
            return
        self.measurement_color = color
        self.update_measurement_color_button()
        if self.active_annotation_index is not None:
            annotation = self.annotations[self.active_annotation_index]
            if annotation.kind == "length":
                self.record_undo_state()
                annotation.color = color
                self.draw_annotations()
                self.status_var.set("已更新选中长度测量线的颜色。")
                return
        self.status_var.set("已选择长度测量线颜色；新建长度线会使用此颜色。")

    def open_fit_line_style_dialog(self) -> None:
        if self.fit_style_dialog is not None and self.fit_style_dialog.winfo_exists():
            self.fit_style_dialog.focus_set()
            return
        self.fit_style_dialog = tk.Toplevel(self)
        self.fit_style_dialog.title("拟合线条样式")
        self.fit_style_dialog.geometry("360x180")
        self.fit_style_dialog.transient(self)
        self.fit_style_dialog.protocol("WM_DELETE_WINDOW", self.close_fit_line_style_dialog)
        content = ttk.Frame(self.fit_style_dialog, padding=14)
        content.pack(fill=tk.BOTH, expand=True)
        ttk.Label(content, text="LER/LWR 拟合边缘（画面/导出）", font=("Helvetica", 13, "bold")).pack(anchor="w")
        ttk.Label(content, text="只改变显示与导出，不改变边缘定位或测量结果。", foreground="#666666").pack(anchor="w", pady=(5, 9))
        left = ttk.Frame(content)
        left.pack(anchor="w")
        ttk.Label(left, text="左拟合边缘：").pack(side=tk.LEFT)
        self.fit_left_color_button = tk.Button(left, text="选择颜色", background=self.fit_left_color, activebackground=self.fit_left_color, command=lambda: self.choose_fit_line_color("left"))
        self.fit_left_color_button.pack(side=tk.LEFT)
        right = ttk.Frame(content)
        right.pack(anchor="w", pady=(6, 0))
        ttk.Label(right, text="右拟合边缘：").pack(side=tk.LEFT)
        self.fit_right_color_button = tk.Button(right, text="选择颜色", background=self.fit_right_color, activebackground=self.fit_right_color, command=lambda: self.choose_fit_line_color("right"))
        self.fit_right_color_button.pack(side=tk.LEFT)
        width_controls = ttk.Frame(content)
        width_controls.pack(anchor="w", pady=(9, 0))
        ttk.Label(width_controls, text="两条线粗细：").pack(side=tk.LEFT)
        width_selector = ttk.Combobox(width_controls, textvariable=self.fit_line_width_var, state="readonly", values=("1", "2", "3", "4", "5", "6"), width=3)
        width_selector.pack(side=tk.LEFT, padx=(2, 3))
        width_selector.bind("<<ComboboxSelected>>", self.refresh_fit_line_style)
        ttk.Label(width_controls, text="px").pack(side=tk.LEFT)

    def close_fit_line_style_dialog(self) -> None:
        if self.fit_style_dialog is not None and self.fit_style_dialog.winfo_exists():
            self.fit_style_dialog.destroy()
        self.fit_style_dialog = None

    def fit_line_width(self) -> int:
        try:
            return int(np.clip(int(self.fit_line_width_var.get()), 1, 6))
        except ValueError:
            return int(DEFAULT_FIT_LINE_WIDTH)

    def choose_fit_line_color(self, side: str) -> None:
        color_attribute = "fit_left_color" if side == "left" else "fit_right_color"
        button_attribute = "fit_left_color_button" if side == "left" else "fit_right_color_button"
        label = "左" if side == "left" else "右"
        color = colorchooser.askcolor(color=getattr(self, color_attribute), parent=self.fit_style_dialog or self, title=f"选择{label}拟合边缘颜色")[1]
        if color is None:
            return
        setattr(self, color_attribute, color)
        getattr(self, button_attribute).configure(background=color, activebackground=color)
        self.refresh_fit_line_style()

    def refresh_fit_line_style(self, _event: tk.Event | None = None) -> None:
        self.draw_image()

    def selected_annotation_kind(self) -> str | None:
        return {
            "长度": "length",
            "矩形": "rectangle",
            "圆形": "circle",
            "正六边形": "hexagon",
        }.get(self.measurement_tool_var.get())

    def canvas_to_image_point(self, x: float, y: float) -> tuple[float, float]:
        return x / self.display_scale, y / self.display_scale

    def normalized_annotation_bounds(self, bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        if self.raw_image is None:
            return bounds
        x0, y0, x1, y1 = bounds
        width, height = self.raw_image.shape[1], self.raw_image.shape[0]
        return (
            float(np.clip(x0, 0, width)),
            float(np.clip(y0, 0, height)),
            float(np.clip(x1, 0, width)),
            float(np.clip(y1, 0, height)),
        )

    def regularize_circle_bounds(self, bounds: tuple[float, float, float, float]) -> tuple[float, float, float, float]:
        x0, y0, x1, y1 = bounds
        delta_x, delta_y = x1 - x0, y1 - y0
        size = max(abs(delta_x), abs(delta_y))
        if size == 0:
            return bounds
        end_x = x0 + math.copysign(size, delta_x if delta_x else 1)
        end_y = y0 + math.copysign(size, delta_y if delta_y else 1)
        return x0, y0, end_x, end_y

    def annotation_display_bounds(self, annotation: MeasurementAnnotation) -> tuple[float, float, float, float]:
        return tuple(value * self.display_scale for value in annotation.bounds_px)

    def annotation_label(self, annotation: MeasurementAnnotation) -> str:
        x0, y0, x1, y1 = annotation.bounds_px
        pixel_size = self.measurement_pixel_size()
        unit = "nm" if pixel_size is not None else "px"
        scale = pixel_size if pixel_size is not None else 1.0
        width = abs(x1 - x0) * scale
        height = abs(y1 - y0) * scale
        if annotation.kind == "length":
            return f"L={math.hypot(x1 - x0, y1 - y0) * scale:.3f} {unit}"
        if annotation.kind == "rectangle":
            return f"W={width:.3f}, H={height:.3f} {unit}"
        if annotation.kind == "circle":
            return f"Ø={min(width, height):.3f} {unit}"
        radius = min(abs(x1 - x0) / 2, abs(y1 - y0) / math.sqrt(3)) * scale
        return f"S={radius:.3f}, D={2 * radius:.3f} {unit}"

    def annotation_color(self, annotation: MeasurementAnnotation) -> str:
        return annotation.color or ANNOTATION_COLORS[annotation.kind]

    def measurement_pixel_size(self) -> float | None:
        try:
            pixel_size = float(self.pixel_size_var.get())
        except ValueError:
            return None
        return pixel_size if math.isfinite(pixel_size) and pixel_size > 0 else None

    def refresh_annotation_labels(self, *_args: str) -> None:
        if self.result is not None:
            pixel_size = self.measurement_pixel_size()
            if pixel_size is None or not math.isclose(pixel_size, self.result.pixel_size_nm, rel_tol=1e-12):
                if self.result.edge_detector == EDGE_DETECTOR_ERA:
                    self.invalidate_era_results()
                    self.era_line_samples = [replace(sample, left_edge=None, right_edge=None, paired_result=None) for sample in self.era_line_samples]
                    self.refresh_era_sample_list()
                else:
                    self.result = None
                    self.analysis_origin = None
                    self.canvas.delete("edge")
                    self.result_var.set("像素尺寸已变化；请重新测量。")
        if self.raw_image is not None:
            self.draw_annotations()

    def annotation_polygon(self, annotation: MeasurementAnnotation, scale: float | None = None) -> list[tuple[float, float]]:
        scale = self.display_scale if scale is None else scale
        x0, y0, x1, y1 = annotation.bounds_px
        if annotation.kind == "rectangle":
            points = [(x0, y0), (x1, y0), (x1, y1), (x0, y1), (x0, y0)]
        elif annotation.kind == "circle":
            return []
        elif annotation.kind == "hexagon":
            center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
            radius = min(abs(x1 - x0) / 2, abs(y1 - y0) / math.sqrt(3))
            points = [
                (center_x - radius, center_y),
                (center_x - radius / 2, center_y - math.sqrt(3) * radius / 2),
                (center_x + radius / 2, center_y - math.sqrt(3) * radius / 2),
                (center_x + radius, center_y),
                (center_x + radius / 2, center_y + math.sqrt(3) * radius / 2),
                (center_x - radius / 2, center_y + math.sqrt(3) * radius / 2),
                (center_x - radius, center_y),
            ]
        else:
            points = [(x0, y0), (x1, y1)]
        return [(x * scale, y * scale) for x, y in points]

    def length_end_caps(self, annotation: MeasurementAnnotation, scale: float, cap_half_length: float) -> list[tuple[float, float, float, float]]:
        x0, y0, x1, y1 = (value * scale for value in annotation.bounds_px)
        line_length = math.hypot(x1 - x0, y1 - y0)
        if line_length == 0:
            return []
        cap_half_length = min(cap_half_length, line_length * 0.2)
        offset_x = -(y1 - y0) * cap_half_length / line_length
        offset_y = (x1 - x0) * cap_half_length / line_length
        return [
            (x0 - offset_x, y0 - offset_y, x0 + offset_x, y0 + offset_y),
            (x1 - offset_x, y1 - offset_y, x1 + offset_x, y1 + offset_y),
        ]

    def draw_annotations(self) -> None:
        self.canvas.delete("annotation")
        for index, annotation in enumerate(self.annotations):
            color = self.annotation_color(annotation)
            x0, y0, x1, y1 = self.annotation_display_bounds(annotation)
            if annotation.kind == "circle":
                self.canvas.create_oval(x0, y0, x1, y1, outline=color, width=2, tags="annotation")
            else:
                points = self.annotation_polygon(annotation)
                if len(points) >= 2:
                    self.canvas.create_line(*[value for point in points for value in point], fill=color, width=2, tags="annotation")
                if annotation.kind == "length":
                    for cap in self.length_end_caps(annotation, self.display_scale, 6):
                        self.canvas.create_line(*cap, fill=color, width=2, tags="annotation")
            label_x, label_y = min(x0, x1) + 5, min(y0, y1) - 7
            self.canvas.create_text(
                label_x,
                label_y,
                anchor=tk.SW,
                text=self.annotation_label(annotation),
                fill=color,
                font=("Menlo", 11, "bold"),
                tags="annotation",
            )
            if index == self.active_annotation_index:
                self.draw_annotation_handles(annotation)

    def draw_annotation_handles(self, annotation: MeasurementAnnotation) -> None:
        x0, y0, x1, y1 = self.annotation_display_bounds(annotation)
        if annotation.kind == "length":
            handles = [(x0, y0), (x1, y1)]
        else:
            handles = [(x0, y0), (x1, y0), (x0, y1), (x1, y1), ((x0 + x1) / 2, (y0 + y1) / 2)]
        for x, y in handles:
            self.canvas.create_rectangle(
                x - ROI_HANDLE_SIZE,
                y - ROI_HANDLE_SIZE,
                x + ROI_HANDLE_SIZE,
                y + ROI_HANDLE_SIZE,
                fill="#ffffff",
                outline="#202020",
                tags="annotation",
            )

    def annotation_at(self, canvas_x: float, canvas_y: float) -> tuple[int, str] | None:
        for index in range(len(self.annotations) - 1, -1, -1):
            mode = self.annotation_hit_test(self.annotations[index], canvas_x, canvas_y)
            if mode is not None:
                return index, mode
        return None

    def annotation_hit_test(self, annotation: MeasurementAnnotation, x: float, y: float) -> str | None:
        x0, y0, x1, y1 = self.annotation_display_bounds(annotation)
        if annotation.kind == "length":
            if math.hypot(x - x0, y - y0) <= ANNOTATION_HANDLE_HIT:
                return "start"
            if math.hypot(x - x1, y - y1) <= ANNOTATION_HANDLE_HIT:
                return "end"
            length = math.hypot(x1 - x0, y1 - y0)
            if length and abs((x1 - x0) * (y0 - y) - (x0 - x) * (y1 - y0)) / length <= 6:
                return "move"
            return None
        handles = {
            "nw": (x0, y0),
            "ne": (x1, y0),
            "sw": (x0, y1),
            "se": (x1, y1),
            "move": ((x0 + x1) / 2, (y0 + y1) / 2),
        }
        for name, (handle_x, handle_y) in handles.items():
            if abs(x - handle_x) <= ANNOTATION_HANDLE_HIT and abs(y - handle_y) <= ANNOTATION_HANDLE_HIT:
                return name
        left, right = sorted((x0, x1))
        top, bottom = sorted((y0, y1))
        if annotation.kind == "circle":
            radius_x, radius_y = max((right - left) / 2, 1), max((bottom - top) / 2, 1)
            return "move" if ((x - (left + right) / 2) / radius_x) ** 2 + ((y - (top + bottom) / 2) / radius_y) ** 2 <= 1 else None
        return "move" if left <= x <= right and top <= y <= bottom else None


    def start_canvas_action(self, event: tk.Event) -> None:
        if self.fft_roi_mode and not self.space_held:
            self.start_fft_roi(event)
            return
        if self.bcp_split_mode and not self.space_held:
            self.start_bcp_manual_split_draw(event)
            return
        if self.bcp_completion_mode and not self.space_held:
            self.start_bcp_completion_draw(event)
            return
        if self.bcp_reference_mode and not self.space_held:
            self.start_bcp_reference(event)
            return
        if self.raw_image is None or self.space_held:
            self.start_roi(event)
            return
        if self.ler_lwr_roi_mode:
            self.active_annotation_index = None
            self.begin_undoable_edit()
            self.start_roi(event)
            return
        if self.measurement_tool_var.get() == "框选标注":
            self.start_annotation_selection(event)
            return
        canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        existing = self.annotation_at(canvas_x, canvas_y)
        if existing is not None:
            self.begin_undoable_edit()
            self.annotation_was_changed = False
            self.active_annotation_index, self.annotation_drag_mode = existing
            self.annotation_drag_anchor = self.canvas_to_image_point(canvas_x, canvas_y)
            self.annotation_start_bounds = self.annotations[self.active_annotation_index].bounds_px
            self.draw_annotations()
            return
        kind = self.selected_annotation_kind()
        if kind is None:
            if self.ler_lwr_roi_mode:
                self.active_annotation_index = None
                self.begin_undoable_edit()
                self.start_roi(event)
            return
        point = self.canvas_to_image_point(canvas_x, canvas_y)
        self.begin_undoable_edit()
        self.annotation_was_changed = False
        color = self.measurement_color if kind == "length" else None
        self.annotations.append(MeasurementAnnotation(kind, (*point, *point), color))
        self.active_annotation_index = len(self.annotations) - 1
        self.annotation_drag_mode = "create"
        self.annotation_drag_anchor = point
        self.annotation_start_bounds = self.annotations[-1].bounds_px
        self.draw_annotations()

    def clear_detected_edges(self, redraw: bool = True) -> None:
        """Clear the unpaired edge-recognition overlay and its image origin."""
        self.detected_edge_mask = None
        self.detected_edge_origin = (0, 0)
        self.detected_edge_overlay = None
        if redraw and self.raw_image is not None:
            self.render_analysis_overlay()

    def clear_auto_line_candidates(self, redraw: bool = True) -> None:
        """Compatibility wrapper for invalidation paths predating edge-only mode."""
        self.clear_detected_edges(redraw)

    def move_canvas_action(self, event: tk.Event) -> None:
        if self.fft_roi_mode and self.fft_roi_drag_start is not None:
            self.move_fft_roi(event)
            return
        if self.annotation_selection_start is not None:
            self.move_annotation_selection(event)
            return
        if self.bcp_split_mode and self.bcp_split_drawing:
            self.move_bcp_manual_split_draw(event)
            return
        if self.bcp_completion_mode and self.bcp_completion_drawing:
            self.move_bcp_completion_draw(event)
            return
        if self.bcp_reference_mode and (self.bcp_reference_start is not None or self.bcp_reference_active_index is not None):
            self.move_bcp_reference(event)
            return
        if self.panning:
            self.move_roi(event)
            return
        if self.annotation_drag_mode is None or self.active_annotation_index is None:
            self.move_roi(event)
            return
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.update_annotation_from_drag(point)
        self.annotation_was_changed = True
        self.draw_annotations()

    def finish_canvas_action(self, event: tk.Event) -> None:
        if self.fft_roi_mode and self.fft_roi_drag_start is not None:
            self.finish_fft_roi(event)
            return
        if self.annotation_selection_start is not None:
            self.finish_annotation_selection(event)
            return
        if self.bcp_split_mode and self.bcp_split_drawing:
            self.finish_bcp_manual_split_draw(event)
            return
        if self.bcp_completion_mode and self.bcp_completion_drawing:
            self.finish_bcp_completion_draw(event)
            return
        if self.bcp_reference_mode and (self.bcp_reference_start is not None or self.bcp_reference_active_index is not None):
            self.finish_bcp_reference(event)
            return
        if self.panning:
            self.finish_roi(event)
            return
        if self.annotation_drag_mode is None or self.active_annotation_index is None:
            roi_was_changed = self.roi_was_changed
            self.finish_roi(event)
            if roi_was_changed:
                self.commit_undoable_edit()
            else:
                self.pending_undo_state = None
            return
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.update_annotation_from_drag(point)
        self.annotation_drag_mode = None
        self.annotation_drag_anchor = None
        self.annotation_start_bounds = None
        if self.annotation_was_changed:
            self.commit_undoable_edit()
        else:
            self.pending_undo_state = None
        self.draw_annotations()
        self.status_var.set("通用测量标注已更新；可继续拖动控制点调整尺寸。")

    def update_annotation_from_drag(self, point: tuple[float, float]) -> None:
        if self.active_annotation_index is None or self.annotation_drag_mode is None or self.annotation_start_bounds is None:
            return
        annotation = self.annotations[self.active_annotation_index]
        x0, y0, x1, y1 = self.annotation_start_bounds
        x, y = point
        mode = self.annotation_drag_mode
        if mode == "create":
            bounds = (x0, y0, x, y)
        elif mode == "move" and self.annotation_drag_anchor is not None:
            anchor_x, anchor_y = self.annotation_drag_anchor
            bounds = (x0 + x - anchor_x, y0 + y - anchor_y, x1 + x - anchor_x, y1 + y - anchor_y)
        elif mode == "start":
            bounds = (x, y, x1, y1)
        elif mode == "end":
            bounds = (x0, y0, x, y)
        elif mode == "nw":
            bounds = (x, y, x1, y1)
        elif mode == "ne":
            bounds = (x0, y, x, y1)
        elif mode == "sw":
            bounds = (x, y0, x1, y)
        else:
            bounds = (x0, y0, x, y)
        if annotation.kind == "circle":
            bounds = self.regularize_circle_bounds(bounds)
        annotation.bounds_px = self.normalized_annotation_bounds(bounds)

    def start_annotation_selection(self, event: tk.Event) -> None:
        if self.raw_image is None:
            return
        x = self.canvas.canvasx(event.x)
        y = self.canvas.canvasy(event.y)
        self.annotation_selection_start = (x, y)
        self.annotation_selection_bounds = (x, y, x, y)
        self.canvas.delete("annotation_selection")
        self.annotation_selection_rectangle = self.canvas.create_rectangle(
            x,
            y,
            x,
            y,
            outline="#ffffff",
            dash=(4, 3),
            width=1,
            tags="annotation_selection",
        )

    def move_annotation_selection(self, event: tk.Event) -> None:
        if self.annotation_selection_start is None:
            return
        start_x, start_y = self.annotation_selection_start
        end_x = self.canvas.canvasx(event.x)
        end_y = self.canvas.canvasy(event.y)
        self.annotation_selection_bounds = self.normalized_roi((start_x, start_y, end_x, end_y))
        if self.annotation_selection_rectangle is not None:
            self.canvas.coords(self.annotation_selection_rectangle, *self.annotation_selection_bounds)

    def finish_annotation_selection(self, event: tk.Event) -> None:
        self.move_annotation_selection(event)
        selection = self.annotation_selection_bounds
        self.annotation_selection_start = None
        self.annotation_selection_bounds = None
        self.annotation_selection_rectangle = None
        self.canvas.delete("annotation_selection")
        if selection is None:
            return
        left, top, right, bottom = selection
        matched = []
        for index, annotation in enumerate(self.annotations):
            x0, y0, x1, y1 = self.annotation_display_bounds(annotation)
            annotation_left, annotation_right = sorted((x0, x1))
            annotation_top, annotation_bottom = sorted((y0, y1))
            if annotation_right >= left and annotation_left <= right and annotation_bottom >= top and annotation_top <= bottom:
                matched.append(index)
        self.active_annotation_index = matched[-1] if matched else None
        self.draw_annotations()
        if not matched:
            self.status_var.set("框选范围内没有标注。")
        elif len(matched) == 1:
            self.status_var.set("已选中框内标注；可直接拖动调整或删除。")
        else:
            self.status_var.set(f"框选到 {len(matched)} 个标注，已选中最上层标注；可直接拖动调整或删除。")

    def delete_active_annotation(self, _event: tk.Event | None = None) -> str:
        if self.active_annotation_index is None:
            self.status_var.set("请先点击一个通用测量标注。")
            return "break"
        self.record_undo_state()
        self.annotations.pop(self.active_annotation_index)
        self.active_annotation_index = None
        self.draw_annotations()
        self.status_var.set("已删除选中标注。")
        return "break"

    def clear_annotations(self, redraw: bool = True, record_history: bool = True) -> None:
        if record_history and self.annotations:
            self.record_undo_state()
        self.annotations.clear()
        self.active_annotation_index = None
        self.annotation_drag_mode = None
        self.annotation_drag_anchor = None
        self.annotation_start_bounds = None
        if redraw and self.raw_image is not None:
            self.draw_annotations()
        if redraw:
            self.status_var.set("已清空所有通用测量标注。")

    def clear_selection(self, _event: tk.Event | None = None) -> str:
        if self.bcp_split_mode or self.bcp_split_start_px is not None:
            self.clear_bcp_manual_split()
            self.status_var.set("已清除手动分割线。")
            return "break"
        if self.bcp_completion_mode or self.bcp_completion_polygon_px or self.bcp_completion_polygons_px:
            self.clear_bcp_completion_selection()
            self.status_var.set("已清除局部补漏框选。")
            return "break"
        if self.active_annotation_index is not None:
            return self.delete_active_annotation()
        return self.clear_roi() if self.ler_lwr_roi_mode else "break"

    def update_roi_from_drag(self, x: float, y: float) -> None:
        if self.roi_drag_mode is None or self.roi_drag_anchor is None:
            return
        if self.roi_drag_mode == "create":
            ax, ay = self.roi_drag_anchor
            self.roi_canvas = self.normalized_roi((ax, ay, x, y))
            return
        if self.roi_start_bounds is None:
            return
        x0, y0, x1, y1 = self.roi_start_bounds
        if self.roi_drag_mode == "move":
            ax, ay = self.roi_drag_anchor
            dx, dy = x - ax, y - ay
            width, height = x1 - x0, y1 - y0
            display_width, display_height = self.display_bounds()
            new_x0 = float(np.clip(x0 + dx, 0, max(0.0, display_width - width)))
            new_y0 = float(np.clip(y0 + dy, 0, max(0.0, display_height - height)))
            self.roi_canvas = (new_x0, new_y0, new_x0 + width, new_y0 + height)
            return
        if self.roi_drag_mode == "nw":
            self.roi_canvas = self.normalized_roi((x, y, x1, y1))
        elif self.roi_drag_mode == "n":
            self.roi_canvas = self.normalized_roi((x0, y, x1, y1))
        elif self.roi_drag_mode == "ne":
            self.roi_canvas = self.normalized_roi((x0, y, x, y1))
        elif self.roi_drag_mode == "w":
            self.roi_canvas = self.normalized_roi((x, y0, x1, y1))
        elif self.roi_drag_mode == "e":
            self.roi_canvas = self.normalized_roi((x0, y0, x, y1))
        elif self.roi_drag_mode == "sw":
            self.roi_canvas = self.normalized_roi((x, y0, x1, y))
        elif self.roi_drag_mode == "s":
            self.roi_canvas = self.normalized_roi((x0, y0, x1, y))
        elif self.roi_drag_mode == "se":
            self.roi_canvas = self.normalized_roi((x0, y0, x, y))

    def current_view_center(self) -> tuple[float, float]:
        """Return the image coordinate currently at the center of the canvas."""
        return (
            self.canvas.canvasx(self.canvas.winfo_width() / 2) / self.display_scale,
            self.canvas.canvasy(self.canvas.winfo_height() / 2) / self.display_scale,
        )

    def restore_view_center(self, image_center: tuple[float, float]) -> None:
        """Keep the same image region visible after a redraw or rotation."""
        if self.raw_image is None:
            return
        self.update_idletasks()
        content_width = self.raw_image.shape[1] * self.display_scale
        content_height = self.raw_image.shape[0] * self.display_scale
        view_width = self.canvas.winfo_width()
        view_height = self.canvas.winfo_height()
        if content_width > view_width:
            position = (image_center[0] * self.display_scale - view_width / 2) / (content_width - view_width)
            self.canvas.xview_moveto(float(np.clip(position, 0, 1)))
        if content_height > view_height:
            position = (image_center[1] * self.display_scale - view_height / 2) / (content_height - view_height)
            self.canvas.yview_moveto(float(np.clip(position, 0, 1)))

    def reset_zoom_control(self) -> None:
        self.zoom_factor = 1.0
        self.zoom_slider_var.set(1.0)
        self.zoom_percent_var.set("100")

    def step_zoom(self, change: float) -> None:
        self.apply_zoom(self.zoom_factor + change)

    def zoom_from_slider(self, value: str) -> None:
        self.apply_zoom(float(value))

    def apply_zoom_percent_value(self, _event: tk.Event | None = None) -> str:
        text = self.zoom_percent_var.get().strip().removesuffix("%")
        try:
            percent = float(text)
        except ValueError:
            self.zoom_percent_var.set(f"{self.zoom_factor * 100:.0f}")
            self.status_var.set("缩放请输入 25–300 之间的百分比。")
            return "break"
        requested_zoom = percent / 100.0
        if not ZOOM_MIN <= requested_zoom <= ZOOM_MAX:
            self.zoom_percent_var.set(f"{self.zoom_factor * 100:.0f}")
            self.status_var.set(f"缩放范围为 {ZOOM_MIN * 100:.0f}%–{ZOOM_MAX * 100:.0f}%。")
            return "break"
        self.apply_zoom(requested_zoom)
        self.zoom_percent_var.set(f"{self.zoom_factor * 100:.0f}")
        return "break"

    def zoom_with_space_wheel(self, event: tk.Event) -> str | None:
        if not self.space_held:
            return None
        delta = getattr(event, "delta", 0)
        if not delta:
            delta = 1 if getattr(event, "num", 0) == 4 else -1
        factor = 1.2 if delta > 0 else 1 / 1.2
        return self.apply_zoom(self.zoom_factor * factor, event.x, event.y)

    def apply_zoom(self, requested_zoom: float, view_x: float | None = None, view_y: float | None = None) -> str | None:
        if self.raw_image is None:
            return "break"
        new_zoom = float(np.clip(requested_zoom, ZOOM_MIN, ZOOM_MAX))
        if math.isclose(new_zoom, self.zoom_factor):
            return "break"
        if view_x is None:
            view_x = self.canvas.winfo_width() / 2
        if view_y is None:
            view_y = self.canvas.winfo_height() / 2
        image_x = self.canvas.canvasx(view_x) / self.display_scale
        image_y = self.canvas.canvasy(view_y) / self.display_scale
        self.zoom_factor = new_zoom
        self.zoom_slider_var.set(new_zoom)
        self.zoom_percent_var.set(f"{new_zoom * 100:.0f}")
        self.draw_image()
        self.update_idletasks()
        content_width = self.raw_image.shape[1] * self.display_scale
        content_height = self.raw_image.shape[0] * self.display_scale
        view_width = self.canvas.winfo_width()
        view_height = self.canvas.winfo_height()
        if content_width > view_width:
            position = (image_x * self.display_scale - view_x) / (content_width - view_width)
            self.canvas.xview_moveto(float(np.clip(position, 0, 1)))
        if content_height > view_height:
            position = (image_y * self.display_scale - view_y) / (content_height - view_height)
            self.canvas.yview_moveto(float(np.clip(position, 0, 1)))
        self.status_var.set(f"图像缩放：{self.zoom_factor * 100:.0f}%")

    def scroll_active_window(self, event: tk.Event) -> str | None:
        top_level = event.widget.winfo_toplevel()
        if self.ler_lwr_dialog is not None and top_level == self.ler_lwr_dialog and self.ler_lwr_dialog_scroll is not None:
            return self.ler_lwr_dialog_scroll.scroll_wheel(event)
        if self.bcp_dialog is not None and top_level == self.bcp_dialog and self.bcp_dialog_scroll is not None:
            return self.bcp_dialog_scroll.scroll_wheel(event)
        if top_level == self:
            return self.main_scroll.scroll_wheel(event)
        return None

    def start_pan_mode(self, _event: tk.Event) -> None:
        self.space_held = True
        self.canvas.configure(cursor="fleur")

    def end_pan_mode(self, _event: tk.Event) -> None:
        self.space_held = False
        if not self.panning:
            self.canvas.configure(cursor="")

    def start_roi(self, event: tk.Event) -> None:
        if self.raw_image is None:
            return
        self.canvas.focus_set()
        if self.space_held:
            self.panning = True
            self.canvas.scan_mark(event.x, event.y)
            return
        x, y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        hit = self.roi_hit_test(x, y)
        self.roi_drag_mode = hit or "create"
        self.roi_drag_anchor = (x, y)
        self.roi_start_bounds = self.roi_canvas
        self.roi_was_changed = False
        if self.roi_drag_mode == "create":
            self.drag_start = (x, y)
            self.roi_canvas = (x, y, x, y)
            self.draw_roi()

    def move_roi(self, event: tk.Event) -> None:
        if self.panning:
            self.canvas.scan_dragto(event.x, event.y, gain=1)
            return
        if self.roi_drag_mode is not None:
            self.update_roi_from_drag(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
            self.roi_was_changed = True
            self.draw_roi()

    def finish_roi(self, event: tk.Event) -> None:
        if self.panning:
            self.panning = False
            if not self.space_held:
                self.canvas.configure(cursor="")
            return
        if self.roi_drag_mode is None:
            return
        self.update_roi_from_drag(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.drag_start = None
        self.roi_drag_mode = None
        self.roi_drag_anchor = None
        self.roi_start_bounds = None
        self.draw_roi()
        if self.era_pending_roi_target is not None:
            self.store_pending_era_roi()
            self.roi_was_changed = False
            return
        if self.roi_was_changed:
            self.periodic_scope_changed()
            self.clear_era_line_samples(redraw=False)
            self.export_roi_bounds_px = None
            self.result = None
            self.analysis_origin = None
            self.clear_auto_line_candidates(redraw=False)
            self.canvas.delete("edge")
            self.result_var.set("ROI 已更新；请重新点击“开始识别 / 分析”。")
        self.status_var.set("ROI 已确定；下一次识别 / 分析将只使用框内图像。")
        self.roi_was_changed = False

    def clear_roi(self, _event: tk.Event | None = None) -> str:
        if self.roi_canvas is None and self.export_roi_bounds_px is None:
            return "break"
        self.record_undo_state()
        self.era_pending_roi_target = None
        self.periodic_scope_changed()
        self.clear_era_line_samples(redraw=False)
        self.roi_canvas = None
        self.export_roi_bounds_px = None
        self.roi_rectangle = None
        self.drag_start = None
        self.roi_drag_mode = None
        self.result = None
        self.analysis_origin = None
        self.clear_auto_line_candidates(redraw=False)
        self.canvas.delete("roi")
        self.canvas.delete("edge")
        self.result_var.set("ROI 已清除；下一次识别 / 分析将使用整张图像。")
        self.status_var.set("已清除 ROI；将使用整图。")
        return "break"

    def hide_roi_after_successful_analysis(self) -> None:
        """Remove the temporary selection outline while preserving the completed result."""
        # Keep the analysis extent in image pixels after its canvas outline disappears.
        # A new full-image analysis replaces the previous export selection as well.
        self.export_roi_bounds_px = self.image_export_roi_bounds() if self.roi_canvas is not None else None
        if self.roi_canvas is None:
            return
        self.roi_canvas = None
        self.roi_rectangle = None
        self.drag_start = None
        self.roi_drag_mode = None
        self.roi_drag_anchor = None
        self.roi_start_bounds = None
        self.roi_was_changed = False
        self.ler_lwr_roi_mode = False
        self.canvas.delete("roi")

    def selected_roi(self) -> tuple[np.ndarray, int, int]:
        if self.raw_image is None or self.roi_canvas is None:
            raise ValueError("请先打开图像并拖动鼠标框选分析区域。")
        x0, y0, x1, y1 = self.roi_canvas
        left = max(0, math.floor(x0 / self.display_scale))
        top = max(0, math.floor(y0 / self.display_scale))
        right = min(self.raw_image.shape[1], math.ceil(x1 / self.display_scale))
        bottom = min(self.raw_image.shape[0], math.ceil(y1 / self.display_scale))
        if right - left < MIN_ROI_WIDTH or bottom - top < MIN_ROI_HEIGHT:
            raise ValueError("选区过小；请框选更长的一段线及两侧背景。")
        analysis_image = self.processed_image
        if analysis_image is None:
            raise ValueError("图像未准备完成。")
        return analysis_image[top:bottom, left:right], left, top

    def selected_ler_lwr_region(self) -> tuple[np.ndarray, int, int, bool]:
        """Return the selected LER/LWR image region, or the full image without an ROI."""
        if self.processed_image is None:
            raise ValueError("图像未准备完成。")
        if self.roi_canvas is None:
            return self.processed_image, 0, 0, False
        roi, left, top = self.selected_roi()
        return roi, left, top, True

    def era_polynomial_degree(self) -> int:
        try:
            degree = int(self.era_polynomial_degree_var.get())
        except ValueError as exc:
            raise ValueError("单边拟合次数必须为 2、3 或 4。") from exc
        if degree not in (2, 3, 4):
            raise ValueError("单边拟合次数必须为 2、3 或 4。")
        return degree

    def era_roi_bounds_from_canvas(self) -> tuple[int, int, int, int]:
        if self.raw_image is None or self.roi_canvas is None:
            raise ValueError("请在主图上拖动框选单条边的 ROI。")
        x0, y0, x1, y1 = self.roi_canvas
        left = max(0, math.floor(x0 / self.display_scale))
        top = max(0, math.floor(y0 / self.display_scale))
        right = min(self.raw_image.shape[1], math.ceil(x1 / self.display_scale))
        bottom = min(self.raw_image.shape[0], math.ceil(y1 / self.display_scale))
        target = self.era_pending_roi_target
        periodic = target is not None and self.era_line_samples[target[0]].edge_profile_kind == "bright_band"
        minimum_width = MIN_BRIGHT_BAND_ROI_WIDTH if periodic else MIN_ERA_ROI_WIDTH
        if right - left < minimum_width or bottom - top < MIN_ERA_ROI_HEIGHT:
            raise ValueError(f"单边 ROI 过小；请至少框选约 {minimum_width} px 宽和 80 px 高。")
        return left, top, right, bottom

    def clear_era_line_samples(self, redraw: bool = True) -> None:
        self.clear_periodic_preview()
        self.era_line_samples.clear()
        self.era_aggregate_result = None
        self.era_lcdu_cd_samples_nm.clear()
        self.era_active_sample_index = None
        self.era_pending_roi_target = None
        if hasattr(self, "pitch_confirm_var"):
            self.pitch_confirm_var.set(False)
        if redraw and self.raw_image is not None:
            self.draw_era_rois()
        self.refresh_era_sample_list()
        self.update_lcdu_summary_text()

    def invalidate_era_results(self) -> None:
        """Hide stale ERA traces whenever its editable sample set changes."""
        self.era_aggregate_result = None
        self.era_lcdu_cd_samples_nm.clear()
        self.era_line_samples = [replace(sample, left_edge=None, right_edge=None, paired_result=None,
                                         measurement_error=None, left_diagnostics=None, right_diagnostics=None)
                                 for sample in self.era_line_samples]
        self.result = None
        self.analysis_origin = None
        self.clear_detected_edges(redraw=False)
        self.canvas.delete("edge")
        self.result_var.set("线样本已变化；请重新分析。")
        self.update_lcdu_summary_text()

    def new_era_line_sample(self) -> None:
        settings = None
        if any(s.edge_profile_kind == "bright_band" for s in self.era_line_samples):
            try:
                settings = self.periodic_line_settings()
            except ValueError as exc:
                messagebox.showwarning("请先确认槽 / 平台", str(exc))
                return
        self.record_undo_state()
        for sample in self.era_line_samples:
            sample.pitch_next_id = None
        if hasattr(self, "pitch_confirm_var"):
            self.pitch_confirm_var.set(False)
        sample = EraLineSample(sample_id=max((s.sample_id for s in self.era_line_samples), default=0) + 1)
        if settings is not None:
            sample = replace(sample, edge_profile_kind="bright_band", target_kind=settings.target_kind,
                             reference_interval=settings.reference_interval, reference_kind=settings.reference_kind,
                             left_position_definition=settings.left_definition, right_position_definition=settings.right_definition,
                             discovery_signature=self.periodic_preview_signature)
        self.era_line_samples.append(sample)
        self.era_active_sample_index = len(self.era_line_samples) - 1
        self.invalidate_era_results()
        self.refresh_era_sample_list()
        self.status_var.set(f"已新建线样本 {len(self.era_line_samples)}；请分别框选左、右两条单边 ROI。")

    def selected_era_line_sample(self) -> EraLineSample:
        if self.era_active_sample_index is None or not (0 <= self.era_active_sample_index < len(self.era_line_samples)):
            self.new_era_line_sample()
        return self.era_line_samples[self.era_active_sample_index]

    def select_era_line_sample(self, _event: tk.Event | None = None) -> None:
        if self.era_sample_listbox is None:
            return
        selected = self.era_sample_listbox.curselection()
        if selected:
            self.era_active_sample_index = selected[0]
            self.show_era_rois = True
            self.draw_era_rois()

    def refresh_era_sample_list(self) -> None:
        if self.era_sample_listbox is None:
            return
        selected_index = self.era_active_sample_index
        self.era_sample_listbox.delete(0, tk.END)
        for index, sample in enumerate(self.era_line_samples, start=1):
            left = "左边已选" if sample.left_roi_bounds_px is not None else "左边未选"
            right = "右边已选" if sample.right_roi_bounds_px is not None else "右边未选"
            measured = "定位失败" if sample.measurement_error else "已计算" if sample.paired_result is not None else "待补边" if sample.left_roi_bounds_px is None or sample.right_roi_bounds_px is None else "待计算"
            source = {"manual": "手动", "automatic": "自动", "automatic_adjusted": "自动后调整"}[sample.selection_source]
            if sample.edge_profile_kind == "bright_band":
                kind = "槽" if sample.target_kind == "trench" else "平台"
                source += f"，{kind}区{sample.interval_index}"
            self.era_sample_listbox.insert(tk.END, f"线 {index}（{source}）: {left}，{right}，{measured}")
        if selected_index is not None and self.era_line_samples:
            self.era_sample_listbox.selection_set(selected_index)
            self.era_sample_listbox.activate(selected_index)

    def delete_selected_era_line_sample(self) -> None:
        if self.era_active_sample_index is None or not self.era_line_samples:
            self.status_var.set("请先选择一个单边线样本。")
            return
        self.record_undo_state()
        removed_index = self.era_active_sample_index
        self.era_line_samples.pop(removed_index)
        self.era_active_sample_index = min(removed_index, len(self.era_line_samples) - 1) if self.era_line_samples else None
        self.invalidate_era_results()
        self.refresh_era_sample_list()
        self.draw_era_rois()
        self.status_var.set("已删除所选单边线样本。")

    def start_era_roi_selection(self, side: str) -> None:
        if self.raw_image is None:
            return
        sample = self.selected_era_line_sample()
        if side not in ("left", "right"):
            raise ValueError("单边 ROI 只能指定为左边或右边。")
        # Preserve the overall analysis/export crop before using green as an edge editor.
        if self.roi_canvas is not None and self.era_pending_roi_target is None:
            self.export_roi_bounds_px = self.image_export_roi_bounds()
        self.era_pending_roi_target = (self.era_active_sample_index, side)
        self.show_era_rois = True
        saved_bounds = sample.left_roi_bounds_px if side == "left" else sample.right_roi_bounds_px
        if saved_bounds is None:
            self.roi_canvas = None
        else:
            left, top, right, bottom = saved_bounds
            self.roi_canvas = (
                left * self.display_scale,
                top * self.display_scale,
                right * self.display_scale,
                bottom * self.display_scale,
            )
        self.ler_lwr_roi_mode = True
        self.active_annotation_index = None
        self.draw_roi()
        self.canvas.configure(cursor="crosshair")
        side_name = "左边" if side == "left" else "右边"
        if saved_bounds is None:
            self.status_var.set(f"请在主图拖动框选线样本 {self.era_active_sample_index + 1} 的{side_name}单边 ROI。")
        else:
            self.status_var.set(f"已载入线样本 {self.era_active_sample_index + 1} 的{side_name} ROI；拖动框内可移动，拖动边或角可调整大小。")

    def store_pending_era_roi(self) -> bool:
        if self.era_pending_roi_target is None:
            return False
        sample_index, side = self.era_pending_roi_target
        try:
            bounds = self.era_roi_bounds_from_canvas()
        except ValueError as exc:
            self.status_var.set(str(exc))
            return False
        sample = self.era_line_samples[sample_index]
        if side == "left":
            sample.left_roi_bounds_px = bounds
            sample.left_edge = None
            sample.left_reference_band_px = None
        else:
            sample.right_roi_bounds_px = bounds
            sample.right_edge = None
            sample.right_reference_band_px = None
        sample.paired_result = None
        sample.measurement_error = None
        for item in self.era_line_samples:
            item.pitch_next_id = None
        if hasattr(self, "pitch_confirm_var"):
            self.pitch_confirm_var.set(False)
        if sample.selection_source != "manual":
            sample.selection_source = "automatic_adjusted"
        self.invalidate_era_results()
        self.era_pending_roi_target = None
        self.roi_canvas = None
        self.roi_rectangle = None
        self.ler_lwr_roi_mode = False
        self.refresh_era_sample_list()
        self.draw_roi()
        side_name = "左边" if side == "left" else "右边"
        self.status_var.set(f"线样本 {sample_index + 1} 的{side_name}单边 ROI 已保存。")
        return True

    def automatic_line_region(self) -> tuple[np.ndarray, int, int]:
        if self.processed_image is None:
            raise ValueError("请先打开 SEM 图像。")
        if self.roi_canvas is not None and self.era_pending_roi_target is None:
            return self.selected_roi()
        if self.export_roi_bounds_px is not None:
            left, top, right, bottom = self.export_roi_bounds_px
            return self.processed_image[top:bottom, left:right], left, top
        return self.processed_image, 0, 0

    def invalidate_line_parameters(self, *_args) -> None:
        if getattr(self, "_restoring_line_parameters", False):
            return
        if self.era_line_samples:
            self.invalidate_era_results()
            self.refresh_era_sample_list()
        else:
            self.result = None
            self.analysis_origin = None
        self.clear_detected_edges(redraw=False)
        self.canvas.delete("edge")

    def confirm_line_pitch_adjacency(self) -> None:
        self.record_undo_state()
        confirmed = self.pitch_confirm_var.get()
        for i, sample in enumerate(self.era_line_samples, 1):
            if not sample.sample_id:
                sample.sample_id = i
            sample.pitch_next_id = None
        ordered = sorted(self.era_line_samples, key=lambda s: np.mean([
            (b[0] + b[2]) / 2 for b in (s.left_roi_bounds_px, s.right_roi_bounds_px) if b is not None
        ]) if s.left_roi_bounds_px or s.right_roi_bounds_px else float("inf"))
        if confirmed:
            for first, second in zip(ordered, ordered[1:]):
                first.pitch_next_id = second.sample_id
        if self.era_aggregate_result is not None:
            self.update_era_result_text()
        self.draw_image()

    def toggle_line_sample_rois(self) -> None:
        self.show_era_rois = not self.show_era_rois
        self.draw_era_rois()

    def preview_line_trajectories(self) -> None:
        try:
            self.run_era_analysis(preview=True)
            self.draw_image()
        except ValueError as exc:
            messagebox.showwarning("无法预览轨迹", str(exc))

    def periodic_line_settings(self) -> PeriodicLineSettings:
        try:
            return PeriodicLineSettings(
                int(self.periodic_reference_interval_var.get()),
                PERIODIC_KIND_LABELS[self.periodic_reference_kind_var.get()],
                PERIODIC_KIND_LABELS[self.periodic_target_kind_var.get()],
                PERIODIC_POSITION_LABELS[self.periodic_left_position_var.get()],
                PERIODIC_POSITION_LABELS[self.periodic_right_position_var.get()],
            )
        except (ValueError, KeyError) as exc:
            raise ValueError("请先预览亮边，指定参考区编号是槽还是平台，并选择左右取点。") from exc

    def clear_periodic_preview(self) -> None:
        self.periodic_bands = []
        self.periodic_preview_signature = None
        self.periodic_reference_kind_var.set("请选择")
        self.canvas.delete("periodic_preview")

    def periodic_options_changed(self, _event: object = None) -> None:
        periodic_samples = [sample for sample in self.era_line_samples if sample.edge_profile_kind == "bright_band"]
        changed = False
        if periodic_samples:
            try:
                settings = self.periodic_line_settings()
                expected = (settings.reference_interval, settings.reference_kind, settings.target_kind, settings.left_definition, settings.right_definition)
                changed = self.auto_line_mode_var.get() != AUTO_MODE_PERIODIC or any(
                    (sample.reference_interval, sample.reference_kind, sample.target_kind, sample.left_position_definition, sample.right_position_definition) != expected
                    for sample in periodic_samples
                )
            except ValueError:
                changed = True
        if changed:
            self.record_undo_state()
            self.invalidate_era_results()
            self.era_line_samples = [replace(sample, left_edge=None, right_edge=None, paired_result=None) for sample in self.era_line_samples]
            self.refresh_era_sample_list()
            self.status_var.set("槽/平台或亮带取点已变化；请重新自动找线并测量。")
        self.draw_periodic_preview()

    def line_position_changed(self, _event: object = None) -> None:
        """Change the requested flank while retaining the confirmed geometrical boxes."""
        self.record_undo_state()
        left = PERIODIC_POSITION_LABELS[self.periodic_left_position_var.get()]
        right = PERIODIC_POSITION_LABELS[self.periodic_right_position_var.get()]
        self.era_line_samples = [replace(s, left_position_definition=left, right_position_definition=right)
                                 if s.edge_profile_kind == "bright_band" else s for s in self.era_line_samples]
        self.invalidate_era_results()
        self.refresh_era_sample_list()

    def periodic_scope_changed(self) -> None:
        self.clear_periodic_preview()
        if any(sample.edge_profile_kind == "bright_band" for sample in self.era_line_samples):
            self.invalidate_era_results()
            self.era_line_samples = [replace(sample, left_edge=None, right_edge=None, paired_result=None) for sample in self.era_line_samples]
            self.refresh_era_sample_list()
        self.status_var.set("分析范围已变化；请重新预览并标定槽/平台参考区。")

    def preview_periodic_lines(self) -> None:
        try:
            image, left, top = self.automatic_line_region()
            bands = detect_bright_bands(image)
            if len(bands) < 2:
                raise ValueError("至少需要两条完整亮边；请检查区域或先旋转图像。")
            self.auto_line_mode_var.set(AUTO_MODE_PERIODIC)
            signature = (id(self.processed_image), left, top, image.shape, tuple(band.center_x_px for band in bands))
            if signature != self.periodic_preview_signature:
                self.periodic_reference_kind_var.set("请选择")
            self.record_undo_state()
            self.periodic_bands = bands
            self.periodic_origin_px = (left, top)
            self.periodic_preview_signature = signature
            self.periodic_preview_visible_var.set(True)
            self.invalidate_era_results()
            self.clear_detected_edges(redraw=False)
            self.show_era_rois = False
            self.draw_image()
            self.result_var.set(f"识别 {len(bands)} 条亮边、{len(bands) - 1} 个相邻区间。\n请在预览中选一个区号，指定它是槽还是平台，再选择测量对象及左右取点。")
            self.status_var.set("黄框标记亮带，区号从左向右排列；槽/平台标签由你指定。图顶数字为区号，过密自动避让/省略，鼠标移入区间可在底部查看完整编号与类别。")
        except ValueError as exc:
            messagebox.showwarning("无法预览周期亮边", str(exc))

    def periodic_reference_index(self) -> int | None:
        """Return the labeled interval number of the calibration reference, if valid."""
        if self.periodic_reference_kind_var.get() not in PERIODIC_KIND_LABELS:
            return None
        try:
            reference = int(self.periodic_reference_interval_var.get())
        except ValueError:
            return None
        if not 1 <= reference <= len(self.periodic_bands) - 1:
            return None
        return reference

    def periodic_interval_label(self, index: int) -> str:
        return f"区{index} {self.periodic_interval_kind_label(index)}"

    def periodic_interval_kind_label(self, index: int) -> str:
        kind = self.periodic_reference_kind_var.get()
        reference = self.periodic_reference_index()
        if kind not in PERIODIC_KIND_LABELS or reference is None:
            return "槽/平台待标定"
        same_kind = (index - reference) % 2 == 0
        return kind if same_kind else ("平台" if kind == "槽" else "槽")

    def periodic_interval_at_canvas(self, canvas_x: float, canvas_y: float) -> int | None:
        """Return the real interval number under the cursor inside the periodic ROI."""
        if not self.periodic_preview_visible_var.get() or not self.periodic_bands:
            return None
        if self.auto_line_mode_var.get() != AUTO_MODE_PERIODIC:
            return None
        scale = self.display_scale
        if not scale or not math.isfinite(scale):
            return None
        offset_x, offset_y = self.periodic_origin_px
        top = min(band.roi_bounds_px[1] for band in self.periodic_bands)
        bottom = max(band.roi_bounds_px[3] for band in self.periodic_bands)
        left = min(band.left_half_px for band in self.periodic_bands)
        right = max(band.right_half_px for band in self.periodic_bands)
        x, y = canvas_x / scale, canvas_y / scale
        if not (left + offset_x <= x <= right + offset_x and top + offset_y <= y <= bottom + offset_y):
            return None
        # Band centres are local to the ROI: compare in the same image coordinate system.
        for index, (first, second) in enumerate(zip(self.periodic_bands, self.periodic_bands[1:]), start=1):
            if first.center_x_px + offset_x <= x <= second.center_x_px + offset_x:
                return index
        return None

    def periodic_hover_motion(self, event: tk.Event) -> None:
        """Motion add-on: only fills in the status bar, never intercepts other handlers.

        Sample ROI tags are asked first, the periodic interval numbers are the fallback.
        """
        if self.update_era_roi_hover_status(event):
            return
        self.update_periodic_hover_status(event)

    def era_roi_at_canvas(self, canvas_x: float, canvas_y: float) -> tuple[int, str, tuple[int, int, int, int]] | None:
        """Return ``(sample index, "L"/"R", bounds)`` of the sample ROI under the cursor.

        Canvas coordinates are divided by ``display_scale`` and compared directly with the stored
        global ROI bounds: sample ROIs are already in image coordinates, so no ``periodic_origin``
        is added. Overlapping ROIs go to the nearest reference-band centre, else ROI centre, with
        the active sample breaking ties.
        """
        if not self.show_era_rois:
            return None
        scale = self.display_scale
        if not scale or not math.isfinite(scale):
            return None
        x, y = canvas_x / scale, canvas_y / scale
        hits = []
        for index, sample in enumerate(self.era_line_samples):
            for side, bounds, reference in (
                ("L", sample.left_roi_bounds_px, sample.left_reference_band_px),
                ("R", sample.right_roi_bounds_px, sample.right_reference_band_px),
            ):
                if bounds is None:
                    continue
                left, top, right, bottom = bounds
                if not (left <= x <= right and top <= y <= bottom):
                    continue
                center_x = ((reference[0] + reference[1]) / 2 if reference is not None
                            else (left + right) / 2)
                center_y = (top + bottom) / 2
                distance = math.hypot(x - center_x, y - center_y)
                hits.append((distance, 0 if index == self.era_active_sample_index else 1, index, side, tuple(bounds)))
        if not hits:
            return None
        _, _, index, side, bounds = min(hits)
        return index, side, bounds  # type: ignore[return-value]

    def era_roi_hover_text(self, index: int, side: str) -> str:
        sample = self.era_line_samples[index]
        text = f"线{index + 1} {'左边选区' if side == 'L' else '右边选区'}"
        if sample.edge_profile_kind == "bright_band":
            kind = "槽" if sample.target_kind == "trench" else "平台"
            interval = f"区{sample.interval_index}" if sample.interval_index is not None else "区号未知"
            text += f"；{interval} {kind}"
        return text

    def update_era_roi_hover_status(self, event: tk.Event) -> bool:
        """Show the full sample identity under the cursor; the tag itself may be omitted when dense."""
        try:
            canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        except (tk.TclError, TypeError, AttributeError):
            return False
        hit = self.era_roi_at_canvas(canvas_x, canvas_y)
        if hit is None:
            return False
        index, side, _ = hit
        self.status_var.set(self.era_roi_hover_text(index, side) + "（图顶仅显示线号，过密会自动避让/省略）")
        return True

    def update_periodic_hover_status(self, event: tk.Event) -> bool:
        """Show the full real interval number under the cursor in the status bar."""
        if not self.periodic_preview_visible_var.get() or not self.periodic_bands:
            return False
        if self.auto_line_mode_var.get() != AUTO_MODE_PERIODIC:
            return False
        canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        index = self.periodic_interval_at_canvas(canvas_x, canvas_y)
        if index is None:
            return False
        self.status_var.set(f"{self.periodic_interval_label(index)}（图顶数字仅显示区号，过密会自动避让/省略）")
        return True

    def periodic_label_bbox(self, item: int) -> tuple[float, float, float, float] | None:
        try:
            box = self.canvas.bbox(item)
            if box:
                return tuple(float(value) for value in box)  # type: ignore[return-value]
        except (tk.TclError, TypeError, AttributeError):
            pass
        return None

    def draw_periodic_preview(self) -> None:
        self.canvas.delete("periodic_preview")
        self.periodic_label_rows = {1: [], 2: []}
        self.label_row_boxes = {1: [], 2: []}
        if not self.periodic_preview_visible_var.get() or not self.periodic_bands or self.auto_line_mode_var.get() != AUTO_MODE_PERIODIC:
            return
        scale = self.display_scale
        offset_x, offset_y = self.periodic_origin_px
        top = min(band.roi_bounds_px[1] for band in self.periodic_bands) + offset_y
        for band in self.periodic_bands:
            self.canvas.create_rectangle(
                (band.left_half_px + offset_x) * scale, (band.roi_bounds_px[1] + offset_y) * scale,
                (band.right_half_px + offset_x) * scale, (band.roi_bounds_px[3] + offset_y) * scale,
                outline="#ffe066", width=1, dash=(3, 3), tags="periodic_preview",
            )
        intervals = list(enumerate(zip(self.periodic_bands, self.periodic_bands[1:]), start=1))
        if not intervals:
            return
        left = (min(band.left_half_px for band in self.periodic_bands) + offset_x) * scale
        right = (max(band.right_half_px for band in self.periodic_bands) + offset_x) * scale
        roi_top = top * scale
        # Only an interval that exists may define the reference kind; a stale or
        # out-of-range interval number must not fake a labeled reference.
        reference = self.periodic_reference_index()
        roi_bottom = (max(band.roi_bounds_px[3] for band in self.periodic_bands) + offset_y) * scale
        bounds = (left, roi_top, right, roi_bottom)
        # Layout-only anchors: two fixed screen-pixel rows just inside the ROI top, spacing
        # never follows the zoom, so the labels stay visible whatever the ROI offset is.
        anchors = {row: roi_top + PERIODIC_LABEL_ROW_INSET_PX + PERIODIC_LABEL_ROW_GAP_PX * (row - 1) for row in (1, 2)}
        occupied = {row: [] for row in (1, 2)}
        for with_suffix in (True, False):
            for index, (first, second) in intervals:
                if (index == reference) != with_suffix:
                    continue
                label = self.periodic_interval_label(index) if with_suffix else f"{index}"
                desired_x = ((first.center_x_px + second.center_x_px) / 2 + offset_x) * scale
                self.periodic_place_label(label, desired_x, anchors, occupied, bounds)

    def periodic_label_width(self, label: str) -> float:
        if not isinstance(getattr(self, "canvas", None), tk.Misc):
            # No GUI (headless fixtures): conservative estimate, no extra Tk window.
            return sum(abs(PERIODIC_LABEL_FONT_PX) if ord(char) > 127 else 0.62 * abs(PERIODIC_LABEL_FONT_PX) for char in label)
        try:
            return float(tkfont.Font(root=self.canvas, font=("Helvetica", PERIODIC_LABEL_FONT_PX)).measure(label))
        except (tk.TclError, TypeError, AttributeError):
            return sum(abs(PERIODIC_LABEL_FONT_PX) if ord(char) > 127 else 0.62 * abs(PERIODIC_LABEL_FONT_PX) for char in label)

    def periodic_place_label(self, label: str, desired_x: float, anchors: dict, occupied: dict,
                            bounds: tuple[float, float, float, float] | None = None,
                            color: str | None = None, tags: tuple[str, ...] = ("periodic_preview",),
                            background_tags: tuple[str, ...] | None = None, label_rows: dict | None = None) -> bool:
        """Draw one label on the first fixed-screen row inside ``bounds`` that has room, else omit it.

        ``bounds`` is the preview ROI rectangle in canvas pixels ``(left, top, right, bottom)``;
        the label centre is clamped inside it and only the text moves, never the bands.
        ``color``/``tags``/``background_tags``/``label_rows`` let the ERA sample ROI tags
        ("1L"/"1R") reuse this exact layout instead of a second copy; the defaults keep the
        periodic interval numbers unchanged. Returns whether the label was placed.
        """
        width = self.periodic_label_width(label) + 2 * PERIODIC_LABEL_PAD_PX
        rows = self.periodic_label_rows if label_rows is None else label_rows
        row_boxes = self.label_row_boxes
        for row in (1, 2):
            y = anchors.get(row)
            if y is None:
                # No fixed row available (too short a ROI): nothing to try on this row.
                continue
            half_height = abs(PERIODIC_LABEL_FONT_PX) / 2 + PERIODIC_LABEL_PAD_PX
            if bounds is not None and (y - half_height < bounds[1] or y + half_height > bounds[3]):
                # The row does not fit wholly inside the visible ROI: skip it.
                continue
            x = desired_x
            if bounds is not None:
                minimum_x = math.ceil(bounds[0] + width / 2)
                maximum_x = math.floor(bounds[2] - width / 2)
                if minimum_x > maximum_x:
                    # The ROI itself is narrower than this label: omit it, the status bar still shows it.
                    continue
                x = min(max(x, minimum_x), maximum_x)
            left, right = x - width / 2, x + width / 2
            occupied_boxes = [box for boxes in row_boxes.values() for box in boxes]
            if row_boxes_overlap((left, y - half_height, right, y + half_height),
                                 occupied_boxes, PERIODIC_LABEL_PAD_PX):
                continue
            item = self.canvas.create_text(
                x, y,
                text=label, fill=color or PERIODIC_LABEL_COLOR, font=("Helvetica", PERIODIC_LABEL_FONT_PX), tags=tags,
            )
            box = self.periodic_label_bbox(item)
            if box is not None:
                if bounds is not None and box[2] - box[0] <= bounds[2] - bounds[0]:
                    shift = (math.ceil(bounds[0] - box[0]) if box[0] < bounds[0]
                             else math.floor(bounds[2] - box[2]) if box[2] > bounds[2] else 0)
                    if shift:
                        self.canvas.move(item, shift, 0)
                        x += shift
                        box = self.periodic_label_bbox(item) or box
                left, right = box[0], box[2]
                if bounds is not None and (left < bounds[0] or right > bounds[2]
                                           or box[1] < bounds[1] or box[3] > bounds[3]):
                    # Real canvas bbox leaves the ROI rectangle (any side): drop and try the next row.
                    self.canvas.delete(item)
                    continue
                if row_boxes_overlap(box, occupied_boxes, PERIODIC_LABEL_PAD_PX):
                    # Real canvas bbox collides after creation: drop and try the next row.
                    self.canvas.delete(item)
                    continue
            placed_box = self.periodic_place_label_background(item, box, (x, y, width, half_height),
                                                              tags=background_tags)
            row_boxes[row].append(placed_box or (left, y - half_height, right, y + half_height))
            rows[row].append(item)
            return True
        return False

    def periodic_place_label_background(self, item: int, box: tuple[float, float, float, float] | None,
                                        estimate: tuple[float, float, float, float],
                                        tags: tuple[str, ...] | None = None
                                        ) -> tuple[float, float, float, float] | None:
        """Put a dark snug plate under an accepted label so the text stays readable on bright bands.

        ``box`` is the real canvas text bbox, ``estimate`` the headless ``(x, y, width, half_height)``
        fallback used when the canvas cannot report a bbox. The plate carries ``periodic_preview`` so the
        existing preview toggle/redraw clears it together with the text: no stale background survives.
        ``tags`` overrides that owner for the ERA sample labels (``era_roi``), so turning the sample ROI
        display off removes the plates too. Returns the plate bbox actually occupied.
        """
        if box is not None:
            left, top, right, bottom = box[0], box[1], box[2], box[3]
        else:
            x, y, width, half_height = estimate
            left, right = x - width / 2, x + width / 2
            top, bottom = y - half_height, y + half_height
        margin = PERIODIC_LABEL_BG_PAD_PX
        try:
            background = self.canvas.create_rectangle(
                left - margin, top - margin, right + margin, bottom + margin,
                fill=PERIODIC_LABEL_BG_FILL, outline="",
                tags=(tags or ("periodic_preview",)) + ("periodic_label_background",),
            )
            self.canvas.tag_lower(background, item)
        except (tk.TclError, TypeError, AttributeError):
            return None
        return left - margin, top - margin, right + margin, bottom + margin

    def place_roi_label(self, label: str, desired_x: float, anchors: dict,
                        bounds: tuple[float, float, float, float] | None = None,
                        color: str | None = None) -> bool:
        """One ERA sample ROI tag (``1L``/``1R``) through the periodic label layout.

        Both families share the periodic placement rules and ``label_row_boxes``: real 2D text
        bboxes per screen row, so a tag and an interval number drawn at different heights are
        still kept apart by rectangle overlap instead of sharing one x-interval.
        """
        return self.periodic_place_label(
            label, desired_x, anchors, self.era_roi_label_rows, bounds,
            color=color, tags=ERA_LABEL_TAGS, background_tags=ERA_LABEL_BACKGROUND_TAGS,
            label_rows=self.era_roi_label_rows,
        )

    def recognize_era_lines(self, measure: bool = False) -> None:
        """Discover line pairs once, replacing the editable sample set without duplicates."""
        try:
            if self.processed_image is None:
                raise ValueError("请先打开 SEM 图像。")
            if measure:
                pixel_size = float(self.pixel_size_var.get())
                if not math.isfinite(pixel_size) or pixel_size <= 0:
                    raise ValueError("请先填写大于 0 的像素尺寸（nm/pixel）。")
            started_at = time.perf_counter()
            image, left, top = self.automatic_line_region()
            if self.auto_line_mode_var.get() == AUTO_MODE_PERIODIC:
                scope_signature = (id(self.processed_image), left, top, image.shape)
                signature = self.periodic_preview_signature
                if signature is None or scope_signature != signature[:4] or not self.periodic_bands:
                    self.preview_periodic_lines()
                    raise ValueError("请根据新预览指定参考区是槽还是平台，然后重新测量。")
                settings = self.periodic_line_settings()
                samples = periodic_line_samples(image, settings, (left, top), bands=self.periodic_bands)
                samples = [replace(sample, discovery_signature=signature) for sample in samples]
            else:
                bright_lines = self.auto_line_polarity_var.get() == AUTO_LINE_BRIGHT
                samples = automatic_era_line_samples(image, bright_lines, (left, top))
                samples = [replace(sample, discovery_signature=(id(self.processed_image), left, top, image.shape, bright_lines)) for sample in samples]
            if not samples:
                raise ValueError("未找到可分离的完整线条；请检查亮线/暗线设置，必要时旋转图像或缩小分析区域。")
            self.record_undo_state()
            self.era_line_samples = [replace(sample, sample_id=i) for i, sample in enumerate(samples, 1)]
            if hasattr(self, "pitch_confirm_var"):
                self.pitch_confirm_var.set(False)
            self.era_active_sample_index = 0
            self.era_pending_roi_target = None
            self.ler_lwr_roi_mode = False
            self.show_era_rois = True
            if self.auto_line_mode_var.get() == AUTO_MODE_PERIODIC:
                self.periodic_preview_visible_var.set(False)
            self.invalidate_era_results()
            self.clear_detected_edges(redraw=False)
            self.bcp_result = None
            self.clear_bcp_completion_selection(redraw=False)
            self.refresh_era_sample_list()
            self.result_var.set(f"已生成 {len(samples)} 根线的左右框。\n请检查、调整样本，选择边缘定位方法，再点击底部统一计算。")
            self.status_var.set(f"自动找线完成：{len(samples)} 根；重复识别会刷新样本，Command+Z 可撤销。")
            self.draw_image()
            if measure:
                self.run_era_analysis()
                self.bcp_result = None
                self.clear_bcp_completion_selection(redraw=False)
                self.draw_image()
                self.status_var.set(f"自动识别 {len(samples)} 根线，{self.era_aggregate_result.line_count} 根完成测量；结果见右侧。")
            self.recognition_duration_var.set(f"识别耗时：{time.perf_counter() - started_at:.2f} 秒")
        except ValueError as exc:
            messagebox.showwarning("无法自动测量", str(exc))

    def run_era_analysis(self, preview: bool = False) -> None:
        if self.processed_image is None:
            raise ValueError("图像未准备完成。")
        pixel_size = float(self.pixel_size_var.get())
        if not math.isfinite(pixel_size) or pixel_size <= 0:
            raise ValueError("像素尺寸必须为大于 0 的有限数值。")
        if any(sample.edge_profile_kind == "bright_band" for sample in self.era_line_samples):
            if self.auto_line_mode_var.get() != AUTO_MODE_PERIODIC:
                self.invalidate_era_results()
                raise ValueError("图像形貌已变化；请重新生成左右框。")
            settings = self.periodic_line_settings()
            expected = (settings.reference_interval, settings.reference_kind, settings.target_kind, settings.left_definition, settings.right_definition)
            for sample in self.era_line_samples:
                if sample.edge_profile_kind == "bright_band":
                    if sample.discovery_signature != self.periodic_preview_signature:
                        self.invalidate_era_results()
                        raise ValueError("周期预览或分析范围已变化；请重新自动找线生成样本。")
                    actual = (sample.reference_interval, sample.reference_kind, sample.target_kind, sample.left_position_definition, sample.right_position_definition)
                    if actual != expected:
                        self.invalidate_era_results()
                        raise ValueError("周期配对或取点规则已变化；请重新自动找线生成样本。")
        for sample in self.era_line_samples:
            if sample.selection_source != "manual" and sample.edge_profile_kind == "transition" and sample.discovery_signature is not None:
                if self.auto_line_mode_var.get() != AUTO_MODE_SOLID or sample.line_polarity != ("bright" if self.auto_line_polarity_var.get() == AUTO_LINE_BRIGHT else "dark"):
                    self.invalidate_era_results()
                    raise ValueError("线条形貌或亮暗已变化；请重新生成左右框。")
        method = LINE_LOCALIZATION_UNIFIED
        degree = self.era_polynomial_degree()
        complete_results = []
        measured_samples = []
        self.invalidate_era_results()
        for original in self.era_line_samples:
            sample = replace(original, left_edge=None, right_edge=None, paired_result=None, measurement_error=None)
            measured_samples.append(sample)
            side_errors: list[str] = []
            for side in ("left", "right"):
                bounds = getattr(sample, f"{side}_roi_bounds_px")
                if bounds is None:
                    continue
                try:
                    if sample.edge_profile_kind == "bright_band":
                        reference = getattr(sample, f"{side}_reference_band_px")
                        if reference is None:
                            reference = reference_bright_band(self.processed_image, bounds)
                            setattr(sample, f"{side}_reference_band_px", reference)
                        edge = analyze_sample_edge(
                            self.processed_image, bounds, pixel_size, method,
                            bright_band=True, definition=getattr(sample, f"{side}_position_definition"),
                            max_jump=self.outlier_threshold_px(), reference_band=reference, degree=degree,
                        )
                    else:
                        polarity = self.era_polarity_var.get()
                        if sample.line_polarity is not None:
                            rising = (sample.line_polarity == "bright") == (side == "left")
                            polarity = ERA_POLARITY_RISING if rising else ERA_POLARITY_FALLING
                        row_mask = automatic_era_row_mask(self.processed_image, bounds, polarity) if sample.selection_source != "manual" else None
                        edge = analyze_sample_edge(
                            self.processed_image, bounds, pixel_size, method, degree=degree, polarity=polarity,
                            max_jump=self.outlier_threshold_px(), row_mask=row_mask,
                        )
                    setattr(sample, f"{side}_edge", edge)
                except ValueError as exc:
                    side_errors.append(f"{'左' if side == 'left' else '右'}边：{exc}")
                    # Keep the full per-row diagnostic record for a failed side so it
                    # remains queryable (primary/recovered/missing) even though the side
                    # never contributes to pooled statistics.  Early input errors carry no
                    # diagnostic record and are silently left None.
                    if isinstance(exc, LocalizationFailure) and exc.diagnostics is not None:
                        setattr(sample, f"{side}_diagnostics", exc.diagnostics)
            if sample.left_edge is not None and sample.right_edge is not None:
                # Both sides localized on their own, but pairing can still fail (e.g. the
                # two ROIs' valid rows do not overlap vertically, or right <= left).  That
                # is THIS sample's failure only: keep both sides' diagnostics, never
                # fabricate points/zeros to force a pair, and keep analysing the rest.
                try:
                    paired = pair_single_edges(sample.left_edge, sample.right_edge, pixel_size)
                except ValueError as exc:
                    side_errors.append(f"左右配对：{exc}")
                else:
                    paired.localization_method = LINE_LOCALIZATION_UNIFIED
                    sample.paired_result = paired
                    complete_results.append(paired)
            if sample.paired_result is None and side_errors:
                sample.measurement_error = "；".join(side_errors)
        self.era_line_samples = measured_samples
        self.refresh_era_sample_list()
        if preview and any(s.left_edge is not None or s.right_edge is not None for s in measured_samples):
            # Keep only independent trajectories; preview cannot be exported as metrology.
            self.era_line_samples = [replace(sample, paired_result=None) for sample in measured_samples]
            self.refresh_era_sample_list()
            self.show_era_rois = False
            self.periodic_preview_visible_var.set(False)
            if self.roi_canvas is not None:
                self.hide_roi_after_successful_analysis()
            self.era_pending_roi_target = None
            self.ler_lwr_roi_mode = False
            self.draw_era_rois()
            self.result_var.set("已预览左右轨迹，选框及标签已隐藏；可重新显示选框调整，检查后点击底部统一计算。")
            return
        if not complete_results:
            if any(sample.measurement_error for sample in measured_samples):
                raise ValueError("已找出线条，但均未通过单边拟合；请检查左右线框或调整预处理后重试。")
            raise ValueError("至少需要一个线样本的左、右单边 ROI 都已框选，才能计算 CD/LWR。")
        self.era_aggregate_result = aggregate_era_line_results(complete_results)
        self.era_lcdu_cd_samples_nm = [result.mean_width_nm for result in complete_results]
        self.result = complete_results[-1]
        if self.roi_canvas is not None and self.era_pending_roi_target is None:
            self.hide_roi_after_successful_analysis()
        self.analysis_origin = (0, 0)
        self.clear_auto_line_candidates(redraw=False)
        self.refresh_era_sample_list()
        self.update_lcdu_summary_text()
        self.update_era_result_text()
        self.show_era_rois = False
        if any(sample.edge_profile_kind == "bright_band" for sample in measured_samples):
            self.periodic_preview_visible_var.set(False)
            self.draw_periodic_preview()
            self.canvas.delete("era_band_reference")

    def update_era_result_text(self) -> None:
        if self.era_aggregate_result is None:
            return
        summary = self.era_aggregate_result
        multiplier = self.sigma_multiplier_var.get()
        automatic_count = sum(sample.selection_source != "manual" for sample in self.era_line_samples)
        periodic_samples = [sample for sample in self.era_line_samples if sample.edge_profile_kind == "bright_band"]
        mode = "自动多线测量" if automatic_count else "线条测量"
        method = self.result.localization_method or self.edge_detector_var.get()
        if not periodic_samples:
            method += f"，{self.era_polynomial_degree()} 次"
        failed_count = sum(sample.measurement_error is not None for sample in self.era_line_samples)
        lines = [
            f"{mode}（{method}）",
            f"输出：{multiplier:.1f}σ（主窗口“显示/导出倍数”）",
            f"当前线样本 {len(self.era_line_samples)} 根；成功 {summary.line_count} 根，失败 {failed_count} 根",
            f"共同有效点    {summary.point_count}",
            f"平均 CD        {summary.mean_width_nm:.3f} nm",
            f"左 ER（LER_L）  {multiplier * summary.ler_left_sigma_nm:.3f} nm",
            f"右 ER（LER_R）  {multiplier * summary.ler_right_sigma_nm:.3f} nm",
            f"宽度 LWR        {multiplier * summary.lwr_sigma_nm:.3f} nm",
            f"原始 σ（L/R/W） {summary.ler_left_sigma_nm:.3f} / {summary.ler_right_sigma_nm:.3f} / {summary.lwr_sigma_nm:.3f} nm",
        ]
        if periodic_samples:
            sample = periodic_samples[0]
            kind = "槽" if sample.target_kind == "trench" else "平台"
            labels = {value: label for label, value in PERIODIC_POSITION_LABELS.items()}
            lines.insert(1, f"对象：{kind}；左：{labels[sample.left_position_definition]}，右：{labels[sample.right_position_definition]}")
        lcdu_sigma = self.lcdu_sigma_nm()
        if lcdu_sigma is not None:
            lines.append(f"LCDU（{len(self.era_lcdu_cd_samples_nm)} 根） {multiplier * lcdu_sigma:.3f} nm")
        else:
            lines.append("LCDU             还需至少 2 根完整线样本")
        pitches = line_pitch_pairs(self.era_line_samples)
        if pitches:
            means = [pair.mean_nm for pair in pitches]
            lines.append(f"Pitch 总平均    {np.mean(means):.3f} nm（{len(pitches)} 对，工作图像横向）")
            if len(means) > 1:
                lines.append(f"相邻对均值间 σ  {np.std(means, ddof=1):.3f} nm")
            for pair in pitches:
                lines.append(f"线 {pair.first_index}→{pair.second_index}: Pitch {pair.mean_nm:.3f} nm；沿线局部 σ {pair.local_sigma_nm:.3f} nm")
        else:
            lines.append("Pitch：至少需要两条相邻同类线，并确认无漏线")
        lines.extend(("", "逐线结果："))
        for index, sample in enumerate(self.era_line_samples, start=1):
            if sample.measurement_error is not None:
                lines.append(f"线 {index}: 未参与统计（{sample.measurement_error}）")
            elif sample.paired_result is not None:
                result = sample.paired_result
                lines.append(
                    f"线 {index}: CD {result.mean_width_nm:.3f} nm，"
                    f"LER_L/R {multiplier * result.ler_left_sigma_nm:.3f}/{multiplier * result.ler_right_sigma_nm:.3f} nm，"
                    f"LWR {multiplier * result.lwr_sigma_nm:.3f} nm"
                )
            elif sample.left_edge is not None or sample.right_edge is not None:
                edge = sample.left_edge or sample.right_edge
                lines.append(f"线 {index}: 单边 LER {multiplier * edge.ler_sigma_nm:.3f} nm（未配对）")
        self.result_var.set("\n".join(lines))

    def active_lcdu_samples(self) -> tuple[list[float], str]:
        if self.era_aggregate_result is not None:
            return self.era_lcdu_cd_samples_nm, "线条测量样本"
        return self.lcdu_cd_samples_nm, "手动样本"

    def lcdu_sigma_nm(self) -> float | None:
        samples_nm, _source = self.active_lcdu_samples()
        sample_count = len(samples_nm)
        if sample_count < 2:
            return None
        samples = np.array(samples_nm, dtype=float)
        residual = samples - np.mean(samples)
        return math.sqrt(float(np.dot(residual, residual)) / (sample_count - 1))

    def update_lcdu_summary_text(self) -> None:
        self.refresh_lcdu_sample_list()
        samples_nm, source = self.active_lcdu_samples()
        sample_count = len(samples_nm)
        sigma = self.lcdu_sigma_nm()
        if sigma is None:
            self.lcdu_summary_var.set(f"LCDU（{source}）：{sample_count} 条线；至少需要 2 条线。")
            return
        multiplier = self.sigma_multiplier_var.get()
        self.lcdu_summary_var.set(
            f"LCDU（{source}）：{sample_count} 条线\n"
            f"LCDU：{multiplier * sigma:.3f} nm  ({multiplier:.1f}σ)，原始 σ={sigma:.3f} nm"
        )

    def refresh_lcdu_sample_list(self) -> None:
        if self.lcdu_sample_listbox is None:
            return
        samples_nm, _source = self.active_lcdu_samples()
        selected = self.lcdu_sample_listbox.curselection()
        selected_index = selected[0] if selected else None
        self.lcdu_sample_listbox.delete(0, tk.END)
        for index, mean_cd_nm in enumerate(samples_nm, start=1):
            self.lcdu_sample_listbox.insert(tk.END, f"{index:02d}. CD = {mean_cd_nm:.3f} nm")
        if selected_index is not None and samples_nm:
            next_index = min(selected_index, len(samples_nm) - 1)
            self.lcdu_sample_listbox.selection_set(next_index)
            self.lcdu_sample_listbox.activate(next_index)

    def add_lcdu_sample(self) -> None:
        if self.era_aggregate_result is not None:
            self.status_var.set("当前完整线样本已自动用于 LCDU，无需手动加入。")
            return
        if self.result is None:
            messagebox.showinfo("暂无 CD", "请先分析一条线，再加入 LCDU 样本。")
            return
        self.lcdu_cd_samples_nm.append(self.result.mean_width_nm)
        self.update_lcdu_summary_text()
        self.status_var.set(f"已加入当前线 CD={self.result.mean_width_nm:.3f} nm；LCDU 样本数 {len(self.lcdu_cd_samples_nm)}。")

    def clear_lcdu_samples(self) -> None:
        if self.era_aggregate_result is not None:
            self.status_var.set("当前 LCDU 来自线条样本；修改框或删除样本后请重新计算。")
            return
        self.lcdu_cd_samples_nm.clear()
        self.update_lcdu_summary_text()
        self.status_var.set("已清空 LCDU 样本。")

    def delete_selected_lcdu_sample(self, _event: tk.Event | None = None) -> str:
        if self.era_aggregate_result is not None:
            self.status_var.set("当前 LCDU 来自线条样本；请修改对应样本或左右框。")
            return "break"
        if self.lcdu_sample_listbox is None:
            return "break"
        selected = self.lcdu_sample_listbox.curselection()
        if not selected:
            self.status_var.set("请先在 LCDU 样本列表中选中一条。")
            return "break"
        index = selected[0]
        removed_cd = self.lcdu_cd_samples_nm.pop(index)
        self.update_lcdu_summary_text()
        self.status_var.set(f"已删除第 {index + 1} 条 LCDU 样本：CD={removed_cd:.3f} nm。")
        return "break"

    def run_analysis(self) -> None:
        try:
            started_at = time.perf_counter()
            self.run_era_analysis()
            self.recognition_duration_var.set(f"识别耗时：{time.perf_counter() - started_at:.2f} 秒")
            self.bcp_result = None
            self.clear_bcp_completion_selection(redraw=False)
            self.draw_image()
            if any(sample.edge_profile_kind == "bright_band" for sample in self.era_line_samples):
                self.status_var.set("线条测量完成；已保留槽/平台及左右取点定义。")
            else:
                self.status_var.set("线条测量完成；左右边仅按样本内已确认的 ROI 配对。")
        except ValueError as exc:
            messagebox.showwarning("无法分析", str(exc))

    def open_ler_lwr_dialog(self) -> None:
        if self.raw_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张线条 SEM 图像。")
            return
        if self.ler_lwr_dialog is not None and self.ler_lwr_dialog.winfo_exists():
            self.close_ler_lwr_dialog()
            return
        window = self.ler_lwr_dialog = tk.Toplevel(self)
        window.title("线条测量 · 左右框 → 边缘定位 → 统一计算")
        window.geometry(f"600x{min(780, max(480, self.winfo_screenheight() - 150))}")
        window.minsize(560, 460)
        window.transient(self)
        window.attributes("-topmost", True)
        window.protocol("WM_DELETE_WINDOW", self.close_ler_lwr_dialog)
        footer = ttk.Frame(window, padding=12)
        footer.pack(side=tk.BOTTOM, fill=tk.X)
        actions = ttk.Frame(footer)
        actions.pack(fill=tk.X, pady=(6, 0))
        ttk.Button(actions, text="预览轨迹", command=self.preview_line_trajectories).pack(side=tk.LEFT)
        ttk.Button(actions, text="计算", command=self.run_analysis).pack(side=tk.LEFT, padx=8)
        ttk.Label(footer, textvariable=self.recognition_duration_var).pack(anchor="w", pady=(5, 0))
        self.ler_lwr_dialog_scroll = VerticalScrollFrame(window, padding=14)
        self.ler_lwr_dialog_scroll.pack(fill=tk.BOTH, expand=True)
        content = self.ler_lwr_dialog_scroll.content
        ttk.Label(content, text="先在主窗口“图像处理”完成倾角校正，再生成左右框。", wraplength=510).pack(anchor="w", pady=(0, 10))

        scope = ttk.LabelFrame(content, text="1. 分析范围与样本定位", padding=10)
        scope.pack(fill=tk.X)
        ttk.Label(scope, text="有绿色总体 ROI：找线与测量共用该范围；无 ROI：使用全图。", wraplength=490).pack(anchor="w")
        row = ttk.Frame(scope)
        row.pack(anchor="w", pady=6)
        ttk.Button(row, text="框选 / 调整总体 ROI", command=self.start_ler_lwr_roi_selection).pack(side=tk.LEFT)
        ttk.Button(row, text="使用全图（清除总体 ROI）", command=self.clear_roi).pack(side=tk.LEFT, padx=8)
        row = ttk.Frame(scope)
        row.pack(anchor="w", pady=6)
        ttk.Label(row, text="图像形貌：").pack(side=tk.LEFT)
        selector = ttk.Combobox(row, textvariable=self.auto_line_mode_var, state="readonly",
                               values=(AUTO_MODE_PERIODIC, AUTO_MODE_SOLID), width=28)
        selector.pack(side=tk.LEFT)
        selector.bind("<<ComboboxSelected>>", self.periodic_options_changed)
        mode_options = ttk.Frame(scope)
        mode_options.pack(fill=tk.X)
        periodic = ttk.Frame(mode_options)
        solid = ttk.Frame(mode_options)
        row = ttk.Frame(periodic)
        row.pack(anchor="w", pady=5)
        ttk.Button(row, text="预览亮边 / 区号", command=self.preview_periodic_lines).pack(side=tk.LEFT)
        ttk.Label(row, text="参考区号：").pack(side=tk.LEFT, padx=(8, 0))
        entry = ttk.Entry(row, textvariable=self.periodic_reference_interval_var, width=5)
        entry.pack(side=tk.LEFT)
        entry.bind("<Return>", self.periodic_options_changed)
        entry.bind("<FocusOut>", self.periodic_options_changed)
        for label, variable, values in (
            ("参考区是：", self.periodic_reference_kind_var, ("请选择", "槽", "平台")),
            ("测量同类：", self.periodic_target_kind_var, ("槽", "平台")),
        ):
            row = ttk.Frame(periodic)
            row.pack(anchor="w", pady=3)
            ttk.Label(row, text=label, width=12).pack(side=tk.LEFT)
            box = ttk.Combobox(row, textvariable=variable, values=values, state="readonly", width=14)
            box.pack(side=tk.LEFT)
            box.bind("<<ComboboxSelected>>", self.periodic_options_changed)
        ttk.Checkbutton(periodic, text="显示预览亮边 / 区号", variable=self.periodic_preview_visible_var,
                        command=self.draw_era_rois).pack(anchor="w", pady=4)
        ttk.Label(solid, text="线条亮暗：").pack(side=tk.LEFT)
        box = ttk.Combobox(solid, textvariable=self.auto_line_polarity_var, state="readonly",
                          values=(AUTO_LINE_BRIGHT, AUTO_LINE_DARK), width=22)
        box.pack(side=tk.LEFT)

        def show_mode(*_args):
            periodic.pack_forget()
            solid.pack_forget()
            (periodic if self.auto_line_mode_var.get() == AUTO_MODE_PERIODIC else solid).pack(fill=tk.X)
        show_mode()
        mode_trace = self.auto_line_mode_var.trace_add("write", show_mode)
        periodic.bind("<Destroy>", lambda event: self.auto_line_mode_var.trace_remove("write", mode_trace) if event.widget == periodic else None)
        ttk.Button(scope, text="生成左右框", command=self.recognize_era_lines).pack(anchor="w", pady=(8, 0))

        samples = ttk.LabelFrame(content, text="2. 线条样本与左右边缘", padding=10)
        samples.pack(fill=tk.X, pady=10)
        self.era_sample_listbox = tk.Listbox(samples, height=5, exportselection=False)
        self.era_sample_listbox.pack(fill=tk.X)
        self.era_sample_listbox.bind("<<ListboxSelect>>", self.select_era_line_sample)
        row = ttk.Frame(samples)
        row.pack(anchor="w", pady=(8, 0))
        for label, command in (
            ("补线样本", self.new_era_line_sample),
            ("调整左框", lambda: self.start_era_roi_selection("left")),
            ("调整右框", lambda: self.start_era_roi_selection("right")),
            ("删除样本", self.delete_selected_era_line_sample),
            ("显示 / 隐藏框", self.toggle_line_sample_rois),
        ):
            ttk.Button(row, text=label, command=command).pack(side=tk.LEFT, padx=(0, 5))
        ttk.Label(samples, text="选中样本后可在主图调整框；缺边和失败样本会保留状态。", foreground="#666666", wraplength=490).pack(anchor="w", pady=5)
        self.refresh_era_sample_list()
        self.pitch_confirm_var.set(any(s.pitch_next_id is not None for s in self.era_line_samples))
        ttk.Checkbutton(samples, text="已核对相邻同类线之间无漏线（允许计算 Pitch）",
                        variable=self.pitch_confirm_var, command=self.confirm_line_pitch_adjacency).pack(anchor="w", pady=4)

        method_frame = ttk.LabelFrame(content, text="3. 精定位", padding=10)
        method_frame.pack(fill=tk.X)
        row = ttk.Frame(method_frame)
        row.pack(anchor="w")
        ttk.Label(row, text="拟合阶数：").pack(side=tk.LEFT)
        ttk.Combobox(row, textvariable=self.era_polynomial_degree_var, values=("2", "3", "4"), state="readonly", width=4).pack(side=tk.LEFT)
        ttk.Label(method_frame, text="实体亮/暗线按所选阶数拟合半高；周期槽/平台用亮带两侧局部基线半高。",
                  foreground="#666666", wraplength=490).pack(anchor="w", pady=4)
        polarity_row = ttk.Frame(method_frame)
        polarity_row.pack(anchor="w", pady=3)
        ttk.Label(polarity_row, text="手动过渡方向：").pack(side=tk.LEFT)
        ttk.Combobox(polarity_row, textvariable=self.era_polarity_var, values=ERA_POLARITIES, state="readonly", width=19).pack(side=tk.LEFT)
        ttk.Label(method_frame, text="自动识别样本按线条亮暗自动判定方向；手动样本使用上方方向。",
                  foreground="#666666", wraplength=490).pack(anchor="w", pady=2)
        band_positions = ttk.Frame(method_frame)
        for label, variable in (("左亮带取点：", self.periodic_left_position_var), ("右亮带取点：", self.periodic_right_position_var)):
            row = ttk.Frame(band_positions)
            row.pack(anchor="w", pady=3)
            ttk.Label(row, text=label).pack(side=tk.LEFT)
            box = ttk.Combobox(row, textvariable=variable, values=tuple(PERIODIC_POSITION_LABELS), state="readonly", width=15)
            box.pack(side=tk.LEFT)
            box.bind("<<ComboboxSelected>>", self.line_position_changed)
        ttk.Label(band_positions, text="左右按图像 x 方向；中心为两侧位置的中点。", foreground="#666666").pack(anchor="w")

        def show_band_positions(*_args):
            if self.auto_line_mode_var.get() == AUTO_MODE_PERIODIC or any(s.edge_profile_kind == "bright_band" for s in self.era_line_samples):
                band_positions.pack(fill=tk.X, pady=3)
            else:
                band_positions.pack_forget()
        show_band_positions()
        band_trace = self.auto_line_mode_var.trace_add("write", show_band_positions)
        band_positions.bind("<Destroy>", lambda event: self.auto_line_mode_var.trace_remove("write", band_trace) if event.widget == band_positions else None)

    def keep_ler_lwr_dialog_above_main(self, _event: tk.Event | None = None) -> None:
        """Keep the non-modal measurement controls visible while the main canvas has focus."""
        dialog = self.ler_lwr_dialog
        if dialog is not None and dialog.winfo_exists():
            dialog.lift(self)

    def close_ler_lwr_dialog(self) -> None:
        self.ler_lwr_roi_mode = False
        if self.era_pending_roi_target is not None:
            self.era_pending_roi_target = None
            self.roi_canvas = None
            self.draw_roi()
        if self.ler_lwr_dialog is not None and self.ler_lwr_dialog.winfo_exists():
            self.ler_lwr_dialog.destroy()
        self.ler_lwr_dialog = None
        self.ler_lwr_dialog_scroll = None
        self.era_sample_listbox = None

    def start_ler_lwr_roi_selection(self) -> None:
        if self.era_pending_roi_target is not None:
            self.era_pending_roi_target = None
            bounds = self.export_roi_bounds_px
            self.roi_canvas = tuple(v * self.display_scale for v in bounds) if bounds is not None else None
            self.draw_roi()
        self.ler_lwr_roi_mode = True
        self.active_annotation_index = None
        self.status_var.set("LER/LWR ROI 框选已启用：请在主图像上拖动选择识别区域。")
        self.canvas.configure(cursor="crosshair")

    def build_lcdu_controls(self, parent: tk.Misc) -> None:
        ttk.Label(parent, textvariable=self.lcdu_summary_var, justify=tk.LEFT).pack(anchor="w", fill=tk.X)
        buttons = ttk.Frame(parent)
        buttons.pack(anchor="w", pady=(6, 0))
        ttk.Button(buttons, text="加入当前线 CD", command=self.add_lcdu_sample).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(buttons, text="删除选中样本", command=self.delete_selected_lcdu_sample).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(buttons, text="清空 LCDU 样本", command=self.clear_lcdu_samples).pack(side=tk.LEFT)
        self.lcdu_sample_listbox = tk.Listbox(parent, height=5, exportselection=False)
        self.lcdu_sample_listbox.pack(fill=tk.X, pady=(8, 0))
        self.lcdu_sample_listbox.bind("<Delete>", self.delete_selected_lcdu_sample)
        self.lcdu_sample_listbox.bind("<BackSpace>", self.delete_selected_lcdu_sample)
        self.update_lcdu_summary_text()

    def open_bcp_recognition_dialog(self) -> None:
        if self.raw_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张俯视 BCP SEM 图像。")
            return
        if self.bcp_dialog is not None and self.bcp_dialog.winfo_exists():
            self.close_bcp_recognition_dialog()
            return
        self.bcp_dialog = tk.Toplevel(self)
        self.bcp_dialog.title("BCP 点阵识别")
        dialog_height = min(760, max(500, self.winfo_screenheight() - 160))
        self.bcp_dialog.geometry(f"500x{dialog_height}")
        self.bcp_dialog.minsize(420, 420)
        self.bcp_dialog.protocol("WM_DELETE_WINDOW", self.close_bcp_recognition_dialog)
        self.bcp_dialog_scroll = VerticalScrollFrame(self.bcp_dialog, padding=16)
        self.bcp_dialog_scroll.pack(fill=tk.BOTH, expand=True)
        content = self.bcp_dialog_scroll.content
        if self.bcp_result is not None:
            self.update_bcp_result_text()
        else:
            self.result_var.set("请设置样本或圆柱大致直径，然后点击“开始识别”。")
        ttk.Label(content, text="BCP 点阵识别", font=("Helvetica", 15, "bold")).pack(anchor="w")
        ttk.Label(content, text="自动识别可使用 DoG 或原始亮暗强度，再经局部分割、二值连通区域和轮廓描绘完成；样本和局部分割均为可选辅助。", wraplength=430).pack(anchor="w", pady=(8, 8))

        assistance = ttk.LabelFrame(content, text="样本与局部分割（可选辅助）", padding=10)
        assistance.pack(fill=tk.X, pady=(0, 10))
        ttk.Checkbutton(
            assistance,
            text="启用局部分割（各图块独立计算当前响应阈值）",
            variable=self.bcp_use_local_segmentation_var,
        ).pack(anchor="w")
        tile_controls = ttk.Frame(assistance)
        tile_controls.pack(anchor="w", pady=(5, 0))
        ttk.Label(tile_controls, text="横向分块：").pack(side=tk.LEFT)
        ttk.Entry(tile_controls, textvariable=self.bcp_horizontal_sections_var, width=5).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(tile_controls, text="竖向分块：").pack(side=tk.LEFT)
        ttk.Entry(tile_controls, textvariable=self.bcp_vertical_sections_var, width=5).pack(side=tk.LEFT, padx=(2, 4))
        ttk.Label(tile_controls, text="份（默认 4 × 4）").pack(side=tk.LEFT)
        area_controls = ttk.Frame(assistance)
        area_controls.pack(anchor="w", pady=(5, 0))
        ttk.Label(area_controls, text="最小保留面积：").pack(side=tk.LEFT)
        ttk.Entry(area_controls, textvariable=self.bcp_min_area_fraction_var, width=6).pack(side=tk.LEFT, padx=(2, 5))
        ttk.Label(area_controls, text="× 样本圈/柱径面积").pack(side=tk.LEFT)
        hole_controls = ttk.Frame(assistance)
        hole_controls.pack(anchor="w", pady=(5, 0))
        ttk.Label(hole_controls, text="柱内空洞忽略上限：").pack(side=tk.LEFT)
        ttk.Entry(hole_controls, textvariable=self.bcp_internal_hole_fraction_var, width=6).pack(side=tk.LEFT, padx=(2, 5))
        ttk.Label(hole_controls, text="× 样本圈/柱径面积（0 = 关闭）").pack(side=tk.LEFT)
        ttk.Label(
            assistance,
            text="样本用于亮暗极性、尺度、面积参数和尺寸校准；局部分割可应对亮度不均，关闭后使用整图阈值。柱内小暗斑会被忽略，不绘制内轮廓。",
            foreground="#666666",
            wraplength=430,
        ).pack(anchor="w", pady=(3, 0))
        ttk.Label(assistance, text="建议标示 3 个以上清晰、孤立的样本；拖蓝圈内部可移动，拖外缘可改大小。", wraplength=430).pack(anchor="w", pady=(8, 2))
        ttk.Label(assistance, textvariable=self.bcp_reference_var, foreground="#2369b0").pack(anchor="w", pady=(0, 5))
        buttons = ttk.Frame(assistance)
        buttons.pack(anchor="w")
        ttk.Button(buttons, text="标示/编辑样本", command=self.start_bcp_reference_marking).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(buttons, text="结束编辑", command=self.stop_bcp_reference_marking).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(buttons, text="清除样本", command=self.clear_bcp_reference_circles).pack(side=tk.LEFT)
        ttk.Checkbutton(
            assistance,
            text="显示标准样本圈（画面/导出）",
            variable=self.bcp_reference_display_var,
            command=self.refresh_bcp_reference_display,
        ).pack(anchor="w", pady=(6, 0))

        recognition = ttk.LabelFrame(content, text="识别", padding=10)
        recognition.pack(fill=tk.X)
        diameter_controls = ttk.Frame(recognition)
        diameter_controls.pack(anchor="w")
        ttk.Label(diameter_controls, text="圆柱大致直径：").pack(side=tk.LEFT)
        ttk.Entry(diameter_controls, textvariable=self.bcp_expected_diameter_var, width=9).pack(side=tk.LEFT, padx=(2, 5))
        ttk.Combobox(diameter_controls, textvariable=self.bcp_expected_unit_var, state="readonly", values=("nm", "px"), width=4).pack(side=tk.LEFT)
        ttk.Label(diameter_controls, text="（无样本时必填）").pack(side=tk.LEFT, padx=(6, 0))
        recognition_buttons = ttk.Frame(recognition)
        recognition_buttons.pack(anchor="w", pady=(10, 0))
        ttk.Button(recognition_buttons, text="开始识别", command=self.perform_bcp_analysis).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(recognition_buttons, text="清除当前结果", command=self.clear_bcp_analysis).pack(side=tk.LEFT)
        ttk.Label(recognition, textvariable=self.result_var, justify=tk.LEFT, wraplength=410).pack(anchor="w", fill=tk.X, pady=(10, 0))

        completion = ttk.LabelFrame(content, text="局部补漏（保留已识别区域）", padding=10)
        completion.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(completion, text="可连续添加多个不规则区域；每个区域各自计算局部阈值，框外绿色轮廓不会重算。", wraplength=430).pack(anchor="w")
        completion_buttons = ttk.Frame(completion)
        completion_buttons.pack(anchor="w", pady=(8, 0))
        ttk.Button(completion_buttons, text="添加补漏区域", command=self.start_bcp_completion_selection).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(completion_buttons, text="识别所选区域", command=self.perform_bcp_completion).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(completion_buttons, text="清除框选", command=self.clear_bcp_completion_selection).pack(side=tk.LEFT)
        ttk.Button(completion, text="完成补漏并计算 CD / Pitch", command=self.finalize_bcp_measurements).pack(anchor="w", pady=(8, 0))

        split = ttk.LabelFrame(content, text="手动分割粘连柱", padding=10)
        split.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(split, text="在一个粘连的绿色轮廓上画一条完整穿过粘连处的分割线；程序只重新计算该轮廓。", wraplength=430).pack(anchor="w")
        split_buttons = ttk.Frame(split)
        split_buttons.pack(anchor="w", pady=(8, 0))
        ttk.Button(split_buttons, text="画分割线", command=self.start_bcp_manual_split).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(split_buttons, text="执行分割", command=self.perform_bcp_manual_split).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Button(split_buttons, text="清除分割线", command=self.clear_bcp_manual_split).pack(side=tk.LEFT)

        line_display = ttk.LabelFrame(content, text="三角网与晶粒显示（完成计算后）", padding=8)
        line_display.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(line_display, text="三角网可按主方向筛选；同一晶粒会以同色半透明区域显示。", foreground="#666666").pack(anchor="w")
        ttk.Checkbutton(
            line_display,
            text="显示三角网叠加层（蓝色）",
            variable=self.bcp_triangulation_overlay_var,
            command=self.refresh_bcp_line_display,
        ).pack(anchor="w", pady=(5, 0))
        display_choices = ttk.Frame(line_display)
        display_choices.pack(anchor="w", pady=(3, 0))
        for mode in TRIANGULATION_DISPLAY_MODES:
            ttk.Radiobutton(
                display_choices,
                text=mode,
                value=mode,
                variable=self.bcp_line_display_var,
                command=self.refresh_bcp_line_display,
            ).pack(side=tk.LEFT, padx=(0, 9))
        ttk.Checkbutton(
            line_display,
            text="显示晶粒取向叠加层（彩色）",
            variable=self.bcp_grain_overlay_var,
            command=self.refresh_bcp_line_display,
        ).pack(anchor="w", pady=(5, 0))
        ttk.Checkbutton(
            line_display,
            text="显示质心虚拟圆柱布局（显示锚点）",
            variable=self.bcp_centroid_layout_overlay_var,
            command=self.refresh_bcp_line_display,
        ).pack(anchor="w", pady=(5, 0))
        overlay_style = ttk.LabelFrame(content, text="BCP 线条样式（画面/导出）", padding=8)
        overlay_style.pack(fill=tk.X, pady=(10, 0))
        ttk.Label(overlay_style, text="仅改变显示和导出，不改变识别、CD 或 Pitch。", foreground="#666666").pack(anchor="w")
        contour_style = ttk.Frame(overlay_style)
        contour_style.pack(anchor="w", pady=(6, 0))
        ttk.Label(contour_style, text="绿色轮廓：").pack(side=tk.LEFT)
        self.bcp_contour_color_button = tk.Button(
            contour_style,
            text="选择颜色",
            background=self.bcp_contour_color,
            activebackground=self.bcp_contour_color,
            command=self.choose_bcp_contour_color,
        )
        self.bcp_contour_color_button.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(contour_style, text="粗细：").pack(side=tk.LEFT)
        contour_width = ttk.Combobox(
            contour_style,
            textvariable=self.bcp_contour_width_var,
            state="readonly",
            values=("1", "2", "3", "4", "5", "6"),
            width=3,
        )
        contour_width.pack(side=tk.LEFT)
        contour_width.bind("<<ComboboxSelected>>", self.refresh_bcp_overlay_style)
        triangulation_style = ttk.Frame(overlay_style)
        triangulation_style.pack(anchor="w", pady=(5, 0))
        ttk.Label(triangulation_style, text="蓝色三角网：").pack(side=tk.LEFT)
        self.bcp_triangulation_color_button = tk.Button(
            triangulation_style,
            text="选择颜色",
            background=self.bcp_triangulation_color,
            activebackground=self.bcp_triangulation_color,
            command=self.choose_bcp_triangulation_color,
        )
        self.bcp_triangulation_color_button.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(triangulation_style, text="粗细：").pack(side=tk.LEFT)
        triangulation_width = ttk.Combobox(
            triangulation_style,
            textvariable=self.bcp_triangulation_width_var,
            state="readonly",
            values=("1", "2", "3", "4", "5", "6"),
            width=3,
        )
        triangulation_width.pack(side=tk.LEFT)
        triangulation_width.bind("<<ComboboxSelected>>", self.refresh_bcp_overlay_style)
        centroid_style = ttk.Frame(overlay_style)
        centroid_style.pack(anchor="w", pady=(5, 0))
        ttk.Label(centroid_style, text="黄色质心点：").pack(side=tk.LEFT)
        self.bcp_centroid_color_button = tk.Button(
            centroid_style,
            text="选择颜色",
            background=self.bcp_centroid_color,
            activebackground=self.bcp_centroid_color,
            command=self.choose_bcp_centroid_color,
        )
        self.bcp_centroid_color_button.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(centroid_style, text="直径：").pack(side=tk.LEFT)
        centroid_diameter = ttk.Combobox(
            centroid_style,
            textvariable=self.bcp_centroid_diameter_var,
            state="readonly",
            values=("3", "4", "5", "6", "8", "10", "12"),
            width=3,
        )
        centroid_diameter.pack(side=tk.LEFT)
        ttk.Label(centroid_style, text="px").pack(side=tk.LEFT, padx=(3, 0))
        centroid_diameter.bind("<<ComboboxSelected>>", self.refresh_bcp_overlay_style)
        layout_style = ttk.Frame(overlay_style)
        layout_style.pack(anchor="w", pady=(5, 0))
        ttk.Label(layout_style, text="虚拟圆柱轮廓：").pack(side=tk.LEFT)
        self.bcp_centroid_layout_color_button = tk.Button(
            layout_style,
            text="选择颜色",
            background=self.bcp_centroid_layout_color,
            activebackground=self.bcp_centroid_layout_color,
            command=self.choose_bcp_centroid_layout_color,
        )
        self.bcp_centroid_layout_color_button.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(layout_style, text="粗细：").pack(side=tk.LEFT)
        layout_width = ttk.Combobox(
            layout_style,
            textvariable=self.bcp_centroid_layout_width_var,
            state="readonly",
            values=("1", "2", "3", "4", "5", "6"),
            width=3,
        )
        layout_width.pack(side=tk.LEFT)
        layout_width.bind("<<ComboboxSelected>>", self.refresh_bcp_overlay_style)
        anchor_style = ttk.Frame(overlay_style)
        anchor_style.pack(anchor="w", pady=(5, 0))
        ttk.Label(anchor_style, text="中心锚点：").pack(side=tk.LEFT)
        self.bcp_centroid_anchor_color_button = tk.Button(
            anchor_style,
            text="选择颜色",
            background=self.bcp_centroid_anchor_color,
            activebackground=self.bcp_centroid_anchor_color,
            command=self.choose_bcp_centroid_anchor_color,
        )
        self.bcp_centroid_anchor_color_button.pack(side=tk.LEFT)

    def close_bcp_recognition_dialog(self) -> None:
        if self.bcp_dialog is not None and self.bcp_dialog.winfo_exists():
            self.bcp_dialog.destroy()
        self.bcp_dialog = None
        self.bcp_dialog_scroll = None

    def perform_bcp_analysis(self) -> None:
        if self.raw_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张俯视 BCP SEM 图像。")
            return
        image = self.processed_image
        if image is None:
            return
        try:
            expected_diameter_px = self.expected_bcp_diameter_px()
            if len(self.bcp_reference_circles) < 3 and expected_diameter_px is None:
                raise ValueError("自动识别请先输入圆柱大致直径；或者标示至少 3 个样本圆柱。")
            min_area_fraction = self.bcp_min_area_fraction()
            internal_hole_fraction = self.bcp_internal_hole_fraction()
            use_local_segmentation = self.bcp_use_local_segmentation_var.get()
            local_horizontal_sections, local_vertical_sections = self.bcp_grid_sections() if use_local_segmentation else (0, 0)
            started_at = time.perf_counter()
            self.bcp_result = analyze_bcp_dots(
                image,
                self.measurement_pixel_size(),
                self.bcp_reference_circles,
                expected_diameter_px,
                min_area_fraction,
                local_horizontal_sections,
                local_vertical_sections,
                use_local_segmentation,
                self.bcp_use_dog_var.get(),
                internal_hole_fraction,
            )
            self.recognition_duration_var.set(f"识别耗时：{time.perf_counter() - started_at:.2f} 秒")
            self.bcp_metrics_finalized = False
            self.bcp_reference_display_var.set(False)
        except ValueError as exc:
            messagebox.showwarning("无法识别 BCP 点阵", str(exc))
            return
        self.result = None
        self.analysis_origin = None
        self.clear_auto_line_candidates(redraw=False)
        self.clear_bcp_completion_selection(redraw=False)
        self.rebuild_bcp_preview()
        self.draw_image()
        self.update_bcp_result_text()
        response_mode = "DoG 对比增强" if self.bcp_use_dog_var.get() else "原始亮暗强度"
        segmentation = f"局部分割：横向 {local_horizontal_sections} × 竖向 {local_vertical_sections}" if use_local_segmentation else "整图分割"
        self.status_var.set(
            f"BCP 点阵识别完成（{response_mode}；{segmentation}；"
            f"最小连通面积 {min_area_fraction:.2f} × 参考面积；"
            f"柱内空洞忽略上限 {internal_hole_fraction:.2f} × 参考面积）："
            "标准样本圈已隐藏但校准仍保留；请检查绿色轮廓并完成局部补漏，再计算 CD / Pitch。"
        )

    def expected_bcp_diameter_px(self) -> float | None:
        text = self.bcp_expected_diameter_var.get().strip()
        if not text:
            return None
        diameter = float(text)
        if diameter <= 0:
            raise ValueError("圆柱大致直径必须大于 0。")
        if self.bcp_expected_unit_var.get() == "px":
            return diameter
        pixel_size = self.measurement_pixel_size()
        if pixel_size is None:
            raise ValueError("输入 nm 尺寸前，请先填写像素尺寸；或把单位改为 px。")
        return diameter / pixel_size

    def bcp_min_area_fraction(self) -> float:
        fraction = float(self.bcp_min_area_fraction_var.get())
        if not 0.0 <= fraction <= 0.80:
            raise ValueError("最小保留面积应在 0–0.80 倍参考面积之间。")
        return fraction

    def bcp_internal_hole_fraction(self) -> float:
        fraction = float(self.bcp_internal_hole_fraction_var.get())
        if not 0.0 <= fraction <= 0.30:
            raise ValueError("柱内空洞忽略上限应在 0–0.30 倍参考面积之间。")
        return fraction

    def bcp_grid_sections(self) -> tuple[int, int]:
        horizontal = int(self.bcp_horizontal_sections_var.get())
        vertical = int(self.bcp_vertical_sections_var.get())
        if not 1 <= horizontal <= 30 or not 1 <= vertical <= 30:
            raise ValueError("横向和竖向分块数均应为 1–30 的整数。")
        return horizontal, vertical

    def clear_bcp_analysis(self) -> None:
        if self.bcp_result is None:
            return
        self.bcp_result = None
        self.bcp_metrics_finalized = False
        self.clear_bcp_completion_selection(redraw=False)
        self.draw_image()
        self.result_var.set("已清除 BCP 点阵识别结果。")
        self.status_var.set("已清除 BCP 绿色轮廓、蓝色三角网和红色晶界标记；蓝色样本圈仍保留。")

    def start_bcp_completion_selection(self) -> None:
        if self.bcp_result is None:
            messagebox.showinfo("请先识别", "请先完成整图 BCP 识别，再使用局部补漏。")
            return
        if self.bcp_metrics_finalized:
            self.bcp_metrics_finalized = False
            self.draw_image()
            self.update_bcp_result_text()
        self.stop_bcp_reference_marking()
        self.clear_bcp_manual_split()
        self.bcp_completion_mode = True
        self.bcp_completion_drawing = False
        self.bcp_completion_polygon_px = []
        self.draw_bcp_completion_polygon()
        self.canvas.configure(cursor="pencil")
        selected_count = len(self.bcp_completion_polygons_px)
        self.status_var.set(
            f"局部补漏框选：按住鼠标左键圈出第 {selected_count + 1} 个遗漏区域；"
            "可继续添加，全部选好后点击“识别所选区域”。"
        )

    def start_bcp_completion_draw(self, event: tk.Event) -> None:
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.bcp_completion_polygon_px = [point]
        self.bcp_completion_drawing = True
        self.draw_bcp_completion_polygon()

    def move_bcp_completion_draw(self, event: tk.Event) -> None:
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if not self.bcp_completion_polygon_px or math.dist(point, self.bcp_completion_polygon_px[-1]) >= 1.5:
            self.bcp_completion_polygon_px.append(point)
            self.draw_bcp_completion_polygon()

    def finish_bcp_completion_draw(self, event: tk.Event) -> None:
        self.move_bcp_completion_draw(event)
        self.bcp_completion_drawing = False
        self.bcp_completion_mode = False
        self.canvas.configure(cursor="")
        if len(self.bcp_completion_polygon_px) < 3:
            self.bcp_completion_polygon_px = []
            self.status_var.set("框选区域过小；请重新圈选。")
        else:
            self.bcp_completion_polygons_px.append(self.bcp_completion_polygon_px)
            self.bcp_completion_polygon_px = []
            selected_count = len(self.bcp_completion_polygons_px)
            self.status_var.set(
                f"已添加 {selected_count} 个补漏区域；可继续添加，全部选好后点击“识别所选区域”。"
            )
        self.draw_bcp_completion_polygon()

    def clear_bcp_completion_selection(self, redraw: bool = True) -> None:
        self.bcp_completion_mode = False
        self.bcp_completion_drawing = False
        self.bcp_completion_polygon_px = []
        self.bcp_completion_polygons_px.clear()
        self.clear_bcp_manual_split(redraw=False)
        if self.raw_image is not None:
            self.canvas.configure(cursor="")
        if redraw and self.raw_image is not None:
            self.draw_bcp_completion_polygon()

    def start_bcp_manual_split(self) -> None:
        if self.bcp_result is None:
            messagebox.showinfo("请先识别", "请先完成整图 BCP 识别，再手动分割粘连柱。")
            return
        if self.bcp_metrics_finalized:
            self.bcp_metrics_finalized = False
            self.draw_image()
            self.update_bcp_result_text()
        self.stop_bcp_reference_marking()
        self.clear_bcp_completion_selection()
        self.bcp_split_mode = True
        self.bcp_split_drawing = False
        self.bcp_split_start_px = None
        self.bcp_split_end_px = None
        self.canvas.configure(cursor="crosshair")
        self.status_var.set("手动分割：在一个粘连绿色轮廓上拖出一条穿过粘连处的分割线，再点击“执行分割”。")

    def start_bcp_manual_split_draw(self, event: tk.Event) -> None:
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.bcp_split_start_px = point
        self.bcp_split_end_px = point
        self.bcp_split_drawing = True
        self.draw_bcp_manual_split()

    def move_bcp_manual_split_draw(self, event: tk.Event) -> None:
        self.bcp_split_end_px = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        self.draw_bcp_manual_split()

    def finish_bcp_manual_split_draw(self, event: tk.Event) -> None:
        self.move_bcp_manual_split_draw(event)
        self.bcp_split_drawing = False
        self.bcp_split_mode = False
        self.canvas.configure(cursor="")
        if self.bcp_split_start_px is None or self.bcp_split_end_px is None or math.dist(self.bcp_split_start_px, self.bcp_split_end_px) < 4.0:
            self.bcp_split_start_px = None
            self.bcp_split_end_px = None
            self.status_var.set("分割线过短；请重新画一条完整穿过粘连处的线。")
        else:
            self.status_var.set("分割线已画好；点击“执行分割”只处理它穿过的一个绿色轮廓。")
        self.draw_bcp_manual_split()

    def clear_bcp_manual_split(self, redraw: bool = True) -> None:
        self.bcp_split_mode = False
        self.bcp_split_drawing = False
        self.bcp_split_start_px = None
        self.bcp_split_end_px = None
        if self.raw_image is not None:
            self.canvas.configure(cursor="")
        if redraw and self.raw_image is not None:
            self.draw_bcp_manual_split()

    def perform_bcp_manual_split(self) -> None:
        if self.bcp_result is None or self.processed_image is None:
            messagebox.showinfo("请先识别", "请先完成整图 BCP 识别，再手动分割粘连柱。")
            return
        if self.bcp_split_start_px is None or self.bcp_split_end_px is None:
            messagebox.showinfo("请先画线", "请先点击“画分割线”，并在一个粘连绿色轮廓上拖出分割线。")
            return
        try:
            cut_mask = line_pixel_mask(self.processed_image.shape, self.bcp_split_start_px, self.bcp_split_end_px)
            updated_result, split_count = split_bcp_component(
                self.bcp_result,
                cut_mask,
                self.bcp_min_area_fraction() * bcp_reference_area(
                    self.bcp_reference_circles,
                    self.expected_bcp_diameter_px() or bcp_layout_diameter_px(self.bcp_result),
                ),
            )
        except ValueError as exc:
            messagebox.showwarning("无法分割粘连柱", str(exc))
            return
        self.bcp_result = updated_result
        self.bcp_metrics_finalized = False
        self.result = None
        self.analysis_origin = None
        self.clear_auto_line_candidates(redraw=False)
        self.clear_bcp_manual_split(redraw=False)
        self.draw_image()
        self.update_bcp_result_text()
        self.status_var.set(f"手动分割完成：已将 1 个粘连轮廓拆为 {split_count} 个区域；请检查绿色轮廓后再计算 CD / Pitch。")

    def perform_bcp_completion(self) -> None:
        if self.bcp_result is None or self.processed_image is None:
            messagebox.showinfo("请先识别", "请先完成整图 BCP 识别，再使用局部补漏。")
            return
        if not self.bcp_completion_polygons_px:
            messagebox.showinfo("请先框选", "请先使用“添加补漏区域”徒手圈出一个或多个不规则区域。")
            return
        try:
            expected_diameter_px = self.expected_bcp_diameter_px()
            if len(self.bcp_reference_circles) < 3 and expected_diameter_px is None:
                raise ValueError("局部补漏需要输入圆柱大致直径，或保留至少 3 个样本圆柱。")
            started_at = time.perf_counter()
            updated_result = self.bcp_result
            added = 0
            for polygon_px in self.bcp_completion_polygons_px:
                selection_mask = polygon_pixel_mask(self.processed_image.shape, polygon_px)
                candidates = local_bcp_completion_candidates(
                    self.processed_image,
                    selection_mask,
                    self.bcp_reference_circles,
                    expected_diameter_px,
                    self.bcp_min_area_fraction(),
                    self.bcp_internal_hole_fraction(),
                    self.bcp_use_dog_var.get(),
                )
                updated_result, added_in_region = append_bcp_completion(updated_result, candidates, selection_mask)
                added += added_in_region
            self.bcp_result = updated_result
            self.recognition_duration_var.set(f"识别耗时：{time.perf_counter() - started_at:.2f} 秒")
            self.bcp_metrics_finalized = False
        except ValueError as exc:
            messagebox.showwarning("无法局部补漏", str(exc))
            return
        self.result = None
        self.analysis_origin = None
        self.clear_auto_line_candidates(redraw=False)
        self.draw_image()
        self.update_bcp_result_text()
        selected_region_count = len(self.bcp_completion_polygons_px)
        self.clear_bcp_completion_selection()
        self.status_var.set(f"局部补漏完成：从 {selected_region_count} 个区域新增 {added} 个轮廓；现在可继续添加补漏区域，确认后再计算 CD / Pitch。")

    def finalize_bcp_measurements(self) -> None:
        if self.bcp_result is None:
            messagebox.showinfo("请先识别", "请先完成整图识别和局部补漏。")
            return
        self.bcp_result = finalize_bcp_measurements(self.bcp_result)
        self.bcp_metrics_finalized = True
        self.draw_image()
        self.update_bcp_result_text()
        self.status_var.set("已按当前全部柱子计算 CD、Pitch、Delaunay 三角网和晶界候选。")

    def displayed_bcp_line_segments(self, segments_px: np.ndarray) -> np.ndarray:
        if self.bcp_result is None or not self.bcp_triangulation_overlay_var.get():
            return np.empty((0, 4), dtype=float)
        primary_axis = triangulation_primary_axis_degrees(self.bcp_result.triangulation_segments_px)
        return filter_triangulation_display_segments(segments_px, self.bcp_line_display_var.get(), primary_axis)

    def bcp_grain_overlay_preview(self) -> Image.Image | None:
        """Build the optional colored grain layer in current canvas coordinates."""
        if self.bcp_result is None or not self.bcp_metrics_finalized or not self.bcp_grain_overlay_var.get():
            return None
        image = self.bcp_preview_image if self.bcp_use_dog_var.get() else self.processed_image
        if image is None:
            return None
        height, width = image.shape
        display_size = (max(1, round(width * self.display_scale)), max(1, round(height * self.display_scale)))
        return bcp_grain_overlay_image(self.bcp_result.centers_px, bcp_grain_labels(self.bcp_result.centers_px), width, height, display_size)

    def bcp_centroid_layout_preview(self) -> Image.Image | None:
        """Build equal-size virtual cylinders centered on the detected dots."""
        if self.bcp_result is None or not self.bcp_metrics_finalized or not self.bcp_centroid_layout_overlay_var.get():
            return None
        image = self.bcp_preview_image if self.bcp_use_dog_var.get() else self.processed_image
        if image is None:
            return None
        height, width = image.shape
        display_size = (max(1, round(width * self.display_scale)), max(1, round(height * self.display_scale)))
        result = self.bcp_result
        anchor = central_bcp_centroid(result.centers_px, width, height)
        return centroid_layout_overlay_image(
            result.centers_px,
            anchor,
            bcp_layout_diameter_px(result),
            width,
            height,
            display_size,
            self.bcp_centroid_layout_color,
            self.bcp_overlay_line_width(self.bcp_centroid_layout_width_var),
            self.bcp_centroid_anchor_color,
        )

    def bcp_centroid_layout_anchor(self) -> np.ndarray | None:
        """Return the original detected centroid used as the layout anchor."""
        if self.bcp_result is None or not self.bcp_metrics_finalized or not self.bcp_centroid_layout_overlay_var.get():
            return None
        image = self.bcp_preview_image if self.bcp_use_dog_var.get() else self.processed_image
        if image is None:
            return None
        height, width = image.shape
        return central_bcp_centroid(self.bcp_result.centers_px, width, height)

    def refresh_bcp_line_display(self) -> None:
        if self.bcp_metrics_finalized:
            self.draw_image()
            self.update_bcp_result_text()

    def bcp_overlay_line_width(self, value: tk.StringVar) -> int:
        try:
            return int(np.clip(int(value.get()), 1, 6))
        except ValueError:
            return int(DEFAULT_BCP_OVERLAY_LINE_WIDTH)

    def bcp_centroid_diameter(self) -> int:
        try:
            return int(np.clip(int(self.bcp_centroid_diameter_var.get()), 3, 12))
        except ValueError:
            return int(DEFAULT_BCP_CENTROID_DIAMETER)

    def refresh_bcp_overlay_style(self, _event: tk.Event | None = None) -> None:
        self.draw_image()

    def choose_bcp_contour_color(self) -> None:
        color = colorchooser.askcolor(color=self.bcp_contour_color, parent=self.bcp_dialog or self, title="选择 BCP 轮廓颜色")[1]
        if color is None:
            return
        self.bcp_contour_color = color
        self.bcp_contour_color_button.configure(background=color, activebackground=color)
        self.refresh_bcp_overlay_style()

    def choose_bcp_triangulation_color(self) -> None:
        color = colorchooser.askcolor(color=self.bcp_triangulation_color, parent=self.bcp_dialog or self, title="选择 BCP 三角网颜色")[1]
        if color is None:
            return
        self.bcp_triangulation_color = color
        self.bcp_triangulation_color_button.configure(background=color, activebackground=color)
        self.refresh_bcp_overlay_style()

    def choose_bcp_centroid_color(self) -> None:
        color = colorchooser.askcolor(color=self.bcp_centroid_color, parent=self.bcp_dialog or self, title="选择 BCP 质心点颜色")[1]
        if color is None:
            return
        self.bcp_centroid_color = color
        self.bcp_centroid_color_button.configure(background=color, activebackground=color)
        self.refresh_bcp_overlay_style()

    def choose_bcp_centroid_layout_color(self) -> None:
        color = colorchooser.askcolor(
            color=self.bcp_centroid_layout_color,
            parent=self.bcp_dialog or self,
            title="选择虚拟圆柱轮廓颜色",
        )[1]
        if color is None:
            return
        self.bcp_centroid_layout_color = color
        self.bcp_centroid_layout_color_button.configure(background=color, activebackground=color)
        self.refresh_bcp_overlay_style()

    def choose_bcp_centroid_anchor_color(self) -> None:
        color = colorchooser.askcolor(
            color=self.bcp_centroid_anchor_color,
            parent=self.bcp_dialog or self,
            title="选择中心锚点颜色",
        )[1]
        if color is None:
            return
        self.bcp_centroid_anchor_color = color
        self.bcp_centroid_anchor_color_button.configure(background=color, activebackground=color)
        self.refresh_bcp_overlay_style()

    def refresh_bcp_reference_display(self) -> None:
        self.draw_bcp_reference_circles()

    def outlier_threshold_px(self) -> float:
        return OUTLIER_LEVELS.get(self.outlier_level_var.get(), OUTLIER_LEVELS[DEFAULT_OUTLIER_LEVEL])

    def render_analysis_overlay(self) -> None:
        self.canvas.delete("edge")
        if self.detected_edge_mask is not None:
            overlay = np.zeros((*self.detected_edge_mask.shape, 4), dtype=np.uint8)
            overlay[self.detected_edge_mask] = (0, 229, 255, 180)
            display_size = (
                max(1, round(self.detected_edge_mask.shape[1] * self.display_scale)),
                max(1, round(self.detected_edge_mask.shape[0] * self.display_scale)),
            )
            rendered = Image.fromarray(overlay, "RGBA").resize(display_size, Image.Resampling.NEAREST)
            self.detected_edge_overlay = ImageTk.PhotoImage(rendered)
            left, top = self.detected_edge_origin
            self.canvas.create_image(
                left * self.display_scale,
                top * self.display_scale,
                image=self.detected_edge_overlay,
                anchor=tk.NW,
                tags="edge",
            )
            return
        if any(s.left_edge is not None or s.right_edge is not None for s in self.era_line_samples):
            scale = self.display_scale
            for sample in self.era_line_samples:
                for edge, color in ((sample.left_edge, self.fit_left_color), (sample.right_edge, self.fit_right_color)):
                    if edge is None or len(edge.rows_px) < 2:
                        continue
                    for segment in single_edge_segments(edge, True):
                        points = (segment * scale).ravel().tolist()
                        self.canvas.create_line(*points, fill=color, width=self.fit_line_width(), tags="edge")
            if self.era_aggregate_result is not None:
                for points, label in line_pitch_annotations(self.era_line_samples):
                    (x0, y0), (x1, y1) = points
                    self.canvas.create_line(x0 * scale, y0 * scale, x1 * scale, y1 * scale,
                                            fill="#ff66dd", arrow=tk.BOTH, tags="edge")
                    self.canvas.create_text((x0 + x1) / 2 * scale, y0 * scale - 10,
                                            text=label, fill="#ff66dd", tags="edge")
            return
        if self.result is None or self.analysis_origin is None:
            return
        overlays = [(self.result, self.analysis_origin)]
        scale = self.display_scale
        for result, (left_offset, top_offset) in overlays:
            points_left = []
            points_right = []
            for row, left, right in zip(result.rows_px, result.left_px, result.right_px):
                points_left.extend([(left + left_offset) * scale, (row + top_offset) * scale])
                points_right.extend([(right + left_offset) * scale, (row + top_offset) * scale])
            if len(points_left) >= 4:
                self.canvas.create_line(*points_left, fill=self.fit_left_color, width=self.fit_line_width(), tags="edge")
            if len(points_right) >= 4:
                self.canvas.create_line(*points_right, fill=self.fit_right_color, width=self.fit_line_width(), tags="edge")

    def render_bcp_overlay(self) -> None:
        self.canvas.delete("bcp")
        self.grain_overlay_image = None
        self.centroid_layout_overlay_image = None
        if self.bcp_result is None:
            return
        scale = self.display_scale
        result = self.bcp_result
        if self.bcp_metrics_finalized:
            overlay = self.bcp_grain_overlay_preview()
            if overlay is not None:
                self.grain_overlay_image = ImageTk.PhotoImage(overlay)
                self.canvas.create_image(0, 0, image=self.grain_overlay_image, anchor=tk.NW, tags="bcp")
            centroid_layout = self.bcp_centroid_layout_preview()
            if centroid_layout is not None:
                self.centroid_layout_overlay_image = ImageTk.PhotoImage(centroid_layout)
                self.canvas.create_image(0, 0, image=self.centroid_layout_overlay_image, anchor=tk.NW, tags="bcp")
            for x0, y0, x1, y1 in self.displayed_bcp_line_segments(result.triangulation_segments_px):
                self.canvas.create_line(
                    x0 * scale,
                    y0 * scale,
                    x1 * scale,
                    y1 * scale,
                    fill=self.bcp_triangulation_color,
                    width=self.bcp_overlay_line_width(self.bcp_triangulation_width_var),
                    tags="bcp",
                )
        for contour in result.contour_segments_px:
            for x0, y0, x1, y1 in contour:
                self.canvas.create_line(
                    x0 * scale,
                    y0 * scale,
                    x1 * scale,
                    y1 * scale,
                    fill=self.bcp_contour_color,
                    width=self.bcp_overlay_line_width(self.bcp_contour_width_var),
                    tags="bcp",
                )
        centroid_radius = self.bcp_centroid_diameter() / 2
        for center_x, center_y in result.centers_px:
            display_x, display_y = center_x * scale, center_y * scale
            self.canvas.create_oval(
                display_x - centroid_radius,
                display_y - centroid_radius,
                display_x + centroid_radius,
                display_y + centroid_radius,
                fill=self.bcp_centroid_color,
                outline="#4a3b00",
                width=1,
                tags="bcp",
            )
        anchor = self.bcp_centroid_layout_anchor()
        if anchor is not None:
            anchor_x, anchor_y = anchor * scale
            self.canvas.create_oval(
                anchor_x - 5,
                anchor_y - 5,
                anchor_x + 5,
                anchor_y + 5,
                fill=self.bcp_centroid_anchor_color,
                outline="#fff5f5",
                width=1,
                tags="bcp",
            )

    def draw_bcp_completion_polygon(self) -> None:
        self.canvas.delete("bcp_completion")
        scale = self.display_scale
        polygons = self.bcp_completion_polygons_px + [self.bcp_completion_polygon_px]
        for polygon_px in polygons:
            if len(polygon_px) < 2:
                continue
            points = [(x * scale, y * scale) for x, y in polygon_px]
            if polygon_px is not self.bcp_completion_polygon_px and len(points) >= 3:
                points.append(points[0])
            self.canvas.create_line(*[coordinate for point in points for coordinate in point], fill="#ffd43b", width=2, dash=(5, 3), tags="bcp_completion")

    def draw_bcp_manual_split(self) -> None:
        self.canvas.delete("bcp_split")
        if self.bcp_split_start_px is None or self.bcp_split_end_px is None:
            return
        start_x, start_y = self.bcp_split_start_px
        end_x, end_y = self.bcp_split_end_px
        self.canvas.create_line(
            start_x * self.display_scale,
            start_y * self.display_scale,
            end_x * self.display_scale,
            end_y * self.display_scale,
            fill="#ff7f50",
            width=2,
            dash=(4, 2),
            tags="bcp_split",
        )

    def draw_bcp_reference_circles(self) -> None:
        self.canvas.delete("bcp_reference")
        if not self.bcp_reference_mode and not self.bcp_reference_display_var.get():
            return
        scale = self.display_scale
        for index, (center_x, center_y, radius) in enumerate(self.bcp_reference_circles, start=1):
            is_active = index - 1 == self.bcp_reference_active_index
            color = "#ffffff" if is_active else "#4ea1ff"
            self.canvas.create_oval(
                (center_x - radius) * scale,
                (center_y - radius) * scale,
                (center_x + radius) * scale,
                (center_y + radius) * scale,
                outline=color,
                width=2,
                tags="bcp_reference",
            )
            self.canvas.create_text(center_x * scale, (center_y - radius) * scale - 5, text=f"样本 {index}", fill="#4ea1ff", tags="bcp_reference")
            if is_active:
                for x, y in ((center_x, center_y), (center_x + radius, center_y)):
                    self.canvas.create_rectangle(x * scale - 4, y * scale - 4, x * scale + 4, y * scale + 4, fill="#ffffff", outline="#2369b0", tags="bcp_reference")
        if self.bcp_reference_start is not None:
            center_x, center_y = self.bcp_reference_start
            radius = self.bcp_reference_preview_radius
            self.canvas.create_oval(
                (center_x - radius) * scale,
                (center_y - radius) * scale,
                (center_x + radius) * scale,
                (center_y + radius) * scale,
                outline="#4ea1ff",
                dash=(4, 2),
                width=2,
                tags="bcp_reference",
            )

    def update_bcp_reference_text(self) -> None:
        count = len(self.bcp_reference_circles)
        self.bcp_reference_var.set("当前没有手动样本；输入柱径后可自动识别。" if not count else f"已标示 {count} 个代表圆柱（建议至少 3 个）。")

    def start_bcp_reference(self, event: tk.Event) -> None:
        if self.raw_image is None:
            return
        canvas_x, canvas_y = self.canvas.canvasx(event.x), self.canvas.canvasy(event.y)
        point = self.canvas_to_image_point(canvas_x, canvas_y)
        hit = self.bcp_reference_hit_test(point)
        if hit is not None:
            self.bcp_reference_active_index, self.bcp_reference_drag_mode = hit
            self.bcp_reference_drag_anchor = point
            self.bcp_reference_start_circle = self.bcp_reference_circles[self.bcp_reference_active_index]
            self.draw_bcp_reference_circles()
            return
        self.bcp_reference_active_index = None
        self.bcp_reference_drag_mode = "create"
        self.bcp_reference_start = point
        self.bcp_reference_preview_radius = 0.0
        self.draw_bcp_reference_circles()

    def bcp_reference_hit_test(self, point: tuple[float, float]) -> tuple[int, str] | None:
        x, y = point
        for index in range(len(self.bcp_reference_circles) - 1, -1, -1):
            center_x, center_y, radius = self.bcp_reference_circles[index]
            distance = math.hypot(x - center_x, y - center_y)
            if abs(distance - radius) <= 8 / self.display_scale:
                return index, "resize"
            if distance <= radius:
                return index, "move"
        return None

    def move_bcp_reference(self, event: tk.Event) -> None:
        point = self.canvas_to_image_point(self.canvas.canvasx(event.x), self.canvas.canvasy(event.y))
        if self.bcp_reference_drag_mode == "create" and self.bcp_reference_start is not None:
            self.bcp_reference_preview_radius = math.dist(self.bcp_reference_start, point)
            self.draw_bcp_reference_circles()
            return
        if self.bcp_reference_active_index is None or self.bcp_reference_start_circle is None:
            return
        center_x, center_y, radius = self.bcp_reference_start_circle
        if self.bcp_reference_drag_mode == "move" and self.bcp_reference_drag_anchor is not None:
            anchor_x, anchor_y = self.bcp_reference_drag_anchor
            center_x += point[0] - anchor_x
            center_y += point[1] - anchor_y
        elif self.bcp_reference_drag_mode == "resize":
            radius = math.dist((center_x, center_y), point)
        candidate = self.clamp_bcp_reference_circle(center_x, center_y, radius)
        if not self.bcp_reference_overlaps(candidate, skip_index=self.bcp_reference_active_index):
            self.bcp_reference_circles[self.bcp_reference_active_index] = candidate
        self.draw_bcp_reference_circles()

    def finish_bcp_reference(self, event: tk.Event) -> None:
        self.move_bcp_reference(event)
        if self.bcp_reference_drag_mode == "create" and self.bcp_reference_start is not None and self.bcp_reference_preview_radius >= 2.0:
            candidate = self.clamp_bcp_reference_circle(*self.bcp_reference_start, self.bcp_reference_preview_radius)
            if self.bcp_reference_overlaps(candidate):
                self.status_var.set("样本圆柱不能重叠；请重新圈选另一个独立圆柱。")
            else:
                self.bcp_reference_circles.append(candidate)
        self.bcp_reference_start = None
        self.bcp_reference_preview_radius = 0.0
        self.bcp_reference_drag_mode = None
        self.bcp_reference_drag_anchor = None
        self.bcp_reference_start_circle = None
        self.update_bcp_reference_text()
        self.draw_bcp_reference_circles()
        self.status_var.set("可继续添加任意数量的蓝色样本圈；有 3 个以上时尺寸校准更稳定。")

    def clamp_bcp_reference_circle(self, center_x: float, center_y: float, radius: float) -> tuple[float, float, float]:
        if self.raw_image is None:
            return center_x, center_y, radius
        radius = float(np.clip(radius, 2.0, min(self.raw_image.shape) / 2 - 1))
        center_x = float(np.clip(center_x, radius, self.raw_image.shape[1] - radius))
        center_y = float(np.clip(center_y, radius, self.raw_image.shape[0] - radius))
        return center_x, center_y, radius

    def bcp_reference_overlaps(self, circle: tuple[float, float, float], skip_index: int | None = None) -> bool:
        center_x, center_y, radius = circle
        for index, (other_x, other_y, other_radius) in enumerate(self.bcp_reference_circles):
            if index != skip_index and math.hypot(center_x - other_x, center_y - other_y) < radius + other_radius:
                return True
        return False

    def start_bcp_reference_marking(self) -> None:
        if self.raw_image is None:
            return
        self.clear_bcp_completion_selection()
        self.bcp_reference_mode = True
        self.bcp_reference_display_var.set(True)
        self.draw_bcp_reference_circles()
        self.status_var.set("样本编辑模式：拖蓝圈内部移动；拖外缘或白色控制点改大小；空白处拖动可添加更多互不重叠的样本。")
        self.canvas.configure(cursor="crosshair")

    def stop_bcp_reference_marking(self) -> None:
        self.bcp_reference_mode = False
        self.bcp_reference_active_index = None
        self.bcp_reference_drag_mode = None
        self.bcp_reference_start = None
        self.bcp_reference_display_var.set(False)
        self.canvas.configure(cursor="")
        self.draw_bcp_reference_circles()
        self.status_var.set("已结束样本编辑；样本圈已隐藏，校准数据仍可用于识别。")

    def clear_bcp_reference_circles(self) -> None:
        self.bcp_reference_mode = False
        self.bcp_reference_start = None
        self.bcp_reference_preview_radius = 0.0
        self.bcp_reference_active_index = None
        self.bcp_reference_drag_mode = None
        self.bcp_reference_drag_anchor = None
        self.bcp_reference_start_circle = None
        self.bcp_reference_display_var.set(False)
        self.bcp_reference_circles.clear()
        self.canvas.configure(cursor="")
        self.update_bcp_reference_text()
        if self.raw_image is not None:
            self.draw_bcp_reference_circles()
        self.status_var.set("已清除 BCP 样本标示。")

    def discard_bcp_reference_circles(self) -> None:
        self.bcp_reference_mode = False
        self.bcp_reference_start = None
        self.bcp_reference_preview_radius = 0.0
        self.bcp_reference_active_index = None
        self.bcp_reference_drag_mode = None
        self.bcp_reference_drag_anchor = None
        self.bcp_reference_start_circle = None
        self.bcp_reference_display_var.set(False)
        self.bcp_reference_circles.clear()
        self.update_bcp_reference_text()


    def update_result_text(self) -> None:
        if self.result is None:
            return
        if self.result.edge_detector == EDGE_DETECTOR_ERA:
            self.update_era_result_text()
            return
        multiplier = self.sigma_multiplier_var.get()
        result = self.result
        self.result_var.set(
            f"输出：{multiplier:.1f}σ\n\n"
            f"左 ER（LER_L）  {multiplier * result.ler_left_sigma_nm:.3f} nm\n"
            f"右 ER（LER_R）  {multiplier * result.ler_right_sigma_nm:.3f} nm\n"
            f"宽度 LWR        {multiplier * result.lwr_sigma_nm:.3f} nm\n"
            f"\n"
            f"原始 σ\n"
            f"左 ER（LER_L）  {result.ler_left_sigma_nm:.3f} nm\n"
            f"右 ER（LER_R）  {result.ler_right_sigma_nm:.3f} nm\n"
            f"LWR             {result.lwr_sigma_nm:.3f} nm\n"
            f"总边缘 RMS      {result.total_ler_sigma_nm:.3f} nm\n"
            f"边缘相关系数 ρ  {result.edge_correlation:.3f}\n\n"
            f"平均线宽  {result.mean_width_nm:.3f} nm\n"
            f"有效点数  {len(result.rows_px)}\n"
            f"剔除点数  {result.rejected_rows}\n"
            f"剔除阈值  {self.outlier_threshold_px():.0f} px\n"
            f"定位方法  {result.localization_method or result.edge_detector}"
        )

    def update_bcp_result_text(self) -> None:
        if self.bcp_result is None:
            return
        result = self.bcp_result
        if not self.bcp_metrics_finalized:
            self.result_var.set(
                "BCP 轮廓识别\n\n"
                f"识别点数        {len(result.centers_px)}\n\n"
                "绿色为轮廓，黄色小点为几何质心；如有遗漏，可反复使用“局部补漏”。\n"
                "确认无遗漏后，点击“完成补漏并计算 CD / Pitch”。"
            )
            return
        scale = result.pixel_size_nm if np.isfinite(result.pixel_size_nm) else 1.0
        unit = "nm" if np.isfinite(result.pixel_size_nm) else "px"
        mean_diameter = float(np.mean(result.equivalent_diameters_px) * scale)
        diameter_sigma = float(np.std(result.equivalent_diameters_px, ddof=1) * scale) if len(result.centers_px) > 1 else 0.0
        mean_major = float(np.mean(result.major_axes_px) * scale)
        mean_minor = float(np.mean(result.minor_axes_px) * scale)
        spacing = result.lattice_spacing_px * scale
        cd_mean, cd_standard_error = mean_and_standard_error(result.cd_means_px * scale)
        grain_labels = bcp_grain_labels(result.centers_px)
        grain_count = len(np.unique(grain_labels[grain_labels >= 0]))
        pitch_sigma_multiplier = self.sigma_multiplier_var.get()
        pitch_lines = []
        for label in PITCH_DIRECTION_LABELS:
            pitch_mean, pitch_sigma_spread = mean_and_sigma_spread(result.pitch_values_by_direction_px[label] * scale, pitch_sigma_multiplier)
            value = "无有效边" if not np.isfinite(pitch_mean) else f"{pitch_mean:.3f} ± {pitch_sigma_spread:.3f} {unit}（{pitch_sigma_multiplier:g}σ）"
            pitch_lines.append(f"Pitch {label:<7} {value}")
        total_pitch_mean, total_pitch_sigma_spread = mean_and_sigma_spread(
            all_directional_pitch_values(result.pitch_values_by_direction_px) * scale,
            pitch_sigma_multiplier,
        )
        total_pitch_value = (
            "无有效边"
            if not np.isfinite(total_pitch_mean)
            else f"{total_pitch_mean:.3f} ± {total_pitch_sigma_spread:.3f} {unit}（{pitch_sigma_multiplier:g}σ）"
        )
        self.result_var.set(
            "BCP 垂直点阵识别\n\n"
            f"识别点数        {len(result.centers_px)}\n"
            f"CD 平均值       {cd_mean:.3f} {unit}\n"
            f"CD 标准误差     {cd_standard_error:.3f} {unit}\n"
            f"等效直径        {mean_diameter:.3f} {unit}\n"
            f"直径标准差      {diameter_sigma:.3f} {unit}\n"
            f"区域长轴均值    {mean_major:.3f} {unit}\n"
            f"区域短轴均值    {mean_minor:.3f} {unit}\n"
            f"最近邻间距      {spacing:.3f} {unit}\n"
            + "\n".join(pitch_lines)
            + f"\nPitch 总平均    {total_pitch_value}"
            + "\n\n"
            + f"三角网边数      {len(result.triangulation_segments_px)}\n"
            f"晶界候选线段    {len(result.boundary_segments_px)}\n"
            f"晶界相关点      {len(result.boundary_dot_indices)}\n\n"
            "绿色：二值连通区域轮廓\n"
            "黄色：区域几何质心\n"
            f"蓝色：Delaunay 三角网（{'显示：' + self.bcp_line_display_var.get() if self.bcp_triangulation_overlay_var.get() else '隐藏'}）\n"
            f"彩色：晶粒取向分区（{grain_count} 个晶粒，{'显示' if self.bcp_grain_overlay_var.get() else '隐藏'}）\n"
            f"质心虚拟圆柱布局（{'显示' if self.bcp_centroid_layout_overlay_var.get() else '隐藏'}，锚点已标示）"
        )

    def update_displayed_results(self) -> None:
        if self.result is not None:
            self.update_result_text()
        elif self.bcp_result is not None:
            self.update_bcp_result_text()
        self.update_lcdu_summary_text()

    def roughness_measurements(self) -> dict[str, list[AnalysisResult]]:
        result = self.result
        pixel_size = self.measurement_pixel_size()
        if result is None or pixel_size is None or not math.isclose(pixel_size, result.pixel_size_nm, rel_tol=1e-12):
            return {}
        if result.edge_detector != EDGE_DETECTOR_ERA:
            return {"当前线条": [result]}
        if self.era_aggregate_result is None:
            return {}
        lines = {
            f"线样本 {index}": [sample.paired_result]
            for index, sample in enumerate(self.era_line_samples, start=1)
            if sample.paired_result is not None
        }
        if len(lines) > 1:
            return {"全部已测线条": [items[0] for items in lines.values()], **lines}
        return lines

    def repeat_scan_measurement(self, measurements: dict[str, list[AnalysisResult]]) -> RepeatScanMeasurement | None:
        if self.image_path is None or self.raw_image is None or self.analysis_origin is None:
            return None
        lines = {name: results[0] for name, results in measurements.items() if len(results) == 1}
        if not lines:
            return None
        methods = {
            f"线样本 {index}": (
                line_localization_signature(sample.paired_result),
                sample.edge_profile_kind, sample.left_position_definition, sample.right_position_definition,
                tuple((edge.polarity, edge.polynomial_degree) for edge in (sample.left_edge, sample.right_edge) if edge),
            )
            for index, sample in enumerate(self.era_line_samples, start=1) if sample.paired_result is not None
        }
        if "当前线条" in lines:
            line = lines["当前线条"]
            methods["当前线条"] = line_localization_signature(line)
        settings = (
            self.rotation_degrees, self.normalize_var.get(), self.gaussian_denoise_var.get(),
            self.blur_method_var.get(), self.gaussian_kernel_size_var.get(), self.gaussian_sigma_scale_var.get(),
            self.outlier_level_var.get(),
        )
        # 打开时刻固化实际处理/标定元数据：双图页据此对 A/B 匹配，不再从 live 控件取。
        pixel_size = self.measurement_pixel_size()
        return RepeatScanMeasurement(
            self.image_path.resolve(), self.raw_image, settings, self.analysis_origin[1], lines, methods,
            preprocessing_signature=self.psd_preprocessing_signature(),
            noise_context=self.psd_noise_context(),
            calibration_nm=pixel_size if pixel_size is not None else float("nan"),
        )

    def psd_noise_context(self) -> str:
        """实际 PSD 模型噪声上下文：只反映真正使用的图像平滑状态，绝不硬设 white。

        均值/高斯平滑都会压低高频密度，均记为 smoothed；未启用平滑时无法先验判定
        噪声相关性，记为 unknown。白噪声仅当显式存在可靠平谱证据时才可由模型结果给出，
        本入口绝不代为声明。背景校正算法尚未接入（后续批次），此处理签名只做可扩展占位。
        """
        return psd_noise_context_from(
            self.gaussian_denoise_var.get(), self.blur_method_var.get(),
        )

    def psd_preprocessing_signature(self) -> str:
        """可扩展的处理签名（当前：平滑 + 归一化；背景按当前实际设置记录）。"""
        return psd_preprocessing_signature_from(
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.blur_method_var.get(),
            self.gaussian_kernel_size(),
            self.gaussian_sigma_scale(),
            self.background_degree(),
        )

    def profile_review_images(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (uncorrected, candidate-corrected) processed images.

        未校正路由 ``background_degree=None`` 现算；候选校正路由 raw + 选定阶数
        （即使开关关闭也独立构造）现算，二者共用同一套归一化/平滑配置。候选校正
        只用于对照显示，绝不应用到 ``self.processed_image``、不修改主窗口任何状态、
        不写 undo。开关关闭时候选校正不再等于未校正图本身，从而真正预览“若启用
        背景校正”的效果。
        """
        uncorrected = preprocess_image(
            self.raw_image,
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.gaussian_kernel_size(),
            self.gaussian_sigma_scale(),
            self.blur_method_var.get(),
            background_degree=None,
        )
        candidate_degree = self._background_degree_selected()
        corrected = preprocess_image(
            self.raw_image,
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.gaussian_kernel_size(),
            self.gaussian_sigma_scale(),
            self.blur_method_var.get(),
            background_degree=candidate_degree,
        )
        return uncorrected, corrected

    def profile_review_active_route_label(self) -> str:
        """当前实际用于测量的那一路（取决于背景开关是否真正应用）。"""
        return "背景校正后" if self.background_enabled() else "未背景校正"

    def profile_review_edge_marker(
        self,
        row: int,
        image: np.ndarray,
        samples: object | None = None,
        pixel_size: float | None = None,
    ) -> tuple[float | None, str]:
        """Locate the edge position actually used for measurement on one scanline.

        按样本 index/side 选择，只在其 ROI 覆盖的全局行范围内求定位；无样本时看
        全图 row。两路（未校正/候选校正）都各自求位置与原因，不伪造假点。只读，
        绝不改动主窗口状态。``samples``/``pixel_size`` 缺省取当前主窗口值（供旧
        调用链），冻结窗口调用方须显式传入冻结点快照与标定。
        """
        if samples is None:
            samples = self.era_line_samples
        if pixel_size is None:
            pixel_size = self.measurement_pixel_size()
        return profile_review_marker_for_row(
            row, image, list(samples), pixel_size,
            polarity=self.era_polarity_var.get(),
            polynomial_degree=self.era_polynomial_degree(),
            max_jump_px=self.outlier_threshold_px(),
        )

    def _profile_review_context(self) -> ProfileReviewContext:
        """Capture the frozen review context at window-open time (never re-read live)."""
        pixel_size = self.measurement_pixel_size()
        return ProfileReviewContext(
            source_label=str(self.image_path) if self.image_path else "",
            image=self.raw_image.copy() if self.raw_image is not None else None,
            samples=profile_review_sample_snapshots(self.era_line_samples),
            pixel_size_nm=pixel_size,
            polarity=self.era_polarity_var.get(),
            polynomial_degree=self.era_polynomial_degree(),
            max_jump_px=self.outlier_threshold_px(),
            background_enabled=self.background_enabled(),
            background_degree=self._background_degree_selected(),
            normalize_enabled=bool(self.normalize_var.get()),
            denoise_enabled=bool(self.gaussian_denoise_var.get()),
            kernel_size=self.gaussian_kernel_size(),
            sigma_scale=self.gaussian_sigma_scale(),
            blur_method=self.blur_method_var.get(),
        )

    def open_profile_review_window(
        self,
        preset_sample_index: int | None = None,
        preset_side: str | None = None,
        preset_row: int | None = None,
        context: ProfileReviewContext | None = None,
    ) -> None:
        """独立可滚动的「灰度 / 灰度差对照」窗口（非 transient，跨显示器可用）。

        打开瞬间捕获不可变 ``ProfileReviewContext``：复制图像、按样本序号冻结
        ROI 几何/样本 id/参考亮带/取点定义/来源，固化标定、极性、多项式阶、异常
        门槛与背景开关/阶数。此后主窗口载入 B 图、改背景开关/阶数/极性/标定/异常
        门槛，本窗口的标签、边位置、数据与来源都保持不变（只读该冻结点快照），
        窗口内图片引用存各自 dialog 局部列表，绝不多个窗口共享同一主窗口列表。

        两张全尺寸图：一张「灰度叠加图」（上半未校正、下半校正），一张「差值叠加
        图」（两路 ΔI = I[x+1]-I[x]，差值 x 轴在 x+0.5 全局面像素）；各自分别显示
        未校正与校正两路的真实定位标记。本窗口只读，绝不改原图/开关/样本/结果/undo。

        ``context``：诊断窗回调传入的开窗时刻冻结上下文。提供时完全只用该上下文
        （不再读 live ``self.raw_image``/``self.processed_image``），从而主图切 B/清空
        后从旧诊断窗点「对照」仍呈现原 A 图、原参数、原样本与所选行；不提供时按
        历史行为在开窗时刻现场捕获一次。
        """
        if context is None:
            if self.raw_image is None or self.processed_image is None:
                messagebox.showinfo("暂无图像", "请先打开一张 SEM 图像。")
                return
            context = self._profile_review_context()
        if context.image is None:
            messagebox.showinfo("暂无图像", "请先打开一张 SEM 图像。")
            return

        dialog = tk.Toplevel(self)
        dialog.title("灰度 / 灰度差对照")
        dialog.transient()
        dialog.minsize(760, 560)
        dialog.geometry(f"860x{min(760, max(560, self.winfo_screenheight() - 120))}")

        root = ttk.Frame(dialog, padding=12)
        root.pack(fill=tk.BOTH, expand=True)

        # 顶部说明 + 行选择 + 来源/参数/当前测量路说明。
        source = context.source_label or "（未命名）"
        ttk.Label(
            root,
            text=(
                "灰度/灰度差对照（打开时快照，主窗口后续改动不影响此窗）。"
                f"来源：{source}　标定：{('1 px（未标定，仅供看灰度）' if context.pixel_size_nm is None else f'{context.pixel_size_nm:.6g} nm/px')}",
            ),
            foreground="#666666",
            wraplength=820,
        ).pack(anchor="w")

        control_row = ttk.Frame(root)
        control_row.pack(fill=tk.X, pady=(8, 0))
        ttk.Label(control_row, text="扫描行（工作图全局 px）").pack(side=tk.LEFT)
        row_var = tk.StringVar(dialog, value="0")
        row_entry = ttk.Entry(control_row, textvariable=row_var, width=8)
        row_entry.pack(side=tk.LEFT, padx=(6, 4))

        # 样本侧别下拉：有样本时可按样本/左/右边选行；否则看全图某扫描行。
        # 结构化目标：每个下拉项对应 (0-based 样本位置, side) 的不变身份，绝不
        # 用 top 行反查（多个 ROI 同 top 不同 bottom 会错）。下拉 label 的「样本 N」
        # 用 N = 位置 + 1（1-based 展示），定位目标始终用 0-based 位置。
        sample_values: list[str] = []
        # sample_targets[i] == (0-based positional index into context.samples, side)
        sample_targets: list[tuple[int, str]] = []
        sample_spans: list[tuple[int, int]] = []
        for position, snapshot in enumerate(context.samples):
            for side in ("left", "right"):
                span = profile_review_sample_row_span(snapshot, side)
                if span is not None:
                    top, bottom = span
                    label = f"样本 {snapshot.index} {('左' if side == 'left' else '右')}边（行 {top}…{bottom - 1}）"
                    sample_values.append(label)
                    sample_targets.append((position, side))
                    sample_spans.append((top, bottom))
        sample_selector = None
        if sample_values:
            sample_selector = ttk.Combobox(control_row, values=sample_values, state="readonly", width=36)
            sample_selector.pack(side=tk.LEFT, padx=(4, 0))

        dynamic_config = {
            "row_var": row_var, "sample_selector": sample_selector,
            "sample_targets": sample_targets, "sample_spans": sample_spans,
        }

        # 每窗口独立图片引用列表；永不写入主窗口共享属性。
        photos: list[ImageTk.PhotoImage] = []

        # 可滚动内容区（两轴）。
        scroll = VerticalScrollFrame(root, padding=8)
        scroll.pack(fill=tk.BOTH, expand=True, pady=(8, 0))
        content = scroll.content

        # 当前选中目标（0-based 位置, side）；由 apply 流程更新，refresh 据此定位该侧。
        selection = {"sample": None, "side": None}

        def _refresh_for(row: int, sample: int | None, side: str | None) -> None:
            self._refresh_profile_review_content(
                dialog, content, photos, context, row,
                selected_sample=sample, selected_side=side,
            )

        def apply_row() -> None:
            try:
                row = int(row_var.get())
            except ValueError:
                messagebox.showwarning("行号无效", "请输入整数扫描行号。", parent=dialog)
                return
            height = context.image.shape[0]
            if not (0 <= row < height):
                messagebox.showwarning("行号越界", f"扫描行须在 0..{height - 1} 之间。", parent=dialog)
                return
            selected_sample = selection["sample"]
            selected_side = selection["side"]
            # 若选中样本侧别，行须落在该侧 ROI 真实行范围（用结构化目标的 span，
            # 不是按 top 反查）内。
            if selected_sample is not None and selected_side is not None:
                span = profile_review_sample_row_span(
                    context.samples[selected_sample], selected_side,
                )
                if span is not None:
                    span_top, span_bottom = span
                    if not (span_top <= row < span_bottom):
                        messagebox.showwarning(
                            "行号越界",
                            f"该样本边的行范围是 {span_top}..{span_bottom - 1}，请选范围内行。",
                            parent=dialog,
                        )
                        return
            _refresh_for(row, selected_sample, selected_side)

        row_entry.bind("<Return>", lambda _e: apply_row())
        ttk.Button(control_row, text="查看", command=apply_row).pack(side=tk.LEFT, padx=(0, 12))

        if sample_selector is not None:
            def apply_sample(_event=None) -> None:
                index = sample_selector.current()
                if index < 0 or index >= len(sample_targets):
                    return
                sample, side = sample_targets[index]
                selection["sample"] = sample
                selection["side"] = side
                span_top, span_bottom = sample_spans[index]
                row_var.set(str(span_top))
                _refresh_for(span_top, sample, side)

            sample_selector.bind("<<ComboboxSelected>>", apply_sample)

        # 当前实际用于测量的那一路与候选对照路由，均取自冻结快照。
        active_text = "背景校正后" if context.background_enabled else "未背景校正"
        candidate_text = "背景校正后" if context.background_degree is not None or context.background_enabled else "未背景校正"
        build_text = context.background_enabled
        ttk.Label(
            control_row,
            text=f"当前实际用于测量：{active_text}（候选对照：{candidate_text}）",
            foreground="#0a7d3c",
        ).pack(side=tk.LEFT, padx=(12, 0))
        _ = build_text  # 候选对照图总是用选定阶数构造，开关只决定“当前实际用于测量”标签。

        self._refresh_profile_review_content(dialog, content, photos, context, 0)

        # Optional preset from the diagnostics review callback: select the sample/side
        # dropdown (if present) and jump to the requested global row, using the
        # structured (0-based sample position, side) target directly — no Chinese
        # "左/右" label substring matching against English "left/right".
        preset_resolved_row = None
        if preset_sample_index is not None and preset_side is not None and sample_selector is not None:
            for idx, (sample, side) in enumerate(sample_targets):
                if sample == preset_sample_index and side == preset_side:
                    sample_selector.current(idx)
                    selection["sample"] = sample
                    selection["side"] = side
                    if preset_row is not None:
                        preset_resolved_row = int(preset_row)
                    else:
                        preset_resolved_row = sample_spans[idx][0]
                    break
            else:
                # 目标样本/侧别未命中（例如该侧未拟合无 ROI）：显式提示，不误弹 0 行。
                if preset_row is not None:
                    preset_resolved_row = int(preset_row)
        # 先按最终目标行呈现（选定目标 + 实际行），绝不先在无关 0 行上弹错误提示。
        if preset_sample_index is not None and preset_side is not None and sample_selector is not None:
            row_var.set(str(preset_resolved_row if preset_resolved_row is not None else 0))
            _refresh_for(
                preset_resolved_row if preset_resolved_row is not None else 0,
                selection["sample"], selection["side"],
            )
        elif preset_row is not None:
            row_var.set(str(int(preset_row)))
            apply_row()

    def _refresh_profile_review_content(
        self, dialog, content, photos, context: ProfileReviewContext, row: int,
        selected_sample: int | None = None,
        selected_side: str | None = None,
    ) -> None:
        """只用冻结 ``context`` 重绘对照内容；绝不读 live 主窗口状态或共享图片列表。

        ``selected_sample``/``selected_side`` 是 (0-based 样本位置, side) 的结构化
        选中目标，缺省时保持历史“首条命中”行为。
        """
        height = context.image.shape[0]
        row = min(max(0, row), height - 1)
        for child in content.winfo_children():
            child.destroy()
        # 只清本窗口传入的图片引用列表（dialog 局部 list），绝不触碰宿主全局/其他窗口列表。
        photos.clear()

        # 独立构造两路图像（候选校正即使开关 off 也用选定 degree 构造，不触碰宿主状态）。
        uncorrected, corrected = self._review_context_images(context)

        raw_profile = profile_scanline_intensity(uncorrected, row)
        corrected_profile = profile_scanline_intensity(corrected, row)

        # 两路都求真实位置标记与原因（不能只画校正后一条，失败要说明原因不画假点）。
        raw_marker, raw_note = profile_review_marker_for_row(
            row, uncorrected, list(context.samples), context.pixel_size_nm,
            polarity=context.polarity, polynomial_degree=context.polynomial_degree,
            max_jump_px=context.max_jump_px,
            selected_sample=selected_sample, selected_side=selected_side,
        )
        corrected_marker, corrected_note = profile_review_marker_for_row(
            row, corrected, list(context.samples), context.pixel_size_nm,
            polarity=context.polarity, polynomial_degree=context.polynomial_degree,
            max_jump_px=context.max_jump_px,
            selected_sample=selected_sample, selected_side=selected_side,
        )

        active_text = "背景校正后" if context.background_enabled else "未背景校正"

        header = ttk.Frame(content)
        header.pack(fill=tk.X, pady=(0, 6))
        ttk.Label(
            header,
            text=f"扫描行 {row}　当前实际用于测量：{active_text}",
        ).pack(anchor="w")
        raw_note_text = raw_note if raw_note else "无"
        corr_note_text = corrected_note if corrected_note else "无"
        ttk.Label(
            header,
            text=f"未校正路定位：{raw_note_text}　|　背景校正路定位：{corr_note_text}",
            foreground="#444444",
        ).pack(anchor="w")

        # 灰度叠加图：上半未校正、下半校正，各自带定位标记（颜色区分）。
        intensity_chart = profile_review_chart_rgb(
            raw_profile, corrected_profile,
            title="灰度叠加（上：未校正　下：背景校正）",
            size=(760, 340),
            markers=[(raw_marker, "#7fd4ff"), (corrected_marker, "#ffb45e")],
        )
        difference_chart = profile_difference_chart_rgb(
            raw_profile, corrected_profile,
            title="灰度差 ΔI = I[x+1] - I[x]（x 轴 x + 0.5，工作图全局 px）",
            size=(760, 340),
            markers=[(raw_marker, "#7fd4ff"), (corrected_marker, "#ffb45e")],
        )

        # 两路整图小缩略图（复制的显示副本，不改变原 array / 测量结果）。
        thumbs = ttk.Frame(content)
        thumbs.pack(anchor="w", pady=(6, 0))
        route_specs = (
            ("未校正", uncorrected, not context.background_enabled),
            ("候选背景校正", corrected, context.background_enabled),
        )
        for route_title, route_image, is_active in route_specs:
            cell = ttk.Frame(thumbs)
            cell.pack(side=tk.LEFT, padx=(0, 12), anchor="n")
            tag = "［active route：当前测量］" if is_active else "［对照］"
            thumb_image = Image.fromarray(route_image).convert("RGB")
            thumb_image.thumbnail((220, 220))
            thumb_photo = ImageTk.PhotoImage(thumb_image)
            photos.append(thumb_photo)
            ttk.Label(
                cell,
                text=f"{route_title}{tag}",
                foreground="#0a7d3c" if is_active else "#666666",
            ).pack(anchor="w")
            ttk.Label(cell, image=thumb_photo).pack(anchor="w")

        for title_text, chart in (("灰度叠加图", intensity_chart), ("差值叠加图", difference_chart)):
            chart_photo = ImageTk.PhotoImage(Image.fromarray(chart))
            photos.append(chart_photo)
            ttk.Label(content, text=title_text).pack(anchor="w", pady=(6, 0))
            ttk.Label(content, image=chart_photo).pack(anchor="w")

    def _review_context_images(self, context: ProfileReviewContext) -> tuple[np.ndarray, np.ndarray]:
        """从冻结上下文里独立构造两路处理图（候选校正用冻结的选定阶数）。"""
        if context.background_degree is not None:
            # 只用开窗时刻固化的归一化/平滑配置（绝不读 live self.*），阶数也用冻结值
            # （off 也构造候选）；宿主后续改参数不会改写本窗口的任何一路。
            uncorrected = preprocess_image(
                context.image,
                context.normalize_enabled,
                context.denoise_enabled,
                context.kernel_size,
                context.sigma_scale,
                context.blur_method,
                background_degree=None,
            )
            corrected = preprocess_image(
                context.image,
                context.normalize_enabled,
                context.denoise_enabled,
                context.kernel_size,
                context.sigma_scale,
                context.blur_method,
                background_degree=context.background_degree,
            )
        else:
            uncorrected = context.image
            corrected = context.image
        return uncorrected, corrected
    def _sample_side_diagnostics(self, sample: EraLineSample, side: str) -> object | None:
        """Resolve one side's localization diagnostics from its stored record.

        Prefer the failed-side diagnostic captured by ``run_era_analysis``; fall back
        to a successful edge's embedded ``diagnostics``.  Returns None when the side
        has no per-row record (never fitted).
        """
        diag = getattr(sample, f"{side}_diagnostics", None)
        if diag is not None:
            return diag
        edge = getattr(sample, f"{side}_edge", None)
        if edge is not None and edge.diagnostics is not None:
            return edge.diagnostics
        return None

    def line_diagnostics_source_info(self) -> dict:
        """Freeze the real source/preprocessing/calibration/rotation metadata now.

        Called once when the diagnostic window opens; the window and its CSV read only
        these frozen strings, so later main-image changes never rewrite report A.
        """
        path = self.image_path if self.image_path is not None else None
        processed = self.processed_image
        size = ""
        if processed is not None:
            size = f"{int(processed.shape[1])}x{int(processed.shape[0])}"
        try:
            preprocessing = self.psd_preprocessing_signature()
        except Exception:  # 控件缺失时不伪造签名
            preprocessing = ""
        try:
            noise_context = self.psd_noise_context()
        except Exception:
            noise_context = ""
        pixel_size = ""
        try:
            pixel_size = f"{float(self.pixel_size_var.get()):g} nm/px"
        except Exception:
            pixel_size = ""
        smoothing = ""
        try:
            smoothing = (
                f"smooth={'on' if self.gaussian_denoise_var.get() else 'off'}; "
                f"method={self.blur_method_var.get()}; kernel={self.gaussian_kernel_size()}; "
                f"sigma={self.gaussian_sigma_scale():g}; normalize={'on' if self.normalize_var.get() else 'off'}"
            )
        except Exception:
            smoothing = ""
        calibration_parts = [part for part in (pixel_size, f"显示倍数 {getattr(self, 'display_scale', 1.0):g}") if part]
        rotation = f"{getattr(self, 'rotation_degrees', 0.0):g}°"
        return {
            "source_path": str(path) if path is not None else "",
            "source_name": path.name if path is not None else DEFAULT_SOURCE_LABEL,
            "source_id": f"{path.resolve() if path is not None else ''}",
            "source_identity": id(self.processed_image) if self.processed_image is not None else None,
            "preprocessing": preprocessing,
            "calibration": "; ".join(calibration_parts),
            "rotation": rotation,
            "image_size": size,
            "processing": smoothing,
            "method": LINE_LOCALIZATION_UNIFIED,
            "captured_at": datetime.now().isoformat(timespec="seconds"),
            "noise_context": noise_context,
        }

    def is_same_live_source(self, capture: dict) -> bool:
        """True only while the main view still shows the SAME processed image object.

        A, B are processed arrays; a new load/reprocessing replaces the object.  The
        path is compared too so re-processing the same file is also treated as change.
        """
        if self.processed_image is None:
            return False
        identity = capture.get("source_identity")
        if identity is not None and id(self.processed_image) != identity:
            return False
        frozen_path = capture.get("source_path") or ""
        live_path = str(self.image_path) if self.image_path is not None else ""
        return live_path == frozen_path

    def open_line_diagnostics_window(self) -> None:
        """独立只读「逐行定位诊断」窗口（非 transient，跨显示器可用）。

        打开瞬间捕获不可变来源快照（当前处理后图像 + 样本拷贝 + 真实来源/处理/
        标定/旋转字段）。此后主图 A 切到 B：旧窗口只读快照，选行时先验证 live 仍是
        同一图/同处理，变更则不平移 B、只给简短提示。绝不改 ROI/采样/统计/undo。
        """
        if self.processed_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张 SEM 图像。")
            return
        info = self.line_diagnostics_source_info()
        live = SimpleNamespace(is_same_live_source=self.is_same_live_source)
        snapshot = SourceSnapshot(
            image=self.processed_image.copy(),
            samples=tuple(replace(sample) for sample in self.era_line_samples),
            live=live,
            **{key: info[key] for key in (
                "source_path", "source_name", "source_id", "source_identity",
                "preprocessing", "calibration", "rotation", "image_size",
                "processing", "method", "captured_at", "noise_context",
            )},
        )
        # Freeze the profile-review context ONCE at diagnostic-window open time, so a
        # later review click still shows original image A (raw + params + samples), even
        # after the main view loaded B or was cleared.
        frozen_review_context = self._profile_review_context()

        def draw_helper(image: np.ndarray, global_row: int, bounds) -> np.ndarray:
            left, top, right, bottom = bounds
            if not (top <= global_row < bottom) or not (0 <= global_row < image.shape[0]):
                return np.array([], dtype=float)
            return image[global_row, left:right].astype(float)

        def on_focus(left: int, top: int, right: int, bottom: int) -> None:
            # Safe read-only jump: recenter the main canvas on the requested region only.
            self.restore_view_center(((left + right) / 2.0, (top + bottom) / 2.0))

        def on_review(sample_index: int, side: str, global_row: int | None) -> None:
            # Open the frozen profile-review window and preset it to this sample/side row.
            # Pass the ProfileReviewContext captured at diagnostic-window open so the
            # review window reads ONLY that frozen A snapshot — never live B after the
            # main image has been switched/cleared, and never rebuilds rawA from
            # processedA.
            self.open_profile_review_window(
                preset_sample_index=sample_index, preset_side=side,
                preset_row=global_row, context=frozen_review_context,
            )

        return build_line_diagnostics_ui(
            self, source_snapshot=snapshot, draw_helper=draw_helper, on_focus=on_focus,
            live_getter=lambda: live,
            scroll_factory=VerticalScrollFrame,
            on_review=on_review,
        )

    def open_roughness_psd(self, fitted_image: Path | None = None) -> None:
        measurements = self.roughness_measurements()
        if not measurements:
            messagebox.showinfo("暂无粗糙度结果", "请先完成一次有像素标定的 LER / LWR 测量。")
            return

        source = str(self.image_path) if self.image_path else ""
        repeat_reference = self.repeat_scan_measurement(measurements)
        pixel_size = next(iter(measurements.values()))[0].pixel_size_nm
        # 打开时刻捕获不可变上下文：后续主窗口载入 B 图或改平滑不得改写 A 的来源。
        first_result = next(iter(measurements.values()))[0] if measurements else None
        window_context = PsdWindowContext(
            source_path=source,
            fitted_image_path=str(fitted_image) if fitted_image else "",
            preprocessing_signature=self.psd_preprocessing_signature(),
            noise_context=self.psd_noise_context(),
            pixel_size_nm=pixel_size,
            localization_signature=(
                line_localization_signature(first_result) if first_result is not None else ()
            ),
            line_localization_rows=tuple(
                psd_line_localization_rows(first_result, self.era_line_samples)
            ),
        )
        metrics = {
            "左边缘 LER": ("left_residual_nm", "ler_left"),
            "右边缘 LER": ("right_residual_nm", "ler_right"),
            "线宽 LWR": ("width_residual_nm", "lwr"),
        }
        dialog = tk.Toplevel(self)
        dialog.title("粗糙度 PSD")
        dialog.minsize(720, 560)
        dialog.geometry(f"760x{min(700, max(540, self.winfo_screenheight() - 100))}")
        tabs = ttk.Notebook(dialog)
        tabs.pack(fill=tk.BOTH, expand=True)

        label_path = fitted_image or self.image_path
        source_label = ""
        if label_path is not None:
            prefix = "对应拟合图" if fitted_image else "源图"
            source_label = f"{prefix}　{label_path.name}"

        # ---- Tab 1: 测得 PSD (measured spectrum, kept from original) ----
        content = ttk.Frame(tabs, padding=16)
        tabs.add(content, text="测得 PSD")
        if source_label:
            ttk.Label(content, text=source_label, wraplength=680).pack(anchor="w")

        choices = ttk.Frame(content)
        choices.pack(anchor="w", pady=(8, 0))
        line_var = tk.StringVar(dialog, value=next(iter(measurements)))
        metric_var = tk.StringVar(dialog, value=next(iter(metrics)))
        line_selector = ttk.Combobox(choices, textvariable=line_var, values=tuple(measurements), state="readonly", width=17)
        line_selector.pack(side=tk.LEFT, padx=(0, 8))
        metric_selector = ttk.Combobox(choices, textvariable=metric_var, values=tuple(metrics), state="readonly", width=15)
        metric_selector.pack(side=tk.LEFT)

        band_controls = ttk.Frame(content)
        band_controls.pack(anchor="w", pady=(8, 0))
        ttk.Label(band_controls, text="尺度分界（nm，可留空）").pack(side=tk.LEFT, padx=(0, 6))
        cutoff_entry = ttk.Entry(band_controls, width=9)
        cutoff_entry.pack(side=tk.LEFT, padx=(0, 6))
        measured_chart = ttk.Label(content)
        measured_chart.pack(anchor="w", pady=(10, 0))
        measured_summary = ttk.Label(content, wraplength=680, justify=tk.LEFT)
        measured_summary.pack(anchor="w", pady=(8, 0))
        ttk.Label(
            content, text="频段 RMS 来自加窗频谱。分界用于比较尺度，频谱含测量噪声。",
            wraplength=680,
        ).pack(anchor="w", pady=(5, 0))

        current_measured_spectrum: dict = {}

        def build_traces(selection_name: str) -> list[tuple[np.ndarray, np.ndarray]]:
            selected = measurements[selection_name]
            attribute, _ = metrics[metric_var.get()]
            return [(result.rows_px, getattr(result, attribute)) for result in selected]

        def render_measured(_event: object = None) -> RoughnessSpectrum | None:
            traces = build_traces(line_var.get())
            try:
                spectrum = roughness_spectrum(traces, pixel_size)
            except ValueError as exc:
                measured_chart.configure(image="")
                measured_chart.image = None
                measured_summary.configure(text=str(exc))
                return None
            current_measured_spectrum["spectrum"] = spectrum
            current_measured_spectrum["traces"] = traces
            current_measured_spectrum["line"] = line_var.get()
            current_measured_spectrum["metric"] = metric_var.get()
            frequencies = spectrum.frequency_per_nm
            scale_text = cutoff_entry.get().strip()
            cutoff = None
            band_note = ""
            if scale_text:
                try:
                    scale_nm = float(scale_text)
                    if not math.isfinite(scale_nm) or not 1 / frequencies[-1] < scale_nm < 1 / frequencies[0]:
                        raise ValueError
                    cutoff = 1 / scale_nm
                    long_rms, short_rms = spectrum.band_rms_nm(cutoff)
                    band_note = f"长尺度（> {scale_nm:g} nm）{long_rms:.3g} nm　短尺度（≤ {scale_nm:g} nm）{short_rms:.3g} nm"
                except ValueError:
                    band_note = f"请输入 {1 / frequencies[-1]:.4g} 到 {1 / frequencies[0]:.4g} nm 之间的分界。"
            power = spectrum.density_nm3
            floor = max(float(power.max()) * 1e-12, np.finfo(float).tiny)
            plot = fft_line_chart_rgb(
                frequencies, ((np.log10(np.maximum(power, floor)), "", "#66d7ea"),),
                title=metrics[metric_var.get()][1].upper(), x_label="cycles/nm", y_label="log10 PSD",
                size=(680, 300), full_range=True, marker_x=cutoff,
            )
            measured_chart.image = ImageTk.PhotoImage(Image.fromarray(plot), master=dialog)
            measured_chart.configure(image=measured_chart.image)
            total_rms = math.sqrt(float(power.sum()) * spectrum.frequency_step_per_nm)
            measured_summary.configure(text="\n".join(filter(None, (
                f"频谱总 RMS {total_rms:.3g} nm　PSD 单位 nm³　频率分辨率 {spectrum.frequency_step_per_nm:.4g} cycles/nm",
                f"覆盖 {spectrum.contributing_lines}/{len(measurements[line_var.get()])} 根线、{spectrum.covered_rows}/{spectrum.total_rows} 个有效行点"
                f"　每窗 {spectrum.segment_rows} 行，共 {spectrum.window_count} 个 Hann 窗",
                band_note,
            ))))
            return spectrum

        def export_measured_psd() -> None:
            spectrum = render_measured()
            if spectrum is None:
                return
            _, metric_code = metrics[metric_var.get()]
            stem = label_path.stem if label_path else "sem"
            target = filedialog.asksaveasfilename(
                parent=dialog, title="保存粗糙度 PSD", defaultextension=".csv",
                initialdir=str(fitted_image.parent) if fitted_image else None,
                initialfile=f"{stem}_{metric_code}_psd.csv", filetypes=[("CSV 文件", "*.csv")],
            )
            if not target:
                return
            cutoff = None
            scale_text = cutoff_entry.get().strip()
            if scale_text:
                try:
                    scale_nm = float(scale_text)
                    if math.isfinite(scale_nm) and 1 / spectrum.frequency_per_nm[-1] < scale_nm < 1 / spectrum.frequency_per_nm[0]:
                        cutoff = 1 / scale_nm
                except ValueError:
                    pass
            try:
                with open(target, "w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.writer(handle)
                    writer.writerows([
                        ("source", window_context.source_path), ("fitted_image", window_context.fitted_image_path),
                        ("line_selection", line_var.get()), ("metric", metric_code), ("pixel_size_nm", pixel_size),
                        ("preprocessing_signature", window_context.preprocessing_signature),
                        ("method", "one_sided_hann_periodogram_average_weighted_mean_removed"),
                        ("segment_rows", spectrum.segment_rows), ("window_count", spectrum.window_count),
                        ("contributing_lines", spectrum.contributing_lines), ("covered_rows", spectrum.covered_rows),
                        ("total_rows", spectrum.total_rows), ("frequency_step_cycles_per_nm", spectrum.frequency_step_per_nm),
                    ])
                    write_psd_localization_block(writer, window_context)
                    if cutoff is not None:
                        long_rms, short_rms = spectrum.band_rms_nm(cutoff)
                        writer.writerows([
                            ("cutoff_cycles_per_nm", cutoff), ("cutoff_wavelength_nm", 1 / cutoff),
                            ("long_scale_rms_nm", long_rms), ("short_scale_rms_nm", short_rms),
                        ])
                    writer.writerow([])
                    writer.writerow(["frequency_cycles_per_nm", "psd_nm3"])
                    writer.writerows(zip(spectrum.frequency_per_nm, spectrum.density_nm3))
            except OSError as exc:
                messagebox.showerror("导出失败", str(exc), parent=dialog)
                return
            self.status_var.set(f"已导出粗糙度 PSD：{target}")

        def refresh_measured_from_shared_var(_name: str, _index: str, _op: str = "") -> None:
            """共享 line/metric StringVar 的写事件：任一页（含单图模型页）改选都刷新测得谱。

            测得页与单图模型页共用同一对 StringVar；另一页的 Combobox 不会触发本页
            控件的 <<ComboboxSelected>>，只听共享变量的 write 才能覆盖全部改选入口。
            trace_add 回调实参为 (变量名, 空串, 'write')，故三参签名并忽略事件。
            """
            render_measured()

        # 不再绑定自身两个 Combobox 的 <<ComboboxSelected>>：选中即写 StringVar，
        # 重复绑定会算两次。导出按钮已显式重算，保持更快照语义。
        line_var.trace_add("write", refresh_measured_from_shared_var)
        metric_var.trace_add("write", refresh_measured_from_shared_var)
        cutoff_entry.bind("<Return>", render_measured)
        ttk.Button(band_controls, text="应用分界", command=render_measured).pack(side=tk.LEFT)
        ttk.Button(band_controls, text="导出 PSD CSV", command=export_measured_psd).pack(side=tk.LEFT, padx=(12, 0))

        # ---- Tab 2: 单图模型估计 (single-image PSD model) ----
        model_tab = ttk.Frame(tabs, padding=16)
        tabs.add(model_tab, text="单图模型估计")
        self.build_single_psd_model_tab(
            dialog, model_tab, measurements, metrics, pixel_size, source_label,
            metric_var, line_var, fitted_image, window_context,
        )

        # ---- Tab 3: 双图差分对照 (repeat-scan model comparison) ----
        if repeat_reference is not None:
            repeat_tab = ttk.Frame(tabs)
            tabs.add(repeat_tab, text="双图差分对照")

            def open_repeat_tab(_event: tk.Event) -> None:
                if tabs.select() != str(repeat_tab) or repeat_tab.winfo_children():
                    return
                self.build_repeat_scan_psd_tab(
                    dialog, repeat_tab, repeat_reference, line_var.get(), metric_var.get(),
                    window_context,
                )

            tabs.bind("<<NotebookTabChanged>>", open_repeat_tab)
        # 首次渲染只调用一次（不以回调形式绑定 trace，避免重复计算）；导出按钮显式重算。
        render_measured()

    def build_single_psd_model_tab(
        self, dialog: tk.Toplevel, content: ttk.Frame, measurements: dict,
        metrics: dict, pixel_size: float, source_label: str,
        trigger_metric_var: tk.StringVar, trigger_line_var: tk.StringVar,
        fitted_image: Path | None,
        window_context: PsdWindowContext,
    ) -> None:
        """单图 PSD 模型估计页：auto/Gaussian/Lorentzian，拟合与积分频段可显式指定。

        corrected_rms 仅在可靠且方差为正时显示为正式值；不可靠时显示缺失原因，
        候选值折叠到诊断区并明确标记为非可靠结果。
        """
        scroll = VerticalScrollFrame(content, padding=4)
        scroll.pack(fill=tk.BOTH, expand=True)
        frame = scroll.content
        if source_label:
            ttk.Label(frame, text=source_label, wraplength=680).pack(anchor="w")

        sel = ttk.Frame(frame)
        sel.pack(anchor="w", pady=(8, 0))
        line_var = trigger_line_var
        metric_var = trigger_metric_var
        ttk.Label(sel, text="线号").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(sel, textvariable=line_var, values=tuple(measurements), state="readonly", width=16).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(sel, text="量").pack(side=tk.LEFT, padx=(0, 4))
        ttk.Combobox(sel, textvariable=metric_var, values=tuple(metrics), state="readonly", width=14).pack(side=tk.LEFT)

        model_controls = ttk.Frame(frame)
        model_controls.pack(anchor="w", pady=(8, 0))
        ttk.Label(model_controls, text="模型").pack(side=tk.LEFT, padx=(0, 4))
        model_var = tk.StringVar(dialog, value="auto")
        ttk.Combobox(model_controls, textvariable=model_var, values=("auto", "Gaussian", "Lorentzian"), state="readonly", width=12).pack(side=tk.LEFT)

        band_frame = ttk.Frame(frame)
        band_frame.pack(anchor="w", pady=(6, 0))
        ttk.Label(band_frame, text="拟合 fmin/fmax 与积分 fmin/fmax（cycles/nm，可空自动）").pack(anchor="w")
        entry_row = ttk.Frame(frame)
        entry_row.pack(anchor="w", pady=(4, 0))
        labels = ("拟合 fmin", "拟合 fmax", "积分 fmin", "积分 fmax")
        entries: dict[str, ttk.Entry] = {}
        entry_vars: dict[str, tk.StringVar] = {}
        for text in labels:
            box = ttk.Frame(entry_row)
            box.pack(side=tk.LEFT, padx=(0, 8))
            ttk.Label(box, text=text).pack(side=tk.LEFT)
            var = tk.StringVar(dialog)
            entry_vars[text] = var
            entry = ttk.Entry(box, textvariable=var, width=9)
            entry.pack(side=tk.LEFT, padx=(3, 0))
            entries[text] = entry

        def parse_band(text: str, what: str) -> float | None:
            text = text.strip()
            if not text:
                return None
            try:
                value = float(text)
            except ValueError:
                raise ValueError(f"{what} 请输入数字（cycles/nm）或留空。")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{what} 必须是正数。")
            return value

        model_chart = ttk.Label(frame)
        model_chart.pack(anchor="w", pady=(10, 0))
        model_diag = ttk.Label(frame, wraplength=680, justify=tk.LEFT)
        model_diag.pack(anchor="w", pady=(8, 0))

        current_model_result: dict = {}

        def invalidate_model(*_args: str) -> None:
            """任何与结果相关设置的写变更都立即清空缓存与显示，避免旧结果混新标签。"""
            current_model_result.clear()
            model_chart.configure(image="")
            model_chart.image = None
            model_diag.configure(text="")

        def model_settings_signature() -> tuple:
            """当前控件状态快照，供导出前校验是否与成功拟合时一致。"""
            return (
                line_var.get(),
                metric_var.get(),
                model_var.get(),
                entries["拟合 fmin"].get(),
                entries["拟合 fmax"].get(),
                entries["积分 fmin"].get(),
                entries["积分 fmax"].get(),
            )

        def render_model(_event: object = None) -> None:
            # 重算开始即清缓存与显示：失败的旧结果绝不保留，导出不会取到旧值。
            invalidate_model()
            try:
                select_line = line_var.get()
                attribute, metric_code = metrics[metric_var.get()]
                traces = [(r.rows_px, getattr(r, attribute)) for r in measurements[select_line]]
                spectrum = roughness_spectrum(traces, pixel_size)
                fit_min = parse_band(entries["拟合 fmin"].get(), "拟合 fmin")
                fit_max = parse_band(entries["拟合 fmax"].get(), "拟合 fmax")
                int_min = parse_band(entries["积分 fmin"].get(), "积分 fmin")
                int_max = parse_band(entries["积分 fmax"].get(), "积分 fmax")
                result = fit_psd_model(
                    spectrum, model=model_var.get(), fit_min=fit_min, fit_max=fit_max,
                    integration_min=int_min, integration_max=int_max,
                    noise_context=window_context.noise_context,
                )
            except ValueError as exc:
                # 失败解析同样先清缓存（已在 invalidate_model 执行），仅显示错误。
                model_diag.configure(text=str(exc))
                return
            current_model_result["result"] = result
            current_model_result["metric_code"] = metric_code
            current_model_result["line"] = select_line
            current_model_result["spectrum"] = spectrum
            # 快照当时请求的模型与频段约束，导出只用此快照，不回 live 控件取标签。
            current_model_result["model_requested"] = model_var.get()
            current_model_result["fit_min_requested"] = fit_min
            current_model_result["fit_max_requested"] = fit_max
            current_model_result["int_min_requested"] = int_min
            current_model_result["int_max_requested"] = int_max
            current_model_result["settings_signature"] = model_settings_signature()
            frequencies = result.frequency_per_nm
            floor = max(float(result.measured_density_nm3.max()) * 1e-12, np.finfo(float).tiny)
            # 测得谱与结构谱用对数；符号校正谱用线性（可显负值，不截零伪装）。
            magnitude_chart = fft_line_chart_rgb(
                frequencies, (
                    (np.log10(np.maximum(result.measured_density_nm3, floor)), "Measured", "#66d7ea"),
                    (np.log10(np.maximum(result.total_fit_density_nm3, floor)), "Total fit", "#8ef0c0"),
                    (np.log10(np.maximum(result.structure_density_nm3, floor)), "Structure", "#ffb45e"),
                    (np.log10(np.maximum(result.noise_density_nm3, floor)), "Noise", "#ff7f9f"),
                ),
                title=f"{metric_code.upper()} 模型谱（对数）", x_label="cycles/nm", y_label="log10 PSD",
                size=(680, 260), full_range=True,
            )
            signed_chart = fft_line_chart_rgb(
                frequencies, (
                    (result.corrected_density_nm3, "Signed corrected", "#c08bff"),
                    (result.residual_density_nm3, "Residual", "#9a9a9a"),
                ),
                title="符号校正谱（线性，可显负值）", x_label="cycles/nm", y_label="PSD nm³",
                size=(680, 200), full_range=True,
            )
            combined = Image.fromarray(np.vstack((magnitude_chart, signed_chart)))
            model_chart.image = ImageTk.PhotoImage(combined, master=dialog)
            model_chart.configure(image=model_chart.image)

            status_cn = {"ok": "可靠", "unreliable": "不可靠", "unidentifiable": "结构/噪声不可分离", "error": "错误"}.get(result.status, result.status)
            lines = [
                f"状态：{status_cn}　模型：{result.model_name or '—'}　噪声上下文：{result.noise_context}",
                f"参数 A（幅度，nm³）＝{result.amplitude_nm3:.4g}　B（谱形参数，nm）＝{result.corner_length_nm:.4g}　C（噪声底，nm³）＝{result.noise_floor_nm3:.4g}",
                f"实际拟合频段 {result.fit_band_per_nm[0]:.4g}–{result.fit_band_per_nm[1]:.4g} cycles/nm　积分频段 {result.rms_band_per_nm[0]:.4g}–{result.rms_band_per_nm[1]:.4g} cycles/nm",
                f"测得 RMS {result.measured_rms_nm:.4g} nm　结构 RMS {result.structure_rms_nm:.4g} nm　噪声 RMS {result.noise_rms_nm:.4g} nm　总拟合 RMS {result.total_fit_rms_nm:.4g} nm",
                f"残差 SSE {result.selected_sse_nm6:.4g} nm⁶　白噪底 SSE {result.white_floor_sse_nm6:.4g} nm⁶　证据改善 {result.structure_evidence_improvement:.3g}",
            ]
            if result.reliable and result.corrected_rms_nm is not None:
                lines.append(f"正式校正 RMS（频谱自由度）＝{result.corrected_rms_nm:.4g} nm")
            else:
                reason = "；".join(result.reliability_reasons) or "未给出"
                lines.append(f"正式校正 RMS：缺失（不可靠）　原因：{reason}")
            model_diag.configure(text="\n".join(lines))
            self._model_dialog_folded = None
            if result.candidate_corrected_rms_nm is not None:
                model_diag.configure(text="\n".join(lines + [f"诊断（非可靠）：候选校正 RMS＝{result.candidate_corrected_rms_nm:.4g} nm，候选模型 {', '.join(sorted(result.candidates))}。"]))

        def export_model_csv() -> None:
            result = current_model_result.get("result")
            if result is None:
                messagebox.showinfo("尚未拟合", "请重新点击“应用模型拟合”得到与当前设置一致的结果。", parent=dialog)
                return
            # 导出前校验当前控件状态与成功拟合时完全一致，否则拒绝过期导出。
            if current_model_result.get("settings_signature") != model_settings_signature():
                messagebox.showinfo(
                    "设置已变更", "检测到拟合参数或选择已改变，请重新点击“应用模型拟合”后再导出。", parent=dialog,
                )
                return
            metric_code = current_model_result["metric_code"]
            stem = psd_export_stem(window_context)
            target = filedialog.asksaveasfilename(
                parent=dialog, title="保存单图模型估计", defaultextension=".csv",
                initialdir=str(fitted_image.parent) if fitted_image else None,
                initialfile=f"{stem}_{metric_code}_psd_model.csv", filetypes=[("CSV 文件", "*.csv")],
            )
            if not target:
                return
            try:
                model_requested = current_model_result["model_requested"]
                with open(target, "w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.writer(handle)
                    writer.writerows([
                        ("source", window_context.source_path),
                        ("fitted_image", window_context.fitted_image_path),
                        ("line", current_model_result["line"]), ("metric", metric_code),
                        ("pixel_size_nm", pixel_size),
                        ("preprocessing_signature", window_context.preprocessing_signature),
                        ("noise_context", result.noise_context),
                        ("model", result.model_name), ("model_requested", model_requested),
                        ("model_constraints", PSD_MODEL_CONSTRAINTS),
                        ("objective", PSD_MODEL_OBJECTIVE),
                        ("fit_min_requested_cycles_per_nm", current_model_result["fit_min_requested"]),
                        ("fit_max_requested_cycles_per_nm", current_model_result["fit_max_requested"]),
                        ("integration_min_requested_cycles_per_nm", current_model_result["int_min_requested"]),
                        ("integration_max_requested_cycles_per_nm", current_model_result["int_max_requested"]),
                        ("status", result.status), ("reliable", int(result.reliable)),
                        ("amplitude_nm3", result.amplitude_nm3),
                        ("corner_length_B_nm", result.corner_length_nm),
                        ("noise_floor_C_nm3", result.noise_floor_nm3),
                        ("fit_band_min_cycles_per_nm", result.fit_band_per_nm[0]),
                        ("fit_band_max_cycles_per_nm", result.fit_band_per_nm[1]),
                        ("rms_band_min_cycles_per_nm", result.rms_band_per_nm[0]),
                        ("rms_band_max_cycles_per_nm", result.rms_band_per_nm[1]),
                        ("measured_rms_nm", result.measured_rms_nm),
                        ("noise_rms_nm", result.noise_rms_nm),
                        ("structure_rms_nm", result.structure_rms_nm),
                        ("total_fit_rms_nm", result.total_fit_rms_nm),
                        ("corrected_rms_nm", result.corrected_rms_nm),
                        ("candidate_corrected_rms_nm", result.candidate_corrected_rms_nm),
                        ("corrected_variance_nm2", result.corrected_variance_nm2),
                        ("selected_sse_nm6", result.selected_sse_nm6),
                        ("white_floor_sse_nm6", result.white_floor_sse_nm6),
                        ("structure_evidence_improvement", result.structure_evidence_improvement),
                        ("reliability_reasons", ";".join(result.reliability_reasons)),
                        ("candidate_models", ",".join(sorted(result.candidates))),
                    ])
                    spectrum = current_model_result["spectrum"]
                    writer.writerows([
                        ("hann_window_rows", spectrum.segment_rows), ("window_count", spectrum.window_count),
                        ("contributing_lines", spectrum.contributing_lines), ("covered_rows", spectrum.covered_rows),
                        ("total_rows", spectrum.total_rows),
                        ("frequency_step_cycles_per_nm", spectrum.frequency_step_per_nm),
                    ])
                    write_psd_localization_block(writer, window_context)
                    writer.writerow([])
                    writer.writerow(["frequency_cycles_per_nm", "measured_nm3", "total_fit_nm3", "structure_nm3", "noise_nm3", "signed_corrected_nm3", "residual_nm3"])
                    writer.writerows(zip(
                        result.frequency_per_nm, result.measured_density_nm3, result.total_fit_density_nm3,
                        result.structure_density_nm3, result.noise_density_nm3, result.corrected_density_nm3,
                        result.residual_density_nm3,
                    ))
            except OSError as exc:
                messagebox.showerror("导出失败", str(exc), parent=dialog)
                return
            self.status_var.set(f"已导出单图模型估计：{target}")

        for entry in entries.values():
            entry.bind("<Return>", render_model)
        # 任何选择或参数的写变更都清缓存与显示；定义顺序先建好 vars 再 trace，避免引用未定义变量。
        for variable in (line_var, metric_var, model_var, *entry_vars.values()):
            variable.trace_add("write", invalidate_model)
        ttk.Button(model_controls, text="应用模型拟合", command=render_model).pack(side=tk.LEFT, padx=(10, 0))
        ttk.Button(model_controls, text="导出模型 CSV", command=export_model_csv).pack(side=tk.LEFT, padx=(8, 0))
        ttk.Label(
            frame, text="B 仅是谱形参数（nm），不是物理相关长度 / 半高相关长度(HHCF)。测得 / 单图模型共用线号与 LER/LWR 选择。",
            wraplength=680, foreground="#8a8a8a",
        ).pack(anchor="w", pady=(6, 0))

    def build_repeat_scan_psd_tab(
        self, dialog: tk.Toplevel, tab: ttk.Frame,
        first: RepeatScanMeasurement, first_line: str, initial_metric: str,
        window_context: PsdWindowContext,
    ) -> None:
        scroll = VerticalScrollFrame(tab, padding=16)
        scroll.pack(fill=tk.BOTH, expand=True)
        content = scroll.content
        second: RepeatScanMeasurement | None = None
        ttk.Label(content, text=f"图 A　{first.source.name}", wraplength=680).pack(anchor="w")
        ttk.Label(
            content, text="保留此窗口。在主窗口打开并测量同一视野的第二次独立扫描，再载入为图 B。",
            wraplength=680,
        ).pack(anchor="w", pady=(4, 4))
        second_label = ttk.Label(content, text="图 B　待载入", wraplength=680)
        second_label.pack(anchor="w")
        selectors = ttk.Frame(content)
        selectors.pack(anchor="w", pady=5)
        ttk.Label(selectors, text="A 中线条").pack(side=tk.LEFT, padx=(0, 4))
        a_var = tk.StringVar(dialog, value=first_line if first_line in first.lines else next(iter(first.lines)))
        ttk.Combobox(selectors, textvariable=a_var, values=tuple(first.lines), state="readonly", width=14).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(selectors, text="B 中同一根线").pack(side=tk.LEFT, padx=(0, 4))
        b_var = tk.StringVar(dialog)
        b_selector = ttk.Combobox(selectors, textvariable=b_var, state="readonly", width=14)
        b_selector.pack(side=tk.LEFT)
        metrics = {"左边缘 LER": "ler_left", "右边缘 LER": "ler_right", "线宽 LWR": "lwr"}
        metric = tk.StringVar(dialog, value=initial_metric)
        ttk.Combobox(selectors, textvariable=metric, values=tuple(metrics), state="readonly", width=14).pack(side=tk.LEFT, padx=(8, 0))

        # model controls (shared with single-image model semantics)
        model_controls = ttk.Frame(content)
        model_controls.pack(anchor="w", pady=(6, 2))
        ttk.Label(model_controls, text="模型").pack(side=tk.LEFT, padx=(0, 4))
        model_var = tk.StringVar(dialog, value="auto")
        ttk.Combobox(model_controls, textvariable=model_var, values=("auto", "Gaussian", "Lorentzian"), state="readonly", width=12).pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(model_controls, text="拟合 fmin").pack(side=tk.LEFT, padx=(0, 2))
        fit_min_var = tk.StringVar(dialog)
        fit_min_entry = ttk.Entry(model_controls, textvariable=fit_min_var, width=8)
        fit_min_entry.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(model_controls, text="fmax").pack(side=tk.LEFT, padx=(0, 2))
        fit_max_var = tk.StringVar(dialog)
        fit_max_entry = ttk.Entry(model_controls, textvariable=fit_max_var, width=8)
        fit_max_entry.pack(side=tk.LEFT, padx=(0, 8))
        ttk.Label(model_controls, text="积分 fmin").pack(side=tk.LEFT, padx=(0, 2))
        int_min_var = tk.StringVar(dialog)
        int_min_entry = ttk.Entry(model_controls, textvariable=int_min_var, width=8)
        int_min_entry.pack(side=tk.LEFT, padx=(0, 4))
        ttk.Label(model_controls, text="fmax").pack(side=tk.LEFT, padx=(0, 2))
        int_max_var = tk.StringVar(dialog)
        int_max_entry = ttk.Entry(model_controls, textvariable=int_max_var, width=8)
        int_max_entry.pack(side=tk.LEFT, padx=(0, 0))

        controls = ttk.Frame(content)
        controls.pack(anchor="w", pady=(6, 2))
        ttk.Label(controls, text="B 沿线移到 A（px）").pack(side=tk.LEFT, padx=(0, 4))
        offset_var = tk.StringVar(dialog, value="0")
        offset_entry = ttk.Entry(controls, textvariable=offset_var, width=6)
        offset_entry.pack(side=tk.LEFT, padx=(0, 6))
        ttk.Label(content, text="B 中同一特征在 A 的上方时填正数。", wraplength=680).pack(anchor="w")
        summary = ttk.Label(content, text="载入图 B 后，请确认两次测量覆盖同一根线和同一段位置。", wraplength=680, justify=tk.LEFT)
        summary.pack(anchor="w", pady=5)
        comparison_view = ttk.Label(content)
        comparison_view.pack(anchor="w")

        def clear_charts(*_args: str) -> None:
            current_comparison.clear()
            comparison_view.configure(image="")
            comparison_view.image = None
            summary.configure(text="请计算当前所选线条和行偏移。")

        def parse_band(text: str, what: str) -> float | None:
            text = text.strip()
            if not text:
                return None
            try:
                value = float(text)
            except ValueError:
                raise ValueError(f"{what} 请输入数字（cycles/nm）或留空。")
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{what} 必须是正数。")
            return value

        def load_second() -> None:
            nonlocal second
            second = None
            clear_charts()
            candidate = self.repeat_scan_measurement(self.roughness_measurements())
            if candidate is None:
                messagebox.showinfo("暂无图 B 测量", "请先在主窗口打开并完成第二张图的 LER / LWR 测量。", parent=dialog)
                return
            if first.source == candidate.source or np.array_equal(first.image, candidate.image):
                messagebox.showwarning("请选择独立扫描", "图 B 与图 A 是同一张图。请使用第二次独立扫描。", parent=dialog)
                return
            if first.settings != candidate.settings:
                messagebox.showwarning("测量设置不同", "请用相同的图像旋转、预处理和异常点设置重新测量图 B。", parent=dialog)
                return
            # A/B 快照处理签名须一致（打开各自窗口时固化的真实处理元数据，非 live 控件）。
            if first.preprocessing_signature != candidate.preprocessing_signature:
                messagebox.showwarning(
                    "处理设置不同",
                    "两次扫描保存的处理签名不一致，请用相同的平滑与归一化设置重新测量图 B。",
                    parent=dialog,
                )
                return
            second = candidate
            b_selector.configure(values=tuple(candidate.lines))
            b_var.set(next(iter(candidate.lines)))
            second_label.configure(text=f"图 B　{candidate.source.name}")
            clear_charts()

        current_comparison: dict = {}

        def render() -> RepeatScanModelComparison | None:
            if second is None:
                messagebox.showinfo("请载入图 B", "完成第二张图的测量后，点击“载入主窗口测量为 B”。", parent=dialog)
                return None
            a_name, b_name = a_var.get(), b_var.get()
            a, b = first.lines[a_name], second.lines[b_name]
            code = metrics[metric.get()]
            try:
                if not math.isclose(a.pixel_size_nm, b.pixel_size_nm, rel_tol=1e-9):
                    raise ValueError("两张图的像素尺寸不同，请使用相同采样间距的重复扫描。")
                if first.line_methods.get(a_name) != second.line_methods.get(b_name):
                    raise ValueError("两根线使用的边缘定位方法或取点设置不同，请统一后重测。")
                try:
                    offset = int(offset_var.get())
                except ValueError as exc:
                    raise ValueError("沿线偏移请输入整数像素，例如 0 或 +3。") from exc
                position_attr = {"ler_left": "left_px", "ler_right": "right_px"}
                values = (
                    tuple(item.right_px - item.left_px for item in (a, b)) if code == "lwr"
                    else tuple(getattr(item, position_attr[code]) for item in (a, b))
                )
                repeat = repeat_scan_spectrum(
                    a.rows_px + first.row_origin, values[0], b.rows_px + second.row_origin, values[1],
                    a.pixel_size_nm, offset, remove_slope=code != "lwr",
                )
                comparison = repeat_scan_model_comparison(
                    repeat, a.pixel_size_nm, model=model_var.get(),
                    fit_min=parse_band(fit_min_entry.get(), "拟合 fmin"),
                    fit_max=parse_band(fit_max_entry.get(), "拟合 fmax"),
                    integration_min=parse_band(int_min_entry.get(), "积分 fmin"),
                    integration_max=parse_band(int_max_entry.get(), "积分 fmax"),
                    noise_context=window_context.noise_context,
                )
            except ValueError as exc:
                clear_charts()
                summary.configure(text=str(exc))
                return None
            current_comparison["comparison"] = comparison
            current_comparison["repeat"] = repeat
            current_comparison["code"] = code
            current_comparison["a"] = first.source
            current_comparison["b"] = second.source
            current_comparison["a_name"] = a_name
            current_comparison["b_name"] = b_name
            current_comparison["offset"] = offset
            # 计算实际使用的像素标定（来自 A/B 测量结果），导出只取此快照。
            current_comparison["pixel_size_nm"] = a.pixel_size_nm
            current_comparison["first_model"] = comparison.first_model
            current_comparison["second_model"] = comparison.second_model
            # 固化为各自快照的处理签名与噪声上下文，导出不再回 live 控件取值。
            current_comparison["a_preprocessing_signature"] = first.preprocessing_signature
            current_comparison["b_preprocessing_signature"] = second.preprocessing_signature
            current_comparison["a_noise_context"] = first.noise_context
            current_comparison["b_noise_context"] = second.noise_context
            # 快照当时请求的模型与频段约束，供导出校验 + 记录，不回 live 控件。
            current_comparison["model_requested"] = model_var.get()
            current_comparison["fit_min_requested"] = parse_band(fit_min_entry.get(), "拟合 fmin")
            current_comparison["fit_max_requested"] = parse_band(fit_max_entry.get(), "拟合 fmax")
            current_comparison["int_min_requested"] = parse_band(int_min_entry.get(), "积分 fmin")
            current_comparison["int_max_requested"] = parse_band(int_max_entry.get(), "积分 fmax")
            current_comparison["settings_signature"] = (
                a_var.get(), b_var.get(), metric.get(), offset, model_var.get(),
                fit_min_entry.get(), fit_max_entry.get(), int_min_entry.get(), int_max_entry.get(),
            )
            # A/B 同物理线随行对齐预览（复用并入前的迹线对比，不改动拟合数据）。
            comparison_view_preview = repeat_scan_alignment_preview_rgb(
                repeat.common_rows, repeat.first_residual_nm, repeat.second_residual_nm,
                offset=offset,
            )
            frequencies = comparison.frequency_per_nm
            floor = max(float(comparison.measured_density_nm3.max()) * 1e-12, np.finfo(float).tiny)
            noise_chart = fft_line_chart_rgb(
                frequencies, (
                    (np.log10(np.maximum(comparison.measured_density_nm3, floor)), "Measured", "#66d7ea"),
                    (np.log10(np.maximum(comparison.model_noise_density_nm3, floor)), "Model noise (avg)", "#8ef0c0"),
                    (np.log10(np.maximum(comparison.difference_noise_density_nm3, floor)), "Difference noise /2", "#ff7f9f"),
                ),
                title=f"{code.upper()} 噪声对照（对数）", x_label="cycles/nm", y_label="log10 PSD",
                size=(680, 260), full_range=True,
            )
            corrected_chart = fft_line_chart_rgb(
                frequencies, (
                    (comparison.model_corrected_density_nm3, "Model corrected", "#c08bff"),
                    (comparison.difference_corrected_density_nm3, "Difference corrected", "#ffb45e"),
                ),
                title="两条独立校正（线性）", x_label="cycles/nm", y_label="PSD nm³",
                size=(680, 200), full_range=True,
            )
            combined = Image.fromarray(np.vstack((comparison_view_preview, noise_chart, corrected_chart)))
            comparison_view.image = ImageTk.PhotoImage(combined, master=dialog)
            comparison_view.configure(image=comparison_view.image)

            status_cn = {"ok": "可靠", "unreliable": "不可靠"}.get(comparison.status, comparison.status)
            model_rms = f"{comparison.model_corrected_rms_nm:.4g} nm" if comparison.model_corrected_rms_nm is not None else "缺失（任一单图模型不可靠）"
            diff_rms = f"{comparison.difference_corrected_rms_nm:.4g} nm" if comparison.difference_corrected_rms_nm is not None else "缺失（差分方差非正）"
            summary.configure(text="\n".join((
                f"状态：{status_cn}　噪声一致性：{comparison.noise_agreement}",
                f"测得 RMS {comparison.measured_rms_nm:.4g} nm　模型噪声 RMS {comparison.model_noise_rms_nm:.4g} nm　差分噪声 RMS {comparison.difference_noise_rms_nm:.4g} nm",
                f"模型校正 RMS {model_rms}　差分校正 RMS {diff_rms}",
                f"共同有效段 {comparison.rms_band_per_nm[0]:.4g}–{comparison.rms_band_per_nm[1]:.4g} cycles/nm",
                f"覆盖 {repeat.measured.covered_rows}/{len(repeat.common_rows)} 行　{repeat.measured.window_count} 个 Hann 窗　每窗 {repeat.measured.segment_rows} 行",
            )))
            if comparison.status_reasons:
                summary.configure(text=summary.cget("text") + f"\n原因：{';'.join(comparison.status_reasons)}")
            return comparison

        def export_comparison() -> None:
            comparison = current_comparison.get("comparison")
            if comparison is None or second is None:
                messagebox.showinfo("尚未计算", "请先点击“计算差分对照”得到结果。", parent=dialog)
                return
            # 导出前校验当前控件状态与成功计算时一致，否则拒绝过期导出。
            current_settings = (
                a_var.get(), b_var.get(), metric.get(), current_comparison["offset"],
                model_var.get(), fit_min_entry.get(), fit_max_entry.get(),
                int_min_entry.get(), int_max_entry.get(),
            )
            if current_comparison.get("settings_signature") != current_settings:
                messagebox.showinfo(
                    "设置已变更", "检测到拟合参数或选择已改变，请重新点击“计算差分对照”后再导出。", parent=dialog,
                )
                return
            target = filedialog.asksaveasfilename(
                parent=dialog, title="保存双图差分对照", defaultextension=".csv",
                initialfile=f"{first.source.stem}_{current_comparison['code']}_repeat_scan_model.csv",
                filetypes=[("CSV 文件", "*.csv")],
            )
            if not target:
                return
            repeat = current_comparison["repeat"]
            first_model = current_comparison["first_model"]
            second_model = current_comparison["second_model"]
            try:
                with open(target, "w", newline="", encoding="utf-8-sig") as handle:
                    writer = csv.writer(handle)
                    writer.writerows([
                        ("source_a", current_comparison["a"]), ("source_b", current_comparison["b"]),
                        ("line_a", current_comparison["a_name"]), ("line_b", current_comparison["b_name"]),
                        ("metric", current_comparison["code"]),
                        ("b_row_offset_px", current_comparison["offset"]),
                        ("preprocessing_signature", window_context.preprocessing_signature),
                        ("noise_context", window_context.noise_context),
                        ("a_preprocessing_signature", current_comparison["a_preprocessing_signature"]),
                        ("b_preprocessing_signature", current_comparison["b_preprocessing_signature"]),
                        ("a_noise_context", current_comparison["a_noise_context"]),
                        ("b_noise_context", current_comparison["b_noise_context"]),
                        ("model", current_comparison["model_requested"]),
                        ("fit_min_requested_cycles_per_nm", current_comparison["fit_min_requested"]),
                        ("fit_max_requested_cycles_per_nm", current_comparison["fit_max_requested"]),
                        ("integration_min_requested_cycles_per_nm", current_comparison["int_min_requested"]),
                        ("integration_max_requested_cycles_per_nm", current_comparison["int_max_requested"]),
                        ("model_constraints", PSD_MODEL_CONSTRAINTS),
                        ("objective", PSD_MODEL_OBJECTIVE),
                        ("pixel_size_nm", current_comparison["pixel_size_nm"]),
                        ("status", comparison.status), ("reliable", int(comparison.reliable)),
                        ("noise_agreement", comparison.noise_agreement),
                        ("measured_rms_nm", comparison.measured_rms_nm),
                        ("model_noise_rms_nm", comparison.model_noise_rms_nm),
                        ("difference_noise_rms_nm", comparison.difference_noise_rms_nm),
                        ("model_corrected_rms_nm", comparison.model_corrected_rms_nm),
                        ("difference_corrected_rms_nm", comparison.difference_corrected_rms_nm),
                        ("rms_band_min_cycles_per_nm", comparison.rms_band_per_nm[0]),
                        ("rms_band_max_cycles_per_nm", comparison.rms_band_per_nm[1]),
                        ("first_model_status", first_model.status),
                        ("first_model_name", first_model.model_name),
                        ("first_model_reliability_reasons", ";".join(first_model.reliability_reasons)),
                        ("first_model_amplitude_nm3", first_model.amplitude_nm3),
                        ("first_model_B_nm", first_model.corner_length_nm),
                        ("first_model_C_nm3", first_model.noise_floor_nm3),
                        ("first_model_fit_band_min_cycles_per_nm", first_model.fit_band_per_nm[0]),
                        ("first_model_fit_band_max_cycles_per_nm", first_model.fit_band_per_nm[1]),
                        ("second_model_status", second_model.status),
                        ("second_model_name", second_model.model_name),
                        ("second_model_reliability_reasons", ";".join(second_model.reliability_reasons)),
                        ("second_model_amplitude_nm3", second_model.amplitude_nm3),
                        ("second_model_B_nm", second_model.corner_length_nm),
                        ("second_model_C_nm3", second_model.noise_floor_nm3),
                        ("second_model_fit_band_min_cycles_per_nm", second_model.fit_band_per_nm[0]),
                        ("second_model_fit_band_max_cycles_per_nm", second_model.fit_band_per_nm[1]),
                        ("status_reasons", ";".join(comparison.status_reasons)),
                        ("method_note", comparison.method_note),
                        ("common_rows", len(repeat.common_rows)),
                        ("covered_rows", repeat.measured.covered_rows),
                        ("total_rows", repeat.measured.total_rows),
                        ("segment_rows", repeat.measured.segment_rows),
                        ("window_count", repeat.measured.window_count),
                        ("frequency_step_cycles_per_nm", repeat.measured.frequency_step_per_nm),
                    ])
                    write_psd_localization_block(writer, window_context)
                    writer.writerow([])
                    writer.writerow([
                        "frequency_cycles_per_nm", "measured_nm3", "first_model_fit_nm3",
                        "first_model_structure_nm3", "first_model_residual_nm3",
                        "second_model_fit_nm3", "second_model_structure_nm3", "second_model_residual_nm3",
                        "first_model_noise_nm3", "second_model_noise_nm3", "model_noise_avg_nm3", "difference_noise_nm3",
                        "model_corrected_nm3", "difference_corrected_nm3",
                    ])
                    writer.writerows(zip(
                        comparison.frequency_per_nm, comparison.measured_density_nm3,
                        first_model.total_fit_density_nm3, first_model.structure_density_nm3, first_model.residual_density_nm3,
                        second_model.total_fit_density_nm3, second_model.structure_density_nm3, second_model.residual_density_nm3,
                        comparison.first_model_noise_density_nm3, comparison.second_model_noise_density_nm3,
                        comparison.model_noise_density_nm3, comparison.difference_noise_density_nm3,
                        comparison.model_corrected_density_nm3, comparison.difference_corrected_density_nm3,
                    ))
            except OSError as exc:
                messagebox.showerror("导出失败", str(exc), parent=dialog)
                return
            self.status_var.set(f"已导出双图差分对照：{target}")

        for variable in (offset_var, a_var, b_var, metric, model_var, fit_min_var, fit_max_var, int_min_var, int_max_var):
            variable.trace_add("write", clear_charts)
        ttk.Button(controls, text="载入主窗口测量为 B", command=load_second).pack(side=tk.LEFT)
        ttk.Button(controls, text="计算差分对照", command=render).pack(side=tk.LEFT, padx=6)
        ttk.Button(controls, text="导出 CSV", command=export_comparison).pack(side=tk.LEFT)

    def image_export_roi_bounds(self) -> tuple[int, int, int, int] | None:
        """Resolve the current or completed selection in working-image pixels."""
        if getattr(self, "era_pending_roi_target", None) is not None:
            return getattr(self, "export_roi_bounds_px", None)
        if self.roi_canvas is None:
            return getattr(self, "export_roi_bounds_px", None)
        if self.display_scale <= 0:
            raise ValueError("图像缩放无效；请重新显示图像后导出。")
        x0, y0, x1, y1 = (value / self.display_scale for value in self.roi_canvas)
        height, width = self.original_image.shape
        bounds = (
            max(0, math.floor(min(x0, x1))), max(0, math.floor(min(y0, y1))),
            min(width, math.ceil(max(x0, x1))), min(height, math.ceil(max(y0, y1))),
        )
        if bounds[2] <= bounds[0] or bounds[3] <= bounds[1]:
            raise ValueError("框选范围为空；请重新框选后导出。")
        return bounds

    def crop_exported_image(self, output: Image.Image) -> Image.Image:
        """Crop the current working view directly to the rectangular selection."""
        bounds = self.image_export_roi_bounds()
        if bounds is None:
            return output
        return output.crop(bounds)

    def export_processed_image(self) -> None:
        """Export the plain preprocessed grayscale image with no overlays or imputation.

        Uses exactly the same full-resolution uint8 base that ``draw_image`` displays:
        the DoG preview when BCP DoG contrast enhancement is active, otherwise the
        regular ``processed_image`` (already rotated, normalized, smoothed and
        background-corrected).  No measurement, calibration, edge/annotation layers or
        PSD are involved — only the bare preprocessed pixels, so the image may be
        exported before any measurement exists.
        """
        if self.original_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张 SEM 图像。")
            return
        if self.bcp_use_dog_var.get():
            image = self.bcp_preview_image
        else:
            image = self.processed_image
        if image is None:
            messagebox.showerror("导出失败", "图像未准备完成。")
            return
        try:
            bounds = self.image_export_roi_bounds()
        except ValueError as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        target = filedialog.asksaveasfilename(
            title="保存处理后图片",
            defaultextension=".png",
            initialfile=f"{self.image_path.stem if self.image_path else 'sem'}_processed.png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if not target:
            return
        # Guard against overwriting the source image (same path, symlink aliases, or a
        # differently named hard link all point at the same inode) with processed data.
        if self.image_path is not None:
            target_path = Path(target)
            try:
                if target_path.exists() and target_path.samefile(self.image_path):
                    messagebox.showerror(
                        "导出失败",
                        "导出路径与当前源图像相同；请另选保存位置。",
                    )
                    return
            except OSError:
                pass
        output = Image.fromarray(image)
        try:
            if bounds is not None:
                output = output.crop(bounds)
            output.save(target, "PNG")
        except (OSError, ValueError) as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self.status_var.set(f"已导出处理后图片：{target}")

    def export_annotated_image(self, *, show_psd: bool = False) -> None:
        if self.original_image is None:
            messagebox.showinfo("暂无图像", "请先打开一张 SEM 图像。")
            return
        try:
            working_orientation = self.image_export_roi_bounds() is not None
        except ValueError as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        # A selected rectangle is already in the user's adjusted working view.
        # Keep both its pixels and all overlay geometry in that same coordinate system.
        image = self.processed_image if working_orientation else preprocess_image(
            self.original_image,
            self.normalize_var.get(),
            self.gaussian_denoise_var.get(),
            self.gaussian_kernel_size(),
            self.gaussian_sigma_scale(),
            self.blur_method_var.get(),
            background_degree=self.background_degree(),
        )
        if image is None:
            messagebox.showerror("导出失败", "图像未准备完成。")
            return
        target = filedialog.asksaveasfilename(
            title="保存拟合图片",
            defaultextension=".png",
            initialfile=f"{self.image_path.stem if self.image_path else 'sem'}_annotated.png",
            filetypes=[("PNG 图片", "*.png")],
        )
        if not target:
            return

        height, width = image.shape
        output = Image.fromarray(image).convert("RGB")
        self.apply_exported_bcp_grain_overlay(output, width, height, working_orientation=working_orientation)
        self.apply_exported_bcp_centroid_layout_overlay(output, width, height, working_orientation=working_orientation)
        self.apply_exported_edge_detection_overlay(output, width, height, working_orientation=working_orientation)
        draw = ImageDraw.Draw(output)
        self.draw_exported_annotations(draw, width, height, working_orientation=working_orientation)
        if self.result is not None and self.analysis_origin is not None:
            if self.result.edge_detector == EDGE_DETECTOR_ERA:
                self.draw_exported_era_edges(draw, width, height, working_orientation=working_orientation)
            else:
                self.draw_exported_analysis_edges(draw, self.result, self.analysis_origin, width, height, working_orientation=working_orientation)
        self.draw_exported_bcp(draw, width, height, working_orientation=working_orientation)

        try:
            output = self.crop_exported_image(output)
            output.save(target, "PNG")
        except (OSError, ValueError) as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self.status_var.set(f"已导出拟合图片：{target}")
        if show_psd:
            self.open_roughness_psd(Path(target))

    def draw_exported_analysis_edges(
        self,
        draw: ImageDraw.ImageDraw,
        result: AnalysisResult,
        origin: tuple[int, int],
        width: int,
        height: int,
        *, working_orientation: bool = False,
    ) -> None:
        left_offset, top_offset = origin
        left_points_rotated = [
            (float(left + left_offset), float(row + top_offset))
            for row, left in zip(result.rows_px, result.left_px)
        ]
        right_points_rotated = [
            (float(right + left_offset), float(row + top_offset))
            for row, right in zip(result.rows_px, result.right_px)
        ]
        angle = 0.0 if working_orientation else -self.rotation_degrees
        left_points = rotate_points_about_center(left_points_rotated, angle, width, height)
        right_points = rotate_points_about_center(right_points_rotated, angle, width, height)
        if len(left_points) >= 2:
            draw.line(left_points, fill=self.fit_left_color, width=self.fit_line_width())
        if len(right_points) >= 2:
            draw.line(right_points, fill=self.fit_right_color, width=self.fit_line_width())

    def draw_exported_era_edges(self, draw: ImageDraw.ImageDraw, width: int, height: int, *, working_orientation: bool = False) -> None:
        """Export independently selected ERA edges in the chosen image orientation."""
        for sample in self.era_line_samples:
            for edge, color in ((sample.left_edge, self.fit_left_color), (sample.right_edge, self.fit_right_color)):
                if edge is None:
                    continue
                for segment in single_edge_segments(edge, True):
                    points = rotate_points_about_center(
                        [(float(x), float(y)) for x, y in segment], 0.0 if working_orientation else -self.rotation_degrees, width, height,
                    )
                    draw.line(points, fill=color, width=self.fit_line_width())
        for points, label in line_pitch_annotations(self.era_line_samples):
            endpoints = rotate_points_about_center(list(points), 0.0 if working_orientation else -self.rotation_degrees, width, height)
            draw.line(endpoints, fill="#ff66dd", width=self.fit_line_width())
            x, y = np.mean(endpoints, axis=0)
            draw.text((float(x), float(y) - 12), label, fill="#ff66dd", anchor="ms")

    def apply_exported_edge_detection_overlay(self, output: Image.Image, width: int, height: int, *, working_orientation: bool = False) -> None:
        """Blend the unpaired edge mask, including an optional ROI offset, into the export."""
        if self.detected_edge_mask is None:
            return
        overlay_pixels = np.zeros((height, width, 4), dtype=np.uint8)
        left, top = self.detected_edge_origin
        mask_height, mask_width = self.detected_edge_mask.shape
        right = min(width, left + mask_width)
        bottom = min(height, top + mask_height)
        if right <= left or bottom <= top:
            return
        visible_mask = self.detected_edge_mask[: bottom - top, : right - left]
        region = overlay_pixels[top:bottom, left:right]
        region[visible_mask] = (0, 229, 255, 180)
        overlay = Image.fromarray(overlay_pixels, "RGBA")
        if self.rotation_degrees and not working_orientation:
            overlay = overlay.rotate(-self.rotation_degrees, resample=Image.Resampling.NEAREST, expand=False)
        output.paste(overlay, (0, 0), overlay)

    def apply_exported_bcp_grain_overlay(self, output: Image.Image, width: int, height: int, *, working_orientation: bool = False) -> None:
        """Blend the optional working-image grain layer back into original orientation."""
        if self.bcp_result is None or not self.bcp_metrics_finalized or not self.bcp_grain_overlay_var.get():
            return
        overlay = bcp_grain_overlay_image(
            self.bcp_result.centers_px,
            bcp_grain_labels(self.bcp_result.centers_px),
            width,
            height,
            (width, height),
        )
        if overlay is None:
            return
        if self.rotation_degrees and not working_orientation:
            overlay = overlay.rotate(-self.rotation_degrees, resample=Image.Resampling.NEAREST, expand=False)
        output.paste(overlay, (0, 0), overlay)

    def apply_exported_bcp_centroid_layout_overlay(self, output: Image.Image, width: int, height: int, *, working_orientation: bool = False) -> None:
        """Blend the optional centroid-centered layout back into original orientation."""
        if self.bcp_result is None or not self.bcp_metrics_finalized or not self.bcp_centroid_layout_overlay_var.get():
            return
        result = self.bcp_result
        anchor = central_bcp_centroid(result.centers_px, width, height)
        overlay = centroid_layout_overlay_image(
            result.centers_px,
            anchor,
            bcp_layout_diameter_px(result),
            width,
            height,
            (width, height),
            self.bcp_centroid_layout_color,
            self.bcp_overlay_line_width(self.bcp_centroid_layout_width_var),
            self.bcp_centroid_anchor_color,
        )
        if overlay is None:
            return
        if self.rotation_degrees and not working_orientation:
            overlay = overlay.rotate(-self.rotation_degrees, resample=Image.Resampling.NEAREST, expand=False)
        output.paste(overlay, (0, 0), overlay)

    def draw_exported_bcp(self, draw: ImageDraw.ImageDraw, width: int, height: int, *, working_orientation: bool = False) -> None:
        if self.bcp_result is None:
            return
        result = self.bcp_result
        angle = 0.0 if working_orientation else -self.rotation_degrees
        if self.bcp_metrics_finalized:
            for x0, y0, x1, y1 in self.displayed_bcp_line_segments(result.triangulation_segments_px):
                points = rotate_points_about_center([(x0, y0), (x1, y1)], angle, width, height)
                draw.line(points, fill=self.bcp_triangulation_color, width=self.bcp_overlay_line_width(self.bcp_triangulation_width_var))
        for contour in result.contour_segments_px:
            for x0, y0, x1, y1 in contour:
                points = rotate_points_about_center([(x0, y0), (x1, y1)], angle, width, height)
                draw.line(points, fill=self.bcp_contour_color, width=self.bcp_overlay_line_width(self.bcp_contour_width_var))
        centroid_radius = self.bcp_centroid_diameter() / 2
        for center_x, center_y in result.centers_px:
            output_x, output_y = rotate_points_about_center([(center_x, center_y)], angle, width, height)[0]
            draw.ellipse(
                (output_x - centroid_radius, output_y - centroid_radius, output_x + centroid_radius, output_y + centroid_radius),
                fill=self.bcp_centroid_color,
                outline=(74, 59, 0),
            )
        if self.bcp_reference_display_var.get():
            for center_x, center_y, radius in self.bcp_reference_circles:
                circle = [
                    (center_x + radius * math.cos(phase), center_y + radius * math.sin(phase))
                    for phase in np.linspace(0, 2 * math.pi, 25)
                ]
                draw.line(rotate_points_about_center(circle, angle, width, height), fill=(78, 161, 255), width=2)
        if self.bcp_centroid_layout_overlay_var.get() and self.bcp_metrics_finalized:
            anchor = central_bcp_centroid(result.centers_px, width, height)
            anchor_x, anchor_y = rotate_points_about_center([tuple(anchor)], angle, width, height)[0]
            draw.ellipse((anchor_x - 5, anchor_y - 5, anchor_x + 5, anchor_y + 5), fill=self.bcp_centroid_anchor_color, outline=(255, 245, 245), width=1)

    def annotation_image_points(self, annotation: MeasurementAnnotation) -> list[tuple[float, float]]:
        if annotation.kind != "circle":
            return self.annotation_polygon(annotation, scale=1.0)
        x0, y0, x1, y1 = annotation.bounds_px
        center_x, center_y = (x0 + x1) / 2, (y0 + y1) / 2
        radius_x, radius_y = abs(x1 - x0) / 2, abs(y1 - y0) / 2
        return [
            (center_x + radius_x * math.cos(angle), center_y + radius_y * math.sin(angle))
            for angle in np.linspace(0, 2 * math.pi, 41)
        ]

    def draw_exported_annotations(self, draw: ImageDraw.ImageDraw, width: int, height: int, *, working_orientation: bool = False) -> None:
        angle = 0.0 if working_orientation else -self.rotation_degrees
        for annotation in self.annotations:
            points = rotate_points_about_center(
                self.annotation_image_points(annotation),
                angle,
                width,
                height,
            )
            if len(points) >= 2:
                draw.line(points, fill=self.annotation_color(annotation), width=2)
            if annotation.kind == "length":
                for cap in self.length_end_caps(annotation, 1.0, 6):
                    cap_points = rotate_points_about_center(
                        [(cap[0], cap[1]), (cap[2], cap[3])],
                        angle,
                        width,
                        height,
                    )
                    draw.line(cap_points, fill=self.annotation_color(annotation), width=2)
            x0, y0, _x1, _y1 = annotation.bounds_px
            label_point = rotate_points_about_center([(x0, y0)], angle, width, height)[0]
            draw.text((label_point[0] + 4, label_point[1] - 14), self.annotation_label(annotation), fill=self.annotation_color(annotation))

    def export_csv(self) -> None:
        if self.result is not None:
            pixel_size = self.measurement_pixel_size()
            if pixel_size is None or not math.isclose(pixel_size, self.result.pixel_size_nm, rel_tol=1e-12):
                messagebox.showwarning("请重新测量", "像素尺寸与当前结果不一致；请按当前标定重新计算后导出。")
                return
        if self.result is None and self.bcp_result is None and not self.annotations:
            messagebox.showinfo("暂无结果", "请先完成 LER/LWR、BCP 点阵分析或添加通用测量标注。")
            return
        if self.bcp_result is not None and not self.bcp_metrics_finalized:
            messagebox.showinfo("请先完成补漏", "请确认所有柱子已补全，再点击“完成补漏并计算 CD / Pitch”后导出。")
            return
        target = filedialog.asksaveasfilename(
            title="保存测量结果",
            defaultextension=".csv",
            initialfile=f"{self.image_path.stem if self.image_path else 'sem'}_measurements.csv",
            filetypes=[("CSV 文件", "*.csv")],
        )
        if not target:
            return
        multiplier = self.sigma_multiplier_var.get()
        try:
            with open(target, "w", newline="", encoding="utf-8-sig") as handle:
                writer = csv.writer(handle)
                writer.writerow(["source", str(self.image_path) if self.image_path else ""])
                pixel_size = self.measurement_pixel_size()
                writer.writerow(["pixel_size_nm_per_px", "" if pixel_size is None else pixel_size])
                writer.writerow(["sigma_multiplier", multiplier])
                writer.writerow(["outlier_rejection_threshold_px", self.outlier_threshold_px()])
                degree = self.background_degree()
                writer.writerow(["background_correction", "on" if degree is not None else "off"])
                writer.writerow(["background_degree", degree if degree is not None else "none"])
                writer.writerow(["background_fit_scope", "full_working_image_low_order_additive_polynomial"])
                writer.writerow(["background_pipeline", "rotate_crop_then_raw_image_background_fit_then_normalize_then_single_smoothing_pass"])
                if self.result is not None:
                    result = self.result
                    aggregate = self.era_aggregate_result if result.edge_detector == EDGE_DETECTOR_ERA else None
                    reported_ler_left = aggregate.ler_left_sigma_nm if aggregate is not None else result.ler_left_sigma_nm
                    reported_ler_right = aggregate.ler_right_sigma_nm if aggregate is not None else result.ler_right_sigma_nm
                    reported_lwr = aggregate.lwr_sigma_nm if aggregate is not None else result.lwr_sigma_nm
                    reported_total_ler = aggregate.total_ler_sigma_nm if aggregate is not None else result.total_ler_sigma_nm
                    reported_correlation = aggregate.edge_correlation if aggregate is not None else result.edge_correlation
                    reported_mean_width = aggregate.mean_width_nm if aggregate is not None else result.mean_width_nm
                    periodic_count = sum(sample.edge_profile_kind == "bright_band" for sample in self.era_line_samples)
                    actual_method = result.localization_method or result.edge_detector
                    writer.writerow(["edge_detector", actual_method])
                    writer.writerow(["line_localization_method", actual_method])
                    writer.writerow(["line_trajectory_policy", "one_directed_edge_per_roi_reject_ambiguous_rows_no_gap_filling"])
                    writer.writerow(["era_input", "current_preprocessed_image_no_internal_spatial_filter"])
                    automatic_count = sum(sample.selection_source != "manual" for sample in self.era_line_samples)
                    writer.writerow(["era_automatic_line_sample_count", automatic_count])
                    writer.writerow(["periodic_bright_band_sample_count", periodic_count])
                    writer.writerow(["periodic_position_method", "individual_flank_polynomial_half_height_center_is_midpoint" if periodic_count else "not_used"])
                    writer.writerow(["periodic_bright_band_polynomial_degree", self.era_polynomial_degree() if periodic_count else "not_used"])
                    writer.writerow(["periodic_row_support_policy", "both_flanks_single_peak_and_amplitude_gt_0.2_roi_p75" if periodic_count else "not_used"])
                    writer.writerow(["periodic_peak_identity_policy", "preview_band_center_radius_max_2px_0.75_halfheight_width_no_dark_region_fallback" if periodic_count else "not_used"])
                    writer.writerow(["era_automatic_polarity_policy", "per_sample_profile_model" if periodic_count else "per_line_bright_dark_left_right" if automatic_count else "not_used"])
                    writer.writerow(["era_automatic_row_support_policy", "per_sample_profile_model" if periodic_count else "flank_contrast_gt_max_3sigma_noise_0.2_p75_contrast" if automatic_count else "not_used"])
                    writer.writerow(["era_failed_line_sample_count", sum(sample.measurement_error is not None for sample in self.era_line_samples)])
                    writer.writerow(["era_polynomial_degree", self.era_polynomial_degree() if not periodic_count else "not_used"])
                    writer.writerow(["era_requested_polarity", self.era_polarity_var.get()])
                    writer.writerow(["era_difference_weight_power", ERA_DIFFERENCE_POWER if not periodic_count else "not_used"])
                    if self.era_aggregate_result is not None:
                        aggregate = self.era_aggregate_result
                        writer.writerow(["era_complete_line_count", aggregate.line_count])
                        writer.writerow(["era_total_common_valid_points", aggregate.point_count])
                        writer.writerow(["era_mean_cd_nm", aggregate.mean_width_nm])
                    writer.writerow(["ler_left_sigma_nm", reported_ler_left])
                    writer.writerow(["ler_right_sigma_nm", reported_ler_right])
                    writer.writerow(["lwr_sigma_nm", reported_lwr])
                    writer.writerow(["total_ler_sigma_nm", reported_total_ler])
                    writer.writerow(["edge_correlation_rho", reported_correlation])
                    writer.writerow(["ler_left_display_nm", multiplier * reported_ler_left])
                    writer.writerow(["ler_right_display_nm", multiplier * reported_ler_right])
                    writer.writerow(["lwr_display_nm", multiplier * reported_lwr])
                    writer.writerow(["mean_width_nm", reported_mean_width])
                    if aggregate is not None:
                        pitches = line_pitch_pairs(self.era_line_samples)
                        means = [pair.mean_nm for pair in pitches]
                        writer.writerow(["line_pitch_definition", "mean_of_confirmed_same_kind_adjacent_center_distances_on_common_valid_rows"])
                        writer.writerow(["line_pitch_direction", "working_image_x_after_user_rotation"])
                        writer.writerow(["line_pitch_image_rotation_degrees", self.rotation_degrees])
                        writer.writerow(["line_pitch_valid_pair_count", len(pitches)])
                        writer.writerow(["line_pitch_mean_nm", float(np.mean(means)) if means else ""])
                        writer.writerow(["line_pitch_between_pair_means_1sigma_nm", float(np.std(means, ddof=1)) if len(means) > 1 else ""])
                        writer.writerow([])
                        writer.writerow(["pitch_first_line_index", "pitch_second_line_index", "mean_pitch_nm", "local_along_line_1sigma_nm", "common_valid_row_count"])
                        for pair in pitches:
                            writer.writerow([pair.first_index, pair.second_index, pair.mean_nm, pair.local_sigma_nm, len(pair.rows_px)])
                        writer.writerow([])
                        writer.writerow(["pitch_first_line_index", "pitch_second_line_index", "row_px", "pitch_nm"])
                        for pair in pitches:
                            writer.writerows((pair.first_index, pair.second_index, row, value) for row, value in zip(pair.rows_px, pair.values_nm))
                if self.bcp_result is not None:
                    bcp = self.bcp_result
                    bcp_scale = bcp.pixel_size_nm if np.isfinite(bcp.pixel_size_nm) else 1.0
                    bcp_unit = "nm" if np.isfinite(bcp.pixel_size_nm) else "px"
                    writer.writerow(["bcp_dot_count", len(bcp.centers_px)])
                    writer.writerow(["bcp_size_unit", bcp_unit])
                    writer.writerow(["bcp_mean_equivalent_diameter", float(np.mean(bcp.equivalent_diameters_px) * bcp_scale)])
                    writer.writerow(["bcp_mean_major_axis", float(np.mean(bcp.major_axes_px) * bcp_scale)])
                    writer.writerow(["bcp_mean_minor_axis", float(np.mean(bcp.minor_axes_px) * bcp_scale)])
                    cd_mean, cd_standard_error = mean_and_standard_error(bcp.cd_means_px * bcp_scale)
                    writer.writerow(["bcp_cd_mean", cd_mean])
                    writer.writerow(["bcp_cd_standard_error", cd_standard_error])
                    writer.writerow(["bcp_lattice_spacing", bcp.lattice_spacing_px * bcp_scale])
                    writer.writerow(["bcp_delaunay_edge_count", len(bcp.triangulation_segments_px)])
                    pitch_sigma_multiplier = multiplier
                    writer.writerow(["bcp_pitch_sigma_multiplier", pitch_sigma_multiplier])
                    for label in PITCH_DIRECTION_LABELS:
                        pitch_values = bcp.pitch_values_by_direction_px[label] * bcp_scale
                        pitch_mean, pitch_one_sigma = mean_and_sigma_spread(pitch_values, 1.0)
                        _, pitch_display_spread = mean_and_sigma_spread(pitch_values, pitch_sigma_multiplier)
                        writer.writerow([f"bcp_pitch_{label}_mean", pitch_mean])
                        writer.writerow([f"bcp_pitch_{label}_1sigma", pitch_one_sigma])
                        writer.writerow([f"bcp_pitch_{label}_display_spread", pitch_display_spread])
                    total_pitch_values = all_directional_pitch_values(bcp.pitch_values_by_direction_px) * bcp_scale
                    total_pitch_mean, total_pitch_one_sigma = mean_and_sigma_spread(total_pitch_values, 1.0)
                    _, total_pitch_display_spread = mean_and_sigma_spread(total_pitch_values, pitch_sigma_multiplier)
                    writer.writerow(["bcp_pitch_total_mean", total_pitch_mean])
                    writer.writerow(["bcp_pitch_total_1sigma", total_pitch_one_sigma])
                    writer.writerow(["bcp_pitch_total_display_spread", total_pitch_display_spread])
                    writer.writerow(["bcp_grain_boundary_segment_count", len(bcp.boundary_segments_px)])
                    writer.writerow(["bcp_reference_sample_count", len(self.bcp_reference_circles)])
                lcdu_samples_nm, lcdu_source = self.active_lcdu_samples()
                lcdu_sigma = self.lcdu_sigma_nm()
                writer.writerow(["multi_line_lcdu_source", lcdu_source])
                writer.writerow(["multi_line_lcdu_sample_count", len(lcdu_samples_nm)])
                writer.writerow(["multi_line_lcdu_sigma_nm", "" if lcdu_sigma is None else lcdu_sigma])
                writer.writerow(["multi_line_lcdu_display_nm", "" if lcdu_sigma is None else multiplier * lcdu_sigma])
                writer.writerow([])
                writer.writerow(["multi_line_lcdu_sample_index", "mean_cd_nm"])
                for index, mean_cd_nm in enumerate(lcdu_samples_nm, start=1):
                    writer.writerow([index, mean_cd_nm])
                writer.writerow([])
                writer.writerow(["annotation_index", "type", "x0_px", "y0_px", "x1_px", "y1_px", "display_label"])
                for index, annotation in enumerate(self.annotations, start=1):
                    writer.writerow([index, annotation.kind, *annotation.bounds_px, self.annotation_label(annotation)])
                if self.bcp_result is not None:
                    bcp = self.bcp_result
                    writer.writerow([])
                    writer.writerow([
                        "bcp_dot_index", "center_x_px", "center_y_px", "equivalent_diameter_px",
                        "major_axis_px", "minor_axis_px", "ellipse_angle_degrees", "area_px2",
                        "cd_horizontal_px", "cd_plus60_px", "cd_minus60_px", "cd_mean_px", "is_grain_boundary_dot",
                    ])
                    boundary_indices = set(bcp.boundary_dot_indices.tolist())
                    for index, values in enumerate(zip(
                        bcp.centers_px[:, 0], bcp.centers_px[:, 1], bcp.equivalent_diameters_px,
                        bcp.major_axes_px, bcp.minor_axes_px, bcp.angles_degrees, bcp.areas_px,
                        bcp.directional_cds_px[:, 0], bcp.directional_cds_px[:, 1], bcp.directional_cds_px[:, 2], bcp.cd_means_px,
                    ), start=1):
                        writer.writerow([index, *values, index - 1 in boundary_indices])
                    writer.writerow([])
                    writer.writerow(["bcp_delaunay_edge_index", "x0_px", "y0_px", "x1_px", "y1_px"])
                    for index, segment in enumerate(bcp.triangulation_segments_px, start=1):
                        writer.writerow([index, *segment])
                    writer.writerow([])
                    writer.writerow(["bcp_boundary_segment_index", "x0_px", "y0_px", "x1_px", "y1_px"])
                    for index, segment in enumerate(bcp.boundary_segments_px, start=1):
                        writer.writerow([index, *segment])
                    writer.writerow([])
                    writer.writerow(["bcp_reference_sample_index", "center_x_px", "center_y_px", "radius_px"])
                    for index, circle in enumerate(self.bcp_reference_circles, start=1):
                        writer.writerow([index, *circle])
                if self.result is not None:
                    if self.result.edge_detector == EDGE_DETECTOR_ERA:
                        writer.writerow([])
                        writer.writerow(["era_line_index", "selection_source", "line_polarity", "recognition_support_fraction", "measurement_status", "measurement_error", "edge_profile_kind", "target_kind", "interval_index", "reference_interval", "reference_kind", "left_reference_band_left_px", "left_reference_band_right_px", "right_reference_band_left_px", "right_reference_band_right_px", "left_position_definition", "right_position_definition", "sample_id", "pitch_confirmed_next_sample_id", "localization_method"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            status = "failed" if sample.measurement_error else "complete" if sample.paired_result is not None else "incomplete"
                            writer.writerow([line_index, sample.selection_source, sample.line_polarity or "", sample.recognition_support_fraction, status, sample.measurement_error or "", sample.edge_profile_kind, sample.target_kind or "", sample.interval_index, sample.reference_interval, sample.reference_kind or "", *(sample.left_reference_band_px or ("", "")), *(sample.right_reference_band_px or ("", "")), sample.left_position_definition, sample.right_position_definition, sample.sample_id, sample.pitch_next_id, actual_method])
                        writer.writerow([])
                        writer.writerow(["era_line_index", "side", "roi_left_px", "roi_top_px", "roi_right_px", "roi_bottom_px", "polarity", "polynomial_degree", "row_px", "edge_px", "edge_residual_nm"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            for side, edge in (("left", sample.left_edge), ("right", sample.right_edge)):
                                if edge is None:
                                    continue
                                for row, position, residual in zip(edge.rows_px, edge.edge_px, edge.residual_nm):
                                    writer.writerow([line_index, side, *edge.roi_bounds_px, edge.polarity, edge.polynomial_degree, row, position, residual])
                        writer.writerow([])
                        writer.writerow(["era_line_index", "mean_cd_nm", "ler_left_sigma_nm", "ler_right_sigma_nm", "lwr_sigma_nm", "common_valid_point_count"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            if sample.paired_result is None:
                                continue
                            paired = sample.paired_result
                            writer.writerow([line_index, paired.mean_width_nm, paired.ler_left_sigma_nm, paired.ler_right_sigma_nm, paired.lwr_sigma_nm, len(paired.rows_px)])
                        # Per-side localization statistics (empty values are "", never 0).
                        # ``valid_rows`` = primary + recovered (same definition as every
                        # other row count here; existing field names are preserved).
                        writer.writerow([])
                        writer.writerow(["era_line_index", "side", "total_rows", "valid_rows", "primary_rows", "recovered_rows", "missing_rows", "coverage_fraction", "longest_gap_rows", "reason_counts"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            for side in ("left", "right"):
                                diag = self._sample_side_diagnostics(sample, side)
                                if diag is None:
                                    continue
                                stats = localization_stats(diag)
                                reasons = ";".join(f"{reason}={count}" for reason, count in sorted(stats.reasons.items()))
                                writer.writerow([
                                    line_index, side, stats.total_rows,
                                    stats.primary_rows + stats.recovered_rows,
                                    stats.primary_rows,
                                    stats.recovered_rows, stats.missing_rows,
                                    "" if not math.isfinite(stats.coverage_fraction) else stats.coverage_fraction,
                                    stats.longest_gap_rows, reasons,
                                ])
                        # Per-line pair statistics (common valid rows / vertical overlap).
                        writer.writerow([])
                        writer.writerow(["era_line_index", "left_total_rows", "right_total_rows", "left_valid_rows", "right_valid_rows", "overlap_rows", "common_valid_rows", "pair_coverage_fraction", "longest_common_gap_rows"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            left_diag = self._sample_side_diagnostics(sample, "left")
                            right_diag = self._sample_side_diagnostics(sample, "right")
                            if left_diag is None and right_diag is None:
                                continue
                            pair_stats = pair_localization_stats(left_diag, right_diag)
                            writer.writerow([
                                line_index, pair_stats.left_total_rows, pair_stats.right_total_rows,
                                pair_stats.left_valid_rows, pair_stats.right_valid_rows,
                                pair_stats.overlap_rows, pair_stats.common_valid_rows,
                                "" if not math.isfinite(pair_stats.coverage_fraction) else pair_stats.coverage_fraction,
                                pair_stats.longest_common_gap_rows,
                            ])
                        # Per-row localization records: candidate / final global x, validity,
                        # stage, reason, recovery seed, and the parameters that produced them.
                        writer.writerow([])
                        writer.writerow(["era_line_index", "side", "global_row", "candidate_global_x", "final_global_x", "valid", "stage", "reason", "recovered_from_global_x", "fit_degree", "position_definition", "polarity", "max_jump_px"])
                        for line_index, sample in enumerate(self.era_line_samples, start=1):
                            for side in ("left", "right"):
                                diag = self._sample_side_diagnostics(sample, side)
                                if diag is None:
                                    continue
                                left, top, _right, _bottom = diag.roi_bounds_px
                                for record in diag_row_records(diag):
                                    writer.writerow([
                                        line_index, side, record["global_row"],
                                        "" if not math.isfinite(record["candidate_global_x"]) else record["candidate_global_x"],
                                        "" if not math.isfinite(record["final_global_x"]) else record["final_global_x"],
                                        "1" if record["stage"] != "missing" else "0",
                                        record["stage"], record["reason"],
                                        "" if not math.isfinite(record["recovered_from_global_x"]) else repr(float(record["recovered_from_global_x"])),
                                        diag.fit_degree, diag.position_definition, diag.polarity, diag.max_jump_px,
                                    ])
                    else:
                        result = self.result
                        writer.writerow([])
                        writer.writerow(["row_px", "left_edge_px", "right_edge_px", "left_residual_nm", "right_residual_nm", "width_nm", "width_residual_nm"])
                        for row in zip(result.rows_px, result.left_px, result.right_px, result.left_residual_nm, result.right_residual_nm, result.width_nm, result.width_residual_nm):
                            writer.writerow(row)
        except OSError as exc:
            messagebox.showerror("导出失败", str(exc))
            return
        self.status_var.set(f"已导出：{target}")


def run_release_self_test() -> None:
    """Check the frozen application's measurement imports without creating a GUI."""
    y, x = np.mgrid[:180, :90]
    image = np.where((x > 25 + 2 * np.sin(y / 18)) & (x < 58 + 2 * np.cos(y / 20)), 190, 45).astype(np.uint8)
    result = analyze_roi(image, 0.2)
    if len(result.rows_px) != 180 or not 6 < result.mean_width_nm < 7:
        raise RuntimeError("Single-line measurement self-test failed.")
    profile = np.array([40, 40, 49, 70, 119, 182, 218, 203, 155, 136, 158, 198, 206, 167, 92, 51, 39, 38, 40, 40, 40, 40, 40, 40, 40, 40, 40, 40], dtype=float)
    image = np.tile(np.r_[np.full(20, 40), np.tile(profile, 6), np.full(20, 40)], (180, 1))
    bands = detect_bright_bands(image)
    samples = periodic_line_samples(image, PeriodicLineSettings(1, "trench", "trench", "center", "center"), bands=bands)
    if len(bands) != 12 or len(samples) != 6:
        raise RuntimeError("Periodic bright-band discovery self-test failed.")
    for sample in samples:
        edges = [analyze_bright_band_edge(image, getattr(sample, f"{side}_roi_bounds_px"), 0.2,
                                        reference_band_px=getattr(sample, f"{side}_reference_band_px"))
                 for side in ("left", "right")]
        if not 0 < pair_single_edges(*edges, 0.2).mean_width_nm < 2:
            raise RuntimeError("Periodic edge measurement self-test failed.")
    print(f"SEM measure {APP_VERSION}: self-test OK (180 scanlines, 12 bright bands, 6 measured pairs)")


if __name__ == "__main__":
    if "--version" in sys.argv:
        print(APP_VERSION)
        raise SystemExit(0)
    if "--self-test" in sys.argv:
        run_release_self_test()
        raise SystemExit(0)
    instance_lock = acquire_single_instance_lock()
    if instance_lock is None:
        show_already_running_message()
    else:
        LERLWRApp().mainloop()
        instance_lock.close()
