"""Modular Template Composer, Full Customization Controls, and Live 9:16 Preview Studio."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Callable, Optional

from PyQt6.QtCore import QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QFontDatabase, QIcon, QImage, QMouseEvent, QPainter, QPen, QPixmap
from PyQt6.QtWidgets import (
    QApplication,
    QCheckBox,
    QColorDialog,
    QComboBox,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from atro.config import AppSettings, get_app_base_dir, save_settings
from atro.core.composer_schema import (
    ClipComposerConfig,
    CommentBubbleItem,
    ComposerSfxCue,
    ShotCropSegment,
    TranscriptSegmentOverride,
)
from atro.core.presets import (
    CAPTION_RECIPES,
    HOOK_STYLE_RECIPES,
    READY_TEMPLATES,
    TEMPLATE_CATEGORIES,
    apply_caption_recipe,
    apply_hook_style_recipe,
    build_preset_config,
    build_ready_template_config,
    export_template_package,
    extract_transcript_overrides,
    generate_social_copywriting,
    get_presets_dir,
    import_template_package,
    load_custom_preset,
    load_or_create_job_clip_config,
    normalize_ready_template_id,
    recommend_templates_for_context,
    reload_ready_templates,
    save_custom_preset,
    save_job_clip_config,
)
from atro.core.schemas import (
    AnalysisResult,
    ClipCandidate,
    DownloadResult,
    JobState,
    TranscriptResult,
    TranscriptSegment,
)
from atro.modules.cutter.backsound import resolve_backsound_tracks, scan_backsound_tracks
from atro.modules.cutter.composer_renderer import (
    detect_composer_shot_crops_sync,
    render_hook_style_thumbnail_qimage,
)
from atro.modules.cutter.opening_narrator import (
    clean_title_for_speech,
    resolve_tts_prosody,
    synthesize_opening_voiceover,
)
from atro.modules.cutter.service import apply_initial_style_overrides, apply_style_template_from_config
from atro.modules.cutter.transitions import TRANSITION_CHOICES, active_transition_window_at
from atro.ui.components import create_vector_icon, play_audio_preview_file
from atro.ui.widgets.preview_canvas import (
    FaceLaneTimelineWidget,
    FrameExtractorCache,
    LivePreviewCanvas9x16,
    SourceCropSelectorWidget,
)
from atro.ui.widgets.timeline_editor import MultiTrackTimelineWidget
from atro.ui.widgets.transcript_panel import InteractiveTranscriptPanel


class _LayoutDiagramIcon(QWidget):
    """Crisp miniature wireframe schematic showing how each framing layout splits the canvas."""

    def __init__(self, card_key: str, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._key = card_key
        self.setFixedSize(36, 46)

    def paintEvent(self, _event) -> None:
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        is_sq = self._key == "square_1_1"
        r = QRectF(4, 10, 28, 28) if is_sq else QRectF(7, 4, 22, 38)
        p.setPen(QPen(QColor("#373E54"), 1.2))
        p.setBrush(QColor("#0D0F16"))
        p.drawRoundedRect(r, 4.0, 4.0)

        p.setPen(Qt.PenStyle.NoPen)
        if self._key in ("auto_face", "square_1_1"):
            p.setBrush(QColor("#7C3AED"))
            p.drawEllipse(QRectF(r.center().x() - 5, r.center().y() - 7, 10, 10))
            p.setBrush(QColor("#06B6D4"))
            p.drawRoundedRect(QRectF(r.left() + 4, r.center().y() + 5, r.width() - 8, 5), 2, 2)
        elif self._key == "gaming_split":
            p.setBrush(QColor("#7C3AED"))
            p.drawRoundedRect(r.adjusted(2, 2, -2, -r.height() * 0.56), 2, 2)
            p.setBrush(QColor("#06B6D4"))
            p.drawRoundedRect(r.adjusted(2, r.height() * 0.48, -2, -2), 2, 2)
        elif self._key == "multi_split":
            p.setBrush(QColor("#7C3AED"))
            p.drawRoundedRect(r.adjusted(2, 2, -2, -r.height() * 0.52), 2, 2)
            p.setBrush(QColor("#10B981"))
            p.drawRoundedRect(r.adjusted(2, r.height() * 0.52, -2, -2), 2, 2)
        elif self._key == "blurred_frame":
            p.setBrush(QColor("#1F2332"))
            p.drawRoundedRect(r.adjusted(1, 1, -1, -1), 3, 3)
            p.setBrush(QColor("#06B6D4"))
            p.drawRoundedRect(r.adjusted(2, r.height() * 0.30, -2, -r.height() * 0.30), 2, 2)
        elif self._key == "pip_facecam":
            p.setBrush(QColor("#06B6D4"))
            p.drawRoundedRect(r.adjusted(2, 2, -2, -2), 2, 2)
            p.setBrush(QColor("#7C3AED"))
            p.drawEllipse(QRectF(r.right() - 10, r.top() + 3, 8, 8))
        p.end()


class _LayoutIconCard(QFrame):
    """Interactive card with miniature wireframe diagram for 1-click Layout Mode selection."""

    clicked = pyqtSignal(str, str, str)  # (card_key, layout_mode, aspect_ratio)

    def __init__(
        self,
        card_key: str,
        title: str,
        layout_mode: str,
        aspect_ratio: str = "9:16",
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.card_key = card_key
        self.layout_mode = layout_mode
        self.aspect_ratio = aspect_ratio
        self.setObjectName("VisualChoiceCard")
        self.setProperty("selected", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)

        lay = QVBoxLayout(self)
        lay.setContentsMargins(6, 8, 6, 8)
        lay.setSpacing(4)
        lay.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lay.addWidget(_LayoutDiagramIcon(card_key, self), 0, Qt.AlignmentFlag.AlignCenter)
        lbl = QLabel(title)
        lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        lbl.setWordWrap(True)
        lbl.setStyleSheet("font-size: 11px; font-weight: 700;")
        lay.addWidget(lbl)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.card_key, self.layout_mode, self.aspect_ratio)
        super().mousePressEvent(event)


class _SubtitlePresetCard(QFrame):
    """Visual typography preview card for subtitle styles (Sorot, Pop, Tumpuk, Minimal, etc.)."""

    clicked = pyqtSignal(str)

    def __init__(
        self,
        recipe_id: str,
        short_title: str,
        meta: dict,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.recipe_id = recipe_id
        self.setObjectName("VisualChoiceCard")
        self.setProperty("selected", "false")
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setToolTip(f"{meta.get('label', short_title)}\n{meta.get('description', '')}")

        lay = QVBoxLayout(self)
        lay.setContentsMargins(8, 8, 8, 8)
        lay.setSpacing(4)

        sample_wrap = QFrame()
        sample_wrap.setStyleSheet("background-color: #090A0F; border-radius: 6px; padding: 4px;")
        sample_lay = QHBoxLayout(sample_wrap)
        sample_lay.setContentsMargins(6, 6, 6, 6)
        sample_lay.setSpacing(4)
        sample_lay.setAlignment(Qt.AlignmentFlag.AlignCenter)

        p_col = str(meta.get("primary_color_hex", "#FFFFFF"))[:7]
        h_col = str(meta.get("highlight_color_hex", "#FACC15"))[:7]
        bg_hex = str(meta.get("active_word_bg_hex", "#7C3AED"))
        bg_mode = str(meta.get("caption_bg_mode", "none"))
        is_big_pop = float(meta.get("active_word_scale") or 1.0) >= 1.25
        ff = str(meta.get("font_family", ""))
        ff_css = f"font-family: '{ff}'; " if ff else ""

        w1_txt = "KATA" if meta.get("uppercase", True) else ("kata" if is_big_pop else "Kata")
        w2_txt = "VIRAL" if meta.get("uppercase", True) else ("viral" if is_big_pop else "Viral")
        w1 = QLabel(w1_txt)
        w1.setStyleSheet(f"{ff_css}color: {p_col}; font-weight: 800; font-size: {'10px' if is_big_pop else '11px'};")
        w2 = QLabel(w2_txt)
        w2_size = "15px" if is_big_pop else "11px"
        if bg_mode in ("active_word_pill", "line_pill"):
            w2.setStyleSheet(
                f"{ff_css}color: {h_col}; background-color: {bg_hex[:7]}; font-weight: 900; font-size: {w2_size}; "
                "padding: 1px 5px; border-radius: 4px;"
            )
        else:
            w2.setStyleSheet(f"{ff_css}color: {h_col}; font-weight: 900; font-size: {w2_size};")
        sample_lay.addWidget(w1)
        sample_lay.addWidget(w2)
        lay.addWidget(sample_wrap)

        name_lbl = QLabel(short_title)
        name_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        name_lbl.setStyleSheet("font-size: 11px; font-weight: 700; color: #F3F4F6;")
        lay.addWidget(name_lbl)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", "true" if selected else "false")
        self.style().unpolish(self)
        self.style().polish(self)

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            self.clicked.emit(self.recipe_id)
        super().mousePressEvent(event)


class ColorSwatchButton(QPushButton):
    """Flat button displaying a color swatch and opening QColorDialog on click."""

    color_changed = pyqtSignal(str)

    def __init__(self, initial_hex: str = "#FFFFFF", parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self._hex = initial_hex.upper()
        self.setObjectName("SmallAction")
        self.setMinimumWidth(96)
        self._apply_visual()
        self.clicked.connect(self._pick_color)

    def color_hex(self) -> str:
        return self._hex

    def set_color_hex(self, hex_str: str) -> None:
        self._hex = (hex_str or "#FFFFFF").strip().upper()
        self._apply_visual()

    def _apply_visual(self) -> None:
        col = QColor(self._hex)
        if not col.isValid():
            col = QColor("#FFFFFF")
        lum = (0.299 * col.red() + 0.587 * col.green() + 0.114 * col.blue()) / 255.0
        txt_col = "#0F172A" if lum > 0.6 else "#F8FAFC"
        self.setText(self._hex[:9])
        self.setStyleSheet(
            f"background-color: {col.name(QColor.NameFormat.HexRgb)}; "
            f"color: {txt_col}; border: 1px solid #475569; border-radius: 6px; padding: 4px 8px; font-weight: 600;"
        )

    def _pick_color(self) -> None:
        init = QColor(self._hex)
        chosen = QColorDialog.getColor(
            init if init.isValid() else QColor("#FFFFFF"),
            self,
            "Pilih Warna",
            QColorDialog.ColorDialogOption.ShowAlphaChannel,
        )
        if chosen.isValid():
            if chosen.alpha() < 255:
                self._hex = chosen.name(QColor.NameFormat.HexArgb).upper()
            else:
                self._hex = chosen.name(QColor.NameFormat.HexRgb).upper()
            self._apply_visual()
            self.color_changed.emit(self._hex)


def _wrap_scroll(widget: QWidget) -> QScrollArea:
    for cb in widget.findChildren(QComboBox):
        cb.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        cb.setMinimumContentsLength(8)
        cb.setMinimumWidth(75)
    for le in widget.findChildren(QLineEdit):
        le.setMinimumWidth(75)
    for fl in widget.findChildren(QFormLayout):
        fl.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
    widget.setMinimumWidth(220)
    scroll = QScrollArea()
    scroll.setWidgetResizable(True)
    scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
    scroll.setWidget(widget)
    return scroll


def _repolish_widget(widget: QWidget) -> None:
    style = widget.style()
    if style is not None:
        style.unpolish(widget)
        style.polish(widget)


class ReadyTemplateCard(QFrame):
    """Selectable WinUI 3 ready-made template card with miniature WYSIWYG thumbnail & favorite star."""

    clicked = pyqtSignal(str)
    favorite_toggled = pyqtSignal(str, bool)

    def __init__(
        self,
        template_id: str,
        badge_text: str,
        title: str,
        description: str,
        category: str = "Podcast",
        is_favorite: bool = False,
        is_recommended: bool = False,
        show_thumb: bool = True,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.template_id = template_id
        self.format_id = template_id
        self.category = category
        self.search_blob = f"{title} {badge_text} {description} {category} {template_id}".lower()
        self._is_favorite = is_favorite
        self._is_recommended = is_recommended

        self.setObjectName("StyleCard")
        self.setProperty("selected", False)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setMinimumHeight(112)

        outer = QHBoxLayout(self)
        outer.setContentsMargins(10, 9, 10, 9)
        outer.setSpacing(10)

        self._thumb_lbl = QLabel()
        self._thumb_lbl.setFixedSize(60, 106)
        self._thumb_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._thumb_lbl.setStyleSheet(
            "background-color: #0E1117; border: 1px solid #2A3140; border-radius: 7px; color: #64748B; font-size: 9px;"
        )
        self._thumb_lbl.setText("9:16")
        self._thumb_lbl.setVisible(show_thumb)
        outer.addWidget(self._thumb_lbl, 0, Qt.AlignmentFlag.AlignTop)

        layout = QVBoxLayout()
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        top = QHBoxLayout()
        top.setSpacing(5)
        badge = QLabel(badge_text)
        badge.setObjectName("VersionPill")
        self._rec_lbl = QLabel("Disarankan")
        self._rec_lbl.setObjectName("StatusPill")
        self._rec_lbl.setProperty("tone", "ok")
        self._rec_lbl.setVisible(is_recommended)
        self._active_lbl = QLabel("Dipilih")
        self._active_lbl.setObjectName("StatusPill")
        self._active_lbl.setProperty("tone", "info")
        self._active_lbl.setVisible(False)
        self._fav_btn = QPushButton("★" if is_favorite else "☆")
        self._fav_btn.setObjectName("SmallAction")
        self._fav_btn.setFixedSize(26, 24)
        self._fav_btn.setToolTip("Simpan ke Favorit")
        self._fav_btn.clicked.connect(self._on_fav_clicked)

        top.addWidget(badge)
        top.addWidget(self._rec_lbl)
        top.addStretch()
        top.addWidget(self._active_lbl)
        top.addWidget(self._fav_btn)
        layout.addLayout(top)

        title_lbl = QLabel(title)
        title_lbl.setStyleSheet("font-size: 13px; font-weight: 700;")
        title_lbl.setWordWrap(True)
        layout.addWidget(title_lbl)

        desc_lbl = QLabel(description)
        desc_lbl.setObjectName("MutedText")
        desc_lbl.setWordWrap(True)
        layout.addWidget(desc_lbl, 1)
        outer.addLayout(layout, 1)

    def _on_fav_clicked(self) -> None:
        self._is_favorite = not self._is_favorite
        self._fav_btn.setText("★" if self._is_favorite else "☆")
        self.favorite_toggled.emit(self.template_id, self._is_favorite)

    def set_favorite(self, fav: bool) -> None:
        self._is_favorite = fav
        self._fav_btn.setText("★" if fav else "☆")

    def set_recommended(self, rec: bool) -> None:
        self._is_recommended = rec
        self._rec_lbl.setVisible(rec)

    def set_thumbnail_image(self, qimg: QImage) -> None:
        if qimg.isNull():
            return
        pm = QPixmap.fromImage(qimg).scaled(
            self._thumb_lbl.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._thumb_lbl.setPixmap(pm)

    def set_selected(self, selected: bool) -> None:
        self.setProperty("selected", selected)
        self._active_lbl.setVisible(selected)
        _repolish_widget(self)

    def mousePressEvent(self, event: Optional[QMouseEvent]) -> None:
        if event is not None and event.button() == Qt.MouseButton.LeftButton:
            child = self.childAt(event.position().toPoint())
            if child is not self._fav_btn:
                self.clicked.emit(self.template_id)
        super().mousePressEvent(event)


class HookTextEdit(QPlainTextEdit):
    """Multi-line hook banner editor preserving Enter newlines with QLineEdit-style .text()/.setText()."""

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)
        self.setMaximumHeight(68)
        self.setTabChangesFocus(True)
        self.setPlaceholderText("Ketik teks hook (tekan Enter untuk baris baru)...")

    def text(self) -> str:
        return self.toPlainText()

    def setText(self, value: str) -> None:
        normalized = value or ""
        if self.toPlainText() != normalized:
            self.setPlainText(normalized)


class BatchClipRenderDialog(QDialog):
    """Dialog for selecting multiple or all existing clips to batch-edit and re-render."""

    def __init__(
        self,
        clips: list[ClipCandidate],
        preselected_indices: Optional[list[int]] = None,
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Edit & Render Beberapa / Semua Klip")
        self.setMinimumWidth(560)
        self.setMinimumHeight(460)
        self.action_mode: str = "render"

        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 14, 16, 14)
        layout.setSpacing(10)

        note = QLabel(
            "Video sudah melalui proses Transcribe & Kurasi AI. Pilih klip yang ingin "
            "diperbarui editannya lalu render ulang langsung via FFmpeg:"
        )
        note.setWordWrap(True)
        note.setObjectName("MutedText")
        layout.addWidget(note)

        sel_bar = QHBoxLayout()
        sel_all_btn = QPushButton("Pilih Semua")
        sel_all_btn.setObjectName("SmallAction")
        sel_all_btn.clicked.connect(lambda: self._set_all_checked(True))
        sel_none_btn = QPushButton("Batal Pilih")
        sel_none_btn.setObjectName("SmallAction")
        sel_none_btn.clicked.connect(lambda: self._set_all_checked(False))
        sel_bar.addWidget(sel_all_btn)
        sel_bar.addWidget(sel_none_btn)
        sel_bar.addStretch()
        layout.addLayout(sel_bar)

        self.clips_list = QListWidget()
        pre_set = set(preselected_indices) if preselected_indices is not None else None
        for idx, clip in enumerate(clips, start=1):
            label = f"#{idx:02d} — {clip.title} [{clip.start_time:.1f}s – {clip.end_time:.1f}s]"
            item = QListWidgetItem(label)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            checked = (idx in pre_set) if pre_set is not None else True
            item.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
            item.setData(Qt.ItemDataRole.UserRole, idx)
            self.clips_list.addItem(item)
        layout.addWidget(self.clips_list, 1)

        self.apply_style_chk = QCheckBox(
            "Terapkan gaya/template & settingan Studio saat ini ke semua klip terpilih"
        )
        self.apply_style_chk.setChecked(True)
        layout.addWidget(self.apply_style_chk)

        self.redetect_face_chk = QCheckBox(
            "Deteksi ulang kamera multi-angle & fokus wajah pembicara aktif (Active Speaker)"
        )
        self.redetect_face_chk.setChecked(True)
        layout.addWidget(self.redetect_face_chk)

        btns = QHBoxLayout()
        cancel_btn = QPushButton("Batal")
        cancel_btn.setObjectName("SmallAction")
        cancel_btn.clicked.connect(self.reject)

        save_only_btn = QPushButton("Simpan Gaya Saja")
        save_only_btn.setObjectName("SmallAction")
        save_only_btn.clicked.connect(lambda: self._finish("save_only"))

        render_btn = QPushButton("Simpan & Render Klip Terpilih (FFmpeg)")
        render_btn.setObjectName("PrimaryButton")
        render_btn.clicked.connect(lambda: self._finish("render"))

        btns.addWidget(cancel_btn)
        btns.addStretch()
        btns.addWidget(save_only_btn)
        btns.addWidget(render_btn)
        layout.addLayout(btns)

    def _set_all_checked(self, checked: bool) -> None:
        state = Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        for r in range(self.clips_list.count()):
            it = self.clips_list.item(r)
            if it is not None:
                it.setCheckState(state)

    def _finish(self, mode: str) -> None:
        if not self.selected_clip_indices():
            QMessageBox.warning(self, "Belum Ada Klip Dipilih", "Centang minimal 1 klip terlebih dahulu.")
            return
        self.action_mode = mode
        self.accept()

    def selected_clip_indices(self) -> list[int]:
        out: list[int] = []
        for r in range(self.clips_list.count()):
            it = self.clips_list.item(r)
            if it is not None and it.checkState() == Qt.CheckState.Checked:
                val = it.data(Qt.ItemDataRole.UserRole)
                if isinstance(val, int):
                    out.append(val)
        return out

    def should_apply_style(self) -> bool:
        return self.apply_style_chk.isChecked()

    def should_redetect_faces(self) -> bool:
        return self.redetect_face_chk.isChecked()


class ClipStudioWidget(QWidget):
    """Full-Viewport 3-Panel Creator Studio + Multi-Track Timeline & 9:16 Live Preview."""

    render_requested = pyqtSignal(str, object)  # (job_id, ClipComposerConfig)
    batch_render_requested = pyqtSignal(str, object, object, bool)  # (job_id, indices, style_cfg, redetect)
    standalone_render_requested = pyqtSignal(str, object)  # (local_video_path, ClipComposerConfig)
    style_applied_to_all = pyqtSignal(int)
    back_requested = pyqtSignal()
    _auto_detect_done = pyqtSignal(int, str, object)  # (request_id, source_path_str, list[ShotCropSegment])
    _tts_audition_ready = pyqtSignal(str, float, str)  # (audio_path_str, duration_sec, error_msg)

    def __init__(
        self,
        settings_provider: Callable[[], AppSettings],
        parent: Optional[QWidget] = None,
    ) -> None:
        super().__init__(parent)
        self._settings_provider = settings_provider
        self._frame_cache = FrameExtractorCache()
        self._job_state: Optional[JobState] = None
        self._download: Optional[DownloadResult] = None
        self._analysis: Optional[AnalysisResult] = None
        self._transcript_segments: list[TranscriptSegment] = []
        self._current_clip_reason: str = ""
        self._source_path: Optional[Path] = None
        self._video_duration_sec: float = 60.0

        self._config: ClipComposerConfig = build_preset_config("podcast")
        self._rel_time_sec: float = 0.0
        self._is_playing: bool = False
        self._syncing_ui: bool = False
        self._detect_in_progress: bool = False
        self._detect_request_id: int = 0
        self._preselected_batch_indices: Optional[list[int]] = None

        self._play_timer = QTimer(self)
        self._play_timer.setInterval(33)  # ~30 FPS live preview playback
        self._play_timer.timeout.connect(self._on_playback_tick)
        self._auto_detect_done.connect(self._on_auto_detect_finished)
        self._tts_audition_ready.connect(self._on_tts_audition_ready)
        self._tts_player = None
        self._tts_audio_output = None
        self._tts_tmp_audio: Optional[Path] = None

        self._build_ui()
        self._load_config_into_ui(self._config)
        self.set_advanced_mode(bool(self._settings_provider().ui_advanced_mode))

    def _build_ui(self) -> None:
        self.preset_buttons: dict[str, QPushButton] = {}
        self.template_cards: dict[str, object] = {}

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # ---- 1. Top Bar: Back, Inline Editable Title, Template Save/Load, Export CTA ----
        toolbar = QFrame()
        toolbar.setObjectName("StudioTopBar")
        toolbar.setFixedHeight(54)
        tb_layout = QHBoxLayout(toolbar)
        tb_layout.setContentsMargins(14, 6, 14, 6)
        tb_layout.setSpacing(8)

        self.back_btn = QPushButton("Kembali")
        self.back_btn.setObjectName("GhostButton")
        self.back_btn.setIcon(create_vector_icon("back", "#D1D5DB", 15))
        self.back_btn.setToolTip("Kembali ke daftar klip / antrean")
        self.back_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.back_btn.clicked.connect(self.back_requested.emit)
        tb_layout.addWidget(self.back_btn)

        self.studio_title_edit = QLineEdit("Klip Studio")
        self.studio_title_edit.setObjectName("TitleEditable")
        self.studio_title_edit.setMinimumWidth(135)
        self.studio_title_edit.setMaximumWidth(320)
        self.studio_title_edit.setToolTip("Klik untuk mengedit judul klip / proyek secara langsung")
        self.studio_title_edit.editingFinished.connect(self._on_title_inline_edited)
        tb_layout.addWidget(self.studio_title_edit, 1)

        self.clip_selector_combo = QComboBox()
        self.clip_selector_combo.setMinimumWidth(115)
        self.clip_selector_combo.setMaximumWidth(160)
        self.clip_selector_combo.setToolTip("Berpindah antar klip dalam proyek")
        self.clip_selector_combo.currentIndexChanged.connect(self._on_clip_selected)
        tb_layout.addWidget(self.clip_selector_combo)

        self.load_local_btn = QPushButton("Muat...")
        self.load_local_btn.setObjectName("SmallAction")
        self.load_local_btn.setToolTip("Muat video lokal langsung untuk diedit di Studio")
        self.load_local_btn.clicked.connect(self._browse_standalone_video)
        tb_layout.addWidget(self.load_local_btn)

        self.save_tpl_menu_btn = QPushButton("Template ▾")
        self.save_tpl_menu_btn.setObjectName("SmallAction")
        self.save_tpl_menu_btn.setToolTip("Pilih template siap pakai atau simpan, muat, dan ekspor paket template")
        tpl_menu = QMenu(self.save_tpl_menu_btn)
        tpl_menu.addAction("Pilih Template Siap Pakai (Galeri)...").triggered.connect(
            self._open_template_picker_dialog
        )
        self._quick_templates_menu = tpl_menu.addMenu("Terapkan Template Cepat")
        self._quick_templates_menu.aboutToShow.connect(self._populate_quick_templates_menu)
        tpl_menu.addSeparator()
        tpl_menu.addAction("Simpan Preset Gaya (.json)...").triggered.connect(self._save_preset_dialog)
        tpl_menu.addAction("Muat Preset Gaya (.json)...").triggered.connect(self._load_preset_dialog)
        tpl_menu.addSeparator()
        tpl_menu.addAction("Ekspor Template Package (.atrotpl)...").triggered.connect(self._export_atrotpl_dialog)
        tpl_menu.addAction("Impor Template Package (.atrotpl)...").triggered.connect(self._import_atrotpl_dialog)
        self.save_tpl_menu_btn.setMenu(tpl_menu)
        tb_layout.addWidget(self.save_tpl_menu_btn)

        # Compatibility buttons kept compact/menu-backed
        self.save_preset_btn = QPushButton("Simpan Preset")
        self.save_preset_btn.setObjectName("SmallAction")
        self.save_preset_btn.clicked.connect(self._save_preset_dialog)
        self.save_preset_btn.setVisible(False)
        self.load_preset_btn = QPushButton("Muat Preset")
        self.load_preset_btn.setObjectName("SmallAction")
        self.load_preset_btn.clicked.connect(self._load_preset_dialog)
        self.load_preset_btn.setVisible(False)

        self.apply_style_all_btn = QPushButton("Apply All")
        self.apply_style_all_btn.setObjectName("SmallAction")
        self.apply_style_all_btn.setToolTip(
            "Salin gaya template, subtitle, warna, overlay & audio klip ini ke seluruh klip dalam job"
        )
        self.apply_style_all_btn.clicked.connect(self._on_apply_style_all_clicked)
        tb_layout.addWidget(self.apply_style_all_btn)

        self.batch_export_btn = QPushButton("Batch...")
        self.batch_export_btn.setObjectName("SmallAction")
        self.batch_export_btn.setToolTip("Pilih beberapa atau semua klip untuk dirender ulang sekaligus")
        self.batch_export_btn.clicked.connect(lambda: self.open_batch_render_dialog())
        tb_layout.addWidget(self.batch_export_btn)

        self.export_btn = QPushButton("Export Video")
        self.export_btn.setObjectName("PrimaryButton")
        self.export_btn.setIcon(create_vector_icon("download", "#FFFFFF", 15))
        self.export_btn.setToolTip("Render & ekspor klip MP4 dengan seluruh perubahan di Studio")
        self.export_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.export_btn.clicked.connect(self._on_export_clicked)
        tb_layout.addWidget(self.export_btn)
        root.addWidget(toolbar)

        # ---- 2. Center 3-Panel Studio Splitter + Bottom Timeline ----
        studio_vert = QSplitter(Qt.Orientation.Vertical)
        studio_vert.setHandleWidth(3)

        panels_splitter = QSplitter(Qt.Orientation.Horizontal)
        panels_splitter.setHandleWidth(3)

        # ---- Left Panel: Interactive Word Transcript & Clips Switcher ----
        left_wrap = QWidget()
        left_wrap.setMinimumWidth(215)
        left_wrap.setMaximumWidth(350)
        left_lay = QVBoxLayout(left_wrap)
        left_lay.setContentsMargins(6, 6, 4, 6)
        left_lay.setSpacing(6)

        self.transcript_panel = InteractiveTranscriptPanel(left_wrap)
        self.transcript_panel.word_seek_requested.connect(self._on_lane_seek)
        self.transcript_panel.transcript_edited.connect(self._on_interactive_transcript_edited)
        self.transcript_panel.clip_selected.connect(self._on_left_clip_clicked)
        self.transcript_panel.reset_transcript_requested.connect(self._reset_interactive_transcript)
        left_lay.addWidget(self.transcript_panel, 1)

        # Compact expandable detail table drawer (keeps tr_table live & synced)
        self.tr_drawer_btn = QPushButton("Edit Tabel && Label Pembicara ▾")
        self.tr_drawer_btn.setObjectName("GhostButton")
        self.tr_drawer_btn.setCheckable(True)
        self.tr_drawer_box = self._build_transcript_tab()
        self.tr_drawer_box.setVisible(False)
        self.tr_drawer_box.setMaximumHeight(190)
        self.tr_drawer_btn.toggled.connect(self.tr_drawer_box.setVisible)
        left_lay.addWidget(self.tr_drawer_btn)
        left_lay.addWidget(self.tr_drawer_box)

        # ---- Center Stage: Live 9:16 Preview + Crop + Minimalist Player Bar ----
        visual_panel = QFrame()
        visual_panel.setObjectName("StudioStage")
        vis_layout = QVBoxLayout(visual_panel)
        vis_layout.setContentsMargins(10, 8, 10, 8)
        vis_layout.setSpacing(8)

        view_bar = QHBoxLayout()
        view_bar.setSpacing(6)

        self.view_preview_btn = QPushButton("9:16 Stage")
        self.view_preview_btn.setObjectName("ModeSwitch")
        self.view_preview_btn.setCheckable(True)
        self.view_preview_btn.setChecked(True)
        self.view_preview_btn.setToolTip("Fokus penuh ke canvas preview vertikal 9:16")
        self.view_preview_btn.clicked.connect(lambda: self._set_preview_view_mode("preview"))

        self.view_crop_btn = QPushButton("Crop 16:9")
        self.view_crop_btn.setObjectName("ModeSwitch")
        self.view_crop_btn.setCheckable(True)
        self.view_crop_btn.setToolTip("Atur kotak crop subjek/gameplay pada sumber video 16:9")
        self.view_crop_btn.clicked.connect(lambda: self._set_preview_view_mode("crop"))

        self.view_both_btn = QPushButton("Split")
        self.view_both_btn.setObjectName("ModeSwitch")
        self.view_both_btn.setCheckable(True)
        self.view_both_btn.setToolTip("Tampilkan crop sumber 16:9 berdampingan dengan preview 9:16")
        self.view_both_btn.clicked.connect(lambda: self._set_preview_view_mode("both"))

        self.auto_detect_btn = QPushButton("Deteksi Wajah")
        self.auto_detect_btn.setObjectName("SmallAction")
        self.auto_detect_btn.setIcon(create_vector_icon("face", "#06B6D4", 14))
        self.auto_detect_btn.setToolTip("Deteksi wajah & multi-angle otomatis di seluruh durasi klip")
        self.auto_detect_btn.clicked.connect(self._run_auto_detect_crops)

        self.preview_info_lbl = QLabel("1080×1920")
        self.preview_info_lbl.setObjectName("VersionPill")

        view_bar.addWidget(self.view_preview_btn)
        view_bar.addWidget(self.view_crop_btn)
        view_bar.addWidget(self.view_both_btn)
        view_bar.addStretch()
        view_bar.addWidget(self.auto_detect_btn)
        view_bar.addWidget(self.preview_info_lbl)
        vis_layout.addLayout(view_bar)

        self.canvas_splitter = QSplitter(Qt.Orientation.Horizontal)
        self.canvas_splitter.setHandleWidth(4)

        self.crop_wrap = QWidget()
        crop_wrap_layout = QVBoxLayout(self.crop_wrap)
        crop_wrap_layout.setContentsMargins(0, 0, 0, 0)
        crop_wrap_layout.setSpacing(4)
        crop_hint = QLabel("Geser kotak Ungu (Wajah/Atas) & Cyan (Layar/Bawah):")
        crop_hint.setObjectName("MutedText")
        self.crop_selector = SourceCropSelectorWidget()
        self.crop_selector.crop_changed.connect(self._on_crop_dragged)
        crop_wrap_layout.addWidget(crop_hint)
        crop_wrap_layout.addWidget(self.crop_selector, 1)

        self.preview_wrap = QWidget()
        prev_wrap_layout = QVBoxLayout(self.preview_wrap)
        prev_wrap_layout.setContentsMargins(0, 0, 0, 0)
        prev_wrap_layout.setSpacing(2)
        self.preview_canvas = LivePreviewCanvas9x16()
        self.preview_canvas.overlay_moved.connect(self._on_preview_overlay_dragged)
        self.preview_canvas.overlay_selected.connect(self._on_canvas_overlay_selected)
        prev_wrap_layout.addWidget(self.preview_canvas, 1)

        self.canvas_splitter.addWidget(self.crop_wrap)
        self.canvas_splitter.addWidget(self.preview_wrap)
        self.canvas_splitter.setStretchFactor(0, 4)
        self.canvas_splitter.setStretchFactor(1, 6)
        self.crop_wrap.setVisible(False)
        vis_layout.addWidget(self.canvas_splitter, 1)

        # Minimalist Player Control Bar
        player_bar = QFrame()
        player_bar.setObjectName("StudioPlayerBar")
        transport = QHBoxLayout(player_bar)
        transport.setContentsMargins(10, 6, 10, 6)
        transport.setSpacing(8)

        self.play_btn = QPushButton("Play")
        self.play_btn.setObjectName("PrimaryButton")
        self.play_btn.setIcon(create_vector_icon("play", "#FFFFFF", 13))
        self.play_btn.setMinimumWidth(68)
        self.play_btn.setToolTip("Putar / Jeda live preview")
        self.play_btn.clicked.connect(self._toggle_playback)

        self.time_readout_lbl = QLabel("00.0s / 30.0s")
        self.time_readout_lbl.setObjectName("StatusPill")

        self.timeline_slider = QSlider(Qt.Orientation.Horizontal)
        self.timeline_slider.setRange(0, 1000)
        self.timeline_slider.setMinimumWidth(80)
        self.timeline_slider.valueChanged.connect(self._on_slider_scrubbed)

        self.zoom_combo = QComboBox()
        self.zoom_combo.setToolTip("Zoom canvas stage preview")
        self.zoom_combo.addItem("Fit", 1.0)
        self.zoom_combo.addItem("75%", 0.75)
        self.zoom_combo.addItem("100%", 1.0)
        self.zoom_combo.addItem("125%", 1.25)
        self.zoom_combo.currentIndexChanged.connect(self._on_zoom_changed)

        self.safe_zone_btn = QPushButton("Safe")
        self.safe_zone_btn.setObjectName("CyanButton")
        self.safe_zone_btn.setIcon(create_vector_icon("safe_zone", "#06B6D4", 14))
        self.safe_zone_btn.setCheckable(True)
        self.safe_zone_btn.setToolTip("Tampilkan panduan area aman UI TikTok / Instagram Reels / Shorts")
        self.safe_zone_btn.toggled.connect(self._on_safe_zone_toggled)

        transport.addWidget(self.play_btn)
        transport.addWidget(self.time_readout_lbl)
        transport.addWidget(self.timeline_slider, 1)
        transport.addWidget(self.zoom_combo)
        transport.addWidget(self.safe_zone_btn)
        vis_layout.addWidget(player_bar)

        # Compact Trim Bar tucked cleanly under Player Bar
        trim_row = QHBoxLayout()
        trim_row.setContentsMargins(4, 0, 4, 0)
        trim_row.setSpacing(8)
        self.trim_start_spin = QDoubleSpinBox()
        self.trim_start_spin.setRange(0.0, 36000.0)
        self.trim_start_spin.setDecimals(2)
        self.trim_start_spin.setSingleStep(0.25)
        self.trim_start_spin.setSuffix("s")
        self.trim_start_spin.valueChanged.connect(self._on_trim_changed)

        self.trim_end_spin = QDoubleSpinBox()
        self.trim_end_spin.setRange(0.5, 36000.0)
        self.trim_end_spin.setDecimals(2)
        self.trim_end_spin.setSingleStep(0.25)
        self.trim_end_spin.setSuffix("s")
        self.trim_end_spin.valueChanged.connect(self._on_trim_changed)

        self.trim_pad_spin = QDoubleSpinBox()
        self.trim_pad_spin.setRange(0.0, 2.0)
        self.trim_pad_spin.setDecimals(2)
        self.trim_pad_spin.setSingleStep(0.05)
        self.trim_pad_spin.setSuffix("s")
        self.trim_pad_spin.valueChanged.connect(self._on_trim_changed)

        for lbl_txt, w_spin in (
            ("Mulai:", self.trim_start_spin),
            ("Selesai:", self.trim_end_spin),
            ("Pad:", self.trim_pad_spin),
        ):
            lbl = QLabel(lbl_txt)
            lbl.setObjectName("MutedText")
            trim_row.addWidget(lbl)
            trim_row.addWidget(w_spin)
        trim_row.addStretch()
        vis_layout.addLayout(trim_row)

        # ---- Right Panel: 4-Tab Scrollable Inspector ----
        controls_panel = QFrame()
        controls_panel.setObjectName("InspectorPanel")
        controls_panel.setMinimumWidth(310)
        ctrl_layout = QVBoxLayout(controls_panel)
        ctrl_layout.setContentsMargins(8, 8, 8, 8)
        ctrl_layout.setSpacing(4)

        self.ctrl_tabs = QTabWidget()
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_layout_tab()), "Layout")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_subtitle_tab()), "Subtitle")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_overlay_tab()), "Overlay")
        self.ctrl_tabs.addTab(_wrap_scroll(self._build_audio_tab()), "Audio")
        ctrl_layout.addWidget(self.ctrl_tabs, 1)

        panels_splitter.addWidget(left_wrap)
        panels_splitter.addWidget(visual_panel)
        panels_splitter.addWidget(controls_panel)
        panels_splitter.setStretchFactor(0, 23)
        panels_splitter.setStretchFactor(1, 45)
        panels_splitter.setStretchFactor(2, 32)

        # ---- Bottom Panel: 4-Track MultiTrackTimelineWidget ----
        self.face_lane = MultiTrackTimelineWidget()
        self.face_lane.time_clicked.connect(self._on_lane_seek)
        self.face_lane.split_requested.connect(self._on_lane_split)
        self.face_lane.speaker_assigned.connect(self._on_lane_speaker_assigned)
        self.face_lane.pin_speaker_requested.connect(self._on_lane_pin_speaker)
        self.face_lane.apply_manual_crop_requested.connect(self._on_lane_apply_crop)
        self.face_lane.redetect_from_requested.connect(self._on_lane_redetect_from)
        self.face_lane.timeline_mutated.connect(self._on_timeline_track_mutated)
        self.face_lane.trim_changed.connect(self._on_timeline_trim_dragged)

        studio_vert.addWidget(panels_splitter)
        studio_vert.addWidget(self.face_lane)
        studio_vert.setStretchFactor(0, 1)
        studio_vert.setStretchFactor(1, 0)
        root.addWidget(studio_vert, 1)

    def _set_preview_view_mode(self, mode: str) -> None:
        self.view_both_btn.setChecked(mode == "both")
        self.view_preview_btn.setChecked(mode == "preview")
        self.view_crop_btn.setChecked(mode == "crop")
        self.crop_wrap.setVisible(mode in ("both", "crop"))
        self.preview_wrap.setVisible(mode in ("both", "preview"))

    def _build_template_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setSpacing(10)

        info_card = QFrame()
        info_card.setObjectName("HeroCard")
        info_l = QVBoxLayout(info_card)
        info_l.setContentsMargins(12, 10, 12, 10)
        info_l.setSpacing(4)
        info_title = QLabel("Pilih Template Jadi Sekali Klik")
        info_title.setObjectName("SectionTitle")
        info_desc = QLabel(
            "Klik salah satu Template Jadi di bawah untuk langsung menerapkan Tata Letak, "
            "Teks Subtitle, Judul/Komentar, dan Musik sekaligus tanpa perlu atur manual satu per satu. "
            "(Jika ingin kustomisasi detail, buka tab 2–6)."
        )
        info_desc.setObjectName("MutedText")
        info_desc.setWordWrap(True)
        info_l.addWidget(info_title)
        info_l.addWidget(info_desc)
        vbox.addWidget(info_card)

        from atro.ui.widgets.template_gallery import TemplateGalleryWidget

        favs = list(self._settings_provider().favorite_templates)
        self.template_gallery = TemplateGalleryWidget(columns=1, favorites=favs, parent=w)
        self.template_gallery.template_selected.connect(self.apply_preset)
        self.template_gallery.favorite_toggled.connect(self._on_template_favorite_toggled)
        self.template_cards = self.template_gallery.cards
        vbox.addWidget(self.template_gallery, 1)

        custom_grp = QGroupBox("Template Kustom & Paket (.json / .atrotpl)")
        cg_l = QVBoxLayout(custom_grp)
        cg_l.setSpacing(6)
        btn_row = QHBoxLayout()
        save_tpl_btn = QPushButton("Simpan JSON...")
        save_tpl_btn.setObjectName("SmallAction")
        save_tpl_btn.clicked.connect(self._save_preset_dialog)
        load_tpl_btn = QPushButton("Muat JSON...")
        load_tpl_btn.setObjectName("SmallAction")
        load_tpl_btn.clicked.connect(self._load_preset_dialog)
        export_pkg_btn = QPushButton("Ekspor .atrotpl...")
        export_pkg_btn.setObjectName("SmallAction")
        export_pkg_btn.clicked.connect(self._export_atrotpl_dialog)
        import_pkg_btn = QPushButton("Impor .atrotpl...")
        import_pkg_btn.setObjectName("SmallAction")
        import_pkg_btn.clicked.connect(self._import_atrotpl_dialog)
        btn_row.addWidget(save_tpl_btn)
        btn_row.addWidget(load_tpl_btn)
        btn_row.addWidget(export_pkg_btn)
        btn_row.addWidget(import_pkg_btn)
        btn_row.addStretch()
        cg_l.addLayout(btn_row)

        self.saved_templates_list = QListWidget()
        self.saved_templates_list.setMaximumHeight(95)
        self.saved_templates_list.itemClicked.connect(self._on_saved_template_clicked)
        cg_l.addWidget(self.saved_templates_list)
        self._refresh_saved_templates_list()

        vbox.addWidget(custom_grp)
        return w

    def _build_layout_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setSpacing(10)

        cards_grp = QGroupBox("Pilih Layout Cepat")
        cg_lay = QGridLayout(cards_grp)
        cg_lay.setContentsMargins(8, 12, 8, 8)
        cg_lay.setHorizontalSpacing(8)
        cg_lay.setVerticalSpacing(8)

        self._layout_icon_cards: dict[str, _LayoutIconCard] = {}
        layout_card_defs = [
            ("auto_face", "Auto Face-Track", "single_focus", "9:16"),
            ("gaming_split", "Gaming Split", "split_screen", "9:16"),
            ("multi_split", "Split 2 Grid", "multi_speaker_split", "9:16"),
            ("blurred_frame", "Blurred Frame", "blurred_frame", "4:5"),
            ("pip_facecam", "PiP Facecam", "pip_facecam", "9:16"),
            ("square_1_1", "Square 1:1", "blurred_frame", "1:1"),
        ]
        for idx, (ckey, ctitle, lmode, baspect) in enumerate(layout_card_defs):
            card = _LayoutIconCard(ckey, ctitle, lmode, baspect, parent=cards_grp)
            card.clicked.connect(self._on_layout_card_clicked)
            self._layout_icon_cards[ckey] = card
            cg_lay.addWidget(card, idx // 2, idx % 2)
        vbox.addWidget(cards_grp)

        mode_grp = QGroupBox("Model && Rasio Split Layar")
        mf = QFormLayout(mode_grp)
        mf.setSpacing(8)
        mf.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)

        self.layout_mode_combo = QComboBox()
        self.layout_mode_combo.setMinimumWidth(140)
        self.layout_mode_combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.layout_mode_combo.addItem("Fokus 1 Orang Penuh (Podcast)", "single_focus")
        self.layout_mode_combo.addItem("Bagi Atas-Bawah (Gaming / Reaksi)", "split_screen")
        self.layout_mode_combo.addItem("Wajah Mengambang / PiP Facecam (Gameplay Penuh)", "pip_facecam")
        self.layout_mode_combo.addItem("Bingkai Tengah + Blur (Streamer)", "blurred_frame")
        self.layout_mode_combo.addItem("Bagi 2 Pembicara (Multi-Speaker)", "multi_speaker_split")
        self.layout_mode_combo.addItem("Bagi 3 Pembicara (Stack Vertikal)", "three_speaker_split")
        self.layout_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        mf.addRow("Jenis Tata Letak", self.layout_mode_combo)

        split_row = QHBoxLayout()
        self.split_ratio_slider = QSlider(Qt.Orientation.Horizontal)
        self.split_ratio_slider.setRange(20, 80)
        self.split_ratio_lbl = QLabel("40:60")
        self.split_ratio_slider.valueChanged.connect(self._on_ui_mutated)
        split_row.addWidget(self.split_ratio_slider, 1)
        split_row.addWidget(self.split_ratio_lbl)
        mf.addRow("Ukuran Atas vs Bawah", split_row)
        vbox.addWidget(mode_grp)

        tr_grp = QGroupBox("Transisi Antar-Kamera (Saat Potongan Pindah Orang)")
        tf = QFormLayout(tr_grp)
        tf.setSpacing(8)
        self.tr_mode_combo = QComboBox()
        self.tr_mode_combo.addItem("Otomatis (Sesuai Konteks Pembicara)", "auto")
        self.tr_mode_combo.addItem("Manual (Pilih Jenis Transisi)", "fixed")
        self.tr_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        tf.addRow("Mode Transisi", self.tr_mode_combo)

        tr_type_row = QHBoxLayout()
        self.tr_type_combo = QComboBox()
        for tr_val, tr_lbl in TRANSITION_CHOICES:
            self.tr_type_combo.addItem(tr_lbl, tr_val)
        self.tr_type_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.tr_dur_spin = QDoubleSpinBox()
        self.tr_dur_spin.setRange(0.10, 0.60)
        self.tr_dur_spin.setSingleStep(0.05)
        self.tr_dur_spin.setDecimals(2)
        self.tr_dur_spin.setSuffix(" s")
        self.tr_dur_spin.valueChanged.connect(self._on_ui_mutated)
        tr_type_row.addWidget(self.tr_type_combo, 1)
        tr_type_row.addWidget(self.tr_dur_spin)
        tf.addRow("Efek & Durasi", tr_type_row)

        tr_sfx_row = QHBoxLayout()
        self.tr_easing_combo = QComboBox()
        self.tr_easing_combo.addItem("Halus (Ease In-Out)", "ease_in_out")
        self.tr_easing_combo.addItem("Cepat Awal (Ease Out)", "ease_out")
        self.tr_easing_combo.addItem("Konstan (Linear)", "linear")
        self.tr_easing_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.tr_sfx_combo = QComboBox()
        self.tr_sfx_combo.addItem("Tanpa Suara", "none")
        self.tr_sfx_combo.addItem("Whoosh (Wuss)", "whoosh")
        self.tr_sfx_combo.addItem("Swipe (Geser)", "swipe")
        self.tr_sfx_combo.addItem("Pop (Klik)", "pop")
        try:
            from atro.modules.cutter.sfx import list_custom_sfx_names

            for _custom_name in list_custom_sfx_names():
                self.tr_sfx_combo.addItem(f"{_custom_name} (kustom)", _custom_name)
        except Exception:
            pass
        self.tr_sfx_combo.currentIndexChanged.connect(self._on_ui_mutated)
        tr_sfx_row.addWidget(self.tr_easing_combo, 1)
        tr_sfx_row.addWidget(self.tr_sfx_combo, 1)
        tf.addRow("Kurva & Suara SFX", tr_sfx_row)

        tr_vol_row = QHBoxLayout()
        self.tr_sfx_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.tr_sfx_vol_slider.setRange(0, 100)
        self.tr_sfx_vol_lbl = QLabel("35%")
        self.tr_sfx_vol_slider.valueChanged.connect(self._on_ui_mutated)
        tr_vol_row.addWidget(self.tr_sfx_vol_slider, 1)
        tr_vol_row.addWidget(self.tr_sfx_vol_lbl)
        tf.addRow("Volume SFX Transisi", tr_vol_row)
        vbox.addWidget(tr_grp)

        spk_grp = QGroupBox("Fokus Pembicara && Podcast AI")
        sf = QFormLayout(spk_grp)
        sf.setSpacing(8)
        self.focus_strategy_combo = QComboBox()
        self.focus_strategy_combo.addItem("Otomatis (Topik & Reaksi POI)", "auto_topic")
        self.focus_strategy_combo.addItem("Pembicara Aktif Saja", "active_speaker")
        self.focus_strategy_combo.addItem("Manual / Pin Pembicara", "manual")
        self.focus_strategy_combo.currentIndexChanged.connect(self._on_ui_mutated)
        sf.addRow("Strategi Sorotan", self.focus_strategy_combo)

        grp_min_row = QHBoxLayout()
        self.group_mode_combo = QComboBox()
        self.group_mode_combo.addItem("Fokus 1 Orang Saja", "focus_only")
        self.group_mode_combo.addItem("Tampil Semua + Blur saat Ramai", "fit_all_blur")
        self.group_mode_combo.addItem("Split 2 Pembicara", "grid")
        self.group_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.min_shot_spin = QDoubleSpinBox()
        self.min_shot_spin.setRange(0.3, 3.0)
        self.min_shot_spin.setSingleStep(0.1)
        self.min_shot_spin.setDecimals(1)
        self.min_shot_spin.setSuffix(" s")
        self.min_shot_spin.valueChanged.connect(self._on_ui_mutated)
        grp_min_row.addWidget(self.group_mode_combo, 1)
        grp_min_row.addWidget(QLabel("Min Tahan"))
        grp_min_row.addWidget(self.min_shot_spin)
        sf.addRow("Mode Ramai & Durasi", grp_min_row)

        pin_row = QHBoxLayout()
        self.pin_speaker_combo = QComboBox()
        self.pin_speaker_combo.addItem("Bebas (Otomatis Ikut Bicara)", "")
        for k in range(1, 6):
            self.pin_speaker_combo.addItem(f"SPK_{k}", f"SPK_{k}")
        self.pin_speaker_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.speaker_alias_edit = QLineEdit()
        self.speaker_alias_edit.setPlaceholderText("Nama pembicara aktif (misal: Host)")
        alias_apply_btn = QPushButton("Namai")
        alias_apply_btn.setObjectName("SmallAction")
        alias_apply_btn.clicked.connect(self._on_apply_speaker_alias)
        pin_row.addWidget(self.pin_speaker_combo, 1)
        pin_row.addWidget(self.speaker_alias_edit, 1)
        pin_row.addWidget(alias_apply_btn)
        sf.addRow("Pin & Nama Pembicara", pin_row)

        self.interactive_cuts_chk = QCheckBox("Cutaway Zoom Reaksi (Otomatis ke Facecam/Aksi)")
        self.interactive_cuts_chk.setToolTip(
            "Saat aktif, Auto Deteksi Wajah akan menyelipkan cutaway zoom penuh ke facecam (atau gameplay) saat momen reaksi / SFX meme."
        )
        self.interactive_cuts_chk.toggled.connect(self._on_ui_mutated)
        sf.addRow("Cutaway Gaming", self.interactive_cuts_chk)
        vbox.addWidget(spk_grp)

        jc_grp = QGroupBox("Jump-Cut && Ritme Cepat (Saat Export)")
        jcf = QFormLayout(jc_grp)
        jcf.setSpacing(6)
        jc_row = QHBoxLayout()
        self.silence_trim_chk = QCheckBox("Buang Jeda Panjang (Jump-Cut)")
        self.silence_trim_chk.toggled.connect(self._on_ui_mutated)
        self.silence_max_gap_spin = QDoubleSpinBox()
        self.silence_max_gap_spin.setRange(0.10, 2.00)
        self.silence_max_gap_spin.setSingleStep(0.05)
        self.silence_max_gap_spin.setDecimals(2)
        self.silence_max_gap_spin.setSuffix(" s")
        self.silence_max_gap_spin.valueChanged.connect(self._on_ui_mutated)
        self.silence_fillers_chk = QCheckBox("Buang Filler (eee/anu/hmm)")
        self.silence_fillers_chk.toggled.connect(self._on_ui_mutated)
        jc_row.addWidget(self.silence_trim_chk)
        jc_row.addWidget(QLabel("Jeda Maks"))
        jc_row.addWidget(self.silence_max_gap_spin)
        jc_row.addWidget(self.silence_fillers_chk)
        jcf.addRow(jc_row)
        vbox.addWidget(jc_grp)

        self._div_grp = QGroupBox("Garis Pembatas Tengah (Lurus / Miring)")
        df = QFormLayout(self._div_grp)
        df.setSpacing(8)
        self.divider_enabled_chk = QCheckBox("Tampilkan Garis Pembatas Tengah")
        self.divider_enabled_chk.toggled.connect(self._on_ui_mutated)
        df.addRow(self.divider_enabled_chk)

        self.divider_thick_spin = QSpinBox()
        self.divider_thick_spin.setRange(0, 40)
        self.divider_thick_spin.setSuffix(" px")
        self.divider_thick_spin.valueChanged.connect(self._on_ui_mutated)
        df.addRow("Ketebalan Garis", self.divider_thick_spin)

        div_col_row = QHBoxLayout()
        self.divider_color_btn = ColorSwatchButton("#F97316")
        self.divider_color_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.divider_glow_chk = QCheckBox("Efek Cahaya (Glow)")
        self.divider_glow_chk.toggled.connect(self._on_ui_mutated)
        div_col_row.addWidget(self.divider_color_btn)
        div_col_row.addWidget(self.divider_glow_chk)
        df.addRow("Warna Garis", div_col_row)

        ang_row = QHBoxLayout()
        self.divider_angle_slider = QSlider(Qt.Orientation.Horizontal)
        self.divider_angle_slider.setRange(-25, 25)
        self.divider_angle_lbl = QLabel("0°")
        self.divider_angle_slider.valueChanged.connect(self._on_ui_mutated)
        ang_row.addWidget(self.divider_angle_slider, 1)
        ang_row.addWidget(self.divider_angle_lbl)
        df.addRow("Kemiringan (Ala Subathon)", ang_row)
        vbox.addWidget(self._div_grp)

        self._blur_grp = QGroupBox("Pengaturan Bingkai Blur (Mode Streamer)")
        bf = QFormLayout(self._blur_grp)
        bf.setSpacing(8)
        self.blur_aspect_combo = QComboBox()
        self.blur_aspect_combo.addItems(["4:3", "1:1", "16:9"])
        self.blur_aspect_combo.currentIndexChanged.connect(self._on_ui_mutated)
        bf.addRow("Bentuk Kotak Video Tengah", self.blur_aspect_combo)

        blur_row = QHBoxLayout()
        self.blur_strength_slider = QSlider(Qt.Orientation.Horizontal)
        self.blur_strength_slider.setRange(2, 60)
        self.blur_strength_lbl = QLabel("24")
        self.blur_strength_slider.valueChanged.connect(self._on_ui_mutated)
        blur_row.addWidget(self.blur_strength_slider, 1)
        blur_row.addWidget(self.blur_strength_lbl)
        bf.addRow("Tingkat Blur Belakang", blur_row)
        vbox.addWidget(self._blur_grp)

        self._pip_grp = QGroupBox("Bingkai Sudut, Neon && PiP Facecam")
        pf = QFormLayout(self._pip_grp)
        pf.setSpacing(8)
        pip_shape_row = QHBoxLayout()
        self.pip_shape_combo = QComboBox()
        self.pip_shape_combo.addItem("Lingkaran (Circle)", "circle")
        self.pip_shape_combo.addItem("Kotak Membulat", "rounded_rect")
        self.pip_shape_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.pip_pos_combo = QComboBox()
        self.pip_pos_combo.addItem("Kanan Atas", "top_right")
        self.pip_pos_combo.addItem("Kiri Atas", "top_left")
        self.pip_pos_combo.addItem("Kanan Bawah", "bottom_right")
        self.pip_pos_combo.addItem("Kiri Bawah", "bottom_left")
        self.pip_pos_combo.currentIndexChanged.connect(self._on_ui_mutated)
        pip_shape_row.addWidget(self.pip_shape_combo)
        pip_shape_row.addWidget(self.pip_pos_combo)
        pf.addRow("Bentuk & Sudut PiP", pip_shape_row)

        pip_scale_row = QHBoxLayout()
        self.pip_scale_slider = QSlider(Qt.Orientation.Horizontal)
        self.pip_scale_slider.setRange(18, 55)
        self.pip_scale_lbl = QLabel("34%")
        self.pip_scale_slider.valueChanged.connect(self._on_ui_mutated)
        pip_scale_row.addWidget(self.pip_scale_slider, 1)
        pip_scale_row.addWidget(self.pip_scale_lbl)
        pf.addRow("Ukuran Facecam PiP", pip_scale_row)

        frame_row = QHBoxLayout()
        self.frame_corner_spin = QSpinBox()
        self.frame_corner_spin.setRange(0, 120)
        self.frame_corner_spin.setSuffix(" px")
        self.frame_corner_spin.valueChanged.connect(self._on_ui_mutated)
        self.frame_border_w_spin = QSpinBox()
        self.frame_border_w_spin.setRange(0, 24)
        self.frame_border_w_spin.setSuffix(" px")
        self.frame_border_w_spin.valueChanged.connect(self._on_ui_mutated)
        self.frame_border_col_btn = ColorSwatchButton("#F97316")
        self.frame_border_col_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        frame_row.addWidget(QLabel("Radius"))
        frame_row.addWidget(self.frame_corner_spin)
        frame_row.addWidget(QLabel("Garis"))
        frame_row.addWidget(self.frame_border_w_spin)
        frame_row.addWidget(self.frame_border_col_btn)
        pf.addRow("Sudut & Garis Bingkai", frame_row)
        vbox.addWidget(self._pip_grp)

        # Collapsible numeric coordinates for power users (hidden by default for beginners)
        self.manual_crop_coords_chk = QCheckBox("Tampilkan Angka Koordinat Crop Manual (X, Y, Lebar, Tinggi)")
        self.manual_crop_coords_chk.setChecked(False)
        vbox.addWidget(self.manual_crop_coords_chk)

        self.manual_crop_widget = QGroupBox("Koordinat Crop Halus (0.00 - 1.00)")
        self.manual_crop_widget.setVisible(False)
        self.manual_crop_coords_chk.toggled.connect(self.manual_crop_widget.setVisible)
        cf = QFormLayout(self.manual_crop_widget)

        def _make_crop_spins() -> tuple[QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox, QDoubleSpinBox]:
            spins = []
            for lo, hi in ((0.0, 0.95), (0.0, 0.95), (0.05, 1.0), (0.05, 1.0)):
                sp = QDoubleSpinBox()
                sp.setRange(lo, hi)
                sp.setSingleStep(0.02)
                sp.setDecimals(2)
                sp.valueChanged.connect(self._on_crop_spin_changed)
                spins.append(sp)
            return spins[0], spins[1], spins[2], spins[3]

        self.top_x, self.top_y, self.top_w, self.top_h = _make_crop_spins()
        top_grid = QHBoxLayout()
        for sp in (self.top_x, self.top_y, self.top_w, self.top_h):
            top_grid.addWidget(sp)
        cf.addRow("Kotak Atas (X,Y,W,H)", top_grid)

        self.bot_x, self.bot_y, self.bot_w, self.bot_h = _make_crop_spins()
        bot_grid = QHBoxLayout()
        for sp in (self.bot_x, self.bot_y, self.bot_w, self.bot_h):
            bot_grid.addWidget(sp)
        cf.addRow("Kotak Bawah (X,Y,W,H)", bot_grid)
        vbox.addWidget(self.manual_crop_widget)
        vbox.addStretch()
        return w

    def _build_subtitle_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setSpacing(10)

        gallery_grp = QGroupBox("Galeri Preset Gaya Subtitle")
        gg_lay = QGridLayout(gallery_grp)
        gg_lay.setContentsMargins(8, 12, 8, 8)
        gg_lay.setHorizontalSpacing(8)
        gg_lay.setVerticalSpacing(8)

        self._subtitle_preset_cards: dict[str, _SubtitlePresetCard] = {}
        card_short_names = {
            "mrbeast_pill": "Sorot",
            "streamer_kinetic": "Pop",
            "clipper_pop_kuning": "Pop Kuning",
            "hormozi_viral": "Tumpuk",
            "abdaal_minimal": "Minimal",
            "lokaclip_neon": "Neon",
            "mageran_glass": "Glass",
            "gamer_split": "Esports",
            "podcast_editorial": "Editorial",
        }
        ordered_recipes = [
            "mrbeast_pill",
            "streamer_kinetic",
            "hormozi_viral",
            "abdaal_minimal",
            *[k for k in CAPTION_RECIPES if k not in ("mrbeast_pill", "streamer_kinetic", "hormozi_viral", "abdaal_minimal")],
        ]
        for idx, rid in enumerate(ordered_recipes):
            meta = CAPTION_RECIPES.get(rid)
            if meta is None:
                continue
            short_title = card_short_names.get(rid, meta.get("label", rid).split("(")[0].strip())
            card = _SubtitlePresetCard(rid, short_title, meta, parent=gallery_grp)
            card.clicked.connect(self._on_subtitle_card_clicked)
            self._subtitle_preset_cards[rid] = card
            gg_lay.addWidget(card, idx // 2, idx % 2)
        vbox.addWidget(gallery_grp)

        basic_grp = QGroupBox("Teks && Sinkronisasi Subtitle")
        form = QFormLayout(basic_grp)
        form.setSpacing(8)

        self.sub_enabled_chk = QCheckBox("Tampilkan Teks Subtitle Otomatis")
        self.sub_enabled_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.sub_enabled_chk)

        self.recipe_combo = QComboBox()
        for rid, meta in CAPTION_RECIPES.items():
            self.recipe_combo.addItem(meta["label"], rid)
        self.recipe_combo.activated.connect(self._on_caption_recipe_selected)
        form.addRow("Resep Gaya Viral (1-Klik)", self.recipe_combo)

        self.sub_style_combo = QComboBox()
        self.sub_style_combo.addItem("Sorot Per Kata (Karaoke)", "karaoke_highlight")
        self.sub_style_combo.addItem("Cepat 1-2 Kata (Ala Streamer)", "kinetic_1_2")
        self.sub_style_combo.addItem("Kalimat 3-4 Kata (Ala Podcast)", "podcast_3_4")
        self.sub_style_combo.addItem("Teks Polos Tanpa Sorotan", "plain")
        self.sub_style_combo.currentIndexChanged.connect(self._on_ui_mutated)
        form.addRow("Gaya Tampilan Teks", self.sub_style_combo)

        self.sub_offset_spin = QDoubleSpinBox()
        self.sub_offset_spin.setRange(-1.50, 1.50)
        self.sub_offset_spin.setSingleStep(0.05)
        self.sub_offset_spin.setDecimals(2)
        self.sub_offset_spin.setSuffix(" dtk")
        self.sub_offset_spin.setToolTip("Isi angka + (misal +0.15) jika teks muncul terlalu cepat, atau - jika terlambat")
        self.sub_offset_spin.valueChanged.connect(self._on_ui_mutated)
        form.addRow("Geser Waktu Teks (+Tunda / -Maju)", self.sub_offset_spin)

        font_row = QHBoxLayout()
        self.font_combo = QComboBox()
        self.font_combo.setEditable(True)
        defaults = ["Arial Black", "Impact", "Segoe UI", "Montserrat", "Tahoma", "Verdana"]
        try:
            families = sorted(set(defaults + list(QFontDatabase.families())))
        except Exception:
            families = defaults
        self.font_combo.addItems(families)
        self.font_combo.currentTextChanged.connect(lambda _t: self._on_ui_mutated())
        self.font_browse_btn = QPushButton("Pilih File Font...")
        self.font_browse_btn.setObjectName("SmallAction")
        self.font_browse_btn.clicked.connect(self._browse_font_file)
        font_row.addWidget(self.font_combo, 1)
        font_row.addWidget(self.font_browse_btn)
        form.addRow("Jenis Huruf (Font)", font_row)

        self.custom_font_lbl = QLabel("Font bawaan sistem")
        self.custom_font_lbl.setObjectName("MutedText")
        form.addRow("File Font Lokal", self.custom_font_lbl)

        self.sub_size_spin = QSpinBox()
        self.sub_size_spin.setRange(20, 140)
        self.sub_size_spin.setSuffix(" pt")
        self.sub_size_spin.valueChanged.connect(self._on_ui_mutated)
        form.addRow("Ukuran Huruf", self.sub_size_spin)

        self.sub_place_combo = QComboBox()
        self.sub_place_combo.addItem("Di Atas Subjek Bicara (Otomatis)", "above_speaker")
        self.sub_place_combo.addItem("Di Garis Tengah Split", "split_line_center")
        self.sub_place_combo.addItem("Tengah Agak Bawah (Aman)", "bottom_safe")
        self.sub_place_combo.addItem("Di Bagian Atas Layar", "top_safe")
        self.sub_place_combo.addItem("Geser Bebas (Custom X/Y)", "custom")
        self.sub_place_combo.currentIndexChanged.connect(self._on_placement_preset_changed)

        self.sub_above_gap_spin = QSpinBox()
        self.sub_above_gap_spin.setRange(0, 200)
        self.sub_above_gap_spin.setSuffix(" px")
        self.sub_above_gap_spin.setToolTip("Jarak teks di atas kepala pembicara (mode Di Atas Subjek)")
        self.sub_above_gap_spin.valueChanged.connect(self._on_ui_mutated)

        place_row = QHBoxLayout()
        place_row.addWidget(self.sub_place_combo, 1)
        place_row.addWidget(QLabel("Jarak Kepala"))
        place_row.addWidget(self.sub_above_gap_spin)
        form.addRow("Posisi Subtitle", place_row)

        pos_row = QHBoxLayout()
        self.sub_pos_x_spin = QSpinBox()
        self.sub_pos_x_spin.setRange(60, 1020)
        self.sub_pos_x_spin.valueChanged.connect(self._on_ui_mutated)
        self.sub_pos_y_spin = QSpinBox()
        self.sub_pos_y_spin.setRange(120, 1840)
        self.sub_pos_y_spin.valueChanged.connect(self._on_ui_mutated)
        pos_row.addWidget(QLabel("Kiri-Kanan (X)"))
        pos_row.addWidget(self.sub_pos_x_spin)
        pos_row.addWidget(QLabel("Atas-Bawah (Y)"))
        pos_row.addWidget(self.sub_pos_y_spin)
        form.addRow("Koordinat Teks", pos_row)
        vbox.addWidget(basic_grp)

        style_grp = QGroupBox("Warna, Garis Tepi && Animasi")
        sf = QFormLayout(style_grp)
        sf.setSpacing(8)

        col_row = QHBoxLayout()
        self.sub_primary_btn = ColorSwatchButton("#FFFFFF")
        self.sub_primary_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.sub_highlight_btn = ColorSwatchButton("#FACC15")
        self.sub_highlight_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.sub_outline_btn = ColorSwatchButton("#000000")
        self.sub_outline_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        col_row.addWidget(self.sub_primary_btn)
        col_row.addWidget(self.sub_highlight_btn)
        col_row.addWidget(self.sub_outline_btn)
        sf.addRow("Warna Utama / Kata Aktif / Tepi", col_row)

        stroke_row = QHBoxLayout()
        self.sub_outline_w_spin = QDoubleSpinBox()
        self.sub_outline_w_spin.setRange(0.0, 20.0)
        self.sub_outline_w_spin.setSingleStep(0.5)
        self.sub_outline_w_spin.valueChanged.connect(self._on_ui_mutated)
        self.sub_shadow_spin = QDoubleSpinBox()
        self.sub_shadow_spin.setRange(0.0, 15.0)
        self.sub_shadow_spin.setSingleStep(0.5)
        self.sub_shadow_spin.valueChanged.connect(self._on_ui_mutated)
        self.sub_glow_spin = QDoubleSpinBox()
        self.sub_glow_spin.setRange(0.0, 15.0)
        self.sub_glow_spin.setSingleStep(0.5)
        self.sub_glow_spin.valueChanged.connect(self._on_ui_mutated)
        stroke_row.addWidget(QLabel("Tebal Tepi"))
        stroke_row.addWidget(self.sub_outline_w_spin)
        stroke_row.addWidget(QLabel("Bayangan"))
        stroke_row.addWidget(self.sub_shadow_spin)
        stroke_row.addWidget(QLabel("Glow"))
        stroke_row.addWidget(self.sub_glow_spin)
        sf.addRow("Ketebalan & Efek", stroke_row)

        anim_row = QHBoxLayout()
        self.sub_anim_combo = QComboBox()
        self.sub_anim_combo.addItems(["pop", "scale", "karaoke", "none"])
        self.sub_anim_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.sub_active_scale_spin = QDoubleSpinBox()
        self.sub_active_scale_spin.setRange(1.00, 1.80)
        self.sub_active_scale_spin.setSingleStep(0.05)
        self.sub_active_scale_spin.setDecimals(2)
        self.sub_active_scale_spin.setSuffix("x")
        self.sub_active_scale_spin.setToolTip("Skala pembesaran kata aktif saat diucapkan (contoh 1.38x untuk gaya pop viral).")
        self.sub_active_scale_spin.valueChanged.connect(self._on_ui_mutated)
        self.sub_upper_chk = QCheckBox("HURUF BESAR")
        self.sub_upper_chk.toggled.connect(self._on_ui_mutated)
        self.sub_max_words_spin = QSpinBox()
        self.sub_max_words_spin.setRange(1, 8)
        self.sub_max_words_spin.valueChanged.connect(self._on_ui_mutated)
        anim_row.addWidget(self.sub_anim_combo)
        anim_row.addWidget(QLabel("Pop"))
        anim_row.addWidget(self.sub_active_scale_spin)
        anim_row.addWidget(self.sub_upper_chk)
        anim_row.addWidget(QLabel("Max Kata"))
        anim_row.addWidget(self.sub_max_words_spin)
        sf.addRow("Gerakan & Baris", anim_row)

        pill_row = QHBoxLayout()
        self.sub_bg_mode_combo = QComboBox()
        self.sub_bg_mode_combo.addItem("Tanpa Kotak Latar", "none")
        self.sub_bg_mode_combo.addItem("Kapsul Kata Aktif (MrBeast Pill)", "active_word_pill")
        self.sub_bg_mode_combo.addItem("Bar Kaca 1 Baris (Mageran Glass)", "full_line_box")
        self.sub_bg_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.sub_pill_col_btn = ColorSwatchButton("#F97316")
        self.sub_pill_col_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.sub_pill_radius_spin = QSpinBox()
        self.sub_pill_radius_spin.setRange(0, 48)
        self.sub_pill_radius_spin.setSuffix(" px")
        self.sub_pill_radius_spin.valueChanged.connect(self._on_ui_mutated)
        pill_row.addWidget(self.sub_bg_mode_combo, 1)
        pill_row.addWidget(self.sub_pill_col_btn)
        pill_row.addWidget(self.sub_pill_radius_spin)
        sf.addRow("Latar Kapsul / Kotak", pill_row)

        viral_fx_row = QHBoxLayout()
        self.sub_dual_kw_chk = QCheckBox("Dual Keyword (Hormozi)")
        self.sub_dual_kw_chk.toggled.connect(self._on_ui_mutated)
        self.sub_sec_col_btn = ColorSwatchButton("#22C55E")
        self.sub_sec_col_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.sub_auto_emoji_chk = QCheckBox("Auto Emoji 🔥")
        self.sub_auto_emoji_chk.toggled.connect(self._on_ui_mutated)
        viral_fx_row.addWidget(self.sub_dual_kw_chk)
        viral_fx_row.addWidget(self.sub_sec_col_btn)
        viral_fx_row.addWidget(self.sub_auto_emoji_chk)
        sf.addRow("Efek Teks Kekinian", viral_fx_row)

        spk_row = QHBoxLayout()
        self.multi_speaker_chk = QCheckBox("Bedakan Warna Pembicara")
        self.multi_speaker_chk.toggled.connect(self._on_ui_mutated)
        self.spk2_hl_btn = ColorSwatchButton("#38BDF8")
        self.spk2_hl_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        self.action_col_btn = ColorSwatchButton("#F97316")
        self.action_col_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        spk_row.addWidget(self.multi_speaker_chk)
        spk_row.addWidget(QLabel("Pembicara 2:"))
        spk_row.addWidget(self.spk2_hl_btn)
        spk_row.addWidget(QLabel("Kata Aksi:"))
        spk_row.addWidget(self.action_col_btn)
        sf.addRow("Multi-Speaker & *LAUGHS*", spk_row)

        fn_row = QHBoxLayout()
        self.footnote_chk = QCheckBox("Tampilkan Catatan")
        self.footnote_chk.toggled.connect(self._on_ui_mutated)
        self.footnote_input = QLineEdit()
        self.footnote_input.setPlaceholderText("Catatan kecil di bawah subtitle (opsional)...")
        self.footnote_input.textChanged.connect(lambda _t: self._on_ui_mutated())
        fn_row.addWidget(self.footnote_chk)
        fn_row.addWidget(self.footnote_input, 1)
        sf.addRow("Catatan Tambahan", fn_row)
        vbox.addWidget(style_grp)
        vbox.addStretch()
        return w

    def _build_overlay_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setSpacing(10)

        # 1. Opening Caption / Hook Title & Opening Voiceover
        hook_grp = QGroupBox("Caption && Judul Awal Video (Sebelum Klip)")
        hf = QFormLayout(hook_grp)
        hf.setSpacing(8)
        self.hook_enabled_chk = QCheckBox("Tampilkan Caption / Judul di Awal Video")
        self.hook_enabled_chk.toggled.connect(self._on_hook_visual_mutated)
        hf.addRow(self.hook_enabled_chk)

        self.hook_tts_mode_combo = QComboBox()
        self.hook_tts_mode_combo.addItem(
            "Pakai Suara Pembaca Caption (Di Awal Sebelum Klip Mulai)",
            True,
        )
        self.hook_tts_mode_combo.addItem(
            "Tanpa Suara (Teks Caption Awal Saja)",
            False,
        )
        self.hook_tts_mode_combo.currentIndexChanged.connect(self._on_hook_tts_mode_changed)
        hf.addRow("Suara Pembaca Awal", self.hook_tts_mode_combo)

        self.hook_intro_mode_combo = QComboBox()
        self.hook_intro_mode_combo.addItem("Bekukan Frame Awal Jernih (Tanpa Blur)", "freeze_clear")
        self.hook_intro_mode_combo.addItem("Bekukan Frame Awal + Zoom Halus", "freeze_zoom")
        self.hook_intro_mode_combo.addItem("Bekukan Frame Awal Blur + Gelap", "freeze_blur")
        self.hook_intro_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        hf.addRow("Tampilan Latar Intro", self.hook_intro_mode_combo)

        self.hook_intro_info_lbl = QLabel("")
        self.hook_intro_info_lbl.setObjectName("MutedText")
        self.hook_intro_info_lbl.setWordWrap(True)
        hf.addRow("", self.hook_intro_info_lbl)

        self.hook_design_combo = QComboBox()
        for sid, smeta in HOOK_STYLE_RECIPES.items():
            self.hook_design_combo.addItem(smeta["label"], sid)
        self.hook_design_combo.currentIndexChanged.connect(self._on_hook_design_combo_changed)
        hf.addRow("Desain Caption Awal", self.hook_design_combo)

        # Visual Miniature Gallery of all 13 Hook Caption Designs
        gallery_scroll = QScrollArea()
        gallery_scroll.setWidgetResizable(True)
        gallery_scroll.setFixedHeight(210)
        gallery_scroll.setFrameShape(QFrame.Shape.NoFrame)
        gal_host = QWidget()
        gal_grid = QGridLayout(gal_host)
        gal_grid.setContentsMargins(2, 2, 2, 2)
        gal_grid.setSpacing(6)
        self._hook_design_cards: dict[str, QPushButton] = {}
        for idx_s, (sid, smeta) in enumerate(HOOK_STYLE_RECIPES.items()):
            card_btn = QPushButton()
            card_btn.setCheckable(True)
            card_btn.setToolTip(f"{smeta['label']}\n{smeta['description']}")
            card_btn.setFixedHeight(86)
            card_btn.setStyleSheet(
                "QPushButton { text-align: center; border: 1.5px solid #3F3F46; border-radius: 10px; padding: 3px; background: #18181B; }"
                "QPushButton:checked { border: 2.5px solid #FACC15; background: #27272A; }"
                "QPushButton:hover { border-color: #F97316; }"
            )
            try:
                qimg = render_hook_style_thumbnail_qimage(sid, width=190, height=74)
                card_btn.setIcon(QIcon(QPixmap.fromImage(qimg)))
                card_btn.setIconSize(QSize(176, 70))
            except Exception:
                card_btn.setText(smeta["label"][:18])
            card_btn.clicked.connect(lambda _c=False, s=sid: self._select_hook_design(s))
            self._hook_design_cards[sid] = card_btn
            gal_grid.addWidget(card_btn, idx_s // 2, idx_s % 2)
        gallery_scroll.setWidget(gal_host)
        hf.addRow("Galeri Gaya Awal", gallery_scroll)

        self.hook_text_edit = HookTextEdit()
        self.hook_text_edit.textChanged.connect(self._on_hook_visual_mutated)
        hf.addRow("Teks Caption Awal", self.hook_text_edit)

        hook_tools_row = QHBoxLayout()
        hook_from_title_btn = QPushButton("Ambil Judul Klip")
        hook_from_title_btn.setObjectName("SmallAction")
        hook_from_title_btn.clicked.connect(self._fill_hook_from_clip_title)
        hook_wrap_btn = QPushButton("Rapikan 2-3 Baris")
        hook_wrap_btn.setObjectName("SmallAction")
        hook_wrap_btn.clicked.connect(self._auto_wrap_hook_lines)
        self.hook_test_tts_btn = QPushButton("Dengar Suara Caption")
        self.hook_test_tts_btn.setObjectName("SmallAction")
        self.hook_test_tts_btn.clicked.connect(self._preview_hook_tts_audio)
        hook_tools_row.addWidget(hook_from_title_btn)
        hook_tools_row.addWidget(hook_wrap_btn)
        hook_tools_row.addWidget(self.hook_test_tts_btn)
        hook_tools_row.addStretch()
        hf.addRow("Aksi Cepat", hook_tools_row)

        h_typo_row = QHBoxLayout()
        self.hook_font_combo = QComboBox()
        self.hook_font_combo.setEditable(True)
        for fname in (
            "Impact",
            "Arial Black",
            "Segoe UI Black",
            "Bahnschrift",
            "Georgia",
            "Corbel",
            "Segoe UI",
        ):
            self.hook_font_combo.addItem(fname)
        self.hook_font_combo.currentTextChanged.connect(self._on_hook_visual_mutated)
        self.hook_italic_chk = QCheckBox("Miring")
        self.hook_italic_chk.toggled.connect(self._on_hook_visual_mutated)
        self.hook_upper_chk = QCheckBox("KAPITAL")
        self.hook_upper_chk.toggled.connect(self._on_hook_visual_mutated)
        h_typo_row.addWidget(self.hook_font_combo, 1)
        h_typo_row.addWidget(self.hook_italic_chk)
        h_typo_row.addWidget(self.hook_upper_chk)
        hf.addRow("Font & Gaya", h_typo_row)

        h_time_row = QHBoxLayout()
        self.hook_size_spin = QSpinBox()
        self.hook_size_spin.setRange(14, 160)
        self.hook_size_spin.setSuffix(" pt")
        self.hook_size_spin.valueChanged.connect(self._on_hook_visual_mutated)
        self.hook_y_spin = QSpinBox()
        self.hook_y_spin.setRange(60, 1750)
        self.hook_y_spin.valueChanged.connect(self._on_hook_visual_mutated)
        h_pos_atas_btn = QPushButton("Atas")
        h_pos_atas_btn.setObjectName("SmallAction")
        h_pos_atas_btn.clicked.connect(lambda: self._set_hook_pos_y(300))
        h_pos_tengah_btn = QPushButton("Tengah")
        h_pos_tengah_btn.setObjectName("SmallAction")
        h_pos_tengah_btn.clicked.connect(lambda: self._set_hook_pos_y(920))
        h_pos_bawah_btn = QPushButton("Bawah")
        h_pos_bawah_btn.setObjectName("SmallAction")
        h_pos_bawah_btn.clicked.connect(lambda: self._set_hook_pos_y(1420))
        h_time_row.addWidget(QLabel("Ukuran"))
        h_time_row.addWidget(self.hook_size_spin)
        h_time_row.addWidget(QLabel("Y"))
        h_time_row.addWidget(self.hook_y_spin)
        h_time_row.addWidget(h_pos_atas_btn)
        h_time_row.addWidget(h_pos_tengah_btn)
        h_time_row.addWidget(h_pos_bawah_btn)
        hf.addRow("Ukuran & Posisi", h_time_row)

        h_col_row = QHBoxLayout()
        self.hook_txt_btn = ColorSwatchButton("#FFE600")
        self.hook_txt_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_sec_txt_btn = ColorSwatchButton("#FFFFFF")
        self.hook_sec_txt_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_acc_btn = ColorSwatchButton("#FACC15")
        self.hook_acc_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_bg_btn = ColorSwatchButton("#E617110F")
        self.hook_bg_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        h_col_row.addWidget(QLabel("Isi"))
        h_col_row.addWidget(self.hook_txt_btn)
        h_col_row.addWidget(QLabel("Baris 1"))
        h_col_row.addWidget(self.hook_sec_txt_btn)
        h_col_row.addWidget(QLabel("Aksen"))
        h_col_row.addWidget(self.hook_acc_btn)
        h_col_row.addWidget(QLabel("Latar"))
        h_col_row.addWidget(self.hook_bg_btn)
        hf.addRow("Warna Teks/Latar", h_col_row)

        h_fx_row = QHBoxLayout()
        self.hook_outline_btn = ColorSwatchButton("#000000")
        self.hook_outline_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_outline_w_spin = QDoubleSpinBox()
        self.hook_outline_w_spin.setRange(0.0, 28.0)
        self.hook_outline_w_spin.setSingleStep(0.5)
        self.hook_outline_w_spin.setDecimals(1)
        self.hook_outline_w_spin.valueChanged.connect(self._on_hook_visual_mutated)
        self.hook_shadow_btn = ColorSwatchButton("#5B21B6")
        self.hook_shadow_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_shadow_depth_spin = QDoubleSpinBox()
        self.hook_shadow_depth_spin.setRange(0.0, 32.0)
        self.hook_shadow_depth_spin.setSingleStep(0.5)
        self.hook_shadow_depth_spin.setDecimals(1)
        self.hook_shadow_depth_spin.valueChanged.connect(self._on_hook_visual_mutated)
        h_fx_row.addWidget(QLabel("Outline"))
        h_fx_row.addWidget(self.hook_outline_btn)
        h_fx_row.addWidget(self.hook_outline_w_spin)
        h_fx_row.addWidget(QLabel("3D/Glow"))
        h_fx_row.addWidget(self.hook_shadow_btn)
        h_fx_row.addWidget(self.hook_shadow_depth_spin)
        hf.addRow("Outline & 3D", h_fx_row)

        h_stk_row = QHBoxLayout()
        self.hook_sticker_btn = ColorSwatchButton("#FFFFFF")
        self.hook_sticker_btn.color_changed.connect(lambda _c: self._on_hook_visual_mutated())
        self.hook_sticker_w_spin = QDoubleSpinBox()
        self.hook_sticker_w_spin.setRange(0.0, 28.0)
        self.hook_sticker_w_spin.setSingleStep(0.5)
        self.hook_sticker_w_spin.setDecimals(1)
        self.hook_sticker_w_spin.valueChanged.connect(self._on_hook_visual_mutated)
        self.hook_eyebrow_edit = QLineEdit()
        self.hook_eyebrow_edit.setPlaceholderText("HOT TOPIC (Breaking)")
        self.hook_eyebrow_edit.textChanged.connect(lambda _t: self._on_hook_visual_mutated())
        h_stk_row.addWidget(QLabel("Tepi Stiker"))
        h_stk_row.addWidget(self.hook_sticker_btn)
        h_stk_row.addWidget(self.hook_sticker_w_spin)
        h_stk_row.addWidget(QLabel("Label"))
        h_stk_row.addWidget(self.hook_eyebrow_edit, 1)
        hf.addRow("Stiker & Badge", h_stk_row)

        h_tr_row = QHBoxLayout()
        self.hook_match_tts_chk = QCheckBox("Durasi ikuti suara")
        self.hook_match_tts_chk.toggled.connect(self._on_ui_mutated)
        self.hook_dur_spin = QDoubleSpinBox()
        self.hook_dur_spin.setRange(0.5, 12.0)
        self.hook_dur_spin.setSingleStep(0.2)
        self.hook_dur_spin.setSuffix(" s")
        self.hook_dur_spin.valueChanged.connect(self._on_hook_visual_mutated)
        self.hook_tr_in_combo = QComboBox()
        self.hook_tr_in_combo.addItems(["fade", "slide", "zoom", "whip", "none"])
        self.hook_tr_in_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.hook_tr_out_combo = QComboBox()
        self.hook_tr_out_combo.addItems(["fade", "slide", "zoom", "whip", "none"])
        self.hook_tr_out_combo.currentIndexChanged.connect(self._on_ui_mutated)
        h_tr_row.addWidget(self.hook_match_tts_chk)
        h_tr_row.addWidget(self.hook_dur_spin)
        h_tr_row.addWidget(QLabel("Masuk"))
        h_tr_row.addWidget(self.hook_tr_in_combo)
        h_tr_row.addWidget(QLabel("Keluar"))
        h_tr_row.addWidget(self.hook_tr_out_combo)
        hf.addRow("Durasi & Transisi", h_tr_row)
        vbox.addWidget(hook_grp)

        # 2. Viewer Comment Bubbles (Twitch/Stream)
        cb_grp = QGroupBox("Viewer Comment Bubbles (Twitch/Stream)")
        cbf = QVBoxLayout(cb_grp)
        cb_top = QHBoxLayout()
        self.cb_list = QListWidget()
        self.cb_list.setMaximumHeight(90)
        self.cb_list.currentRowChanged.connect(self._on_bubble_selected)
        cb_btns = QVBoxLayout()
        self.cb_add_btn = QPushButton("+ Tambah")
        self.cb_add_btn.setObjectName("SmallAction")
        self.cb_add_btn.clicked.connect(self._add_comment_bubble)
        self.cb_del_btn = QPushButton("Hapus")
        self.cb_del_btn.setObjectName("SmallAction")
        self.cb_del_btn.clicked.connect(self._remove_comment_bubble)
        cb_btns.addWidget(self.cb_add_btn)
        cb_btns.addWidget(self.cb_del_btn)
        cb_btns.addStretch()
        cb_top.addWidget(self.cb_list, 1)
        cb_top.addLayout(cb_btns)
        cbf.addLayout(cb_top)

        cb_form = QFormLayout()
        self.cb_enabled_chk = QCheckBox("Bubble Aktif")
        self.cb_enabled_chk.toggled.connect(self._on_bubble_fields_changed)
        cb_form.addRow(self.cb_enabled_chk)

        cb_user_row = QHBoxLayout()
        self.cb_label_edit = QLineEdit("viewers:")
        self.cb_label_edit.textChanged.connect(lambda _t: self._on_bubble_fields_changed())
        self.cb_user_edit = QLineEdit("twitch_viewer")
        self.cb_user_edit.textChanged.connect(lambda _t: self._on_bubble_fields_changed())
        cb_user_row.addWidget(self.cb_label_edit)
        cb_user_row.addWidget(self.cb_user_edit)
        cb_form.addRow("Label / Nama", cb_user_row)

        self.cb_text_edit = QLineEdit()
        self.cb_text_edit.textChanged.connect(lambda _t: self._on_bubble_fields_changed())
        cb_form.addRow("Teks Komentar", self.cb_text_edit)

        cb_t_row = QHBoxLayout()
        self.cb_start_spin = QDoubleSpinBox()
        self.cb_start_spin.setRange(0.0, 600.0)
        self.cb_start_spin.setSingleStep(0.2)
        self.cb_start_spin.valueChanged.connect(self._on_bubble_fields_changed)
        self.cb_end_spin = QDoubleSpinBox()
        self.cb_end_spin.setRange(0.2, 600.0)
        self.cb_end_spin.setSingleStep(0.2)
        self.cb_end_spin.valueChanged.connect(self._on_bubble_fields_changed)
        self.cb_y_spin = QSpinBox()
        self.cb_y_spin.setRange(80, 1800)
        self.cb_y_spin.valueChanged.connect(self._on_bubble_fields_changed)
        cb_t_row.addWidget(QLabel("Mulai"))
        cb_t_row.addWidget(self.cb_start_spin)
        cb_t_row.addWidget(QLabel("Selesai"))
        cb_t_row.addWidget(self.cb_end_spin)
        cb_t_row.addWidget(QLabel("Y"))
        cb_t_row.addWidget(self.cb_y_spin)
        cb_form.addRow("Waktu & Y", cb_t_row)

        cb_av_row = QHBoxLayout()
        self.cb_av_col_btn = ColorSwatchButton("#9146FF")
        self.cb_av_col_btn.color_changed.connect(lambda _c: self._on_bubble_fields_changed())
        self.cb_av_btn = QPushButton("Avatar...")
        self.cb_av_btn.setObjectName("SmallAction")
        self.cb_av_btn.clicked.connect(self._browse_bubble_avatar)
        cb_av_row.addWidget(self.cb_av_col_btn)
        cb_av_row.addWidget(self.cb_av_btn)
        cb_form.addRow("Avatar", cb_av_row)
        cbf.addLayout(cb_form)
        vbox.addWidget(cb_grp)

        # 3. Watermark / Channel Logo / Source Credit / Share CTA
        wm_grp = QGroupBox("Watermark, Kredit Sumber && CTA Share")
        wmf = QFormLayout(wm_grp)
        wm_chk_row = QHBoxLayout()
        self.wm_enabled_chk = QCheckBox("Tampilkan Watermark")
        self.wm_enabled_chk.toggled.connect(self._on_ui_mutated)
        self.wm_circle_chk = QCheckBox("Crop Bulat")
        self.wm_circle_chk.toggled.connect(self._on_ui_mutated)
        wm_chk_row.addWidget(self.wm_enabled_chk)
        wm_chk_row.addWidget(self.wm_circle_chk)
        wm_chk_row.addStretch()
        wmf.addRow(wm_chk_row)

        wm_txt_row = QHBoxLayout()
        self.wm_text_edit = QLineEdit("@ATRO")
        self.wm_text_edit.textChanged.connect(lambda _t: self._on_ui_mutated())
        self.wm_logo_btn = QPushButton("Logo PNG...")
        self.wm_logo_btn.setObjectName("SmallAction")
        self.wm_logo_btn.clicked.connect(self._browse_watermark_logo)
        self.wm_clear_logo_btn = QPushButton("Reset")
        self.wm_clear_logo_btn.setObjectName("SmallAction")
        self.wm_clear_logo_btn.clicked.connect(self._clear_watermark_logo)
        wm_txt_row.addWidget(self.wm_text_edit, 1)
        wm_txt_row.addWidget(self.wm_logo_btn)
        wm_txt_row.addWidget(self.wm_clear_logo_btn)
        wmf.addRow("Teks / Logo", wm_txt_row)

        wm_pos_row = QHBoxLayout()
        self.wm_pos_combo = QComboBox()
        for val, lbl in (
            ("top_right", "Kanan Atas"),
            ("top_left", "Kiri Atas"),
            ("bottom_right", "Kanan Bawah"),
            ("bottom_left", "Kiri Bawah"),
            ("center_split", "Tengah"),
        ):
            self.wm_pos_combo.addItem(lbl, val)
        self.wm_pos_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.wm_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self.wm_opacity_slider.setRange(5, 100)
        self.wm_opacity_slider.valueChanged.connect(self._on_ui_mutated)
        wm_pos_row.addWidget(self.wm_pos_combo)
        wm_pos_row.addWidget(QLabel("Opacity"))
        wm_pos_row.addWidget(self.wm_opacity_slider, 1)
        wmf.addRow("Posisi & Opacity", wm_pos_row)

        sc_row = QHBoxLayout()
        self.source_credit_chk = QCheckBox("Kredit Sumber")
        self.source_credit_chk.toggled.connect(self._on_ui_mutated)
        self.source_credit_edit = QLineEdit()
        self.source_credit_edit.setPlaceholderText("YT NAMA CHANNEL - ACARA")
        self.source_credit_edit.textChanged.connect(lambda _t: self._on_ui_mutated())
        self.share_cta_chk = QCheckBox("Pil CTA Share")
        self.share_cta_chk.toggled.connect(self._on_ui_mutated)
        sc_row.addWidget(self.source_credit_chk)
        sc_row.addWidget(self.source_credit_edit, 1)
        sc_row.addWidget(self.share_cta_chk)
        wmf.addRow("Kredit & CTA", sc_row)
        vbox.addWidget(wm_grp)

        # 4. Climax Effects
        cl_grp = QGroupBox("Efek Klimaks && Warna")
        clf = QFormLayout(cl_grp)
        cl_chk_row = QHBoxLayout()
        self.climax_contrast_chk = QCheckBox("Subtle Contrast Boost")
        self.climax_contrast_chk.toggled.connect(self._on_ui_mutated)
        self.climax_pbar_chk = QCheckBox("Progress Bar")
        self.climax_pbar_chk.toggled.connect(self._on_ui_mutated)
        self.climax_pbar_col_btn = ColorSwatchButton("#FACC15")
        self.climax_pbar_col_btn.color_changed.connect(lambda _c: self._on_ui_mutated())
        cl_chk_row.addWidget(self.climax_contrast_chk)
        cl_chk_row.addWidget(self.climax_pbar_chk)
        cl_chk_row.addWidget(self.climax_pbar_col_btn)
        clf.addRow(cl_chk_row)

        zp_row = QHBoxLayout()
        self.zoom_punch_chk = QCheckBox("Zoom Punch")
        self.zoom_punch_chk.toggled.connect(self._on_ui_mutated)
        self.zoom_start_spin = QDoubleSpinBox()
        self.zoom_start_spin.setRange(0.0, 600.0)
        self.zoom_start_spin.setSingleStep(0.5)
        self.zoom_start_spin.setSuffix(" s")
        self.zoom_start_spin.valueChanged.connect(self._on_ui_mutated)
        self.zoom_factor_spin = QDoubleSpinBox()
        self.zoom_factor_spin.setRange(1.02, 1.40)
        self.zoom_factor_spin.setSingleStep(0.02)
        self.zoom_factor_spin.setSuffix("x")
        self.zoom_factor_spin.valueChanged.connect(self._on_ui_mutated)
        self.zoom_repeat_spin = QDoubleSpinBox()
        self.zoom_repeat_spin.setRange(0.0, 30.0)
        self.zoom_repeat_spin.setSingleStep(0.5)
        self.zoom_repeat_spin.setDecimals(1)
        self.zoom_repeat_spin.setSpecialValueText("1x saja")
        self.zoom_repeat_spin.setSuffix(" s")
        self.zoom_repeat_spin.setToolTip("0 = 1x saja; >0 = ulangi zoom punch setiap N detik")
        self.zoom_repeat_spin.valueChanged.connect(self._on_ui_mutated)
        zp_row.addWidget(self.zoom_punch_chk)
        zp_row.addWidget(QLabel("Mulai"))
        zp_row.addWidget(self.zoom_start_spin)
        zp_row.addWidget(QLabel("Zoom"))
        zp_row.addWidget(self.zoom_factor_spin)
        zp_row.addWidget(QLabel("Ulang"))
        zp_row.addWidget(self.zoom_repeat_spin)
        clf.addRow("Zoom Klimaks", zp_row)

        zp_cfg_row = QHBoxLayout()
        self.zoom_curve_combo = QComboBox()
        self.zoom_curve_combo.addItem("Loncat Instan (Step)", "step")
        self.zoom_curve_combo.addItem("Mulus In-Out (Gaming)", "smooth_in_out")
        self.zoom_curve_combo.addItem("Snap Cepat + Mundur", "snap_out")
        self.zoom_curve_combo.currentIndexChanged.connect(self._on_ui_mutated)

        self.zoom_target_combo = QComboBox()
        self.zoom_target_combo.addItem("Tengah Kanvas", "center")
        self.zoom_target_combo.addItem("Auto Konteks (SFX/Reaksi)", "auto_context")
        self.zoom_target_combo.addItem("Fokus Facecam", "facecam")
        self.zoom_target_combo.addItem("Fokus Gameplay", "gameplay")
        self.zoom_target_combo.currentIndexChanged.connect(self._on_ui_mutated)

        self.zoom_sync_sfx_chk = QCheckBox("Sinkron SFX")
        self.zoom_sync_sfx_chk.setToolTip(
            "Otomatis jalankan zoom in-out tepat saat SFX meme / beat reaksi berbunyi."
        )
        self.zoom_sync_sfx_chk.toggled.connect(self._on_ui_mutated)

        zp_cfg_row.addWidget(QLabel("Kurva"))
        zp_cfg_row.addWidget(self.zoom_curve_combo, 1)
        zp_cfg_row.addWidget(QLabel("Target"))
        zp_cfg_row.addWidget(self.zoom_target_combo, 1)
        zp_cfg_row.addWidget(self.zoom_sync_sfx_chk)
        clf.addRow("Zoom Interaktif", zp_cfg_row)

        hdr_row = QHBoxLayout()
        self.vignette_chk = QCheckBox("Vignette Gelap Sinematik")
        self.vignette_chk.toggled.connect(self._on_ui_mutated)
        self.topic_hdr_chk = QCheckBox("Label Topik Atas")
        self.topic_hdr_chk.toggled.connect(self._on_ui_mutated)
        self.topic_hdr_edit = QLineEdit()
        self.topic_hdr_edit.setPlaceholderText("Contoh: CARA CEPAT NAIK LEVEL")
        self.topic_hdr_edit.textChanged.connect(lambda _t: self._on_ui_mutated())
        hdr_row.addWidget(self.vignette_chk)
        hdr_row.addWidget(self.topic_hdr_chk)
        hdr_row.addWidget(self.topic_hdr_edit, 1)
        clf.addRow("Suasana & Label Atas", hdr_row)
        vbox.addWidget(cl_grp)

        # 5. Auto Social Copywriting & Viral Hashtags
        social_grp = QGroupBox("Auto Caption && Hashtag Viral (TikTok / Reels / Shorts)")
        sl = QVBoxLayout(social_grp)
        sl.setSpacing(6)
        self.social_caption_edit = QPlainTextEdit()
        self.social_caption_edit.setMaximumHeight(105)
        self.social_caption_edit.setPlaceholderText("Caption media sosial & hashtag otomatis siap tempel...")
        sl.addWidget(self.social_caption_edit)
        social_btns = QHBoxLayout()
        self.regen_social_btn = QPushButton("Buat Ulang Caption")
        self.regen_social_btn.setObjectName("SmallAction")
        self.regen_social_btn.clicked.connect(self._refresh_social_copywriting)
        self.copy_social_btn = QPushButton("Salin Caption && Hashtag")
        self.copy_social_btn.setObjectName("SmallAction")
        self.copy_social_btn.clicked.connect(self._copy_social_caption)
        social_btns.addWidget(self.regen_social_btn)
        social_btns.addWidget(self.copy_social_btn)
        social_btns.addStretch()
        sl.addLayout(social_btns)
        vbox.addWidget(social_grp)

        vbox.addStretch()
        return w

    def _build_audio_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)
        form.setSpacing(10)

        self.bgm_enabled_chk = QCheckBox("Aktifkan Backsound Lokal")
        self.bgm_enabled_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.bgm_enabled_chk)

        dir_row = QHBoxLayout()
        self.bgm_dir_edit = QLineEdit()
        self.bgm_dir_edit.setReadOnly(True)
        self.bgm_dir_btn = QPushButton("Folder BGM...")
        self.bgm_dir_btn.setObjectName("SmallAction")
        self.bgm_dir_btn.clicked.connect(self._browse_bgm_folder)
        dir_row.addWidget(self.bgm_dir_edit, 1)
        dir_row.addWidget(self.bgm_dir_btn)
        form.addRow("Folder Backsound", dir_row)

        self.bgm_mode_combo = QComboBox()
        self.bgm_mode_combo.addItem("Rotasi Otomatis", "rotate")
        self.bgm_mode_combo.addItem("Acak (Random)", "random")
        self.bgm_mode_combo.addItem("Pilih Track Manual", "manual")
        self.bgm_mode_combo.currentIndexChanged.connect(self._on_ui_mutated)
        form.addRow("Mode Pilih Track", self.bgm_mode_combo)

        track_row = QHBoxLayout()
        self.bgm_track_combo = QComboBox()
        self.bgm_track_combo.currentIndexChanged.connect(self._on_ui_mutated)
        self.bgm_random_pick_btn = QPushButton("Acak Track")
        self.bgm_random_pick_btn.setObjectName("SmallAction")
        self.bgm_random_pick_btn.clicked.connect(self._pick_random_bgm_track)
        track_row.addWidget(self.bgm_track_combo, 1)
        track_row.addWidget(self.bgm_random_pick_btn)
        form.addRow("Track Backsound", track_row)

        vol_row = QHBoxLayout()
        self.bgm_vol_slider = QSlider(Qt.Orientation.Horizontal)
        self.bgm_vol_slider.setRange(0, 100)
        self.bgm_vol_lbl = QLabel("14%")
        self.bgm_vol_slider.valueChanged.connect(self._on_ui_mutated)
        vol_row.addWidget(self.bgm_vol_slider, 1)
        vol_row.addWidget(self.bgm_vol_lbl)
        form.addRow("Volume Backsound", vol_row)

        self.audio_ducking_chk = QCheckBox("Audio Ducking (BGM mengecil saat suara bicara)")
        self.audio_ducking_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.audio_ducking_chk)

        self.vocal_loudnorm_chk = QCheckBox("Vocal Loudnorm (-16 LUFS)")
        self.vocal_loudnorm_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.vocal_loudnorm_chk)

        self.opening_tts_chk = QCheckBox("Suara Pembaca Caption Awal (Sebelum Klip Mulai)")
        self.opening_tts_chk.toggled.connect(self._on_opening_tts_chk_toggled)
        form.addRow(self.opening_tts_chk)

        self.ctx_sfx_chk = QCheckBox("SFX Meme Kontekstual (Sesuai Bahasan Klip)")
        self.ctx_sfx_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.ctx_sfx_chk)

        self.censor_profanity_chk = QCheckBox("Auto-Sensor Kata Kasar (Mute + Bleep Censor)")
        self.censor_profanity_chk.toggled.connect(self._on_ui_mutated)
        form.addRow(self.censor_profanity_chk)

        self.sfx_cues_table = QTableWidget(0, 3)
        self.sfx_cues_table.setHorizontalHeaderLabels(["Detik (s)", "Nama SFX", "Vol (0-1)"])
        self.sfx_cues_table.setMaximumHeight(130)
        sfx_hdr = self.sfx_cues_table.horizontalHeader()
        if sfx_hdr is not None:
            sfx_hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            sfx_hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
            sfx_hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
        self.sfx_cues_table.cellChanged.connect(self._on_sfx_cue_cell_changed)
        sfx_btns = QHBoxLayout()
        sfx_add_btn = QPushButton("+ Tambah SFX di Playhead")
        sfx_add_btn.setObjectName("SmallAction")
        sfx_add_btn.clicked.connect(self._add_sfx_cue_row)
        sfx_play_btn = QPushButton("▶ Tes SFX")
        sfx_play_btn.setObjectName("SmallAction")
        sfx_play_btn.clicked.connect(self._preview_selected_sfx_cue)
        sfx_del_btn = QPushButton("Hapus SFX")
        sfx_del_btn.setObjectName("SmallAction")
        sfx_del_btn.clicked.connect(self._remove_sfx_cue_row)
        sfx_btns.addWidget(sfx_add_btn)
        sfx_btns.addWidget(sfx_play_btn)
        sfx_btns.addWidget(sfx_del_btn)
        sfx_btns.addStretch()
        sfx_box = QVBoxLayout()
        sfx_box.setContentsMargins(0, 0, 0, 0)
        sfx_box.addWidget(self.sfx_cues_table)
        sfx_box.addLayout(sfx_btns)
        form.addRow("Titik SFX Meme", sfx_box)
        return w

    def _build_transcript_tab(self) -> QWidget:
        w = QWidget()
        vbox = QVBoxLayout(w)
        vbox.setContentsMargins(6, 6, 6, 6)
        vbox.setSpacing(8)

        hint = QLabel("Perbaiki typo hasil Whisper dan atur label Speaker (SPEAKER_1 / SPEAKER_2 / ACTION).")
        hint.setObjectName("MutedText")
        hint.setWordWrap(True)
        vbox.addWidget(hint)

        self.tr_table = QTableWidget(0, 4)
        self.tr_table.setHorizontalHeaderLabels(["Mulai (s)", "Selesai (s)", "Speaker", "Teks Transkrip"])
        hdr = self.tr_table.horizontalHeader()
        if hdr is not None:
            hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(2, QHeaderView.ResizeMode.ResizeToContents)
            hdr.setSectionResizeMode(3, QHeaderView.ResizeMode.Stretch)
        self.tr_table.cellChanged.connect(self._on_transcript_cell_changed)
        vbox.addWidget(self.tr_table, 1)

        btn_row = QHBoxLayout()
        add_btn = QPushButton("+ Tambah Baris")
        add_btn.setObjectName("SmallAction")
        add_btn.clicked.connect(self._add_transcript_row)
        del_btn = QPushButton("Hapus Baris")
        del_btn.setObjectName("SmallAction")
        del_btn.clicked.connect(self._remove_transcript_row)
        btn_row.addWidget(add_btn)
        btn_row.addWidget(del_btn)
        btn_row.addStretch()
        vbox.addLayout(btn_row)
        return w

    # --- Public Data Loading API ---
    def set_batch_preselection(self, clip_indices: Optional[list[int]]) -> None:
        self._preselected_batch_indices = list(clip_indices) if clip_indices is not None else None

    def load_job_context(
        self,
        state: Optional[JobState],
        select_clip_index: Optional[int] = None,
    ) -> None:
        """Load selected JobState artifacts (metadata, transcript, analysis) into Studio."""
        self._pause_playback()
        self._preselected_batch_indices = None
        self._job_state = state
        self._download = None
        self._analysis = None
        self._transcript_segments = []

        self._syncing_ui = True
        self.clip_selector_combo.clear()
        if state is None:
            self._syncing_ui = False
            self._refresh_preview()
            return

        ws_dir = Path(state.workspace_dir)
        meta_path = Path(state.artifacts.metadata_json) if state.artifacts.metadata_json else ws_dir / "metadata.json"
        if meta_path.is_file():
            try:
                self._download = DownloadResult.model_validate_json(meta_path.read_text(encoding="utf-8"))
                self._source_path = Path(self._download.source_video_path)
                self._video_duration_sec = self._download.duration_sec
            except Exception:
                pass

        tr_path = Path(state.artifacts.transcript_json) if state.artifacts.transcript_json else ws_dir / "transcript.json"
        if tr_path.is_file():
            try:
                tr = TranscriptResult.model_validate_json(tr_path.read_text(encoding="utf-8"))
                self._transcript_segments = tr.segments
            except Exception:
                pass

        an_path = Path(state.artifacts.analysis_json) if state.artifacts.analysis_json else ws_dir / "analysis.json"
        if an_path.is_file():
            try:
                self._analysis = AnalysisResult.model_validate_json(an_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        if self._analysis and self._analysis.clips:
            sample_tr = " ".join(s.text for s in self._transcript_segments[:15])
            vid_title = self._download.title if self._download else state.request.display_source
            recs = recommend_templates_for_context(
                title=vid_title,
                transcript_text=sample_tr,
                edit_format=state.request.edit_format,
            )
            if hasattr(self, "template_gallery"):
                self.template_gallery.set_recommended(recs)
            target_row = 0
            for idx, clip in enumerate(self._analysis.clips, start=1):
                self.clip_selector_combo.addItem(f"#{idx:02d} — {clip.title}", idx)
                if select_clip_index is not None and idx == select_clip_index:
                    target_row = idx - 1
            if hasattr(self, "transcript_panel"):
                self.transcript_panel.set_clips(
                    self._analysis.clips,
                    active_clip_index=select_clip_index or 1,
                )
            self.clip_selector_combo.setCurrentIndex(target_row)
            self._syncing_ui = False
            self._on_clip_selected(target_row)
        else:
            if hasattr(self, "transcript_panel"):
                self.transcript_panel.set_clips([], active_clip_index=None)
            self._syncing_ui = False
            self._refresh_preview()

    def _on_clip_selected(self, combo_idx: int) -> None:
        if self._syncing_ui or combo_idx < 0 or self._analysis is None:
            return
        clip_idx = self.clip_selector_combo.itemData(combo_idx)
        if not isinstance(clip_idx, int) or clip_idx < 1 or clip_idx > len(self._analysis.clips):
            return
        clip = self._analysis.clips[clip_idx - 1]
        self._current_clip_reason = getattr(clip, "reason", "") or ""
        assert self._job_state is not None
        ws_dir = Path(self._job_state.workspace_dir)
        settings = self._settings_provider()
        clip_cfg_file = ws_dir / "clip_configs" / f"clip_{clip_idx:02d}.json"
        cfg = load_or_create_job_clip_config(
            job_dir=ws_dir,
            clip_index=clip_idx,
            clip_title=clip.title,
            start_time=clip.start_time,
            end_time=clip.end_time,
            edit_format=self._job_state.request.edit_format,
            padding_sec=self._job_state.request.padding_sec,
            transcript_segments=self._transcript_segments,
            backsound_dir=str(settings.backsound_dir),
        )
        if not clip_cfg_file.is_file():
            apply_initial_style_overrides(cfg, self._job_state.request.initial_style_overrides)
            clip_win_start = max(0.0, clip.start_time - self._job_state.request.padding_sec)
            if not cfg.audio.sfx_cues and getattr(clip, "sfx_cues", None):
                cfg.audio.sfx_cues = [
                    ComposerSfxCue(
                        time_sec=max(0.0, round(c.t_sec - clip_win_start, 3)),
                        sfx_name=c.sfx_name,
                        volume=c.volume,
                        reason=c.reason,
                    )
                    for c in clip.sfx_cues
                    if c.t_sec >= clip_win_start
                ]
        cfg.aspect_ratio = self._job_state.request.aspect_ratio
        if cfg.aspect_ratio == "16:9":
            cfg.canvas_width, cfg.canvas_height = 1920, 1080
        self._rel_time_sec = 0.0
        self._load_config_into_ui(cfg)
        self._maybe_schedule_auto_detect()

    def _browse_standalone_video(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Muat Video Lokal ke Studio Preview",
            "",
            "Video Files (*.mp4 *.mkv *.mov *.webm *.avi);;All Files (*)",
        )
        if not chosen:
            return
        path = Path(chosen)
        self._pause_playback()
        self._job_state = None
        self._download = None
        self._analysis = None
        self._source_path = path
        _w, _h, _fps, dur = self._frame_cache.get_video_info(path)
        self._video_duration_sec = dur
        self.clip_selector_combo.blockSignals(True)
        self.clip_selector_combo.clear()
        self.clip_selector_combo.addItem(f"Video Lokal: {path.name}", 1)
        self.clip_selector_combo.blockSignals(False)

        cfg = build_preset_config(
            preset_id=self._config.preset_id,
            clip_title=path.stem,
            start_time=0.0,
            end_time=min(30.0, dur),
            clip_index=1,
            padding_sec=0.0,
            backsound_dir=str(self._settings_provider().backsound_dir),
        )
        if not cfg.transcript_overrides:
            cfg.transcript_overrides = [
                TranscriptSegmentOverride(
                    index=0,
                    start=0.5,
                    end=min(dur, 4.5),
                    text="Contoh subtitle dinamis ATRO Studio *LAUGHS*",
                    speaker="SPEAKER_1",
                )
            ]
        self._rel_time_sec = 0.0
        self._load_config_into_ui(cfg)
        self._maybe_schedule_auto_detect()

    def _maybe_schedule_auto_detect(self) -> None:
        """Run background multi-angle detection only when Studio tab is actually visible."""
        crops = self._config.layout.shot_crops
        needs_detect = (not crops) or any(
            (s.top_crop.label or "").startswith("Angle #") for s in crops
        )
        if (
            self.isVisible()
            and self._config.layout.framing_tracking_mode == "auto_face"
            and needs_detect
            and self._source_path is not None
            and self._source_path.is_file()
            and not self._detect_in_progress
        ):
            self._run_auto_detect_crops()

    def current_config(self) -> ClipComposerConfig:
        """Return a deep copy of the active ClipComposerConfig."""
        return self._config.model_copy(deep=True)

    # --- Preset & JSON Persistence ---
    def apply_preset(self, preset_id: str) -> None:
        """Apply one of READY_TEMPLATES (layout + caption recipe + overlays + audio) in 1 click."""
        new_cfg = build_ready_template_config(
            template_id=preset_id,
            clip_title=self._config.clip_title,
            start_time=self._config.timing.start_time,
            end_time=self._config.timing.end_time,
            clip_index=self._config.clip_index,
            padding_sec=self._config.timing.padding_sec,
            backsound_dir=self._config.audio.backsound_dir or str(self._settings_provider().backsound_dir),
        )
        new_cfg.aspect_ratio = self._config.aspect_ratio
        new_cfg.canvas_width = self._config.canvas_width
        new_cfg.canvas_height = self._config.canvas_height
        new_cfg.sync_subtitle_anchor()
        new_cfg.transcript_overrides = list(self._config.transcript_overrides)
        if new_cfg.overlays.source_credit.enabled and not new_cfg.overlays.source_credit.text.strip():
            chan = (self._download.channel or "").strip() if self._download else ""
            if chan and chan.lower() != "local file":
                new_cfg.overlays.source_credit.text = chan.upper() if chan.upper().startswith("YT") else f"YT {chan.upper()}"
            else:
                new_cfg.overlays.source_credit.text = "PODCAST HIGHLIGHT"
        if self._config.audio.sfx_cues:
            new_cfg.audio.sfx_cues = [c.model_copy(deep=True) for c in self._config.audio.sfx_cues]
        elif new_cfg.audio.contextual_sfx_enabled and self._transcript_segments:
            from atro.modules.analyzer.validator import build_heuristic_sfx_cues
            from atro.modules.cutter.sfx import list_all_sfx_names

            p_start = max(0.0, new_cfg.timing.start_time - new_cfg.timing.padding_sec)
            p_end = max(p_start + 1.0, new_cfg.timing.end_time + new_cfg.timing.padding_sec)
            tpl_meta = READY_TEMPLATES.get(preset_id, {})
            inferred_fmt = (
                "game"
                if (
                    tpl_meta.get("category") == "Gaming"
                    or "gaming" in preset_id.lower()
                    or (new_cfg.layout.interactive_reaction_cuts and "podcast" not in preset_id.lower())
                )
                else str(tpl_meta.get("job_edit_format") or "podcast")
            )
            heur = build_heuristic_sfx_cues(
                self._transcript_segments,
                p_start,
                p_end,
                list_all_sfx_names(),
                edit_format=inferred_fmt,
            )
            new_cfg.audio.sfx_cues = [
                ComposerSfxCue(
                    time_sec=max(0.0, round(c.t_sec - p_start, 3)),
                    sfx_name=c.sfx_name,
                    volume=c.volume,
                    reason=c.reason,
                )
                for c in heur
                if c.t_sec >= p_start
            ]
        if (
            new_cfg.layout.mode == self._config.layout.mode
            and new_cfg.layout.interactive_reaction_cuts == self._config.layout.interactive_reaction_cuts
        ):
            if self._config.layout.shot_crops:
                new_cfg.layout.shot_crops = [s.model_copy(deep=True) for s in self._config.layout.shot_crops]
            if self._config.layout.speaker_turns:
                new_cfg.layout.speaker_turns = [t.model_copy(deep=True) for t in self._config.layout.speaker_turns]
        self._load_config_into_ui(new_cfg)

    def _populate_quick_templates_menu(self) -> None:
        menu = getattr(self, "_quick_templates_menu", None)
        if menu is None:
            return
        menu.clear()
        packs = reload_ready_templates()
        active_tid = normalize_ready_template_id(self._config.preset_id) if self._config.preset_id in packs else ""
        by_cat: dict[str, list[tuple[str, str]]] = {}
        for tid, meta in packs.items():
            cat = str(meta.get("category") or "Lainnya")
            by_cat.setdefault(cat, []).append((tid, str(meta.get("title") or tid)))

        ordered_cats = [c for c in TEMPLATE_CATEGORIES if c in by_cat] + [
            c for c in by_cat if c not in TEMPLATE_CATEGORIES
        ]
        for cat in ordered_cats:
            sub = menu.addMenu(cat)
            for tid, title in by_cat[cat]:
                act = sub.addAction(title)
                act.setCheckable(True)
                act.setChecked(tid == active_tid)
                act.triggered.connect(lambda _chk=False, _tid=tid: self.apply_preset(_tid))

    def _open_template_picker_dialog(self) -> None:
        from atro.ui.widgets.template_gallery import TemplateGalleryWidget

        dlg = QDialog(self)
        dlg.setWindowTitle("Pilih Template Studio")
        dlg.resize(900, 620)
        lay = QVBoxLayout(dlg)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        hdr = QLabel("Klik salah satu template siap pakai untuk langsung diterapkan ke klip aktif:")
        hdr.setObjectName("MutedText")
        lay.addWidget(hdr)

        favs = list(self._settings_provider().favorite_templates)
        gallery = TemplateGalleryWidget(columns=3, favorites=favs, parent=dlg)
        active_tid = (
            normalize_ready_template_id(self._config.preset_id)
            if self._config.preset_id in READY_TEMPLATES
            else ""
        )
        if active_tid:
            gallery.set_selected(active_tid)

        def _on_pick(tid: str) -> None:
            self.apply_preset(tid)
            dlg.accept()

        gallery.template_selected.connect(_on_pick)
        gallery.favorite_toggled.connect(self._on_template_favorite_toggled)
        lay.addWidget(gallery, 1)

        btn_row = QHBoxLayout()
        btn_row.addStretch()
        close_btn = QPushButton("Tutup")
        close_btn.setObjectName("SmallAction")
        close_btn.clicked.connect(dlg.reject)
        btn_row.addWidget(close_btn)
        lay.addLayout(btn_row)
        dlg.exec()

    def _refresh_saved_templates_list(self) -> None:
        if not hasattr(self, "saved_templates_list"):
            return
        self.saved_templates_list.clear()
        presets_dir = get_presets_dir()
        for path in sorted(presets_dir.glob("*.json")):
            item = QListWidgetItem(path.stem)
            item.setData(Qt.ItemDataRole.UserRole, str(path))
            self.saved_templates_list.addItem(item)

    def _on_saved_template_clicked(self, item: QListWidgetItem) -> None:
        path_str = item.data(Qt.ItemDataRole.UserRole)
        if path_str:
            self._apply_loaded_preset_path(Path(path_str))

    def _apply_loaded_preset_path(self, path: Path) -> None:
        try:
            loaded = load_custom_preset(path)
        except Exception as exc:
            QMessageBox.warning(self, "Preset Tidak Valid", f"Gagal memuat preset:\n{exc}")
            return
        # Keep active clip timing/transcript when applying style preset to current clip
        loaded.clip_index = self._config.clip_index
        loaded.timing = self._config.timing.model_copy(deep=True)
        if self._config.transcript_overrides:
            loaded.transcript_overrides = list(self._config.transcript_overrides)
        self._load_config_into_ui(loaded)

    def _save_preset_dialog(self) -> None:
        presets_dir = get_presets_dir()
        default_name = presets_dir / f"{self._config.preset_id}_custom.json"
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Simpan Custom Preset JSON",
            str(default_name),
            "JSON Preset (*.json)",
        )
        if not chosen:
            return
        save_custom_preset(self._config, Path(chosen))
        self._refresh_saved_templates_list()
        QMessageBox.information(self, "Preset Tersimpan", f"Preset JSON disimpan ke:\n{chosen}")

    def _load_preset_dialog(self) -> None:
        presets_dir = get_presets_dir()
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Muat Custom Preset JSON",
            str(presets_dir),
            "JSON Preset (*.json)",
        )
        if not chosen:
            return
        self._apply_loaded_preset_path(Path(chosen))

    def _on_template_favorite_toggled(self, template_id: str, is_fav: bool) -> None:
        settings = self._settings_provider()
        favs = list(settings.favorite_templates)
        if is_fav and template_id not in favs:
            favs.append(template_id)
        elif not is_fav and template_id in favs:
            favs.remove(template_id)
        settings.favorite_templates = favs
        save_settings(settings)

    def _export_atrotpl_dialog(self) -> None:
        chosen, _ = QFileDialog.getSaveFileName(
            self,
            "Ekspor Paket Template ATRO (.atrotpl)",
            f"{self._config.preset_id}_pack.atrotpl",
            "ATRO Template Package (*.atrotpl)",
        )
        if not chosen:
            return
        out = export_template_package(self._config, Path(chosen), title=self._config.preset_name)
        QMessageBox.information(self, "Paket Diekspor", f"Paket template disimpan ke:\n{out}")

    def _import_atrotpl_dialog(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self,
            "Impor Paket Template ATRO (.atrotpl)",
            "",
            "ATRO Template Package (*.atrotpl)",
        )
        if not chosen:
            return
        try:
            installed_id = import_template_package(Path(chosen))
            reload_ready_templates()
            if hasattr(self, "template_gallery"):
                self.template_gallery.rebuild_from_registry()
                self.template_cards = self.template_gallery.cards
            self.apply_preset(installed_id)
        except Exception as exc:
            QMessageBox.warning(self, "Gagal Impor Paket", str(exc))

    # --- Sync Config <-> Controls ---
    def _load_config_into_ui(self, cfg: ClipComposerConfig) -> None:
        self._syncing_ui = True
        self._config = cfg

        for pid, btn in self.preset_buttons.items():
            btn.setChecked(pid == cfg.preset_id)

        active_tid = normalize_ready_template_id(cfg.preset_id) if cfg.preset_id in READY_TEMPLATES else ""
        if hasattr(self, "template_cards"):
            for tid, card in self.template_cards.items():
                card.set_selected(tid == active_tid)

        self.preview_info_lbl.setText(f"{cfg.canvas_width}×{cfg.canvas_height}")
        if hasattr(self, "studio_title_edit"):
            self.studio_title_edit.setText(cfg.clip_title or "Klip Studio")
        if hasattr(self, "auto_detect_btn"):
            n_angles = len(cfg.layout.shot_crops)
            self.auto_detect_btn.setText(
                f"Deteksi Wajah ({n_angles} Angle)" if n_angles > 1 else "Deteksi Wajah"
            )
        if hasattr(self, "_layout_icon_cards"):
            is_sq = cfg.layout.mode == "blurred_frame" and cfg.layout.blurred_frame_aspect == "1:1"
            for ckey, lcard in self._layout_icon_cards.items():
                if is_sq:
                    lcard.set_selected(ckey == "square_1_1")
                else:
                    lcard.set_selected(ckey != "square_1_1" and lcard.layout_mode == cfg.layout.mode)

        # Timing
        self.trim_start_spin.setValue(cfg.timing.start_time)
        self.trim_end_spin.setValue(cfg.timing.end_time)
        self.trim_pad_spin.setValue(cfg.timing.padding_sec)
        self.silence_trim_chk.setChecked(cfg.timing.silence_trim_enabled)
        self.silence_max_gap_spin.setValue(cfg.timing.silence_max_gap_sec)
        self.silence_fillers_chk.setChecked(cfg.timing.silence_remove_fillers)

        # Layout
        lm_idx = self.layout_mode_combo.findData(cfg.layout.mode)
        self.layout_mode_combo.setCurrentIndex(max(0, lm_idx))
        pct_top = int(round(cfg.layout.split_ratio_top * 100))
        self.split_ratio_slider.setValue(pct_top)
        self.split_ratio_lbl.setText(f"{pct_top}:{100 - pct_top}")
        self.divider_enabled_chk.setChecked(cfg.layout.divider.enabled)
        self.divider_thick_spin.setValue(cfg.layout.divider.thickness_px)
        self.divider_color_btn.set_color_hex(cfg.layout.divider.color_hex)
        self.divider_glow_chk.setChecked(cfg.layout.divider.glow_enabled)
        ang_int = int(round(cfg.layout.divider.angle_deg))
        self.divider_angle_slider.setValue(ang_int)
        self.divider_angle_lbl.setText(f"{ang_int:+d}°" if ang_int != 0 else "0°")
        self.blur_aspect_combo.setCurrentText(cfg.layout.blurred_frame_aspect)
        self.blur_strength_slider.setValue(cfg.layout.background_blur_strength)
        self.blur_strength_lbl.setText(str(cfg.layout.background_blur_strength))
        ps_idx = self.pip_shape_combo.findData(cfg.layout.pip_shape)
        self.pip_shape_combo.setCurrentIndex(max(0, ps_idx))
        pp_idx = self.pip_pos_combo.findData(cfg.layout.pip_position)
        self.pip_pos_combo.setCurrentIndex(max(0, pp_idx))
        pip_pct = int(round(cfg.layout.pip_scale * 100))
        self.pip_scale_slider.setValue(pip_pct)
        self.pip_scale_lbl.setText(f"{pip_pct}%")
        self.frame_corner_spin.setValue(cfg.layout.frame_corner_radius_px)
        self.frame_border_w_spin.setValue(cfg.layout.frame_border_width_px)
        self.frame_border_col_btn.set_color_hex(cfg.layout.frame_border_color_hex)

        tr = cfg.layout.transition
        self.tr_mode_combo.setCurrentIndex(max(0, self.tr_mode_combo.findData(tr.mode)))
        self.tr_type_combo.setCurrentIndex(max(0, self.tr_type_combo.findData(tr.type)))
        self.tr_type_combo.setEnabled(tr.mode == "fixed")
        self.tr_dur_spin.setValue(tr.duration_sec)
        self.tr_easing_combo.setCurrentIndex(max(0, self.tr_easing_combo.findData(tr.easing)))
        self.tr_sfx_combo.setCurrentIndex(max(0, self.tr_sfx_combo.findData(tr.sfx)))
        tr_vol_pct = int(round(tr.sfx_volume * 100))
        self.tr_sfx_vol_slider.setValue(tr_vol_pct)
        self.tr_sfx_vol_lbl.setText(f"{tr_vol_pct}%")

        self.focus_strategy_combo.setCurrentIndex(
            max(0, self.focus_strategy_combo.findData(cfg.layout.focus_strategy))
        )
        self.group_mode_combo.setCurrentIndex(
            max(0, self.group_mode_combo.findData(cfg.layout.group_mode))
        )
        self.min_shot_spin.setValue(cfg.layout.min_shot_sec)
        self.pin_speaker_combo.setCurrentIndex(
            max(0, self.pin_speaker_combo.findData(cfg.layout.pinned_speaker_id or ""))
        )
        if hasattr(self, "interactive_cuts_chk"):
            self.interactive_cuts_chk.setChecked(bool(getattr(cfg.layout, "interactive_reaction_cuts", False)))

        self._sync_crop_spins_from_config()

        # Subtitles
        subs = cfg.subtitles
        self.sub_enabled_chk.setChecked(subs.enabled)
        rec_idx = self.recipe_combo.findData(subs.caption_recipe)
        self.recipe_combo.setCurrentIndex(max(0, rec_idx))
        if hasattr(self, "_subtitle_preset_cards"):
            for rid, scard in self._subtitle_preset_cards.items():
                scard.set_selected(rid == subs.caption_recipe)
        sm_idx = self.sub_style_combo.findData(subs.style_mode)
        self.sub_style_combo.setCurrentIndex(max(0, sm_idx))
        self.sub_offset_spin.setValue(subs.timing_offset_sec)
        self.font_combo.setCurrentText(subs.font_family)
        self.custom_font_lbl.setText(
            Path(subs.custom_font_path).name if subs.custom_font_path else "Font sistem / default"
        )
        self.sub_size_spin.setValue(subs.font_size)
        pl_idx = self.sub_place_combo.findData(subs.placement_preset)
        self.sub_place_combo.setCurrentIndex(max(0, pl_idx))
        self.sub_above_gap_spin.setValue(subs.above_speaker_gap_px)
        self.sub_pos_x_spin.setValue(subs.pos_x)
        self.sub_pos_y_spin.setValue(subs.pos_y)
        self.sub_primary_btn.set_color_hex(subs.primary_color_hex)
        self.sub_highlight_btn.set_color_hex(subs.highlight_color_hex)
        self.sub_outline_btn.set_color_hex(subs.outline_color_hex)
        self.sub_outline_w_spin.setValue(subs.outline_width)
        self.sub_shadow_spin.setValue(subs.shadow_depth)
        self.sub_glow_spin.setValue(subs.glow_strength)
        self.sub_anim_combo.setCurrentText(subs.animation)
        default_sc = 1.16 if subs.animation == "scale" else (1.12 if subs.animation == "pop" else 1.0)
        self.sub_active_scale_spin.setValue(
            float(subs.active_word_scale) if subs.active_word_scale is not None else default_sc
        )
        self.sub_upper_chk.setChecked(subs.uppercase)
        self.sub_max_words_spin.setValue(subs.max_words_per_line)
        bgm_mode_idx = self.sub_bg_mode_combo.findData(subs.caption_bg_mode)
        self.sub_bg_mode_combo.setCurrentIndex(max(0, bgm_mode_idx))
        self.sub_pill_col_btn.set_color_hex(subs.active_word_bg_hex)
        self.sub_pill_radius_spin.setValue(subs.active_word_bg_radius)
        self.sub_dual_kw_chk.setChecked(subs.dual_keyword_enabled)
        self.sub_sec_col_btn.set_color_hex(subs.secondary_keyword_color_hex)
        self.sub_auto_emoji_chk.setChecked(subs.auto_emoji_enabled)
        self.multi_speaker_chk.setChecked(subs.multi_speaker_enabled)
        spk2 = subs.speaker_palettes.get("SPEAKER_2")
        self.spk2_hl_btn.set_color_hex(spk2.highlight_hex if spk2 else "#38BDF8")
        self.action_col_btn.set_color_hex(subs.action_token_color_hex)
        self.footnote_chk.setChecked(subs.footnote.enabled)
        self.footnote_input.setText(subs.footnote.text)

        # Overlays
        hb = cfg.overlays.hook_banner
        self.hook_enabled_chk.setChecked(hb.enabled)
        tts_idx = self.hook_tts_mode_combo.findData(bool(cfg.timing.opening_tts_enabled))
        self.hook_tts_mode_combo.setCurrentIndex(max(0, tts_idx))
        im_idx = self.hook_intro_mode_combo.findData(getattr(hb, "opening_intro_mode", "freeze_clear"))
        self.hook_intro_mode_combo.setCurrentIndex(max(0, im_idx))
        hs_idx = self.hook_design_combo.findData(getattr(hb, "design_style", "viral_sticker"))
        self.hook_design_combo.setCurrentIndex(max(0, hs_idx))
        for sid, btn in getattr(self, "_hook_design_cards", {}).items():
            btn.setChecked(sid == getattr(hb, "design_style", "viral_sticker"))
        self.hook_text_edit.setText(hb.text)
        self.hook_font_combo.setCurrentText(getattr(hb, "font_family", "Impact") or "Impact")
        self.hook_italic_chk.setChecked(bool(getattr(hb, "italic", True)))
        self.hook_upper_chk.setChecked(bool(getattr(hb, "uppercase", True)))
        self.hook_size_spin.setValue(hb.font_size)
        self.hook_dur_spin.setValue(hb.duration_sec)
        self.hook_y_spin.setValue(hb.pos_y)
        self.hook_bg_btn.set_color_hex(hb.bg_color_hex)
        self.hook_txt_btn.set_color_hex(hb.text_color_hex)
        self.hook_sec_txt_btn.set_color_hex(getattr(hb, "secondary_text_color_hex", "#FFFFFF"))
        self.hook_acc_btn.set_color_hex(hb.accent_color_hex)
        self.hook_outline_btn.set_color_hex(getattr(hb, "outline_color_hex", "#000000"))
        self.hook_outline_w_spin.setValue(float(getattr(hb, "outline_width", 7.0)))
        self.hook_shadow_btn.set_color_hex(getattr(hb, "shadow_color_hex", "#5B21B6"))
        self.hook_shadow_depth_spin.setValue(float(getattr(hb, "shadow_depth", 7.5)))
        self.hook_sticker_btn.set_color_hex(getattr(hb, "sticker_border_color_hex", "#FFFFFF"))
        self.hook_sticker_w_spin.setValue(float(getattr(hb, "sticker_border_width", 6.5)))
        self.hook_eyebrow_edit.setText(getattr(hb, "eyebrow_text", "HOT TOPIC"))
        self.hook_match_tts_chk.setChecked(bool(getattr(hb, "match_opening_tts_duration", True)))
        self.hook_tr_in_combo.setCurrentText(hb.transition_in)
        self.hook_tr_out_combo.setCurrentText(hb.transition_out)
        self._update_hook_intro_info_label()

        self._reload_comment_bubble_list()

        wm = cfg.overlays.watermark
        self.wm_enabled_chk.setChecked(wm.enabled)
        if hasattr(self, "wm_circle_chk"):
            self.wm_circle_chk.setChecked(bool(getattr(wm, "circle_crop", False)))
        self.wm_text_edit.setText(wm.text)
        wm_idx = self.wm_pos_combo.findData(wm.position)
        self.wm_pos_combo.setCurrentIndex(max(0, wm_idx))
        self.wm_opacity_slider.setValue(int(round(wm.opacity * 100)))
        if hasattr(self, "source_credit_chk"):
            self.source_credit_chk.setChecked(bool(cfg.overlays.source_credit.enabled))
            self.source_credit_edit.setText(cfg.overlays.source_credit.text)
        if hasattr(self, "share_cta_chk"):
            self.share_cta_chk.setChecked(bool(cfg.overlays.share_cta.enabled))

        cl = cfg.overlays.climax_effects
        self.climax_contrast_chk.setChecked(cl.contrast_boost_enabled)
        self.climax_pbar_chk.setChecked(cl.progress_bar_enabled)
        self.climax_pbar_col_btn.set_color_hex(cl.progress_bar_color_hex)
        self.zoom_punch_chk.setChecked(cl.zoom_punch_enabled)
        self.zoom_start_spin.setValue(cl.zoom_punch_start_sec)
        self.zoom_factor_spin.setValue(cl.zoom_punch_factor)
        self.zoom_repeat_spin.setValue(cl.zoom_punch_repeat_sec)
        if hasattr(self, "zoom_curve_combo"):
            self.zoom_curve_combo.setCurrentIndex(
                max(0, self.zoom_curve_combo.findData(getattr(cl, "zoom_curve", "step")))
            )
            self.zoom_target_combo.setCurrentIndex(
                max(0, self.zoom_target_combo.findData(getattr(cl, "zoom_target", "center")))
            )
            self.zoom_sync_sfx_chk.setChecked(bool(getattr(cl, "zoom_sync_sfx", False)))
        self.vignette_chk.setChecked(cl.vignette_enabled)
        self.topic_hdr_chk.setChecked(cl.topic_header_enabled)
        self.topic_hdr_edit.setText(cl.topic_header_text)
        self._refresh_social_copywriting()

        # Audio
        au = cfg.audio
        self.bgm_enabled_chk.setChecked(au.backsound_enabled)
        bgm_dir = au.backsound_dir or str(self._settings_provider().backsound_dir)
        self.bgm_dir_edit.setText(bgm_dir)
        bm_idx = self.bgm_mode_combo.findData(au.selection_mode)
        self.bgm_mode_combo.setCurrentIndex(max(0, bm_idx))
        self._refresh_bgm_tracks_combo(bgm_dir, au.selected_track_filename)
        vol_pct = int(round(au.backsound_volume * 100))
        self.bgm_vol_slider.setValue(vol_pct)
        self.bgm_vol_lbl.setText(f"{vol_pct}%")
        self.audio_ducking_chk.setChecked(au.audio_ducking)
        self.vocal_loudnorm_chk.setChecked(au.vocal_loudnorm)
        self.opening_tts_chk.setChecked(cfg.timing.opening_tts_enabled)
        self.ctx_sfx_chk.setChecked(au.contextual_sfx_enabled)
        if hasattr(self, "censor_profanity_chk"):
            self.censor_profanity_chk.setChecked(bool(getattr(au, "censor_profanity_enabled", False)))
        self._reload_sfx_cues_table()

        # Transcript Table + Interactive Word Panel
        self._reload_transcript_table()
        if hasattr(self, "transcript_panel"):
            p_start = max(0.0, cfg.timing.start_time - cfg.timing.padding_sec)
            p_end = max(p_start + 1.0, cfg.timing.end_time + cfg.timing.padding_sec)
            ov_map = {str(ov.index): ov.text for ov in cfg.transcript_overrides}
            self.transcript_panel.load_segments(
                self._transcript_segments,
                clip_start_sec=p_start,
                clip_end_sec=p_end,
                overrides=ov_map,
            )
            if self._analysis and self._analysis.clips:
                self.transcript_panel.set_clips(
                    self._analysis.clips, active_clip_index=cfg.clip_index
                )

        self._syncing_ui = False
        self._refresh_preview()

    def _sync_crop_spins_from_config(self) -> None:
        tc, bc = self._config.layout.resolve_crops_at_time(self._rel_time_sec)
        for sp, val in (
            (self.top_x, tc.x),
            (self.top_y, tc.y),
            (self.top_w, tc.w),
            (self.top_h, tc.h),
            (self.bot_x, bc.x),
            (self.bot_y, bc.y),
            (self.bot_w, bc.w),
            (self.bot_h, bc.h),
        ):
            sp.blockSignals(True)
            sp.setValue(val)
            sp.blockSignals(False)

    def _on_crop_dragged(self) -> None:
        self._sync_crop_spins_from_config()
        self._refresh_preview()

    def _on_crop_spin_changed(self) -> None:
        if self._syncing_ui:
            return
        tc = self._config.layout.top_crop
        tc.auto_detect = False
        tc.x = self.top_x.value()
        tc.y = self.top_y.value()
        tc.w = min(1.0 - tc.x, self.top_w.value())
        tc.h = min(1.0 - tc.y, self.top_h.value())

        bc = self._config.layout.bottom_crop
        bc.auto_detect = False
        bc.x = self.bot_x.value()
        bc.y = self.bot_y.value()
        bc.w = min(1.0 - bc.x, self.bot_w.value())
        bc.h = min(1.0 - bc.y, self.bot_h.value())

        self._config.layout.framing_tracking_mode = "manual_crop"
        self._refresh_preview()

    def _on_preview_overlay_dragged(self) -> None:
        self._syncing_ui = True
        self.sub_pos_x_spin.setValue(self._config.subtitles.pos_x)
        self.sub_pos_y_spin.setValue(self._config.subtitles.pos_y)
        pl_idx = self.sub_place_combo.findData(self._config.subtitles.placement_preset)
        self.sub_place_combo.setCurrentIndex(max(0, pl_idx))
        self.hook_y_spin.setValue(self._config.overlays.hook_banner.pos_y)
        row = self.cb_list.currentRow()
        if 0 <= row < len(self._config.overlays.comment_bubbles):
            self.cb_y_spin.setValue(self._config.overlays.comment_bubbles[row].pos_y)
        self._syncing_ui = False
        self._refresh_preview()

    def _on_placement_preset_changed(self) -> None:
        if self._syncing_ui:
            return
        preset = self.sub_place_combo.currentData() or "bottom_safe"
        self._config.subtitles.placement_preset = preset
        self._config.sync_subtitle_anchor()
        self._syncing_ui = True
        self.sub_pos_x_spin.setValue(self._config.subtitles.pos_x)
        self.sub_pos_y_spin.setValue(self._config.subtitles.pos_y)
        self._syncing_ui = False
        self._refresh_preview()

    def _on_ui_mutated(self) -> None:
        if self._syncing_ui:
            return
        cfg = self._config
        # Layout
        cfg.layout.mode = self.layout_mode_combo.currentData() or "single_focus"
        cfg.layout.blurred_frame_aspect = self.blur_aspect_combo.currentText()  # type: ignore[assignment]
        if hasattr(self, "_layout_icon_cards"):
            is_sq = cfg.layout.mode == "blurred_frame" and cfg.layout.blurred_frame_aspect == "1:1"
            for ckey, lcard in self._layout_icon_cards.items():
                if is_sq:
                    lcard.set_selected(ckey == "square_1_1")
                else:
                    lcard.set_selected(ckey != "square_1_1" and lcard.layout_mode == cfg.layout.mode)
        pct = self.split_ratio_slider.value()
        cfg.layout.split_ratio_top = pct / 100.0
        self.split_ratio_lbl.setText(f"{pct}:{100 - pct}")
        cfg.layout.divider.enabled = self.divider_enabled_chk.isChecked()
        cfg.layout.divider.thickness_px = self.divider_thick_spin.value()
        cfg.layout.divider.color_hex = self.divider_color_btn.color_hex()
        cfg.layout.divider.glow_enabled = self.divider_glow_chk.isChecked()
        ang = self.divider_angle_slider.value()
        cfg.layout.divider.angle_deg = float(ang)
        self.divider_angle_lbl.setText(f"{ang:+d}°" if ang != 0 else "0°")
        cfg.layout.blurred_frame_aspect = self.blur_aspect_combo.currentText()  # type: ignore[assignment]
        blur_v = self.blur_strength_slider.value()
        cfg.layout.background_blur_strength = blur_v
        self.blur_strength_lbl.setText(str(blur_v))
        cfg.layout.pip_shape = self.pip_shape_combo.currentData() or "circle"
        cfg.layout.pip_position = self.pip_pos_combo.currentData() or "top_right"
        pip_pct = self.pip_scale_slider.value()
        cfg.layout.pip_scale = pip_pct / 100.0
        self.pip_scale_lbl.setText(f"{pip_pct}%")
        cfg.layout.frame_corner_radius_px = self.frame_corner_spin.value()
        cfg.layout.frame_border_width_px = self.frame_border_w_spin.value()
        cfg.layout.frame_border_color_hex = self.frame_border_col_btn.color_hex()

        tr = cfg.layout.transition
        tr.mode = self.tr_mode_combo.currentData() or "auto"
        self.tr_type_combo.setEnabled(tr.mode == "fixed")
        tr.type = self.tr_type_combo.currentData() or "fade"
        tr.duration_sec = round(self.tr_dur_spin.value(), 2)
        tr.easing = self.tr_easing_combo.currentData() or "ease_in_out"
        tr.sfx = self.tr_sfx_combo.currentData() or "none"
        tr_vol_pct = self.tr_sfx_vol_slider.value()
        tr.sfx_volume = round(tr_vol_pct / 100.0, 2)
        self.tr_sfx_vol_lbl.setText(f"{tr_vol_pct}%")

        cfg.layout.focus_strategy = self.focus_strategy_combo.currentData() or "auto_topic"
        cfg.layout.group_mode = self.group_mode_combo.currentData() or "focus_only"
        cfg.layout.min_shot_sec = round(self.min_shot_spin.value(), 1)
        pin_val = self.pin_speaker_combo.currentData() or None
        cfg.layout.pinned_speaker_id = str(pin_val) if pin_val else None
        if hasattr(self, "interactive_cuts_chk"):
            cfg.layout.interactive_reaction_cuts = self.interactive_cuts_chk.isChecked()

        cfg.timing.silence_trim_enabled = self.silence_trim_chk.isChecked()
        cfg.timing.silence_max_gap_sec = round(self.silence_max_gap_spin.value(), 2)
        cfg.timing.silence_remove_fillers = self.silence_fillers_chk.isChecked()

        # Subtitles
        subs = cfg.subtitles
        subs.enabled = self.sub_enabled_chk.isChecked()
        subs.style_mode = self.sub_style_combo.currentData() or "karaoke_highlight"
        subs.timing_offset_sec = round(self.sub_offset_spin.value(), 2)
        subs.font_family = self.font_combo.currentText().strip() or "Arial Black"
        subs.font_size = self.sub_size_spin.value()
        subs.above_speaker_gap_px = self.sub_above_gap_spin.value()
        subs.pos_x = self.sub_pos_x_spin.value()
        subs.pos_y = self.sub_pos_y_spin.value()
        if subs.placement_preset == "split_line_center":
            cfg.sync_subtitle_anchor()
            self._syncing_ui = True
            self.sub_pos_y_spin.setValue(subs.pos_y)
            self._syncing_ui = False
        subs.primary_color_hex = self.sub_primary_btn.color_hex()
        subs.highlight_color_hex = self.sub_highlight_btn.color_hex()
        subs.outline_color_hex = self.sub_outline_btn.color_hex()
        subs.outline_width = self.sub_outline_w_spin.value()
        subs.shadow_depth = self.sub_shadow_spin.value()
        subs.glow_strength = self.sub_glow_spin.value()
        subs.animation = self.sub_anim_combo.currentText()  # type: ignore[assignment]
        subs.active_word_scale = round(self.sub_active_scale_spin.value(), 2)
        subs.uppercase = self.sub_upper_chk.isChecked()
        subs.max_words_per_line = self.sub_max_words_spin.value()
        subs.caption_bg_mode = self.sub_bg_mode_combo.currentData() or "none"
        subs.active_word_bg_hex = self.sub_pill_col_btn.color_hex()
        subs.active_word_bg_radius = self.sub_pill_radius_spin.value()
        subs.dual_keyword_enabled = self.sub_dual_kw_chk.isChecked()
        subs.secondary_keyword_color_hex = self.sub_sec_col_btn.color_hex()
        subs.auto_emoji_enabled = self.sub_auto_emoji_chk.isChecked()
        subs.multi_speaker_enabled = self.multi_speaker_chk.isChecked()
        if "SPEAKER_2" in subs.speaker_palettes:
            subs.speaker_palettes["SPEAKER_2"].highlight_hex = self.spk2_hl_btn.color_hex()
        subs.action_token_color_hex = self.action_col_btn.color_hex()
        subs.footnote.enabled = self.footnote_chk.isChecked()
        subs.footnote.text = self.footnote_input.text()

        # Overlays
        hb = cfg.overlays.hook_banner
        hb.enabled = self.hook_enabled_chk.isChecked()
        hb.design_style = self.hook_design_combo.currentData() or "viral_sticker"  # type: ignore[assignment]
        hb.opening_intro_mode = self.hook_intro_mode_combo.currentData() or "freeze_clear"  # type: ignore[assignment]
        hb.text = self.hook_text_edit.text()
        hb.font_family = self.hook_font_combo.currentText().strip() or "Impact"
        hb.italic = self.hook_italic_chk.isChecked()
        hb.uppercase = self.hook_upper_chk.isChecked()
        hb.font_size = self.hook_size_spin.value()
        hb.duration_sec = self.hook_dur_spin.value()
        hb.pos_y = self.hook_y_spin.value()
        hb.bg_color_hex = self.hook_bg_btn.color_hex()
        hb.text_color_hex = self.hook_txt_btn.color_hex()
        hb.secondary_text_color_hex = self.hook_sec_txt_btn.color_hex()
        hb.accent_color_hex = self.hook_acc_btn.color_hex()
        hb.outline_color_hex = self.hook_outline_btn.color_hex()
        hb.outline_width = round(self.hook_outline_w_spin.value(), 1)
        hb.shadow_color_hex = self.hook_shadow_btn.color_hex()
        hb.shadow_depth = round(self.hook_shadow_depth_spin.value(), 1)
        hb.sticker_border_color_hex = self.hook_sticker_btn.color_hex()
        hb.sticker_border_width = round(self.hook_sticker_w_spin.value(), 1)
        hb.eyebrow_text = self.hook_eyebrow_edit.text().strip() or "HOT TOPIC"
        hb.match_opening_tts_duration = self.hook_match_tts_chk.isChecked()
        hb.transition_in = self.hook_tr_in_combo.currentText()  # type: ignore[assignment]
        hb.transition_out = self.hook_tr_out_combo.currentText()  # type: ignore[assignment]
        for sid, btn in getattr(self, "_hook_design_cards", {}).items():
            btn.blockSignals(True)
            btn.setChecked(sid == hb.design_style)
            btn.blockSignals(False)
        self._update_hook_intro_info_label()

        wm = cfg.overlays.watermark
        wm.enabled = self.wm_enabled_chk.isChecked()
        if hasattr(self, "wm_circle_chk"):
            wm.circle_crop = self.wm_circle_chk.isChecked()
        wm.text = self.wm_text_edit.text()
        wm.position = self.wm_pos_combo.currentData() or "top_right"
        wm.opacity = self.wm_opacity_slider.value() / 100.0
        if hasattr(self, "source_credit_chk"):
            cfg.overlays.source_credit.enabled = self.source_credit_chk.isChecked()
            cfg.overlays.source_credit.text = self.source_credit_edit.text()
        if hasattr(self, "share_cta_chk"):
            cfg.overlays.share_cta.enabled = self.share_cta_chk.isChecked()

        cl = cfg.overlays.climax_effects
        cl.contrast_boost_enabled = self.climax_contrast_chk.isChecked()
        cl.progress_bar_enabled = self.climax_pbar_chk.isChecked()
        cl.progress_bar_color_hex = self.climax_pbar_col_btn.color_hex()
        cl.zoom_punch_enabled = self.zoom_punch_chk.isChecked()
        cl.zoom_punch_start_sec = self.zoom_start_spin.value()
        cl.zoom_punch_factor = self.zoom_factor_spin.value()
        cl.zoom_punch_repeat_sec = round(self.zoom_repeat_spin.value(), 2)
        if hasattr(self, "zoom_curve_combo"):
            cl.zoom_curve = self.zoom_curve_combo.currentData() or "step"  # type: ignore[assignment]
            cl.zoom_target = self.zoom_target_combo.currentData() or "center"  # type: ignore[assignment]
            cl.zoom_sync_sfx = self.zoom_sync_sfx_chk.isChecked()
        cl.vignette_enabled = self.vignette_chk.isChecked()
        cl.topic_header_enabled = self.topic_hdr_chk.isChecked()
        cl.topic_header_text = self.topic_hdr_edit.text()

        # Audio
        au = cfg.audio
        au.backsound_enabled = self.bgm_enabled_chk.isChecked()
        au.selection_mode = self.bgm_mode_combo.currentData() or "rotate"
        au.selected_track_filename = self.bgm_track_combo.currentData()
        vol_pct = self.bgm_vol_slider.value()
        au.backsound_volume = vol_pct / 100.0
        self.bgm_vol_lbl.setText(f"{vol_pct}%")
        au.audio_ducking = self.audio_ducking_chk.isChecked()
        au.vocal_loudnorm = self.vocal_loudnorm_chk.isChecked()
        cfg.timing.opening_tts_enabled = self.opening_tts_chk.isChecked()
        au.contextual_sfx_enabled = self.ctx_sfx_chk.isChecked()
        if hasattr(self, "censor_profanity_chk"):
            au.censor_profanity_enabled = self.censor_profanity_chk.isChecked()

        self._update_hook_intro_info_label()
        self._refresh_preview()

    # --- Hook Design, Intro Voiceover & Live Preview Helpers ---
    def _ensure_hook_visible_playhead(self) -> None:
        if self._rel_time_sec > 1.2 or self._rel_time_sec <= 0.0:
            self._rel_time_sec = 0.25

    def _on_hook_visual_mutated(self) -> None:
        if self._syncing_ui:
            return
        self._ensure_hook_visible_playhead()
        self._on_ui_mutated()

    def _select_hook_design(self, style_id: str) -> None:
        sid = style_id if style_id in HOOK_STYLE_RECIPES else "viral_sticker"
        self._syncing_ui = True
        apply_hook_style_recipe(self._config, sid)
        self._config.overlays.hook_banner.enabled = True
        self._syncing_ui = False
        self._ensure_hook_visible_playhead()
        self._load_config_into_ui(self._config)

    def _on_hook_design_combo_changed(self) -> None:
        if self._syncing_ui:
            return
        sid = str(self.hook_design_combo.currentData() or "viral_sticker")
        self._select_hook_design(sid)

    def _on_hook_tts_mode_changed(self) -> None:
        if self._syncing_ui:
            return
        enabled = bool(self.hook_tts_mode_combo.currentData())
        self._syncing_ui = True
        self.opening_tts_chk.setChecked(enabled)
        self._syncing_ui = False
        self._on_ui_mutated()

    def _on_opening_tts_chk_toggled(self, checked: bool) -> None:
        if self._syncing_ui:
            return
        self._syncing_ui = True
        idx = self.hook_tts_mode_combo.findData(bool(checked))
        if idx >= 0:
            self.hook_tts_mode_combo.setCurrentIndex(idx)
        self._syncing_ui = False
        self._on_ui_mutated()

    def _set_hook_pos_y(self, pos_y: int) -> None:
        self.hook_y_spin.setValue(max(60, min(1750, int(pos_y))))

    def _fill_hook_from_clip_title(self) -> None:
        title = (self._config.clip_title or "").strip()
        if title:
            self.hook_text_edit.setPlainText(title)

    def _auto_wrap_hook_lines(self) -> None:
        raw = " ".join((self.hook_text_edit.text() or "").split())
        if not raw:
            return
        words = raw.split()
        if len(words) <= 2:
            self.hook_text_edit.setPlainText(raw)
            return
        lines: list[str] = []
        target_lines = 3 if len(words) >= 5 else 2
        per_line = max(1, (len(words) + target_lines - 1) // target_lines)
        for idx in range(0, len(words), per_line):
            lines.append(" ".join(words[idx : idx + per_line]))
        self.hook_text_edit.setPlainText("\n".join(lines[:4]))

    def _update_hook_intro_info_label(self) -> None:
        if not hasattr(self, "hook_intro_info_lbl"):
            return
        use_tts = self.opening_tts_chk.isChecked() if hasattr(self, "opening_tts_chk") else False
        hb_on = self.hook_enabled_chk.isChecked() if hasattr(self, "hook_enabled_chk") else True
        if use_tts:
            raw_txt = (self.hook_text_edit.text() if hasattr(self, "hook_text_edit") else "") or self._config.clip_title
            clean = clean_title_for_speech(raw_txt)
            words = max(1, len(clean.split())) if clean else 3
            est = round(max(1.2, min(4.5, words * 0.42 + 0.25)), 1)
            self.hook_intro_info_lbl.setText(
                f"Aktif: Narator membacakan '{clean[:48]}' (~{est:.1f}s) di atas frame awal sebelum klip dimulai."
            )
            self.hook_intro_mode_combo.setEnabled(True)
        elif hb_on:
            dur = self.hook_dur_spin.value() if hasattr(self, "hook_dur_spin") else 2.8
            self.hook_intro_info_lbl.setText(
                f"Tanpa suara: Klip langsung berjalan dan teks awal tampil selama {dur:.1f}s."
            )
            self.hook_intro_mode_combo.setEnabled(False)
        else:
            self.hook_intro_info_lbl.setText("Caption awal & suara pembuka nonaktif.")
            self.hook_intro_mode_combo.setEnabled(False)

    def _preview_hook_tts_audio(self) -> None:
        raw_txt = (
            (self.hook_text_edit.text() or "").strip()
            if self.hook_enabled_chk.isChecked()
            else ""
        ) or self._config.clip_title
        clean = clean_title_for_speech(raw_txt)
        if not clean:
            QMessageBox.information(self, "Teks Kosong", "Isi Teks Caption Awal terlebih dahulu untuk didengarkan.")
            return

        import asyncio
        import tempfile
        from atro.core.logging_utils import JobLogger

        self.hook_test_tts_btn.setEnabled(False)
        self.hook_test_tts_btn.setText("Membuat Suara...")
        settings = self._settings_provider()
        tmp_base = Path(tempfile.gettempdir()) / "atro_studio_tts_preview"
        ffprobe_p = None
        try:
            from atro.core.preflight import resolve_binary

            ffprobe_p = resolve_binary("ffprobe", settings.bin_dir)
        except Exception:
            ffprobe_p = None

        def _worker() -> None:
            try:
                log_tmp = Path(tempfile.gettempdir()) / "atro_studio_tts.log"
                logger = JobLogger("tts_preview", log_tmp)
                tts_rate, tts_pitch = resolve_tts_prosody(
                    tts_style=getattr(settings, "tts_style", "energetic"),
                    rate=getattr(settings, "tts_rate", None),
                    pitch=getattr(settings, "tts_pitch", None),
                )
                audio_path, dur = asyncio.run(
                    synthesize_opening_voiceover(
                        text=raw_txt,
                        output_audio_path=tmp_base,
                        voice=settings.tts_voice,
                        rate=tts_rate,
                        ffprobe_path=ffprobe_p,
                        logger=logger,
                        pitch=tts_pitch,
                    )
                )
                self._tts_audition_ready.emit(str(audio_path) if audio_path else "", float(dur), "")
            except Exception as exc:
                self._tts_audition_ready.emit("", 0.0, str(exc))

        threading.Thread(target=_worker, daemon=True).start()

    def _on_tts_audition_ready(self, audio_path_str: str, dur: float, err_msg: str) -> None:
        self.hook_test_tts_btn.setEnabled(True)
        self.hook_test_tts_btn.setText("Dengar Suara Caption")
        if err_msg or not audio_path_str or not Path(audio_path_str).is_file():
            self.hook_intro_info_lbl.setText(
                f"Gagal memutar suara preview: {err_msg or 'TTS tidak tersedia.'}"
            )
            return
        self._tts_tmp_audio = Path(audio_path_str)
        self.hook_intro_info_lbl.setText(f"Memutar suara pembuka ({dur:.1f}s)...")
        play_audio_preview_file(self, self._tts_tmp_audio)

    # --- Contextual SFX Cue CRUD ---
    def _reload_sfx_cues_table(self) -> None:
        if not hasattr(self, "sfx_cues_table"):
            return
        self.sfx_cues_table.blockSignals(True)
        self.sfx_cues_table.setRowCount(0)
        for cue in self._config.audio.sfx_cues:
            self._insert_sfx_cue_row(cue)
        self.sfx_cues_table.blockSignals(False)

    def _insert_sfx_cue_row(self, cue: ComposerSfxCue) -> None:
        from atro.modules.cutter.sfx import get_sfx_context, list_all_sfx_names

        row = self.sfx_cues_table.rowCount()
        self.sfx_cues_table.insertRow(row)
        self.sfx_cues_table.setItem(row, 0, QTableWidgetItem(f"{cue.time_sec:.2f}"))

        sfx_combo = QComboBox()
        sfx_combo.setEditable(True)
        for nm in list_all_sfx_names():
            sfx_combo.addItem(nm, nm)
            spec = get_sfx_context(nm)
            if spec is not None:
                idx = sfx_combo.count() - 1
                sfx_combo.setItemData(
                    idx,
                    f"[{spec.category}] {spec.usage_id} | Zoom: {spec.zoom_role}",
                    Qt.ItemDataRole.ToolTipRole,
                )
        if cue.sfx_name and sfx_combo.findText(cue.sfx_name) < 0:
            sfx_combo.addItem(cue.sfx_name, cue.sfx_name)
        sfx_combo.setCurrentText(cue.sfx_name)
        spec_cur = get_sfx_context(cue.sfx_name)
        if spec_cur is not None:
            sfx_combo.setToolTip(f"[{spec_cur.category}] {spec_cur.usage_id} | Zoom: {spec_cur.zoom_role}")
        sfx_combo.currentTextChanged.connect(lambda _t: self._sync_sfx_cues_from_table())
        self.sfx_cues_table.setCellWidget(row, 1, sfx_combo)

        self.sfx_cues_table.setItem(row, 2, QTableWidgetItem(f"{cue.volume:.2f}"))

    def _preview_selected_sfx_cue(self) -> None:
        from atro.modules.cutter.sfx import resolve_transition_sfx_path

        row = self.sfx_cues_table.currentRow()
        if row < 0 and self.sfx_cues_table.rowCount() > 0:
            row = 0
        if row < 0:
            return
        sfx_w = self.sfx_cues_table.cellWidget(row, 1)
        name = sfx_w.currentText().strip() if isinstance(sfx_w, QComboBox) else ""
        wav = resolve_transition_sfx_path(name)
        if wav is not None and wav.is_file():
            play_audio_preview_file(self, wav)

    def _on_sfx_cue_cell_changed(self, _row: int, _col: int) -> None:
        if not self._syncing_ui:
            self._sync_sfx_cues_from_table()

    def _sync_sfx_cues_from_table(self) -> None:
        cues: list[ComposerSfxCue] = []
        for r in range(self.sfx_cues_table.rowCount()):
            try:
                t_it = self.sfx_cues_table.item(r, 0)
                v_it = self.sfx_cues_table.item(r, 2)
                sfx_w = self.sfx_cues_table.cellWidget(r, 1)
                t_sec = max(0.0, float(t_it.text()) if t_it else 0.0)
                vol = max(0.05, min(1.0, float(v_it.text()) if v_it else 0.75))
                name = sfx_w.currentText().strip() if isinstance(sfx_w, QComboBox) else "pop"
                if name:
                    cues.append(ComposerSfxCue(time_sec=round(t_sec, 3), sfx_name=name, volume=round(vol, 2)))
            except Exception:
                continue
        cues.sort(key=lambda c: c.time_sec)
        self._config.audio.sfx_cues = cues

    def _add_sfx_cue_row(self) -> None:
        from atro.modules.cutter.sfx import list_all_sfx_names

        names = list_all_sfx_names()
        default_name = names[0] if names else "pop"
        cue = ComposerSfxCue(time_sec=round(self._rel_time_sec, 2), sfx_name=default_name, volume=0.75)
        self.sfx_cues_table.blockSignals(True)
        self._insert_sfx_cue_row(cue)
        self.sfx_cues_table.blockSignals(False)
        self._config.audio.contextual_sfx_enabled = True
        self.ctx_sfx_chk.blockSignals(True)
        self.ctx_sfx_chk.setChecked(True)
        self.ctx_sfx_chk.blockSignals(False)
        self._sync_sfx_cues_from_table()

    def _remove_sfx_cue_row(self) -> None:
        row = self.sfx_cues_table.currentRow()
        if row >= 0:
            self.sfx_cues_table.removeRow(row)
            self._sync_sfx_cues_from_table()

    # --- Comment Bubble CRUD ---
    def _reload_comment_bubble_list(self) -> None:
        self.cb_list.blockSignals(True)
        self.cb_list.clear()
        for b in self._config.overlays.comment_bubbles:
            item = QListWidgetItem(f"{b.author_label} {b.username} [{b.start_sec:.1f}-{b.end_sec:.1f}s]")
            self.cb_list.addItem(item)
        self.cb_list.blockSignals(False)
        if self._config.overlays.comment_bubbles:
            self.cb_list.setCurrentRow(0)
            self._on_bubble_selected(0)
        else:
            self._on_bubble_selected(-1)

    def _on_bubble_selected(self, row: int) -> None:
        bubbles = self._config.overlays.comment_bubbles
        valid = 0 <= row < len(bubbles)
        for w in (
            self.cb_enabled_chk,
            self.cb_label_edit,
            self.cb_user_edit,
            self.cb_text_edit,
            self.cb_start_spin,
            self.cb_end_spin,
            self.cb_y_spin,
            self.cb_av_col_btn,
            self.cb_av_btn,
        ):
            w.setEnabled(valid)
        if not valid:
            return
        b = bubbles[row]
        prev = self._syncing_ui
        self._syncing_ui = True
        self.cb_enabled_chk.setChecked(b.enabled)
        self.cb_label_edit.setText(b.author_label)
        self.cb_user_edit.setText(b.username)
        self.cb_text_edit.setText(b.text)
        self.cb_start_spin.setValue(b.start_sec)
        self.cb_end_spin.setValue(b.end_sec)
        self.cb_y_spin.setValue(b.pos_y)
        self.cb_av_col_btn.set_color_hex(b.avatar_color_hex)
        self._syncing_ui = prev

    def _on_bubble_fields_changed(self) -> None:
        if self._syncing_ui:
            return
        row = self.cb_list.currentRow()
        bubbles = self._config.overlays.comment_bubbles
        if not (0 <= row < len(bubbles)):
            return
        b = bubbles[row]
        b.enabled = self.cb_enabled_chk.isChecked()
        b.author_label = self.cb_label_edit.text()
        b.username = self.cb_user_edit.text()
        b.text = self.cb_text_edit.text()
        b.start_sec = self.cb_start_spin.value()
        b.end_sec = max(b.start_sec + 0.2, self.cb_end_spin.value())
        b.pos_y = self.cb_y_spin.value()
        b.avatar_color_hex = self.cb_av_col_btn.color_hex()
        item = self.cb_list.item(row)
        if item is not None:
            item.setText(f"{b.author_label} {b.username} [{b.start_sec:.1f}-{b.end_sec:.1f}s]")
        self._refresh_preview()

    def _add_comment_bubble(self) -> None:
        idx = len(self._config.overlays.comment_bubbles) + 1
        new_b = CommentBubbleItem(
            id=f"cb_{idx}",
            start_sec=round(self._rel_time_sec, 1),
            end_sec=round(self._rel_time_sec + 3.5, 1),
        )
        self._config.overlays.comment_bubbles.append(new_b)
        self._reload_comment_bubble_list()
        self.cb_list.setCurrentRow(len(self._config.overlays.comment_bubbles) - 1)
        self._refresh_preview()

    def _remove_comment_bubble(self) -> None:
        row = self.cb_list.currentRow()
        if 0 <= row < len(self._config.overlays.comment_bubbles):
            self._config.overlays.comment_bubbles.pop(row)
            self._reload_comment_bubble_list()
            self._refresh_preview()

    def _browse_bubble_avatar(self) -> None:
        row = self.cb_list.currentRow()
        if not (0 <= row < len(self._config.overlays.comment_bubbles)):
            return
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Pilih Avatar Comment Bubble", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if chosen:
            self._config.overlays.comment_bubbles[row].avatar_path = chosen
            self._refresh_preview()

    # --- File Pickers & Auto-Detect ---
    def _browse_font_file(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Pilih Font Subtitle Lokal", "", "Fonts (*.ttf *.otf)"
        )
        if chosen:
            self._config.subtitles.custom_font_path = chosen
            self.custom_font_lbl.setText(Path(chosen).name)
            self._refresh_preview()

    def _browse_watermark_logo(self) -> None:
        chosen, _ = QFileDialog.getOpenFileName(
            self, "Pilih Logo Watermark PNG", "", "Images (*.png *.jpg *.jpeg *.webp)"
        )
        if chosen:
            self._config.overlays.watermark.logo_path = chosen
            self._config.overlays.watermark.enabled = True
            self.wm_enabled_chk.setChecked(True)
            self._refresh_preview()

    def _clear_watermark_logo(self) -> None:
        self._config.overlays.watermark.logo_path = None
        self._refresh_preview()

    def _browse_bgm_folder(self) -> None:
        chosen = QFileDialog.getExistingDirectory(self, "Pilih Folder Backsound Lokal")
        if chosen:
            self._config.audio.backsound_dir = chosen
            self.bgm_dir_edit.setText(chosen)
            self._refresh_bgm_tracks_combo(chosen, self._config.audio.selected_track_filename)

    def _refresh_bgm_tracks_combo(self, bgm_dir_str: str, selected: Optional[str]) -> None:
        self.bgm_track_combo.blockSignals(True)
        self.bgm_track_combo.clear()
        bgm_path = Path(bgm_dir_str) if bgm_dir_str else None
        default_dir = (get_app_base_dir() / "backsound").resolve()
        allow_fallback = bgm_path is None or bgm_path.resolve() == default_dir
        tracks = resolve_backsound_tracks(bgm_path, allow_builtin_fallback=allow_fallback)
        if not tracks:
            self.bgm_track_combo.addItem("(Folder kosong)", None)
        else:
            for t in tracks:
                self.bgm_track_combo.addItem(t.name, t.name)
            if selected:
                idx = self.bgm_track_combo.findData(selected)
                if idx >= 0:
                    self.bgm_track_combo.setCurrentIndex(idx)
        self.bgm_track_combo.blockSignals(False)

    def _pick_random_bgm_track(self) -> None:
        import random

        count = self.bgm_track_combo.count()
        if count <= 0 or self.bgm_track_combo.itemData(0) is None:
            return
        idx = random.randrange(0, count)
        self.bgm_mode_combo.setCurrentIndex(self.bgm_mode_combo.findData("manual"))
        self.bgm_track_combo.setCurrentIndex(idx)
        self._on_ui_mutated()

    def _active_clip_focus_hints(self) -> list:
        if self._analysis is None:
            return []
        for c in self._analysis.clips:
            if abs(float(c.start_time) - float(self._config.timing.start_time)) < 0.8:
                return list(getattr(c, "focus_hints", []) or [])
        return []

    def _run_auto_detect_crops(self) -> None:
        if self._source_path is None or not self._source_path.is_file():
            return
        p_start, p_end = self._effective_window()
        src_path = self._source_path
        layout_snap = self._config.layout.model_copy(deep=True)
        mode = layout_snap.mode
        src_w = self._download.width if self._download else 1920
        src_h = self._download.height if self._download else 1080
        fps = self._download.fps if self._download else 30.0
        job_dir = Path(self._job_state.workspace_dir) if self._job_state is not None else None
        hints = self._active_clip_focus_hints()
        segs_tr = list(self._transcript_segments)
        sfx_snap = [c.model_copy(deep=True) for c in self._config.audio.sfx_cues]

        self._detect_request_id += 1
        req_id = self._detect_request_id
        self._detect_in_progress = True
        self._config.layout.framing_tracking_mode = "auto_face"
        self._config.layout.top_crop.auto_detect = True
        self._config.layout.bottom_crop.auto_detect = True
        self.auto_detect_btn.setEnabled(False)
        self.auto_detect_btn.setText("Mendeteksi Pembicara && Angle...")

        def _worker() -> None:
            try:
                segs = detect_composer_shot_crops_sync(
                    source_path=src_path,
                    start_sec=p_start,
                    end_sec=p_end,
                    mode=mode,
                    src_w=src_w,
                    src_h=src_h,
                    fps=fps,
                    layout=layout_snap,
                    job_dir=job_dir,
                    focus_hints=hints,
                    transcript_segments=segs_tr,
                    sfx_cues=sfx_snap,
                )
            except Exception:
                segs = []
            self._auto_detect_done.emit(req_id, str(src_path), segs)

        threading.Thread(target=_worker, daemon=True).start()

    def _on_auto_detect_finished(self, req_id: int, src_str: str, segs_obj: object) -> None:
        if req_id != self._detect_request_id:
            return
        self._detect_in_progress = False
        self.auto_detect_btn.setEnabled(True)

        segs = list(segs_obj) if isinstance(segs_obj, list) else []
        if segs and self._source_path is not None and str(self._source_path) == src_str:
            lay = self._config.layout
            lay.shot_crops = segs
            lay.framing_tracking_mode = "auto_face"
            if lay.top_crop.auto_detect:
                lay.top_crop = segs[0].top_crop.model_copy(deep=True)
            if lay.bottom_crop.auto_detect and segs[0].bottom_crop is not None:
                lay.bottom_crop = segs[0].bottom_crop.model_copy(deep=True)
            if self._job_state is not None:
                save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
            self.auto_detect_btn.setText(
                f"Deteksi Wajah ({len(segs)} Angle)" if len(segs) > 1 else "Deteksi Wajah Otomatis"
            )
            self._sync_crop_spins_from_config()
            self._refresh_preview()
        else:
            self.auto_detect_btn.setText("Deteksi Wajah Otomatis")

    # --- Interactive Face Lane & Speaker Corrections ---
    def _on_lane_seek(self, rel_t: float) -> None:
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        self._rel_time_sec = max(0.0, min(dur, float(rel_t)))
        self._refresh_preview()

    def _on_lane_split(self, t_sec: float) -> None:
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        lay = self._config.layout
        if not lay.shot_crops:
            lay.shot_crops = [
                ShotCropSegment(
                    t_start=0.0,
                    t_end=round(dur, 3),
                    top_crop=lay.top_crop.model_copy(deep=True),
                    speaker_id="SPK_1",
                    reason="manual",
                )
            ]
        for i, seg in enumerate(lay.shot_crops):
            if seg.t_start + 0.35 <= t_sec <= seg.t_end - 0.35:
                orig_end = seg.t_end
                seg.t_end = round(t_sec, 3)
                new_seg = seg.model_copy(deep=True)
                new_seg.t_start = round(t_sec, 3)
                new_seg.t_end = orig_end
                new_seg.reason = "manual"
                lay.shot_crops.insert(i + 1, new_seg)
                break
        lay.framing_tracking_mode = "auto_face"
        if self._job_state is not None:
            save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
        self._refresh_preview()

    def _on_lane_speaker_assigned(self, seg_idx: int, speaker_id: str) -> None:
        lay = self._config.layout
        if 0 <= seg_idx < len(lay.shot_crops):
            seg = lay.shot_crops[seg_idx]
            seg.speaker_id = speaker_id
            seg.reason = "manual"
            seg.top_crop.label = lay.speaker_aliases.get(speaker_id, speaker_id)
            if self._job_state is not None:
                save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
            self._refresh_preview()

    def _on_lane_pin_speaker(self, speaker_id: str) -> None:
        self._config.layout.pinned_speaker_id = speaker_id or None
        self._syncing_ui = True
        self.pin_speaker_combo.setCurrentIndex(
            max(0, self.pin_speaker_combo.findData(speaker_id or ""))
        )
        self._syncing_ui = False
        self._run_auto_detect_crops()

    def _on_lane_apply_crop(self, seg_idx: int) -> None:
        lay = self._config.layout
        if 0 <= seg_idx < len(lay.shot_crops):
            seg = lay.shot_crops[seg_idx]
            seg.top_crop = lay.top_crop.model_copy(deep=True)
            seg.top_crop.auto_detect = False
            seg.reason = "manual"
            if self._job_state is not None:
                save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
            self._refresh_preview()

    def _on_lane_redetect_from(self, t_sec: float) -> None:
        if self._source_path is None or not self._source_path.is_file():
            return
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        split_rel = max(0.0, min(dur - 0.5, float(t_sec)))
        tail_segs = detect_composer_shot_crops_sync(
            source_path=self._source_path,
            start_sec=p_start + split_rel,
            end_sec=p_end,
            mode=self._config.layout.mode,
            src_w=self._download.width if self._download else 1920,
            src_h=self._download.height if self._download else 1080,
            fps=self._download.fps if self._download else 30.0,
            layout=self._config.layout,
            job_dir=Path(self._job_state.workspace_dir) if self._job_state is not None else None,
            focus_hints=self._active_clip_focus_hints(),
            transcript_segments=self._transcript_segments,
        )
        if not tail_segs:
            return
        kept: list[ShotCropSegment] = []
        for s in self._config.layout.shot_crops:
            if s.t_start >= split_rel - 0.05:
                continue
            cp = s.model_copy(deep=True)
            cp.t_end = min(cp.t_end, round(split_rel, 3))
            if cp.t_end - cp.t_start >= 0.15:
                kept.append(cp)
        for ts in tail_segs:
            ts.t_start = round(split_rel + ts.t_start, 3)
            ts.t_end = min(round(dur, 3), round(split_rel + ts.t_end, 3))
            if ts.t_end - ts.t_start >= 0.15:
                kept.append(ts)
        if kept:
            kept[0].t_start = 0.0
            kept[-1].t_end = round(dur, 3)
            self._config.layout.shot_crops = kept
            self._config.layout.framing_tracking_mode = "auto_face"
            if self._job_state is not None:
                save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
            self._refresh_preview()

    def _on_apply_speaker_alias(self) -> None:
        alias = self.speaker_alias_edit.text().strip()
        if not alias:
            return
        lay = self._config.layout
        active_spk: Optional[str] = None
        for seg in lay.shot_crops:
            if seg.t_start <= self._rel_time_sec <= seg.t_end and seg.speaker_id:
                active_spk = seg.speaker_id
                break
        if active_spk is None:
            active_spk = lay.pinned_speaker_id or "SPK_1"
        lay.speaker_aliases[active_spk] = alias
        for seg in lay.shot_crops:
            if seg.speaker_id == active_spk:
                seg.top_crop.label = alias
        if self._job_state is not None:
            save_job_clip_config(Path(self._job_state.workspace_dir), self._config)
        self._refresh_preview()

    # --- Transcript Table Editing ---
    def _reload_transcript_table(self) -> None:
        self.tr_table.blockSignals(True)
        self.tr_table.setRowCount(0)
        for ov in self._config.transcript_overrides:
            self._insert_transcript_row(ov)
        self.tr_table.blockSignals(False)

    def _insert_transcript_row(self, ov: TranscriptSegmentOverride) -> None:
        row = self.tr_table.rowCount()
        self.tr_table.insertRow(row)
        self.tr_table.setItem(row, 0, QTableWidgetItem(f"{ov.start:.2f}"))
        self.tr_table.setItem(row, 1, QTableWidgetItem(f"{ov.end:.2f}"))

        spk_combo = QComboBox()
        spk_combo.addItems(["SPEAKER_1", "SPEAKER_2", "ACTION"])
        spk_combo.setCurrentText(ov.speaker or "SPEAKER_1")
        spk_combo.currentTextChanged.connect(lambda _t: self._sync_transcript_from_table())
        self.tr_table.setCellWidget(row, 2, spk_combo)

        self.tr_table.setItem(row, 3, QTableWidgetItem(ov.text))

    def _on_transcript_cell_changed(self, _row: int, _col: int) -> None:
        if not self._syncing_ui:
            self._sync_transcript_from_table()

    def _sync_transcript_from_table(self) -> None:
        old_overrides = list(self._config.transcript_overrides)
        overrides: list[TranscriptSegmentOverride] = []
        for r in range(self.tr_table.rowCount()):
            try:
                st_it = self.tr_table.item(r, 0)
                en_it = self.tr_table.item(r, 1)
                tx_it = self.tr_table.item(r, 3)
                spk_w = self.tr_table.cellWidget(r, 2)
                st = max(0.0, float(st_it.text()) if st_it else 0.0)
                en = max(st + 0.2, float(en_it.text()) if en_it else st + 2.0)
                txt = (tx_it.text() if tx_it else "").strip()
                spk = spk_w.currentText() if isinstance(spk_w, QComboBox) else "SPEAKER_1"
                old_words = (
                    list(old_overrides[r].words)
                    if r < len(old_overrides)
                    and len(old_overrides[r].words) == len(txt.split())
                    and abs(old_overrides[r].start - st) < 0.05
                    and abs(old_overrides[r].end - en) < 0.05
                    else []
                )
                if txt:
                    overrides.append(
                        TranscriptSegmentOverride(
                            index=r,
                            start=st,
                            end=en,
                            text=txt,
                            speaker=spk,
                            words=old_words,
                        )
                    )
            except Exception:
                continue
        self._config.transcript_overrides = overrides
        self._refresh_preview()

    def _add_transcript_row(self) -> None:
        p_start, _ = self._effective_window()
        st = round(p_start + self._rel_time_sec, 2)
        ov = TranscriptSegmentOverride(
            index=len(self._config.transcript_overrides),
            start=st,
            end=round(st + 2.5, 2),
            text="Teks subtitle baru",
            speaker="SPEAKER_1",
        )
        self.tr_table.blockSignals(True)
        self._insert_transcript_row(ov)
        self.tr_table.blockSignals(False)
        self._sync_transcript_from_table()

    def _remove_transcript_row(self) -> None:
        row = self.tr_table.currentRow()
        if row >= 0:
            self.tr_table.removeRow(row)
            self._sync_transcript_from_table()

    # --- Timeline & Playback ---
    def _effective_window(self) -> tuple[float, float]:
        pad = max(0.0, float(self._config.timing.padding_sec))
        p_start = max(0.0, round(self._config.timing.start_time - pad, 3))
        p_end = min(self._video_duration_sec, round(self._config.timing.end_time + pad, 3))
        if p_end <= p_start:
            p_end = round(p_start + 1.0, 3)
        return p_start, p_end

    def _on_trim_changed(self) -> None:
        if self._syncing_ui:
            return
        st = self.trim_start_spin.value()
        en = max(st + 0.5, self.trim_end_spin.value())
        pad = self.trim_pad_spin.value()
        self._config.timing.start_time = round(st, 3)
        self._config.timing.end_time = round(en, 3)
        self._config.timing.padding_sec = round(pad, 3)
        if self._transcript_segments and not self._config.transcript_overrides:
            self._config.transcript_overrides = extract_transcript_overrides(
                self._transcript_segments, st, en, pad
            )
            self._reload_transcript_table()
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        self._rel_time_sec = min(dur, max(0.0, self._rel_time_sec))
        self._refresh_preview()

    def _toggle_playback(self) -> None:
        if self._is_playing:
            self._pause_playback()
        else:
            self._is_playing = True
            self.play_btn.setText("Pause")
            self.play_btn.setIcon(create_vector_icon("pause", "#FFFFFF", 13))
            self._play_timer.start()

    def _pause_playback(self) -> None:
        self._is_playing = False
        self._play_timer.stop()
        self.play_btn.setText("Play")
        self.play_btn.setIcon(create_vector_icon("play", "#FFFFFF", 13))

    def _on_playback_tick(self) -> None:
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        prev_t = self._rel_time_sec
        self._rel_time_sec += 0.033
        wrapped = False
        if self._rel_time_sec >= dur:
            self._rel_time_sec = 0.0
            wrapped = True
        if self.isVisible() and self._config.audio.contextual_sfx_enabled and self._config.audio.sfx_cues:
            from atro.modules.cutter.sfx import resolve_transition_sfx_path

            for cue in self._config.audio.sfx_cues:
                ct = float(cue.time_sec)
                hit = (prev_t <= ct < self._rel_time_sec) if not wrapped else (prev_t <= ct <= dur)
                if hit:
                    wav = resolve_transition_sfx_path(cue.sfx_name)
                    if wav is not None and wav.is_file():
                        play_audio_preview_file(self, wav)
                    break
        self._sync_timeline_slider(dur)
        self._refresh_preview()

    def _on_slider_scrubbed(self, val: int) -> None:
        if self._syncing_ui:
            return
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        self._rel_time_sec = (val / 1000.0) * dur
        self._refresh_preview()

    def _sync_timeline_slider(self, dur: float) -> None:
        self.timeline_slider.blockSignals(True)
        self.timeline_slider.setValue(int(round(max(0.0, min(1.0, self._rel_time_sec / max(0.1, dur))) * 1000)))
        self.timeline_slider.blockSignals(False)

    def _refresh_preview(self) -> None:
        p_start, p_end = self._effective_window()
        dur = max(0.5, p_end - p_start)
        self._rel_time_sec = max(0.0, min(dur, self._rel_time_sec))
        self._sync_timeline_slider(dur)
        self.time_readout_lbl.setText(f"{self._rel_time_sec:05.2f}s / {dur:05.2f}s")

        src_ts = p_start + self._rel_time_sec
        frame_bgr = self._frame_cache.get_frame(self._source_path, src_ts)
        prev_frame_bgr = None
        if self._config.layout.framing_tracking_mode == "auto_face" and len(self._config.layout.shot_crops) > 1:
            tr_win = active_transition_window_at(
                self._config.layout.shot_crops,
                self._config.layout.transition,
                self._rel_time_sec,
            )
            if tr_win is not None:
                prev_ts = max(p_start, p_start + tr_win[2].cut_time_sec - 0.04)
                prev_frame_bgr = self._frame_cache.get_frame(self._source_path, prev_ts)

        self.crop_selector.set_state(self._config, frame_bgr, rel_time_sec=self._rel_time_sec)
        if hasattr(self.face_lane, "set_composer_data"):
            self.face_lane.set_composer_data(self._config, self._transcript_segments, p_start)
        self.face_lane.set_state(
            shots=self._config.layout.shot_crops,
            duration_sec=dur,
            rel_time_sec=self._rel_time_sec,
            aliases=self._config.layout.speaker_aliases,
            pinned_speaker_id=self._config.layout.pinned_speaker_id,
        )
        if hasattr(self, "transcript_panel"):
            self.transcript_panel.update_playhead(self._rel_time_sec)
        self._sync_crop_spins_from_config()
        self.preview_canvas.render_state(
            source_frame_bgr=frame_bgr,
            config=self._config,
            rel_time_sec=self._rel_time_sec,
            segments=self._transcript_segments,
            clip_start_sec=p_start,
            clip_end_sec=p_end,
            prev_source_frame_bgr=prev_frame_bgr,
        )

    def _on_export_clicked(self) -> None:
        self._pause_playback()
        cfg = self.current_config()
        if self._job_state is not None:
            save_job_clip_config(Path(self._job_state.workspace_dir), cfg)
            self.render_requested.emit(self._job_state.job_id, cfg)
        elif self._source_path is not None and self._source_path.is_file():
            self.standalone_render_requested.emit(str(self._source_path), cfg)
        else:
            QMessageBox.information(
                self,
                "Belum Ada Video",
                "Pilih job klip yang sudah diproses atau klik 'Muat Video...' terlebih dahulu.",
            )

    def apply_current_style_to_clips(
        self,
        clip_indices: list[int],
        reset_auto_face: bool = True,
    ) -> int:
        """Apply active Studio style & layout settings to specified clips and persist JSON."""
        if self._job_state is None or self._analysis is None or not self._analysis.clips:
            return 0
        ws_dir = Path(self._job_state.workspace_dir)
        settings = self._settings_provider()
        style_cfg = self.current_config()
        updated = 0
        for idx in dict.fromkeys(clip_indices):
            if idx < 1 or idx > len(self._analysis.clips):
                continue
            if idx == style_cfg.clip_index:
                target_cfg = style_cfg.model_copy(deep=True)
                if reset_auto_face and target_cfg.layout.framing_tracking_mode == "auto_face":
                    target_cfg.layout.top_crop.auto_detect = True
                    target_cfg.layout.bottom_crop.auto_detect = True
                    target_cfg.layout.shot_crops = []
            else:
                clip = self._analysis.clips[idx - 1]
                cfg_file = ws_dir / "clip_configs" / f"clip_{idx:02d}.json"
                existed = cfg_file.is_file()
                target_cfg = load_or_create_job_clip_config(
                    job_dir=ws_dir,
                    clip_index=idx,
                    clip_title=clip.title,
                    start_time=clip.start_time,
                    end_time=clip.end_time,
                    edit_format=self._job_state.request.edit_format,
                    padding_sec=self._job_state.request.padding_sec,
                    transcript_segments=self._transcript_segments,
                    backsound_dir=str(settings.backsound_dir),
                )
                if not existed:
                    apply_initial_style_overrides(
                        target_cfg,
                        self._job_state.request.initial_style_overrides,
                    )
                apply_style_template_from_config(
                    style_cfg,
                    target_cfg,
                    reset_auto_face=reset_auto_face,
                )
            save_job_clip_config(ws_dir, target_cfg)
            updated += 1
        return updated

    def _on_apply_style_all_clicked(self) -> None:
        if self._job_state is None or self._analysis is None or not self._analysis.clips:
            QMessageBox.information(
                self,
                "Belum Ada Job",
                "Pilih job yang sudah selesai dari Daftar Job untuk menerapkan gaya ke semua klip.",
            )
            return
        all_indices = list(range(1, len(self._analysis.clips) + 1))
        count = self.apply_current_style_to_clips(all_indices, reset_auto_face=True)
        self.style_applied_to_all.emit(count)

    def set_advanced_mode(self, enabled: bool) -> None:
        """Toggle advanced Inspector sub-panels cleanly within the 4 Creator Studio tabs."""
        is_pro = bool(enabled)
        self._advanced_mode = is_pro
        for idx in range(self.ctrl_tabs.count()):
            self.ctrl_tabs.setTabVisible(idx, True)
        self._div_grp.setVisible(is_pro)
        self._blur_grp.setVisible(is_pro or self._config.layout.mode == "blurred_frame")
        self._pip_grp.setVisible(is_pro or self._config.layout.mode == "pip_facecam")
        self.manual_crop_coords_chk.setVisible(is_pro)
        if not is_pro:
            self.manual_crop_coords_chk.setChecked(False)

    # --- Dark Creator Studio Panel Interactions ---
    def _on_layout_card_clicked(self, card_key: str, layout_mode: str, blur_aspect: str) -> None:
        self._syncing_ui = True
        try:
            lm_idx = self.layout_mode_combo.findData(layout_mode)
            if lm_idx >= 0:
                self.layout_mode_combo.setCurrentIndex(lm_idx)
            if blur_aspect in ("1:1", "4:5", "16:9"):
                self.blur_aspect_combo.setCurrentText(blur_aspect)
        finally:
            self._syncing_ui = False
        self._on_ui_mutated()

    def _on_subtitle_card_clicked(self, recipe_id: str) -> None:
        idx = self.recipe_combo.findData(recipe_id)
        if idx >= 0:
            self.recipe_combo.setCurrentIndex(idx)
        apply_caption_recipe(self._config, recipe_id)
        self._load_config_into_ui(self._config)

    def _on_title_inline_edited(self) -> None:
        if self._syncing_ui:
            return
        new_title = self.studio_title_edit.text().strip()
        if new_title:
            self._config.clip_title = new_title

    def _on_left_clip_clicked(self, clip_index: int) -> None:
        idx = self.clip_selector_combo.findData(clip_index)
        if idx >= 0 and idx != self.clip_selector_combo.currentIndex():
            self.clip_selector_combo.setCurrentIndex(idx)

    def _on_interactive_transcript_edited(self, seg_index: int, new_text: str) -> None:
        if self._syncing_ui or not new_text.strip():
            return
        updated = False
        for ov in self._config.transcript_overrides:
            if ov.index == seg_index:
                ov.text = new_text.strip()
                ov.words = []
                updated = True
                break
        if not updated and 0 <= seg_index < len(self._transcript_segments):
            seg = self._transcript_segments[seg_index]
            self._config.transcript_overrides.append(
                TranscriptSegmentOverride(
                    index=seg_index,
                    start=seg.start,
                    end=seg.end,
                    text=new_text.strip(),
                    speaker="SPEAKER_1",
                    words=[],
                )
            )
            self._config.transcript_overrides.sort(key=lambda o: o.start)
        self._reload_transcript_table()
        p_start, p_end = self._effective_window()
        ov_map = {str(ov.index): ov.text for ov in self._config.transcript_overrides}
        if hasattr(self, "transcript_panel"):
            self.transcript_panel.load_segments(
                self._transcript_segments,
                clip_start_sec=p_start,
                clip_end_sec=p_end,
                overrides=ov_map,
            )
        self._refresh_preview()

    def _reset_interactive_transcript(self) -> None:
        p_start, p_end = self._effective_window()
        self._config.transcript_overrides = extract_transcript_overrides(
            self._transcript_segments, p_start, p_end
        )
        self._load_config_into_ui(self._config)

    def _on_zoom_changed(self) -> None:
        z = float(self.zoom_combo.currentData() or 1.0)
        self.preview_canvas.set_zoom_factor(z)

    def _on_safe_zone_toggled(self, checked: bool) -> None:
        self.preview_canvas.set_safe_zone_enabled(checked)

    def _on_canvas_overlay_selected(self, overlay_name: str) -> None:
        if overlay_name == "subtitle":
            self.ctrl_tabs.setCurrentIndex(1)
        elif overlay_name in ("hook_banner", "comment_bubble", "watermark"):
            self.ctrl_tabs.setCurrentIndex(2)

    def _on_timeline_track_mutated(self) -> None:
        self._syncing_ui = True
        try:
            self.hook_dur_spin.setValue(self._config.overlays.hook_banner.duration_sec)
            self._reload_comment_bubble_list()
            self._reload_sfx_cues_table()
        finally:
            self._syncing_ui = False
        self._refresh_preview()

    def _on_timeline_trim_dragged(self, rel_s: float, rel_e: float) -> None:
        # Update preview scrub time cleanly during trim handle feedback
        self._rel_time_sec = rel_s
        self._refresh_preview()

    def open_batch_render_dialog(self, preselected_indices: Optional[list[int]] = None) -> None:
        if self._job_state is None or self._analysis is None or not self._analysis.clips:
            QMessageBox.information(
                self,
                "Belum Ada Klip Job",
                "Batch edit/render tersedia untuk klip dari job yang sudah selesai ditranscribe & dipotong.",
            )
            return
        self._pause_playback()
        pre = (
            preselected_indices
            if preselected_indices is not None
            else self._preselected_batch_indices
        )
        dlg = BatchClipRenderDialog(
            self._analysis.clips,
            preselected_indices=pre,
            parent=self,
        )
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        indices = dlg.selected_clip_indices()
        apply_style = dlg.should_apply_style()
        redetect = dlg.should_redetect_faces()
        if dlg.action_mode == "save_only":
            if apply_style:
                count = self.apply_current_style_to_clips(indices, reset_auto_face=redetect)
                QMessageBox.information(
                    self,
                    "Pengaturan Batch Disimpan",
                    f"Gaya Studio disimpan ke {count} klip terpilih.",
                )
            return

        style_cfg = self.current_config() if apply_style else None
        if style_cfg is not None:
            # Persist active clip changes if active clip was edited before dispatching batch
            save_job_clip_config(Path(self._job_state.workspace_dir), style_cfg)
        self.batch_render_requested.emit(self._job_state.job_id, indices, style_cfg, redetect)

    def _on_caption_recipe_selected(self) -> None:
        if self._syncing_ui:
            return
        recipe_id = self.recipe_combo.currentData() or "hormozi_viral"
        apply_caption_recipe(self._config, str(recipe_id))
        self._load_config_into_ui(self._config)

    def _refresh_social_copywriting(self) -> None:
        title = self._config.overlays.hook_banner.text.strip() or self._config.clip_title
        plat = (
            getattr(self._job_state.request, "platform_target", "youtube_shorts")
            if self._job_state is not None
            else "youtube_shorts"
        )
        copy_pack = generate_social_copywriting(
            clip_title=title,
            reason=self._current_clip_reason,
            preset_id=self._config.preset_id,
            platform_target=plat,
        )
        self.social_caption_edit.setPlainText(copy_pack["full_post"])

    def _copy_social_caption(self) -> None:
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(self.social_caption_edit.toPlainText())
            old = self.copy_social_btn.text()
            self.copy_social_btn.setText("Tersalin!")
            QTimer.singleShot(1400, lambda: self.copy_social_btn.setText(old))

    def closeEvent(self, event) -> None:
        self._pause_playback()
        self._frame_cache.close()
        super().closeEvent(event)
