import sys
import os
import shutil
import subprocess
import re
import traceback
import time
import copy
import json
import statistics

ffmpeg_exe = os.path.abspath("ffmpeg.exe")
os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ["PATH"]

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import demucs.separate
import demucs.audio
import soundfile as sf
import sounddevice as sd
import numpy as np
import yt_dlp 
import librosa
import torch

from PyQt6.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QSlider, QFileDialog, 
                             QFrame, QMessageBox, QProgressBar, QDialog, QListWidget,
                             QListWidgetItem, QLineEdit, QDoubleSpinBox,
                             QComboBox, QMenu, QInputDialog)
from PyQt6.QtCore import Qt, pyqtSignal, QObject, QThread, QTimer, QMutex, QRectF
from PyQt6.QtGui import QFont, QKeySequence, QShortcut, QAction, QPainter, QColor, QPen

#로딩 50ms마다 30도
class LoadingSpinner(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.angle = 0
        self.timer = QTimer(self)
        self.timer.timeout.connect(self.rotate)
        self.setFixedSize(60, 60)
        
        self.color = QColor("#00e676")
        self.bg_color = QColor("#444444")

    def rotate(self):
        self.angle = (self.angle + 30) % 360
        self.update()

    def start(self):
        self.show()
        self.timer.start(50)

    def stop(self):
        self.timer.stop()
        self.hide()

    def paintEvent(self, event):
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        
        w, h = self.width(), self.height()
        center_x, center_y = w / 2, h / 2
        radius = min(w, h) / 2 - 5
        
        rect = QRectF(center_x - radius, center_y - radius, radius * 2, radius * 2)

        pen_bg = QPen(self.bg_color)
        pen_bg.setWidth(6)
        pen_bg.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen_bg)
        painter.drawArc(rect, 0, 360 * 16)

        pen = QPen(self.color)
        pen.setWidth(6)
        pen.setCapStyle(Qt.PenCapStyle.RoundCap)
        painter.setPen(pen)
        
        painter.drawArc(rect, -self.angle * 16, -100 * 16)


class LatencyCalibrationDialog(QDialog):
    def __init__(self, mixer, parent=None):
        super().__init__(parent)
        self.mixer = mixer
        self.setWindowTitle("클릭 레이턴시 보정")
        self.setGeometry(400, 300, 450, 450)
        self.setStyleSheet("background-color: #333; color: white;")
        
        # BPM 변수
        self.target_bpm = 100.0 
        self.measured_diffs = []
        
        # 워밍업 카운트
        self.warmup_count = 3 
        self.current_tap_count = 0
        
        layout = QVBoxLayout()
        layout.setSpacing(15)
        
        info_label = QLabel("메트로놈 소리에 맞춰 버튼을 누르세요.")
        info_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        info_label.setFont(QFont("Arial", 14))
        layout.addWidget(info_label)
        
        # 탭 버튼
        self.tap_btn = QPushButton("여기를 Tap하세요!")
        self.tap_btn.setFixedSize(200, 120)
        self.tap_btn.setStyleSheet("""
            QPushButton { 
                background-color: #555; color: #aaa; 
                font-size: 24px; font-weight: bold; border-radius: 15px; 
                border: 4px solid #444;
            }
        """)
        self.tap_btn.setEnabled(False) 
        self.tap_btn.pressed.connect(self.on_tap) 
        
        btn_container = QHBoxLayout()
        btn_container.addStretch()
        btn_container.addWidget(self.tap_btn)
        btn_container.addStretch()
        layout.addLayout(btn_container)
        
        # 결과 표시 영역
        self.stats_frame = QFrame()
        self.stats_frame.setStyleSheet("background-color: #222; border-radius: 5px; padding: 10px;")
        stats_layout = QVBoxLayout(self.stats_frame)
        
        self.result_label = QLabel("현재 설정값: 0ms")
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.result_label.setFont(QFont("Arial", 16, QFont.Weight.Bold))
        self.result_label.setStyleSheet("color: #00e676;")
        
        self.detail_label = QLabel("잠시만 기다려주세요...")
        self.detail_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.detail_label.setStyleSheet("color: #aaa; font-size: 12px;")
        
        stats_layout.addWidget(self.result_label)
        stats_layout.addWidget(self.detail_label)
        layout.addWidget(self.stats_frame)
        
        # 하단 버튼
        btn_layout = QHBoxLayout()
        self.reset_btn = QPushButton("다시하기")
        self.reset_btn.clicked.connect(self.reset_measurement)
        self.reset_btn.setStyleSheet("background-color: #e65100; padding: 10px;")

        self.apply_btn = QPushButton("적용하기")
        self.apply_btn.clicked.connect(self.accept)
        self.apply_btn.setStyleSheet("background-color: #007acc; padding: 10px; font-weight: bold;")
        
        self.cancel_btn = QPushButton("취소")
        self.cancel_btn.clicked.connect(self.reject)
        self.cancel_btn.setStyleSheet("background-color: #555; padding: 10px;")
        
        btn_layout.addWidget(self.reset_btn)
        btn_layout.addWidget(self.apply_btn)
        btn_layout.addWidget(self.cancel_btn)
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)
        
        # 시작 딜레이
        QTimer.singleShot(1000, self.start_calibration)

    #
    def start_calibration(self):
        self.original_latency = self.mixer.input_latency_sec
        self.original_bpm = self.mixer.metro_bpm
        self.original_metro_state = self.mixer.metro_on
        # 음악 멈추고 메트로놈 재생
        self.mixer.stop_music()
        self.mixer.set_metro_bpm(self.target_bpm)
        self.mixer.toggle_metro(True)
        self.mixer.set_metro_volume(0.8)
        
        current_ms = int(self.original_latency * 1000)
        self.result_label.setText(f"{current_ms}ms (기존)")
        self.reset_measurement()

    def reset_measurement(self):
        self.measured_diffs = []
        self.current_tap_count = 0
        self.update_ui_state()

    def update_ui_state(self):
        if self.current_tap_count < self.warmup_count:
            left = self.warmup_count - self.current_tap_count
            self.tap_btn.setText(f"워밍업... {left}")
            self.tap_btn.setStyleSheet("background-color: #666; color: white; border-radius: 15px; border: 4px solid #555; font-size: 24px; font-weight: bold;")
            self.tap_btn.setEnabled(True)
            self.detail_label.setText("박자를 듣고 편안하게 누르세요.")
        else:
            collected = len(self.measured_diffs)
            self.tap_btn.setText("TAP!")
            self.tap_btn.setStyleSheet("background-color: #2196f3; color: white; border-radius: 15px; border: 4px solid #1976d2; font-size: 32px; font-weight: bold;")
            self.detail_label.setText(f"데이터 수집 중... ({collected}개)")
    
    #버튼 누르는 순간 tap 감지
    def on_tap(self):
        tap_time = time.perf_counter()
        
        # 워밍업 단계면 카운트만
        if self.current_tap_count < self.warmup_count:
            self.current_tap_count += 1
            self.feedback_animation()
            self.update_ui_state()
            return

        last_beat = self.mixer.last_beat_realtime
        interval = 60.0 / self.target_bpm 
        
        diff_prev = tap_time - last_beat           # 지난 박자와의 거리 (항상 양수)
        diff_next = (last_beat + interval) - tap_time # 다음 박자와의 거리
    
        
        raw_diff = diff_prev
        
        # 만약 박자 간격보다 더 큰 값이 나오면 보정
        while raw_diff > interval:
            raw_diff -= interval

        # 유효 범위 0.01초 ~ 0.6초
        if 0.01 < raw_diff < 0.6:
            self.measured_diffs.append(raw_diff)
            self.feedback_animation()
            self.update_calculation()
        else:
            self.detail_label.setText("탭 타이밍이 너무 빠르거나 늦습니다.")

    def feedback_animation(self):
        # 버튼 누르는 애니메이션 효과 
        origin_style = self.tap_btn.styleSheet()
        self.tap_btn.setStyleSheet(origin_style + "background-color: white; color: #2196f3;")
        QTimer.singleShot(50, lambda: self.tap_btn.setStyleSheet(origin_style))

    def update_calculation(self):
        count = len(self.measured_diffs)
        if count < 3:
            self.detail_label.setText(f"데이터 수집 중... ({count}/3)")
            return
            
        # 절사 평균
        sorted_data = sorted(self.measured_diffs)
        if count >= 5:
            trimmed_data = sorted_data[1:-1]
        else:
            trimmed_data = sorted_data
            
        avg_val = statistics.mean(trimmed_data)
        
        # 표준편차
        if count > 1:
            stdev = statistics.stdev(self.measured_diffs) * 1000
        else:
            stdev = 0
            
        ms_val = int(avg_val * 1000)
        self.result_label.setText(f"{ms_val}ms")
        
        stability = "🔴 불안정"
        if stdev < 20: stability = "🟢 매우 안정적"
        elif stdev < 50: stability = "🟡 보통"
        
        self.detail_label.setText(f"수집: {count}개 | 편차: ±{stdev:.1f}ms ({stability})")
        
        self.mixer.input_latency_sec = avg_val

    def closeEvent(self, event):
        super().closeEvent(event)

    def reject(self):
        self.mixer.input_latency_sec = self.original_latency
        self.cleanup()
        super().reject()
        
    def accept(self):
        self.cleanup()
        super().accept()

    def cleanup(self):
        self.mixer.toggle_metro(self.original_metro_state)
        self.mixer.set_metro_bpm(self.original_bpm)

class SavedProjectDialog(QDialog):
    def __init__(self, base_path, parent=None):
        super().__init__(parent)
        self.setWindowTitle("저장된 프로젝트 관리")
        self.setGeometry(300, 300, 450, 500)
        self.selected_path = None
        self.base_path = os.path.abspath(base_path)
        
        # 스타일링
        self.setStyleSheet("""
            QDialog { background-color: #333333; color: white; }
            QLabel { color: white; font-size: 15px; font-weight: bold; margin-bottom: 5px; }
            QListWidget { background-color: #1e1e1e; color: white; border: 1px solid #555; border-radius: 5px; font-size: 14px; outline: 0; }
            QListWidget::item { padding: 10px; border-bottom: 1px solid #333; }
            QListWidget::item:selected { background-color: #007acc; color: white; border-radius: 3px; }
            QListWidget::item:hover { background-color: #444444; }
            QMenu { background-color: #444; color: white; border: 1px solid #666; }
            QMenu::item { padding: 5px 20px; }
            QMenu::item:selected { background-color: #007acc; }
        """)
        
        layout = QVBoxLayout()
        
        # 안내 문구
        info_label = QLabel("📂 프로젝트 목록")
        layout.addWidget(info_label)
        
        help_label = QLabel("💡 팁: 항목을 우클릭하면 삭제하거나 이름을 바꿀 수 있습니다.")
        help_label.setStyleSheet("color: #aaa; font-size: 12px; font-weight: normal; margin-bottom: 10px;")
        layout.addWidget(help_label)
        
        self.list_widget = QListWidget()
        self.list_widget.itemDoubleClicked.connect(self.on_item_double_clicked)
        
        # 우클릭 메뉴
        self.list_widget.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self.list_widget.customContextMenuRequested.connect(self.show_context_menu)
        
        layout.addWidget(self.list_widget)
        
        self.load_projects()
        
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("불러오기")
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ok_btn.setStyleSheet("QPushButton { background-color: #007acc; color: white; font-weight: bold; padding: 10px; border-radius: 5px; } QPushButton:hover { background-color: #008be6; }")
        ok_btn.clicked.connect(self.accept_selection)
        
        cancel_btn = QPushButton("닫기")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet("QPushButton { background-color: #555; color: white; padding: 10px; border-radius: 5px; } QPushButton:hover { background-color: #666; }")
        cancel_btn.clicked.connect(self.reject)
        
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        
        self.setLayout(layout)

    def load_projects(self):
        self.list_widget.clear()
        if not os.path.exists(self.base_path): os.makedirs(self.base_path)
        
        try:
            folders = [f for f in os.listdir(self.base_path) if os.path.isdir(os.path.join(self.base_path, f))]
        except: folders = []
        
        if not folders:
            item = QListWidgetItem("저장된 프로젝트가 없습니다.")
            item.setFlags(Qt.ItemFlag.NoItemFlags)
            self.list_widget.addItem(item)
            return
            
        for folder_name in sorted(folders):
            folder_full_path = os.path.join(self.base_path, folder_name)
            try:
                files = os.listdir(folder_full_path)
                if any(f.lower().endswith('.wav') for f in files):
                    item = QListWidgetItem(f"💿 {folder_name}")
                    item.setData(Qt.ItemDataRole.UserRole, folder_full_path) 
                    self.list_widget.addItem(item)
            except: continue

    # 우클릭 컨텍스트
    def show_context_menu(self, pos):
        item = self.list_widget.itemAt(pos)
        if not item or not item.data(Qt.ItemDataRole.UserRole):
            return

        menu = QMenu(self)
        
        rename_action = QAction("✏️ 이름 변경", self)
        rename_action.triggered.connect(lambda: self.rename_project(item))
        menu.addAction(rename_action)
        
        delete_action = QAction("🗑️ 삭제", self)
        delete_action.triggered.connect(lambda: self.delete_project(item))
        menu.addAction(delete_action)
        
        menu.exec(self.list_widget.mapToGlobal(pos))

    # 이름 변경
    def rename_project(self, item):
        old_path = item.data(Qt.ItemDataRole.UserRole)
        old_name = os.path.basename(old_path)
        
        # 입력창
        input_dialog = QInputDialog(self)
        input_dialog.setWindowTitle("이름 변경")
        input_dialog.setLabelText("새 프로젝트 이름:")
        input_dialog.setTextValue(old_name)
        input_dialog.setInputMode(QInputDialog.InputMode.TextInput)
        
        # 스타일시트
        input_dialog.setStyleSheet("""
            QDialog { background-color: #333; color: white; }
            QLabel { color: white; font-size: 13px; font-weight: bold; }
            QLineEdit { 
                background-color: #1e1e1e; 
                color: white; 
                border: 1px solid #555; 
                border-radius: 3px; 
                padding: 5px;
            }
            QLineEdit:focus { border: 1px solid #007acc; }
            QPushButton {
                background-color: #555;
                color: white;
                border: 1px solid #777;
                border-radius: 5px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #666; }
            QPushButton:pressed { background-color: #444; }
        """)
        
        ok = input_dialog.exec()
        text = input_dialog.textValue()
        
        if ok and text:
            # 특수문자 제거 및 공백 정리
            clean_name = re.sub(r'[^\w\s가-힣-]', '', text).strip()
            if not clean_name:
                QMessageBox.warning(self, "오류", "유효하지 않은 이름입니다.")
                return
                
            new_path = os.path.join(self.base_path, clean_name)
            
            if new_path == old_path:
                return
            
            if os.path.exists(new_path):
                QMessageBox.warning(self, "오류", "이미 존재하는 프로젝트 이름입니다.")
                return
            
            try:
                os.rename(old_path, new_path)
                item.setText(f"💿 {clean_name}")
                item.setData(Qt.ItemDataRole.UserRole, new_path)
                
                success_box = QMessageBox(self)
                success_box.setWindowTitle("성공")
                success_box.setText("이름이 변경되었습니다.")
                success_box.setIcon(QMessageBox.Icon.Information)
                success_box.setStyleSheet("""
                    QMessageBox { background-color: #333; color: white; }
                    QLabel { color: white; }
                    QPushButton {
                        background-color: #007acc; color: white;
                        border: none; border-radius: 5px; padding: 5px 15px; font-weight: bold;
                    }
                    QPushButton:hover { background-color: #008be6; }
                """)
                success_box.exec()
                
            except Exception as e:
                err_box = QMessageBox(self)
                err_box.setWindowTitle("오류")
                err_box.setText(f"이름 변경 실패:\n{e}\n(파일이 사용 중일 수 있습니다)")
                err_box.setIcon(QMessageBox.Icon.Critical)
                err_box.setStyleSheet("""
                    QMessageBox { background-color: #333; color: white; }
                    QLabel { color: white; }
                    QPushButton { background-color: #555; color: white; border-radius: 5px; padding: 5px 10px; }
                """)
                err_box.exec()

# 삭제
    def delete_project(self, item):
        path = item.data(Qt.ItemDataRole.UserRole)
        name = os.path.basename(path)
        
        # 메시지 박스
        msg_box = QMessageBox(self)
        msg_box.setWindowTitle("삭제 확인")
        msg_box.setText(f"정말로 '{name}' 프로젝트를 삭제하시겠습니까?\n이 작업은 되돌릴 수 없습니다.")
        msg_box.setIcon(QMessageBox.Icon.Question)
        msg_box.setStandardButtons(QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No)
        msg_box.setDefaultButton(QMessageBox.StandardButton.No)
        
        # 스타일시트
        msg_box.setStyleSheet("""
            QMessageBox { background-color: #333; color: white; }
            QLabel { color: white; font-size: 13px; }
            QPushButton {
                background-color: #555;
                color: white;
                border: 1px solid #777;
                border-radius: 5px;
                padding: 5px 15px;
                font-weight: bold;
            }
            QPushButton:hover { background-color: #666; }
            QPushButton:pressed { background-color: #444; }
        """)
        
        reply = msg_box.exec()
                                     
        if reply == QMessageBox.StandardButton.Yes:
            try:
                shutil.rmtree(path)
                row = self.list_widget.row(item)
                self.list_widget.takeItem(row)
                
                if self.list_widget.count() == 0:
                    self.load_projects()
                    
            except Exception as e:
                QMessageBox.critical(self, "오류", f"삭제 실패:\n{e}\n(파일이 사용 중일 수 있습니다)")

    def on_item_double_clicked(self, item):
        self.selected_path = item.data(Qt.ItemDataRole.UserRole)
        if self.selected_path: self.accept()

    def accept_selection(self):
        current_item = self.list_widget.currentItem()
        if current_item and current_item.data(Qt.ItemDataRole.UserRole):
            self.selected_path = current_item.data(Qt.ItemDataRole.UserRole)
            self.accept()
        else:
            QMessageBox.warning(self, "경고", "목록에서 곡을 선택해주세요.")
class YoutubeInputDialog(QDialog):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("YouTube 링크 입력")
        self.setGeometry(400, 300, 500, 250)
        self.link = None
        self.title = None
        self.setStyleSheet("""
            QDialog { background-color: #333333; color: white; }
            QLabel { color: white; font-size: 14px; font-weight: bold; margin-bottom: 5px; margin-top: 10px; }
            QLineEdit { background-color: #1e1e1e; color: white; border: 1px solid #555; border-radius: 5px; padding: 8px; font-size: 14px; }
            QLineEdit:focus { border: 1px solid #007acc; }
        """)
        layout = QVBoxLayout()
        layout.addWidget(QLabel("🔗 YouTube 링크:"))
        self.link_input = QLineEdit()
        self.link_input.setPlaceholderText("https://www.youtube.com/watch?v=...")
        layout.addWidget(self.link_input)
        layout.addWidget(QLabel("🎵 저장할 곡 제목 (프로젝트명):"))
        self.title_input = QLineEdit()
        self.title_input.setPlaceholderText("예: NewJeans_HypeBoy")
        layout.addWidget(self.title_input)
        btn_layout = QHBoxLayout()
        ok_btn = QPushButton("확인")
        ok_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ok_btn.setStyleSheet("QPushButton { background-color: #ff0000; color: white; font-weight: bold; padding: 10px; border-radius: 5px; margin-top: 15px; } QPushButton:hover { background-color: #cc0000; }")
        ok_btn.clicked.connect(self.accept_input)
        cancel_btn = QPushButton("취소")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        cancel_btn.setStyleSheet("QPushButton { background-color: #555; color: white; padding: 10px; border-radius: 5px; margin-top: 15px; } QPushButton:hover { background-color: #666; }")
        cancel_btn.clicked.connect(self.reject)
        btn_layout.addWidget(ok_btn)
        btn_layout.addWidget(cancel_btn)
        layout.addLayout(btn_layout)
        self.setLayout(layout)

    def accept_input(self):
        link = self.link_input.text().strip()
        title = self.title_input.text().strip()
        if not link or not title:
            QMessageBox.warning(self, "경고", "링크와 제목을 모두 입력해주세요.")
            return
        title = re.sub(r'[\\/*?:"<>|]', "", title) 
        self.link = link
        self.title = title
        self.accept()


# 유튜브 다운로드 작업 클래스
class YoutubeDownloader(QThread):
    finished = pyqtSignal(str, str) 
    error = pyqtSignal(str)    
    
    def __init__(self, url, title):
        super().__init__()
        self.url = url
        self.title = title
        self.download_folder = os.path.abspath("downloads_temp")
        
        # 폴더 초기화
        if os.path.exists(self.download_folder):
            try: shutil.rmtree(self.download_folder)
            except: pass
        if not os.path.exists(self.download_folder):
            os.makedirs(self.download_folder)

    def run(self):
        # FFmpeg 확인
        ffmpeg_exe = os.path.abspath("ffmpeg.exe")
        if os.path.exists(ffmpeg_exe):
            os.environ["PATH"] = os.path.dirname(ffmpeg_exe) + os.pathsep + os.environ["PATH"]
        else:
            self.error.emit("오류: ffmpeg.exe 파일이 없습니다.\nmain.py와 같은 폴더에 넣어주세요.")
            return

        # 2. 다운로드- m4a/webm 형식임
        ydl_opts = {
            'format': 'bestaudio/best',
            'outtmpl': os.path.join(self.download_folder, 'temp_download.%(ext)s'), 
            'restrictfilenames': True, 
            'noplaylist': True,
            'quiet': True,
            'no_warnings': True,
            'nocheckcertificate': True,
            'ignoreerrors': True,
        }

        try:
            print(f"[Download Start] URL: {self.url}")
            with yt_dlp.YoutubeDL(ydl_opts) as ydl:
                ydl.extract_info(self.url, download=True)
            
            downloaded_file = None
            for f in os.listdir(self.download_folder):
                if not f.endswith('.wav'):
                    downloaded_file = os.path.join(self.download_folder, f)
                    break
            
            if not downloaded_file:
                 self.error.emit("다운로드 실패 (파일 생성 안됨)")
                 return

            # FFmpeg 돌려서
            wav_output = os.path.join(self.download_folder, f"{self.title}.wav")
            print(f"🔄 [Convert Start] -> {wav_output}")
            
            startupinfo = subprocess.STARTUPINFO()
            startupinfo.dwFlags |= subprocess.STARTF_USESHOWWINDOW
            
            # wav로 변환
            subprocess.run(
                [
                    ffmpeg_exe, 
                    "-y", 
                    "-i", downloaded_file, 
                    "-acodec", "pcm_s16le",
                    "-ar", "44100",         # 44.1kHz
                    "-ac", "2", 
                    wav_output
                ],
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                startupinfo=startupinfo,
                check=True
            )

            if os.path.exists(wav_output):
                try: os.remove(downloaded_file) 
                except: pass
                self.finished.emit(wav_output, self.title)
            else:
                self.error.emit("변환 실패: wav 파일이 생성되지 않았습니다.")

        except Exception as e:
            print("YoutubeDownloaderClass Exception")
            traceback.print_exc()
            self.error.emit(f"작업 중 오류 발생:\n{str(e)}")


class SeparationWorker(QThread):
    progress_updated = pyqtSignal(str)
    finished = pyqtSignal(bool, str)

    def __init__(self, input_path, out_dir):
        super().__init__()
        self.input_path = input_path
        self.out_dir = out_dir

    def run(self):
        try:
            device = "cuda" if torch.cuda.is_available() else "cpu"
            device_msg = "GPU(cuda)" if device == "cuda" else "CPU"
            self.progress_updated.emit(f" 장치 설정: {device_msg}")

            model_name = "htdemucs_6s"
            
            args = [
                "-n", model_name,
                "-d", device,
                "-o", str(self.out_dir), 
                self.input_path
            ]

            self.progress_updated.emit("분리 작업 시작...")
            demucs.separate.main(args)


            self.progress_updated.emit("파일 정리 중...")
            
            track_name = os.path.splitext(os.path.basename(self.input_path))[0]
            
            deep_path = os.path.join(self.out_dir, model_name, track_name)
            
            if os.path.exists(deep_path):
                for filename in os.listdir(deep_path):
                    src = os.path.join(deep_path, filename)
                    dst = os.path.join(self.out_dir, filename)
                    
                    if os.path.exists(dst):
                        os.remove(dst)
                    shutil.move(src, dst)
                
                model_folder = os.path.join(self.out_dir, model_name)
                try:
                    shutil.rmtree(model_folder) 
                except Exception as e:
                    print(f"폴더 삭제 중 경미한 오류: {e}")

            self.progress_updated.emit("작업 완료!")
            self.finished.emit(True, str(self.out_dir))

        except Exception as e:
            self.progress_updated.emit(f"오류 발생: {str(e)}")
            print(f"Detailed Error: {e}")
            self.finished.emit(False, str(e))

class AudioAnalysisWorker(QThread):
    finished = pyqtSignal(float, float) 

    def __init__(self, file_path, save_dir=None):
        super().__init__()
        self.file_path = file_path
        self.save_dir = save_dir

    def run(self):
        try:
            print(f"BPM 및 비트 분석 시작: {self.file_path}")
            
            with open(self.file_path, "rb") as f:
                data, sr = sf.read(f)
            
            if data.ndim > 1: y = np.mean(data, axis=1)
            else: y = data
            
            # 분석 앞부분 60초만 
            max_samples = 60 * sr
            if len(y) > max_samples: y = y[:max_samples]

            #BPM 및 비트 프레임
            print("Running beat tracker...")
            #beat_frames은 배열
            tempo, beat_frames = librosa.beat.beat_track(y=y, sr=sr)
            
            if np.ndim(tempo) > 0: raw_bpm = float(tempo[0])
            else: raw_bpm = float(tempo)
            bpm = round(raw_bpm * 2) / 2.0 
            
            # 첫 박 시간 계산
            first_beat_time = 0.0
            if len(beat_frames) > 0:
                beat_times = librosa.frames_to_time(beat_frames, sr=sr)
                if len(beat_times) > 0:
                    first_beat_time = float(beat_times[0])
                    print(f"첫 비트 감지: {first_beat_time:.3f}초")

            print(f"분석 완료: {bpm} BPM")
            
            if self.save_dir and os.path.exists(self.save_dir):
                info_path = os.path.join(self.save_dir, "info.txt")
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write(f"{bpm}\n0\n0") 
            
            self.finished.emit(bpm, first_beat_time)
            
        except Exception as e:
            print(f" [Analysis] 실패: {e}")
            traceback.print_exc()
            self.finished.emit(120.0, 0.0) # 실패 기본값

class AudioProcessingWorker(QThread):
    finished = pyqtSignal(dict) 

    def __init__(self, original_tracks, sr, pitch_steps, speed_rate):
        super().__init__()
        self.original_tracks = original_tracks
        self.sr = sr
        self.pitch_steps = pitch_steps
        self.speed_rate = speed_rate

    def run(self):
        processed_tracks = {}
        try:
            
            for name, data in self.original_tracks.items():
                processed_data = data.copy()

                if self.pitch_steps != 0:
                    if name == "Drums": 
                        pass # 드럼 제외
                    else:
                        if processed_data.ndim == 2:
                            left = librosa.effects.pitch_shift(processed_data[:, 0], sr=self.sr, n_steps=self.pitch_steps)
                            right = librosa.effects.pitch_shift(processed_data[:, 1], sr=self.sr, n_steps=self.pitch_steps)
                            processed_data = np.column_stack((left, right))
                        else:
                            processed_data = librosa.effects.pitch_shift(processed_data, sr=self.sr, n_steps=self.pitch_steps)

                if self.speed_rate != 1.0:
                    if processed_data.ndim == 2:

                        left = librosa.effects.time_stretch(processed_data[:, 0], rate=self.speed_rate)
                        right = librosa.effects.time_stretch(processed_data[:, 1], rate=self.speed_rate)
                        
                        min_len = min(len(left), len(right))
                        processed_data = np.column_stack((left[:min_len], right[:min_len]))
                    else:
                        processed_data = librosa.effects.time_stretch(processed_data, rate=self.speed_rate)

                processed_tracks[name] = processed_data.astype(np.float32)
            
            self.finished.emit(processed_tracks)
        except Exception as e:
            print(f"Audio Processing Error: {e}")
            traceback.print_exc()
            self.finished.emit({})

class AudioMixer(QObject):
    finished = pyqtSignal() 
    def __init__(self):
        super().__init__()
        self.tracks = {}      
        self.original_tracks = {} 
        self.volumes = {}     
        self.master_volume = 0.8 
        self.samplerate = 44100
        self.stream = None
        self.lock = QMutex()
        
        self.current_frame = 0
        self.total_frames = 0
        self.is_music_playing = False 

        self.metro_on = False
        self.metro_bpm = 120.0
        self.metro_vol = 0.8
        self.metro_samples_per_beat = int(44100 * 60 / 120)
        
        self.last_beat_realtime = 0.0 
        self.input_latency_sec = 0.2
        self.metro_grid_offset = 0 
        self.metro_free_counter = 0 
        self.metro_play_idx = -1 

        duration = 0.08
        t = np.linspace(0, duration, int(44100 * duration), endpoint=False)
        wave = 0.8 * np.sin(2 * np.pi * 1200 * t) * np.exp(-30 * t)
        self.metro_wave = wave.astype(np.float32)
        self.metro_wave = np.column_stack((self.metro_wave, self.metro_wave))

    def update_stream_status(self):
        should_run = self.is_music_playing
        if self.metro_on: should_run = True

        if should_run and (self.stream is None or not self.stream.active):
            self.stream = sd.OutputStream(
                samplerate=self.samplerate, 
                channels=2,
                callback=self.audio_callback, 
                finished_callback=self.on_finished, 
                latency='low'
            )
            self.stream.start()
        elif not should_run and self.stream and self.stream.active:
            self.stream.stop()
            self.stream.close()

    def load_tracks(self, folder_path):
        self.lock.lock()
        file_map = { 'vocals.wav': 'Vocals', 'drums.wav': 'Drums', 'bass.wav': 'Bass',
                     'guitar.wav': 'Guitar', 'piano.wav': 'Piano', 'other.wav': 'Other' }
        temp_tracks = {}
        max_len = 0
        for filename, track_name in file_map.items():
            path = os.path.join(folder_path, filename)
            if os.path.exists(path):
                with open(path, "rb") as f:
                    data, sr = sf.read(f, dtype='float32')
                self.samplerate = sr
                temp_tracks[track_name] = data
                self.volumes[track_name] = 0.8 
                if len(data) > max_len: max_len = len(data)
        
        final_tracks = {}
        for name, data in temp_tracks.items():
            if len(data) < max_len:
                padding = np.zeros((max_len - len(data), data.shape[1]), dtype='float32')
                final_tracks[name] = np.concatenate((data, padding))
            else:
                final_tracks[name] = data

        self.tracks = final_tracks
        self.original_tracks = copy.deepcopy(final_tracks)
        self.total_frames = max_len
        self.current_frame = 0
        self.is_music_playing = False
        self.lock.unlock()
        
        self.metro_grid_offset = 0
        self.metro_free_counter = 0
        self.update_metro_params()
        self.update_stream_status()

    def apply_shifted_tracks(self, new_tracks):
        self.lock.lock()
        
        old_length = self.total_frames
        
        self.tracks = new_tracks
        if new_tracks:
            new_length = len(next(iter(new_tracks.values())))
            self.total_frames = new_length

            if old_length > 0 and new_length > 0:
                ratio = new_length / old_length
                
                self.current_frame = int(self.current_frame * ratio)
                
                self.metro_grid_offset = int(self.metro_grid_offset * ratio)
            
            else:
                self.current_frame = 0
                self.metro_grid_offset = 0

            if self.current_frame >= self.total_frames:
                self.current_frame = max(0, self.total_frames - 1)

        self.lock.unlock()

    def restore_original_tracks(self):
        self.lock.lock()
        if self.original_tracks:
            old_length = self.total_frames
            
            self.tracks = copy.deepcopy(self.original_tracks)
            
            new_length = len(next(iter(self.tracks.values())))
            self.total_frames = new_length
            
            if old_length > 0 and new_length > 0:
                ratio = new_length / old_length 
                
                self.current_frame = int(self.current_frame * ratio)
                self.metro_grid_offset = int(self.metro_grid_offset * ratio)
            else:
                self.current_frame = 0
                self.metro_grid_offset = 0

            if self.current_frame >= self.total_frames:
                self.current_frame = max(0, self.total_frames - 1)
                
        self.lock.unlock()

    def update_metro_params(self):
        if self.metro_bpm > 0:
            self.metro_samples_per_beat = int(self.samplerate * 60.0 / self.metro_bpm)

    def set_metro_bpm(self, bpm):
        self.metro_bpm = bpm
        self.update_metro_params()

    def set_metro_volume(self, vol):
        self.metro_vol = vol
        
    def toggle_metro(self, enabled):
        self.metro_on = enabled
        if enabled:
            self.metro_play_idx = -1
        self.update_stream_status()

    def trigger_metro_sync(self):
        latency_samples = int(self.samplerate * self.input_latency_sec)
        
        if self.is_music_playing:
            self.metro_grid_offset = self.current_frame - latency_samples
        else:
            self.metro_free_counter = self.metro_samples_per_beat - latency_samples
            if self.metro_free_counter < 0: 
                self.metro_free_counter = 0 

        self.metro_play_idx = -1 
        
        if not self.metro_on:
            self.toggle_metro(True)

    def set_grid_shift(self, shift_val):
        self.metro_grid_offset = shift_val
        phase = (0 - shift_val) % self.metro_samples_per_beat
        if phase < 0: phase += self.metro_samples_per_beat
        self.metro_free_counter = int(self.metro_samples_per_beat - phase)

    def set_volume(self, track_name, volume_0_to_100):
        if track_name == "Master":
            self.master_volume = volume_0_to_100 / 100.0
        elif track_name in self.volumes:
            self.volumes[track_name] = volume_0_to_100 / 100.0

    def seek(self, seconds):
        target_frame = int(seconds * self.samplerate)
        if target_frame < 0: target_frame = 0
        if target_frame >= self.total_frames: target_frame = self.total_frames - 1
        self.current_frame = target_frame
        
        if self.metro_samples_per_beat > 0:
            dist_from_grid = self.current_frame - self.metro_grid_offset
            phase = dist_from_grid % self.metro_samples_per_beat
            if phase < 0: phase += self.metro_samples_per_beat
            self.metro_free_counter = int(self.metro_samples_per_beat - phase)
            self.metro_play_idx = -1

    def get_current_status(self):
        current_time = self.current_frame / self.samplerate if self.samplerate else 0
        total_time = self.total_frames / self.samplerate if self.samplerate else 0
        return current_time, total_time

    def audio_callback(self, outdata, frames, time_info, status):
        if status: pass
        mixed_audio = np.zeros((frames, 2), dtype='float32')

        if not self.lock.tryLock():
            outdata[:] = mixed_audio
            return

        if self.is_music_playing and self.total_frames > 0:
            remaining = self.total_frames - self.current_frame
            if remaining <= 0:
                self.is_music_playing = False
                self.current_frame = 0
                self.metro_free_counter = 0
            else:
                valid_frames = min(frames, remaining)
                for name, track_data in self.tracks.items():
                    vol = self.volumes.get(name, 0.0)
                    if vol > 0:
                        chunk = track_data[self.current_frame : self.current_frame + valid_frames]
                        if len(chunk) < valid_frames:
                            temp = np.zeros((valid_frames, 2), dtype='float32')
                            temp[:len(chunk)] = chunk
                            chunk = temp
                        mixed_audio[:valid_frames] += chunk * vol
                
                mixed_audio[:valid_frames] *= self.master_volume
                self.current_frame += valid_frames

        if self.metro_on and self.metro_samples_per_beat > 0:
            cursor = 0
            wave_len = len(self.metro_wave)
            
            while cursor < frames:
                if self.metro_play_idx >= 0:
                    wave_remaining = wave_len - self.metro_play_idx
                    space_remaining = frames - cursor
                    to_copy = min(wave_remaining, space_remaining)
                    
                    mixed_audio[cursor : cursor+to_copy] += self.metro_wave[self.metro_play_idx : self.metro_play_idx+to_copy] * self.metro_vol
                    
                    self.metro_play_idx += to_copy
                    cursor += to_copy
                    
                    if self.metro_play_idx >= wave_len:
                        self.metro_play_idx = -1
                else:
                    space_remaining = frames - cursor
                    dist_to_beat = 999999
                    
                    if self.is_music_playing:
                        abs_pos = (self.current_frame - frames) + cursor
                        phase = (abs_pos - self.metro_grid_offset) % self.metro_samples_per_beat
                        dist_to_beat = self.metro_samples_per_beat - phase
                        if dist_to_beat == self.metro_samples_per_beat: dist_to_beat = 0
                    else:
                        dist_to_beat = self.metro_free_counter
                    
                    if dist_to_beat < space_remaining:
                        cursor += int(dist_to_beat)
                        self.metro_play_idx = 0 
                        
                        self.last_beat_realtime = time.perf_counter()
                        
                        self.metro_free_counter = self.metro_samples_per_beat
                    else:
                        if not self.is_music_playing:
                            self.metro_free_counter -= space_remaining
                        cursor = frames 

        self.lock.unlock()
        outdata[:] = mixed_audio

    def play_music(self):
        if not self.tracks: return
        self.is_music_playing = True
        self.update_stream_status()

    def pause_music(self):
        self.is_music_playing = False
        self.update_stream_status()

    def stop_music(self):
        self.is_music_playing = False
        self.current_frame = 0
        self.metro_free_counter = 0
        self.metro_play_idx = -1
        self.update_stream_status()

    def on_finished(self):
        pass


class InstrumentChannel(QWidget):
    def __init__(self, name, color_hex, parent_mixer, save_callback=None):
        super().__init__()
        self.name = name
        self.mixer = parent_mixer 
        self.save_callback = save_callback
        
        self.layout = QVBoxLayout()
        self.layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        
        self.name_label = QLabel(name)
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self.name_label.setStyleSheet(f"color: {color_hex};")
        
        self.slider = QSlider(Qt.Orientation.Vertical)
        self.slider.setRange(0, 100)
        self.slider.setValue(80)
        self.slider.setStyleSheet(f"""
            QSlider::groove:vertical {{ background: #444; width: 8px; border-radius: 4px; }}
            QSlider::handle:vertical {{ background: {color_hex}; height: 20px; width: 20px; margin: 0 -6px; border-radius: 10px; }}
            QSlider::add-page:vertical {{ background: #444; }}
            QSlider::sub-page:vertical {{ background: #666; }}
        """)
        self.slider.valueChanged.connect(self.update_volume)
        
        if self.save_callback:
            self.slider.sliderReleased.connect(self.save_callback)
        
        self.val_label = QLabel("80%")
        self.val_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.val_label.setStyleSheet("color: #aaa;")
        
        self.layout.addWidget(self.name_label)
        self.layout.addWidget(self.slider, 0, Qt.AlignmentFlag.AlignHCenter)
        self.layout.addWidget(self.val_label, 0, Qt.AlignmentFlag.AlignHCenter)
        
        self.setLayout(self.layout)

    def update_volume(self, value):
        self.val_label.setText(f"{value}%")
        self.mixer.set_volume(self.name, value)

class MetronomeChannel(QWidget):
    def __init__(self, main_app):
        super().__init__()
        self.main_app = main_app
        self.layout = QVBoxLayout()
        self.layout.setSpacing(10)
        self.layout.setAlignment(Qt.AlignmentFlag.AlignHCenter)
        
        self.name_label = QLabel("Metro")
        self.name_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.name_label.setFont(QFont("Arial", 12, QFont.Weight.Bold))
        self.name_label.setStyleSheet("color: #00e676;") 
        
        self.slider = QSlider(Qt.Orientation.Vertical)
        self.slider.setRange(0, 100)
        self.slider.setValue(80)
        self.slider.setStyleSheet("""
            QSlider::groove:vertical { background: #444; width: 8px; border-radius: 4px; }
            QSlider::handle:vertical { background: #00e676; height: 20px; width: 20px; margin: 0 -6px; border-radius: 10px; }
            QSlider::add-page:vertical { background: #444; }
            QSlider::sub-page:vertical { background: #666; }
        """)
        self.slider.valueChanged.connect(self.update_volume)
        
        self.slider.sliderReleased.connect(self.main_app.save_project_info)
        
        self.toggle_btn = QPushButton("OFF")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setFixedSize(50, 60) 
        self.toggle_btn.setStyleSheet("""
            QPushButton { background-color: #555; color: white; border-radius: 8px; font-weight: bold; font-size: 14px; }
            QPushButton:checked { background-color: #00e676; color: black; }
        """)
        self.toggle_btn.clicked.connect(self.toggle_metronome)

        self.tap_btn = QPushButton("TAP")
        self.tap_btn.setFixedSize(50, 60) 
        self.tap_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.tap_btn.setStyleSheet("""
            QPushButton { background-color: #2196f3; color: white; font-weight: bold; border-radius: 8px; font-size: 14px; border: 2px solid #0b7dda; }
            QPushButton:pressed { background-color: #0b7dda; margin-top: 2px; }
        """)
        self.tap_btn.pressed.connect(self.main_app.on_tap_clicked)

        self.calib_btn = QPushButton("cali")
        self.calib_btn.setFixedSize(30, 50)
        self.calib_btn.setStyleSheet("background-color: #444; color: white; font-size: 8px; border-radius: 5px;")
        self.calib_btn.clicked.connect(self.open_calibration)

        self.layout.addWidget(self.name_label)
        self.layout.addWidget(self.slider, 0, Qt.AlignmentFlag.AlignHCenter)
        self.layout.addWidget(self.toggle_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        self.layout.addWidget(self.tap_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        self.layout.addWidget(self.calib_btn, 0, Qt.AlignmentFlag.AlignHCenter)
        
        self.setLayout(self.layout)

    def update_volume(self, value):
        self.main_app.audio_mixer.set_metro_volume(value / 100.0)

    def toggle_metronome(self, checked):
        if checked:
            self.toggle_btn.setText("ON")
            self.main_app.audio_mixer.toggle_metro(True)
            self.main_app.audio_mixer.set_metro_bpm(self.main_app.current_bpm)
        else:
            self.toggle_btn.setText("OFF")
            self.main_app.audio_mixer.toggle_metro(False)
        
        self.main_app.save_project_info()

    def open_calibration(self):
        dialog = LatencyCalibrationDialog(self.main_app.audio_mixer, self)
        if dialog.exec():
            new_ms = int(self.main_app.audio_mixer.input_latency_sec * 1000)
            self.main_app.status_bar.showMessage(f" 싱크 보정 완료: {new_ms}ms")
            self.main_app.save_global_settings()

class MusicMixerApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.base_bpm = 120.0     
        self.current_bpm = 120.0  
        self.current_pitch = 0
        self.current_speed = 1.0  
        self.current_project_path = None
        self.is_bpm_fixed = False
        self.tap_times = []
        self.channel_widgets = {} 
        self.keep_current_bpm = False 
        self.ai_first_beat = 0.0
        self.ai_bpm = 120.0 

        self.setWindowTitle("230717_Music_Practice")
        self.setGeometry(100, 100, 1100, 800)
        self.setStyleSheet("background-color: #2b2b2b;")

        # 스페이스바로 재생 일시정지 되게...근데 왜 되다 안되다 하는거지
        self.play_shortcut = QShortcut(QKeySequence(Qt.Key.Key_Space), self)
        self.play_shortcut.setContext(Qt.ShortcutContext.WindowShortcut)
        self.play_shortcut.activated.connect(self.toggle_play)

        self.audio_mixer = AudioMixer()
        self.audio_mixer.finished.connect(self.stop_play)
        self.worker = None
        self.yt_worker = None
        self.analysis_worker = None
        self.processing_worker = None

        self.base_save_path = os.path.abspath("saved_tracks")
        if not os.path.exists(self.base_save_path): os.makedirs(self.base_save_path)

        main_widget = QWidget()
        self.setCentralWidget(main_widget)
        main_layout = QVBoxLayout()
        main_widget.setLayout(main_layout)

        header_layout = QHBoxLayout()
        self.upload_btn = QPushButton("🎵 새 파일 분석하기")
        self.upload_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.upload_btn.setStyleSheet("QPushButton { background-color: #007acc; color: white; font-weight: bold; padding: 10px; border-radius: 5px; } QPushButton:hover { background-color: #005f9e; }")
        self.upload_btn.clicked.connect(self.select_file)

        self.youtube_btn = QPushButton("📺 유튜브 링크 분석")
        self.youtube_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.youtube_btn.setStyleSheet("QPushButton { background-color: #ff0000; color: white; font-weight: bold; padding: 10px; border-radius: 5px; } QPushButton:hover { background-color: #cc0000; }")
        self.youtube_btn.clicked.connect(self.input_youtube_link)

        self.load_saved_btn = QPushButton("📂 저장된 프로젝트 열기")
        self.load_saved_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.load_saved_btn.setStyleSheet("QPushButton { background-color: #6f42c1; color: white; font-weight: bold; padding: 10px; border-radius: 5px; } QPushButton:hover { background-color: #5a32a3; }")
        self.load_saved_btn.clicked.connect(self.open_saved_project_dialog)

        self.bpm_widget = QWidget()
        self.bpm_widget.setStyleSheet("""
            QWidget { background-color: #1e1e1e; border: 1px solid #00e676; border-radius: 5px; }
        """)
        self.bpm_widget.setFixedHeight(50) 
        
        bpm_layout = QHBoxLayout(self.bpm_widget)
        bpm_layout.setContentsMargins(10, 5, 10, 5) 
        bpm_layout.setSpacing(10) 
        
        # 공통 스타일
        common_style = """
            background-color: #333; 
            color: white; 
            border: none; 
            font-weight: bold; 
            font-size: 14px;
            border-radius: 3px;
        """

        combo_style_no_arrow = f"""
            QComboBox {{ 
                {common_style} 
                padding-left: 10px; 
                padding-right: 10px; 
            }}
            QComboBox::drop-down {{ 
                border: none; 
                width: 0px;  /* 핵심: 화살표 버튼 영역을 없앰 */
            }}
            QComboBox::down-arrow {{ 
                image: none; /* 이미지 없음 */
                border: none; 
            }}
            QComboBox QAbstractItemView {{ 
                background-color: #333; 
                color: white; 
                selection-background-color: #555; 
                outline: none; 
            }}
        """
        
        bpm_label = QLabel("BPM:")
        bpm_label.setStyleSheet("color: #00e676; font-weight: bold; border: none; background-color: transparent;")
        
        self.top_bpm_spin = QDoubleSpinBox()
        self.top_bpm_spin.setRange(10.0, 600.0)
        self.top_bpm_spin.setValue(120.0)
        self.top_bpm_spin.setSingleStep(0.5)
        self.top_bpm_spin.setDecimals(1)
        self.top_bpm_spin.setFixedWidth(70)
        self.top_bpm_spin.setFixedHeight(30) 
        self.top_bpm_spin.setAlignment(Qt.AlignmentFlag.AlignCenter) 
        self.top_bpm_spin.setStyleSheet(f"""
            QDoubleSpinBox {{ {common_style} }}
            QDoubleSpinBox::up-button {{ width: 0px; }} 
            QDoubleSpinBox::down-button {{ width: 0px; }}
        """)
        self.top_bpm_spin.valueChanged.connect(self.on_bpm_changed_manually)

        self.lock_btn = QPushButton("🔓 Unlocked")
        self.lock_btn.setCheckable(True)
        self.lock_btn.setFixedWidth(90) 
        self.lock_btn.setFixedHeight(30) 
        self.lock_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.lock_btn.setStyleSheet(f"""
            QPushButton {{ background-color: #444; color: #aaa; border: none; border-radius: 3px; font-weight: bold; }}
            QPushButton:checked {{ background-color: #d9534f; color: white; }} 
        """)
        self.lock_btn.clicked.connect(self.toggle_bpm_lock)
        
        # 구분선 1
        line1 = QFrame()
        line1.setFrameShape(QFrame.Shape.VLine)
        line1.setFixedWidth(1)
        line1.setFixedHeight(20) 
        line1.setStyleSheet("background-color: #00e676; border: none;") 
        
        self.top_key_label = QLabel("Key:")
        self.top_key_label.setStyleSheet("color: #00e676; font-weight: bold; border: none; font-size: 14px; background-color: transparent;")
        
        self.key_combo = QComboBox()
        keys = [f"{i:+d}" if i != 0 else "0" for i in range(-12, 13)]
        self.key_combo.addItems(keys)
        self.key_combo.setCurrentText("0") 
        self.key_combo.setFixedWidth(60)
        self.key_combo.setFixedHeight(30) 
        self.key_combo.setStyleSheet(combo_style_no_arrow)

        # 구분선 2
        line2 = QFrame()
        line2.setFrameShape(QFrame.Shape.VLine)
        line2.setFixedWidth(1)
        line2.setFixedHeight(20)
        line2.setStyleSheet("background-color: #00e676; border: none;")

        # 배속 UI
        self.top_speed_label = QLabel("Speed:")
        self.top_speed_label.setStyleSheet("color: #00e676; font-weight: bold; border: none; font-size: 14px; background-color: transparent;")
        
        self.speed_combo = QComboBox()
        speeds = [f"{x:.2f}x" for x in np.arange(0.05, 2.05, 0.05)]
        self.speed_combo.addItems(speeds)
        self.speed_combo.setCurrentText("1.00x")
        self.speed_combo.setFixedWidth(80)
        self.speed_combo.setFixedHeight(30) 
        self.speed_combo.setStyleSheet(combo_style_no_arrow)

        # 변환 버튼
        self.apply_btn = QPushButton("변환")
        self.apply_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.apply_btn.setFixedSize(60, 30) 
        self.apply_btn.setStyleSheet("""
            QPushButton { background-color: #007acc; color: white; border: none; border-radius: 3px; font-weight: bold; }
            QPushButton:hover { background-color: #008be6; }
            QPushButton:pressed { background-color: #005f9e; }
        """)
        self.apply_btn.clicked.connect(self.on_apply_clicked)

        bpm_layout.addWidget(bpm_label, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.top_bpm_spin, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.lock_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(line1, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.top_key_label, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.key_combo, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(line2, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.top_speed_label, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addWidget(self.speed_combo, 0, Qt.AlignmentFlag.AlignVCenter)
        bpm_layout.addSpacing(10)
        bpm_layout.addWidget(self.apply_btn, 0, Qt.AlignmentFlag.AlignVCenter)

        self.file_label = QLabel("대기 중...")
        self.file_label.setStyleSheet("color: #aaa; padding: 10px;")

        header_layout.addWidget(self.upload_btn)
        header_layout.addWidget(self.youtube_btn)
        header_layout.addWidget(self.load_saved_btn)
        header_layout.addWidget(self.bpm_widget)
        header_layout.addWidget(self.file_label)

        mixer_frame = QFrame()
        mixer_frame.setStyleSheet("background-color: #1e1e1e; border-radius: 10px; margin: 20px 0;")
        mixer_layout = QHBoxLayout()
        mixer_frame.setLayout(mixer_layout)
        
        tracks = [("Vocals", "#FF5555"), ("Drums", "#55AAFF"), ("Bass", "#55FF55"),
                  ("Guitar", "#FFA500"), ("Piano", "#CC8899"), ("Other", "#FFFF55")]
        
        for name, color in tracks:
            channel = InstrumentChannel(name, color, self.audio_mixer, self.save_project_info)
            self.channel_widgets[name] = channel 
            mixer_layout.addWidget(channel)
            
        line = QFrame()
        line.setFrameShape(QFrame.Shape.VLine)
        line.setLineWidth(2)
        line.setStyleSheet("color: #444; background-color: #444; margin: 0 10px;")
        mixer_layout.addWidget(line)

        self.master_channel = InstrumentChannel("Master", "#FFFFFF", self.audio_mixer, self.save_project_info)
        mixer_layout.addWidget(self.master_channel)

        self.metro_channel = MetronomeChannel(self) 
        mixer_layout.addWidget(self.metro_channel)

        self.dynamic_widget = QWidget()
        self.dynamic_layout = QVBoxLayout(self.dynamic_widget)

        self.dynamic_widget = QWidget()
        self.dynamic_layout = QVBoxLayout(self.dynamic_widget)

        self.progress_container = QWidget()
        progress_vbox = QVBoxLayout(self.progress_container)
        progress_vbox.setAlignment(Qt.AlignmentFlag.AlignCenter)

        # 스피너 생성
        self.loading_spinner = LoadingSpinner(self)
        self.loading_spinner.hide()
        
        # 라벨 생성
        self.progress_label = QLabel("준비됨")
        self.progress_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.progress_label.setStyleSheet("color: #aaa; font-size: 14px; margin-top: 15px; font-weight: bold;")
        
        progress_vbox.addWidget(self.loading_spinner, 0, Qt.AlignmentFlag.AlignCenter)
        progress_vbox.addWidget(self.progress_label, 0, Qt.AlignmentFlag.AlignCenter)
        
        self.playback_container = QWidget()
        playback_vbox = QVBoxLayout(self.playback_container)
        
        playback_ctrl_layout = QHBoxLayout()
        self.small_play_btn = QPushButton("▶")
        self.small_play_btn.setFixedSize(40, 40)
        self.small_play_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.small_play_btn.setStyleSheet("QPushButton { background-color: #ffc107; color: black; font-weight: bold; border-radius: 20px; font-size: 18px; } QPushButton:hover { background-color: #e0a800; }")
        self.small_play_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.small_play_btn.clicked.connect(self.toggle_play)
        
        self.small_stop_btn = QPushButton("■")
        self.small_stop_btn.setFixedSize(40, 40)
        self.small_stop_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.small_stop_btn.setStyleSheet("QPushButton { background-color: #d9534f; color: white; font-weight: bold; border-radius: 20px; font-size: 18px; } QPushButton:hover { background-color: #c9302c; }")
        self.small_stop_btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.small_stop_btn.clicked.connect(self.stop_play)
        
        self.time_label = QLabel("00:00 / 00:00")
        self.time_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.time_label.setStyleSheet("color: #fff; font-weight: bold; font-size: 14px; margin-left: 10px;")
        
        playback_ctrl_layout.addWidget(self.small_play_btn)
        playback_ctrl_layout.addWidget(self.small_stop_btn)
        playback_ctrl_layout.addStretch()
        playback_ctrl_layout.addWidget(self.time_label)

        self.seek_slider = QSlider(Qt.Orientation.Horizontal)
        self.seek_slider.setRange(0, 1000)
        self.seek_slider.setCursor(Qt.CursorShape.PointingHandCursor)
        self.seek_slider.setStyleSheet("""
            QSlider::groove:horizontal { background: #444; height: 8px; border-radius: 4px; }
            QSlider::handle:horizontal { background: #ffc107; width: 18px; height: 18px; margin: -5px 0; border-radius: 9px; }
            QSlider::sub-page:horizontal { background: #d39e00; border-radius: 4px; }
        """)
        self.seek_slider.sliderPressed.connect(self.on_seek_pressed)
        self.seek_slider.sliderReleased.connect(self.on_seek_released)
        self.seek_slider.valueChanged.connect(self.on_seek_moved)
        
        playback_vbox.addLayout(playback_ctrl_layout)
        playback_vbox.addWidget(self.seek_slider)

        self.dynamic_layout.addWidget(self.progress_container)
        self.dynamic_layout.addWidget(self.playback_container)
        self.progress_container.hide()
        self.playback_container.hide()
        
        main_layout.addLayout(header_layout)
        main_layout.addWidget(mixer_frame)
        main_layout.addWidget(self.dynamic_widget)
        
        self.status_bar = self.statusBar()
        self.status_bar.showMessage("준비됨")
        self.status_bar.setStyleSheet("color: white;")

        self.timer = QTimer()
        self.timer.timeout.connect(self.on_timer_tick)
        self.timer_mode = "NONE"
        self.estimated_time = 0
        self.elapsed_time = 0
        self.is_seeking = False
        
        self.load_global_settings()

    # 현재 믹서값, BPM, Key 등 info.txt에 저장하는 함수
    def save_project_info(self):
        if self.current_project_path and os.path.exists(self.current_project_path):
            info_path = os.path.join(self.current_project_path, "info.txt")
            is_fixed_str = "1" if self.is_bpm_fixed else "0"
            grid_shift = self.audio_mixer.metro_grid_offset
            
            vol_data = {}
            for k, v in self.audio_mixer.volumes.items():
                vol_data[k] = int(v * 100)
            vol_data["Master"] = int(self.audio_mixer.master_volume * 100)
            vol_data["Metro"] = int(self.audio_mixer.metro_vol * 100)            
            vol_json = json.dumps(vol_data)

            try:
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write(f"{self.base_bpm}\n{is_fixed_str}\n{grid_shift}\n{vol_json}")
            except Exception as e:
                print(f"Save Failed: {e}")

# config 파일에서 레이턴시 값을 읽어옴. 
    def load_global_settings(self):
        config_path = "config.json"
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "latency" in data:
                        self.audio_mixer.input_latency_sec = float(data["latency"])
                        print(f"Global Config Loaded: Latency = {self.audio_mixer.input_latency_sec}s")
            except Exception as e:
                print(f"Config Load Error: {e}")
        else:
            self.audio_mixer.input_latency_sec = 0.09
    # config.json 파일에 레이턴시 설정값
    def save_global_settings(self):
        config_path = "config.json"
        data = {
            "latency": self.audio_mixer.input_latency_sec
        }
        try:
            with open(config_path, "w", encoding="utf-8") as f:
                json.dump(data, f, indent=4)
            print("Global Config Saved.")
        except Exception as e:
            print(f"Config Save Error: {e}")

    # 변환 버튼 클릭하면 키랑 재생속도 변환 적용하는 함수
    def on_apply_clicked(self):
        key_text = self.key_combo.currentText()
        try: 
            self.current_pitch = int(key_text)
        except: 
            self.current_pitch = 0

        speed_text = self.speed_combo.currentText()
        try:
            self.current_speed = float(speed_text.replace("x", ""))
        except:
            self.current_speed = 1.0
        self.trigger_audio_processing()

    #키, 재생속도 변환 스레드 돌리는 함수
    def trigger_audio_processing(self):
        if not self.audio_mixer.original_tracks: return
        
        # 원본 세팅이면 그대로 복구하는 거 완료
        if self.current_pitch == 0 and self.current_speed == 1.0:
            self.audio_mixer.restore_original_tracks()
            self.update_bpm_display() # BPM 원복
            self.status_bar.showMessage("변환 완료. 원키, 원 재생속도")
            return

        self.status_bar.showMessage(f"변환 중... (Key: {self.current_pitch:+d}, Speed: {self.current_speed}x)")
        self.key_combo.setEnabled(False)
        self.speed_combo.setEnabled(False)
        self.upload_btn.setEnabled(False)
        self.load_saved_btn.setEnabled(False)
        
        # 작업 돌려
        self.processing_worker = AudioProcessingWorker(
            self.audio_mixer.original_tracks, 
            self.audio_mixer.samplerate, 
            self.current_pitch,
            self.current_speed
        )
        self.processing_worker.finished.connect(self.on_processed)#콜백 함수 부르기
        self.processing_worker.start()

    #키, 배속 작업 끝나면 콜백으로 호출됨
    def on_processed(self, new_tracks):
        if new_tracks:
            self.audio_mixer.apply_shifted_tracks(new_tracks)
            self.update_bpm_display()
            self.status_bar.showMessage(f"변환 완료! (Key: {self.current_pitch:+d}, Speed: {self.current_speed}x)")
        else:
            self.status_bar.showMessage("변환 실패..")
        
        self.key_combo.setEnabled(True)
        self.speed_combo.setEnabled(True)
        self.upload_btn.setEnabled(True)
        self.load_saved_btn.setEnabled(True)

    # 재생속도 계산해서 BPM창 업데이트하는 함수
    def update_bpm_display(self):
        self.current_bpm = self.base_bpm * self.current_speed
        
        self.top_bpm_spin.blockSignals(True)
        self.top_bpm_spin.setValue(self.current_bpm)
        self.top_bpm_spin.blockSignals(False)
        
        self.audio_mixer.set_metro_bpm(self.current_bpm)

    # BPM LOCK버튼 함수
    def toggle_bpm_lock(self, checked):
        self.is_bpm_fixed = checked
        if checked:
            self.lock_btn.setText("🔒 Locked")
            self.top_bpm_spin.setEnabled(False) 
        else:
            self.lock_btn.setText("🔓 Unlocked")
            self.top_bpm_spin.setEnabled(True)
        self.save_project_info()

    # BPM 직접 수정하면 적용하는 함수.. 스핀박스에 적용됨
    def on_bpm_changed_manually(self, val):
        self.current_bpm = val
        if self.current_speed > 0:
            self.base_bpm = val / self.current_speed
        else:
            self.base_bpm = val
            
        self.audio_mixer.set_metro_bpm(val)
        self.save_project_info()

    # Tap 눌러서 메트로놈 돌리는 함수
    def on_tap_clicked(self):
        #tap 누르면 메트로놈 킴
        if not self.metro_channel.toggle_btn.isChecked():
            self.metro_channel.toggle_btn.setChecked(True)
            self.metro_channel.toggle_btn.setText("ON")
            self.audio_mixer.toggle_metro(True)
        # 리싱크하고 저장
        self.audio_mixer.trigger_metro_sync()
        self.save_project_info()

        # BPM 락걸려있으면 Tap Tempo X
        if self.is_bpm_fixed: return

        current = time.time()
        self.tap_times.append(current)
        if len(self.tap_times) > 1:
            # 2초 넘으면 리셋
            if current - self.tap_times[-2] > 2.0:
                self.tap_times = [current]
                return 
            # tap 2번 누를 때부터 4번치 가져와서 간격 평균내고.. 
            # 나중에 초기화 전까지 다 가져오도록 고쳐도 ㄱㅊ하겠는디
        if len(self.tap_times) > 2:
            recent_taps = self.tap_times[-4:]
            intervals = [recent_taps[i] - recent_taps[i-1] for i in range(1, len(recent_taps))]
            avg_interval = sum(intervals) / len(intervals)
            if avg_interval > 0:
                new_bpm = round((60.0 / avg_interval) * 2) / 2.0
                if 10 <= new_bpm <= 600:
                    self.top_bpm_spin.setValue(new_bpm) 

    # 로딩중이면 재생바끄고..스위치하는 함수 타이머 공유함
    def switch_view(self, mode):
        if mode == "LOADING":
            self.progress_container.show()
            self.playback_container.hide()
            self.timer_mode = "LOADING"
            self.small_play_btn.setEnabled(False)
            self.small_stop_btn.setEnabled(False)
        elif mode == "PLAYBACK":
            self.loading_spinner.stop()
            self.progress_container.hide()
            self.playback_container.show()
            self.timer_mode = "PLAYING"
            self.timer.start(100)
            self.small_play_btn.setEnabled(True)
            self.small_stop_btn.setEnabled(True)
        else:
            self.loading_spinner.stop()
            self.progress_container.hide()
            self.playback_container.hide()
            self.timer.stop()

    # 다이얼로그 열고.. 파일 위치 받아오는 함수
    def select_file(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "새 파일 분석", "", "Audio Files (*.mp3 *.wav)")
        if file_path:
            self.file_label.setText(file_path)
            self.start_processing(file_path, None)

    # 다이얼로그 열고.. 유튜브 링크 받아오는 함수
    def input_youtube_link(self):
        dialog = YoutubeInputDialog(self) 
        if dialog.exec():
            link = dialog.link
            title = dialog.title
            if link and title:
                self.switch_view("LOADING")
                self.progress_label.setText("YouTube 다운로드 중...")
                self.loading_spinner.start()
                self.elapsed_time = 0
                self.timer.start(1000)

                self.yt_worker = YoutubeDownloader(link, title)
                self.yt_worker.finished.connect(self.on_youtube_downloaded)
                self.yt_worker.error.connect(self.on_youtube_error)
                self.yt_worker.start()

    # 유튜브 다운로드 끝나면 콜백되는 함수
    def on_youtube_downloaded(self, file_path, project_title):
        self.status_bar.showMessage("음원 분석 중...")
        self.file_label.setText(project_title)
        self.start_processing(file_path, project_title)

    # 유튜브 다운로드하다가 에러나면 콜백되는 함수
    def on_youtube_error(self, err_msg):
        self.switch_view("NONE")
        self.upload_btn.setEnabled(True)
        self.youtube_btn.setEnabled(True)
        self.load_saved_btn.setEnabled(True)
        QMessageBox.critical(self, "다운로드 오류", err_msg)

    # 저장된 프로젝트 열기 버튼 함수
    def open_saved_project_dialog(self):
        dialog = SavedProjectDialog(self.base_save_path, self)
        if dialog.exec():
            selected_path = dialog.selected_path
            if selected_path:
                self.file_label.setText(f"Project: {os.path.basename(selected_path)}")
                self.load_and_ready(selected_path)

    # 오류날 파일명 지워주는 함수
    def get_clean_filename(self, path):
        clean_name = re.sub(r'[^\w\s가-힣-]', '', os.path.splitext(os.path.basename(path))[0]).strip()
        return clean_name

    # 프로세싱 시작
    def start_processing(self, file_path, project_name=None):
        if project_name:
            clean_name = re.sub(r'[^\w\s가-힣-]', '', project_name).strip()
        else:
            clean_name = self.get_clean_filename(file_path)
        target_dir = os.path.join(self.base_save_path, clean_name)

        # 이미 저장된 곡인 경우 바로 로딩
        if os.path.exists(target_dir) and os.path.exists(os.path.join(target_dir, "vocals.wav")):
            self.status_bar.showMessage("이미 저장된 곡입니다! 바로 로딩합니다.")
            self.load_and_ready(target_dir)
            return
        # 저장 안된 곡이면
        if not os.path.exists(target_dir): os.makedirs(target_dir)
        self.status_bar.showMessage("음원 분리중...")
        self.upload_btn.setEnabled(False)
        self.youtube_btn.setEnabled(False)
        self.load_saved_btn.setEnabled(False)
        self.switch_view("LOADING")
        
        self.progress_label.setText("AI가 음악을 분석하고 있습니다...")
        self.loading_spinner.start()
        # 성능측정 타이머
        self.elapsed_time = 0
        self.timer.start(1000) 

        # 백그라운드 작업 돌리기
        self.worker = SeparationWorker(file_path, target_dir)
        self.worker.finished.connect(self.on_process_finished)
        self.worker.start()

    # librosa 분석 돌리는 함수
    def run_analysis(self, file_path, save_dir=None):
        target_file = file_path
        if os.path.isdir(file_path):
            target_file = os.path.join(file_path, "drums.wav")
        self.analysis_worker = AudioAnalysisWorker(target_file, save_dir)
        self.analysis_worker.finished.connect(self.on_analysis_finished)
        self.analysis_worker.start()

    # 분석 끝나면 콜백되는 함수
    def on_analysis_finished(self, bpm, first_beat_time):
        analyzed_dir = self.analysis_worker.save_dir
        
        # 분석으로 맞춘 싱크
        sr = self.audio_mixer.samplerate
        auto_offset = int(first_beat_time * sr)
        
        # info 파일 만들기
        if analyzed_dir and os.path.exists(analyzed_dir):
            info_path = os.path.join(analyzed_dir, "info.txt")
            
            vol_data = {
                "Master": 80, "Metro": 80, "Vocals": 80, "Drums": 80, 
                "Bass": 80, "Guitar": 80, "Piano": 80, "Other": 80,
                "ai_beat": first_beat_time,
                "ai_bpm": bpm
            }
            vol_json = json.dumps(vol_data)
            
            try:
                with open(info_path, "w", encoding="utf-8") as f:
                    f.write(f"{bpm}\n0\n{auto_offset}\n{vol_json}")
                print(f"Info saved: {os.path.basename(analyzed_dir)}")
            except Exception as e:
                print(f"Failed to save info.txt: {e}")
                # bpm이랑 마디 싱크도 설정함
        if self.current_project_path and analyzed_dir:
            if os.path.abspath(self.current_project_path) == os.path.abspath(analyzed_dir):
                
                self.ai_bpm = bpm
                self.ai_first_beat = first_beat_time

                if not self.keep_current_bpm:
                    self.base_bpm = bpm
                    
                    self.update_bpm_display()
                    msg_bpm = f"{bpm} BPM"
                else:
                    msg_bpm = f"{self.base_bpm} BPM (사용자 설정 유지)"
                    self.audio_mixer.set_metro_bpm(self.base_bpm)
                
                self.audio_mixer.set_grid_shift(auto_offset)
                self.status_bar.showMessage(f"분석 완료: {msg_bpm}, 첫 박자 자동 맞춤 ({first_beat_time:.2f}초)")
                self.keep_current_bpm = False
    
    # 타이머 틱 계속 돌리는 함수
    def on_timer_tick(self):
        # 로딩 타이머
        if self.timer_mode == "LOADING":
            self.elapsed_time += 1
            current_text = self.progress_label.text().split("\n")[0] 
            self.progress_label.setText(f"{current_text}\n({self.elapsed_time}초 경과)")
        # 슬라이더 타이머
        elif self.timer_mode == "PLAYING":
            if not self.audio_mixer.is_music_playing and self.small_play_btn.text() == "⏸":
                self.stop_play()
                return
            # 슬라이더 오류 고침 이제 잡으면 잡힘....
            if not self.is_seeking:
                curr, total = self.audio_mixer.get_current_status()
                if total > 0:
                    slider_val = int((curr / total) * 1000)
                    self.seek_slider.setValue(slider_val)
                    self.update_time_label(curr, total)

    # 분 초 계산 함수
    def update_time_label(self, current_sec, total_sec):
        def fmt(s):
            m = int(s // 60)
            s = int(s % 60)
            return f"{m:02d}:{s:02d}"
        self.time_label.setText(f"{fmt(current_sec)} / {fmt(total_sec)}")
    
    # 곡 가져와서 재생준비 시키는..함수...
    def load_and_ready(self, folder_path):
        # 곡 파일 올리기
        self.current_project_path = folder_path
        self.worker = None 
        self.audio_mixer.load_tracks(folder_path)
        self.upload_btn.setEnabled(True)
        self.youtube_btn.setEnabled(True)
        self.load_saved_btn.setEnabled(True)
        self.switch_view("PLAYBACK")
        _, total = self.audio_mixer.get_current_status()
        self.update_time_label(0, total)
        self.seek_slider.setValue(0)
        self.small_play_btn.setText("▶")
        self.status_bar.showMessage(f"준비 완료! (곡: {os.path.basename(folder_path)})")
        
        info_path = os.path.join(folder_path, "info.txt")
        has_saved_info = False

        # 슬라이더 기본값 초기화
        for w in self.channel_widgets.values(): 
            w.slider.blockSignals(True) 
            w.slider.setValue(80)
            w.slider.blockSignals(False)
        self.master_channel.slider.blockSignals(True)
        self.master_channel.slider.setValue(80)
        self.master_channel.slider.blockSignals(False)
        self.metro_channel.slider.blockSignals(True)
        self.metro_channel.slider.setValue(80)
        self.metro_channel.slider.blockSignals(False)
        
        # 키/배속 초기화
        self.current_pitch = 0
        self.key_combo.blockSignals(True)
        self.key_combo.setCurrentText("0")
        self.key_combo.blockSignals(False)
        self.current_speed = 1.0
        self.speed_combo.blockSignals(True)
        self.speed_combo.setCurrentText("1.00x")
        self.speed_combo.blockSignals(False)

        # AI 변수 초기화
        self.ai_first_beat = 0.0
        self.ai_bpm = 120.0

        # info.txt 확인
        if os.path.exists(info_path):
            # 불러오기
            self.keep_current_bpm = True
            try:
                with open(info_path, "r", encoding="utf-8") as f:
                    content = f.read().splitlines()
                    if len(content) >= 3: 
                        bpm_val = float(content[0])
                        self.base_bpm = bpm_val
                        self.current_bpm = bpm_val 
                        self.top_bpm_spin.setValue(bpm_val)
                        
                        is_locked = (content[1].strip() == "1")
                        self.lock_btn.setChecked(is_locked)
                        self.toggle_bpm_lock(is_locked)
                        
                        self.audio_mixer.restore_original_tracks()
                        
                        saved_shift = int(content[2].strip())
                        self.audio_mixer.set_grid_shift(saved_shift)
                        
                        has_saved_info = True

                    if len(content) >= 4:
                        try:
                            vol_data = json.loads(content[3])
                            if "ai_beat" in vol_data: self.ai_first_beat = float(vol_data["ai_beat"])
                            if "ai_bpm" in vol_data: self.ai_bpm = float(vol_data["ai_bpm"])

                            for name, val in vol_data.items():
                                if name in ["Speed", "Latency", "ai_beat", "ai_bpm"]: continue
                                val = int(val)
                                target_widget = None
                                if name == "Master": target_widget = self.master_channel
                                elif name == "Metro": target_widget = self.metro_channel
                                elif name in self.channel_widgets: target_widget = self.channel_widgets[name]
                                if target_widget: target_widget.slider.setValue(val) 
                        except: pass
            except: pass
        else:
            # info.txt 없음
            self.keep_current_bpm = False
            self.base_bpm = 120.0
            self.current_bpm = 120.0
            self.top_bpm_spin.setValue(120.0)
            self.audio_mixer.set_metro_bpm(120.0)
            
            # BPM 락 해제
            self.is_bpm_fixed = False
            self.lock_btn.setChecked(False)
            self.toggle_bpm_lock(False)
            
            # 싱크 초기화
            self.audio_mixer.set_grid_shift(0)
        
        if not has_saved_info:
            print("정보 파일이 없으므로 재분석을 수행합니다.")
            self.run_analysis(folder_path, folder_path)
        else:
            print("저장된 설정을 로드했습니다.")
            self.status_bar.showMessage(f"✅ 로드 완료: {self.base_bpm} BPM")

        self.update_bpm_display()

    # 분리작업 끝나면 호출되는 콜백 함수
    def on_process_finished(self, success, result_msg):
        if success:
            self.current_project_path = result_msg
            self.load_and_ready(result_msg)
        else:
            self.timer.stop()
            self.switch_view("NONE")
            self.upload_btn.setEnabled(True)
            self.youtube_btn.setEnabled(True)
            self.load_saved_btn.setEnabled(True)
            QMessageBox.critical(self, "오류", result_msg)

    # 재생/일시정지 버튼 함수
    def toggle_play(self):
        if self.audio_mixer.is_music_playing:
            self.audio_mixer.pause_music()
            self.small_play_btn.setText("▶")
            self.small_play_btn.setStyleSheet("QPushButton { background-color: #ffc107; color: black; font-weight: bold; border-radius: 20px; font-size: 18px; } QPushButton:hover { background-color: #e0a800; }")
        else:
            self.audio_mixer.play_music()
            self.small_play_btn.setText("⏸")
            self.small_play_btn.setStyleSheet("QPushButton { background-color: #ffc107; color: black; font-weight: bold; border-radius: 20px; font-size: 20px; } QPushButton:hover { background-color: #e0a800; }")
    # 정지 버튼 함수
    def stop_play(self):
        self.audio_mixer.stop_music()
        self.seek_slider.setValue(0)
        _, total = self.audio_mixer.get_current_status()
        self.update_time_label(0, total)
        self.small_play_btn.setText("▶")

    # 곡 슬라이더 잡고있는 함수
    def on_seek_pressed(self):
        self.is_seeking = True

    # 곡 슬라이더 놓을 때
    def on_seek_released(self):
        self.is_seeking = False
        val = self.seek_slider.value()
        _, total = self.audio_mixer.get_current_status()
        if total > 0:
            target_sec = (val / 1000) * total
            self.audio_mixer.seek(target_sec)

    # 곡 슬라이더 드래그 중일 때
    def on_seek_moved(self, val):
        if self.is_seeking:
            _, total = self.audio_mixer.get_current_status()
            if total > 0:
                target_sec = (val / 1000) * total
                self.update_time_label(target_sec, total)

if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = MusicMixerApp()
    window.show()
    sys.exit(app.exec())