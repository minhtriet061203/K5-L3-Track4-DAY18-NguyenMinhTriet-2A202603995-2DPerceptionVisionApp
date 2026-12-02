"""Trợ lý biển báo cho tài xế (Day 18 - 2D Perception Vision App).

Model YOLO26n tự train phát hiện 5 nhóm biển báo VN: P (cấm), W (nguy hiểm),
R (hiệu lệnh), I (chỉ dẫn), S (phụ). App biến box thành quyết định:
  - Biển chỉ được "xác nhận" khi thấy N frame liên tiếp (chống chớp, giảm báo nhầm).
  - Biển tắt khi M frame liên tiếp không thấy.
  - P và W -> CẢNH BÁO; R/I/S -> thông tin.
  - Cuối video: thống kê số lần gặp mỗi nhóm biển + dòng thời gian cảnh báo.

Chạy giao diện web:   python src/app.py
Chạy không giao diện: python src/app.py --video duong_dan.mp4 --out docs/demo/demo.mp4
Ngưỡng confidence đọc từ models/conf.txt (chọn trên val).
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT / "models" / "final.pt"
CONF = float((ROOT / "models" / "conf.txt").read_text().strip())

# Thông tin từng nhóm: tên hiển thị, mức độ, màu BGR
GROUP = {
    "P": ("Bien cam", "Biển cấm", "ALERT", (0, 0, 255)),
    "W": ("Bien nguy hiem", "Biển nguy hiểm", "ALERT", (0, 200, 255)),
    "R": ("Bien hieu lenh", "Biển hiệu lệnh", "INFO", (255, 0, 0)),
    "I": ("Bien chi dan", "Biển chỉ dẫn", "INFO", (255, 180, 0)),
    "S": ("Bien phu", "Biển phụ", "INFO", (200, 200, 200)),
}

model = YOLO(str(MODEL_PATH))
NAMES = model.names  # {0:'I', 1:'P', 2:'R', 3:'S', 4:'W'}


class SignState:
    """Bật nhóm biển sau N frame liên tiếp thấy, tắt sau M frame liên tiếp không thấy."""

    def __init__(self, n_on: int = 3, m_off: int = 5):
        self.n_on, self.m_off = n_on, m_off
        self.on_run = {g: 0 for g in GROUP}
        self.off_run = {g: 0 for g in GROUP}
        self.active = {g: False for g in GROUP}
        self.events = Counter()   # số lần một nhóm biển được xác nhận (bật lên)
        self.timeline = []        # (giây, nhóm)

    def update(self, seen: set[str], t: float) -> list[str]:
        for g in GROUP:
            if g in seen:
                self.on_run[g] += 1
                self.off_run[g] = 0
            else:
                self.on_run[g] = 0
                self.off_run[g] += 1
            if not self.active[g] and self.on_run[g] >= self.n_on:
                self.active[g] = True
                self.events[g] += 1
                self.timeline.append((t, g))
            elif self.active[g] and self.off_run[g] >= self.m_off:
                self.active[g] = False
        return [g for g in GROUP if self.active[g]]


def detect(frame: np.ndarray):
    """Trả về list (nhóm, conf, box xyxy) với conf >= CONF."""
    r = model.predict(frame, conf=CONF, imgsz=640, verbose=False)[0]
    out = []
    for b, c, s in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.cls.cpu().numpy(), r.boxes.conf.cpu().numpy()):
        out.append((NAMES[int(c)], float(s), b.astype(int)))
    return out


def draw(frame: np.ndarray, dets, active: list[str] | None = None) -> np.ndarray:
    im = frame.copy()
    for g, s, b in dets:
        color = GROUP[g][3]
        cv2.rectangle(im, tuple(b[:2]), tuple(b[2:]), color, 2)
        cv2.putText(im, f"{g} {s:.2f}", (b[0], max(b[1] - 5, 12)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    if active is not None:
        alerts = [g for g in active if GROUP[g][2] == "ALERT"]
        infos = [g for g in active if GROUP[g][2] == "INFO"]
        h = 40 if alerts or infos else 0
        if h:
            cv2.rectangle(im, (0, 0), (im.shape[1], h), (0, 0, 0), -1)
        x = 10
        for g in alerts:
            txt = f"! {GROUP[g][0].upper()}"
            cv2.putText(im, txt, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, GROUP[g][3], 2)
            x += 20 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.8, 2)[0][0]
        for g in infos:
            txt = GROUP[g][0]
            cv2.putText(im, txt, (x, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, GROUP[g][3], 2)
            x += 20 + cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)[0][0]
    return im


def run_image(img_rgb: np.ndarray):
    frame = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)
    dets = detect(frame)
    seen = sorted({g for g, _, _ in dets}, key=list(GROUP).index)
    vis = draw(frame, dets, seen)
    cnt = Counter(g for g, _, _ in dets)
    lines = [f"Ngưỡng conf = {CONF} | Phát hiện {len(dets)} biển"]
    alerts = [g for g in seen if GROUP[g][2] == "ALERT"]
    if alerts:
        lines.append("⚠️ CẢNH BÁO: " + ", ".join(f"{GROUP[g][1]} ({cnt[g]})" for g in alerts))
    else:
        lines.append("✅ Không có biển cấm / nguy hiểm")
    for g in seen:
        if GROUP[g][2] == "INFO":
            lines.append(f"ℹ️ {GROUP[g][1]}: {cnt[g]}")
    return cv2.cvtColor(vis, cv2.COLOR_BGR2RGB), "\n".join(lines)


def run_video(src: str, out: str, n_on: int = 3, m_off: int = 5, stride: int = 1):
    import imageio.v2 as imageio

    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    writer = imageio.get_writer(out, fps=fps / stride, codec="libx264", quality=7, macro_block_size=1)
    state, i = SignState(n_on, m_off), 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            dets = detect(frame)
            active = state.update({g for g, _, _ in dets}, i / fps)
            writer.append_data(cv2.cvtColor(draw(frame, dets, active), cv2.COLOR_BGR2RGB))
        i += 1
    cap.release()
    writer.close()

    lines = [f"Video {i / fps:.1f}s | conf = {CONF} | bật sau {n_on} frame, tắt sau {m_off} frame",
             "Số lần gặp mỗi nhóm biển:"]
    for g in GROUP:
        lines.append(f"  {'⚠️' if GROUP[g][2] == 'ALERT' else 'ℹ️'} {GROUP[g][1]}: {state.events[g]}")
    alerts = [(t, g) for t, g in state.timeline if GROUP[g][2] == "ALERT"]
    lines.append("Dòng thời gian cảnh báo:")
    lines += [f"  {t:6.1f}s  {GROUP[g][1]}" for t, g in alerts] or ["  (không có)"]
    return out, "\n".join(lines)


def ui():
    import gradio as gr

    def _video(path, n_on, m_off, stride):
        if not path:
            return None, "Hãy chọn video."
        out = str(ROOT / "runs" / "app_out.mp4")
        Path(out).parent.mkdir(exist_ok=True)
        return run_video(path, out, int(n_on), int(m_off), int(stride))

    with gr.Blocks(title="Trợ lý biển báo") as demo:
        gr.Markdown("# 🚦 Trợ lý biển báo cho tài xế\nPhát hiện 5 nhóm biển (P cấm · W nguy hiểm · R hiệu lệnh · I chỉ dẫn · S phụ). "
                    "Cảnh báo khi gặp biển cấm hoặc biển nguy hiểm.")
        with gr.Tab("Video"):
            with gr.Row():
                v_in = gr.Video(label="Video dashcam")
                v_out = gr.Video(label="Kết quả")
            with gr.Row():
                n_on = gr.Slider(1, 10, value=3, step=1, label="Bật cảnh báo sau N frame liên tiếp")
                m_off = gr.Slider(1, 15, value=5, step=1, label="Tắt sau M frame không thấy")
                stride = gr.Slider(1, 5, value=1, step=1, label="Xử lý 1 trên K frame (tăng tốc)")
            v_txt = gr.Textbox(label="Thống kê", lines=10)
            gr.Button("Chạy", variant="primary").click(_video, [v_in, n_on, m_off, stride], [v_out, v_txt])
        with gr.Tab("Ảnh"):
            with gr.Row():
                i_in = gr.Image(label="Ảnh", type="numpy")
                i_out = gr.Image(label="Kết quả")
            i_txt = gr.Textbox(label="Kết luận", lines=6)
            gr.Button("Chạy", variant="primary").click(run_image, i_in, [i_out, i_txt])
    demo.launch()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", help="Chạy không giao diện trên video này")
    ap.add_argument("--out", default="docs/demo/demo.mp4")
    ap.add_argument("--n-on", type=int, default=3)
    ap.add_argument("--m-off", type=int, default=5)
    ap.add_argument("--stride", type=int, default=1)
    a = ap.parse_args()
    if a.video:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        path, summary = run_video(a.video, a.out, a.n_on, a.m_off, a.stride)
        print(summary)
        (Path(a.out).with_suffix(".txt")).write_text(summary, encoding="utf-8")
        print("Đã lưu:", path)
    else:
        ui()