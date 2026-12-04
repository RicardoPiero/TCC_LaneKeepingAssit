"""Interface OpenCV para selecao de modo e acompanhamento da visao."""
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np

WIDTH = 1280
HEIGHT = 800
TARGET_NAMES = {"left": "LATERAL ESQUERDA", "center": "CENTRAL", "right": "LATERAL DIREITA"}
BG = (31, 24, 20)
PANEL = (49, 40, 33)
INK = (241, 244, 247)
MUTED = (179, 168, 157)
ACCENT = (167, 190, 53)


def text(img, value, x, y, size=0.6, color=INK, thickness=1):
    cv2.putText(img, str(value), (x, y), cv2.FONT_HERSHEY_SIMPLEX,
                size, color, thickness, cv2.LINE_AA)


def button(img, rect, label, selected=False):
    x1, y1, x2, y2 = rect
    color = (94, 120, 34) if selected else (76, 63, 53)
    cv2.rectangle(img, (x1, y1), (x2, y2), color, -1)
    cv2.rectangle(img, (x1, y1), (x2, y2), (129, 111, 92), 1)
    (w, h), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.57, 1)
    text(img, label, x1 + (x2-x1-w)//2, y1 + (y2-y1+h)//2, 0.57)


def blank():
    img = np.empty((HEIGHT, WIDTH, 3), dtype=np.uint8)
    img[:] = BG
    return img


def show_image(img, frame, rect):
    x1, y1, x2, y2 = rect
    h, w = frame.shape[:2]
    ratio = min((x2-x1)/w, (y2-y1)/h)
    nw, nh = max(1, round(w*ratio)), max(1, round(h*ratio))
    x, y = x1+(x2-x1-nw)//2, y1+(y2-y1-nh)//2
    img[y:y+nh, x:x+nw] = cv2.resize(frame, (nw, nh))
    return x, y, nw, nh


class Window:
    def __init__(self, name):
        self.name = name
        self.buttons = {}
        self.action = None
        self.image_click = None
        cv2.namedWindow(name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(name, WIDTH, HEIGHT)
        cv2.setMouseCallback(name, self._click)

    def _click(self, event, x, y, flags, param):
        if event != cv2.EVENT_LBUTTONDOWN:
            return
        for action, (x1,y1,x2,y2) in self.buttons.items():
            if x1 <= x <= x2 and y1 <= y <= y2:
                self.action = action
                return
        self.image_click = (x, y)

    def add(self, img, action, rect, label, selected=False):
        self.buttons[action] = rect
        button(img, rect, label, selected)

    def poll(self, img, delay=1):
        cv2.imshow(self.name, img)
        key = cv2.waitKeyEx(max(1, delay))
        try:
            visible = cv2.getWindowProperty(self.name, cv2.WND_PROP_VISIBLE)
        except cv2.error:
            visible = -1
        if visible < 1 or key in (27, ord("q"), ord("Q")):
            return "close", key
        action, self.action = self.action, None
        return action, key

    def close(self):
        try:
            cv2.destroyWindow(self.name)
        except cv2.error:
            pass


def choose_mode(source, capture_factory):
    cap = capture_factory(source)
    win = None
    try:
        if not cap.isOpened():
            raise RuntimeError("Nao foi possivel abrir: " + str(source))
        ok, frame = cap.read()
        if not ok:
            raise RuntimeError("Nao foi possivel ler a imagem inicial")
        live = str(source).startswith("camera://")
        win = Window("LKA - Menu")
        while True:
            canvas = blank()
            text(canvas, "SISTEMA DE VISAO | SegFormer-B0", 32, 44, 0.9, INK, 2)
            text(canvas, "Fonte: " + str(source)[-100:], 32, 77, 0.55, MUTED)
            show_image(canvas, frame, (32, 100, 1248, 600))
            text(canvas, "Escolha o modo de operacao", 32, 638, 0.7, INK, 2)
            win.add(canvas, "train", (32, 665, 410, 750), "Treinar modelo")
            win.add(canvas, "vision", (435, 665, 900, 750), "Testes / Rodar visao", True)
            win.add(canvas, "close", (925, 665, 1248, 750), "Fechar")
            action, _ = win.poll(canvas, 20)
            if action in ("train", "vision", "close"):
                return action
            if live:
                ok, next_frame = cap.read()
                if ok:
                    frame = next_frame
                else:
                    raise RuntimeError("Fonte de camera interrompida")
    finally:
        cap.release()
        if win is not None:
            win.close()


def automatic_csv_path():
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return str(Path("experiments/vision_logs") / ("visao_" + stamp + "_" + uuid4().hex[:8] + ".csv"))


def value_text(value, digits=2):
    return "--" if value is None else f"{value:.{digits}f}"


class VisionWindow(Window):
    def __init__(self):
        super().__init__("LKA - Testes / Visao")

    def render(self, source, result, data):
        canvas = blank()
        text(canvas, "TESTES / RODAR VISAO", 24, 36, 0.8, INK, 2)
        text(canvas, "FPS real: " + value_text(data["fps"], 1), 650, 35, 0.7, ACCENT, 2)
        text(canvas, "Fonte: " + value_text(data["source_fps"], 1) + " FPS", 940, 35, 0.6, MUTED)
        text(canvas, "IMAGEM ORIGINAL + ROI", 24, 66, 0.55, MUTED)
        text(canvas, "SEGFORMER / BEV", 654, 66, 0.55, MUTED)
        show_image(canvas, source, (24, 80, 626, 480))
        show_image(canvas, result, (654, 80, 1256, 480))
        cv2.rectangle(canvas, (24, 490), (1256, 704), PANEL, -1)
        text(canvas, "Faixa seguida: " + TARGET_NAMES[data["target"]], 42, 523, 0.7, INK, 2)
        text(canvas, "Frame: " + str(data["frame"]), 965, 523, 0.55, MUTED)
        text(canvas, "Medicao na base da BEV", 42, 555, 0.53, MUTED)
        text(canvas, "Pixels (x)", 650, 555, 0.57, MUTED)
        text(canvas, "Metros (borda esq. = 0)", 950, 555, 0.55, MUTED)
        rows = [
            ("Posicao da faixa selecionada", data["target_x"], data["target_x_m"]),
            ("Posicao central do veiculo", data["vehicle_x"], data["vehicle_x_m"]),
            ("Erro lateral (veiculo - faixa)", data["error_px"], data["error_m"]),
        ]
        for i, (label, px, metres) in enumerate(rows):
            y = 588 + 34*i
            cv2.line(canvas, (42, y-23), (1238, y-23), (80, 70, 61), 1)
            text(canvas, label, 42, y, 0.59)
            text(canvas, value_text(px), 650, y, 0.65)
            text(canvas, value_text(metres, 4), 950, y, 0.66, ACCENT if i==2 else INK, 2 if i==2 else 1)
        text(canvas, data["status"], 42, 691, 0.5, MUTED)
        for i, (target, label) in enumerate((("left","Esquerda"),("center","Central"),("right","Direita"))):
            x = 24 + 200*i
            self.add(canvas, target, (x, 724, x+184, 776), label, data["target"] == target)
        self.add(canvas, "pause", (638, 724, 886, 776), "Continuar" if data.get("paused") else "Pausar")
        self.add(canvas, "close", (910, 724, 1256, 776), "Fechar e salvar CSV")
        return canvas
