import argparse
import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from .geometry import LaneTemporalTracker, detect_lane_pixels
from .interface import VisionWindow, automatic_csv_path, choose_mode, WIDTH, HEIGHT
from .model import infer_mask, load_checkpoint
from .overlay import draw_overlay
from .setpoint import (
    build_setpoint_coefficients,
    calculate_target_guidance,
    convert_error_px_to_m,
)


WINDOW_NAME = "LKA - SegFormer-B0"

DATASET_FIELDS = [
    "video",
    "video_path",
    "config_path",
    "frame",
    "timestamp_s",
    "source_fps",
    "bev_width",
    "bev_height",
    "target",
    "target_available",
    "vehicle_center_x",
    "target_x",
    "error_px",
    "error_m",
    "error_threshold_px",
    "command",
    "pseudo_left_offset_px",
    "pseudo_right_offset_px",
    "raw_left_detected",
    "raw_right_detected",
    "left_detected",
    "right_detected",
    "left_x_base",
    "right_x_base",
    "pseudo_left_x_base",
    "center_x_base",
    "pseudo_right_x_base",
    "left_confidence",
    "right_confidence",
    "left_curvature",
    "right_curvature",
    "processing_ms",
    "runtime_fps",
]


VISION_DATASET_FIELDS = DATASET_FIELDS + [
    "target_x_m", "vehicle_center_x_m", "lane_width_px", "lane_width_m",
    "metric_available", "metric_fresh", "actual_fps",
]


@dataclass
class RuntimeConfig:
    roi_top_left: tuple
    roi_top_right: tuple
    roi_bottom_left: tuple
    roi_bottom_right: tuple
    bev_width: int
    bev_height: int
    clahe_clip_limit: float
    clahe_grid_size: int


def load_runtime_config(path):
    """Carrega apenas ROI, BEV e CLAHE do JSON usado no projeto."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return RuntimeConfig(
        roi_top_left=tuple(data["roi"]["top_left"]),
        roi_top_right=tuple(data["roi"]["top_right"]),
        roi_bottom_left=tuple(data["roi"]["bottom_left"]),
        roi_bottom_right=tuple(data["roi"]["bottom_right"]),
        bev_width=int(data["bev"]["width"]),
        bev_height=int(data["bev"]["height"]),
        clahe_clip_limit=float(data["clahe"]["clip_limit"]),
        clahe_grid_size=int(data["clahe"]["grid_size"]),
    )


def apply_roi_overrides(cfg, args):
    """Sobrescreve somente os cantos de ROI informados na linha de comando."""
    if args.roi_top_left is not None:
        cfg.roi_top_left = tuple(args.roi_top_left)
    if args.roi_top_right is not None:
        cfg.roi_top_right = tuple(args.roi_top_right)
    if args.roi_bottom_left is not None:
        cfg.roi_bottom_left = tuple(args.roi_bottom_left)
    if args.roi_bottom_right is not None:
        cfg.roi_bottom_right = tuple(args.roi_bottom_right)
    return cfg


def validate_roi(cfg, frame_width, frame_height):
    """Valida a ROI aceitando pontos exatamente nas bordas do frame."""
    points = {
        "top-left": cfg.roi_top_left,
        "top-right": cfg.roi_top_right,
        "bottom-left": cfg.roi_bottom_left,
        "bottom-right": cfg.roi_bottom_right,
    }
    for name, point in points.items():
        x, y = point
        if not (0 <= x <= frame_width and 0 <= y <= frame_height):
            raise ValueError(
                f"ROI {name} fora do frame: ({x}, {y}); "
                f"resolucao={frame_width}x{frame_height}"
            )


def resolve_pseudo_offsets(args):
    """Resolve offsets independentes, mantendo compatibilidade com --pseudo-offset."""
    common = 20.0 if args.pseudo_offset is None else abs(float(args.pseudo_offset))
    left = common if args.pseudo_left_offset is None else abs(float(args.pseudo_left_offset))
    right = common if args.pseudo_right_offset is None else abs(float(args.pseudo_right_offset))
    return left, right


def draw_roi(frame, cfg):
    out = frame.copy()
    pts = np.asarray(
        [
            cfg.roi_top_left,
            cfg.roi_top_right,
            cfg.roi_bottom_right,
            cfg.roi_bottom_left,
        ],
        dtype=np.int32,
    )
    cv2.polylines(out, [pts], True, (0, 255, 0), 2)
    for label, point in zip(("TL", "TR", "BR", "BL"), pts):
        cv2.circle(out, tuple(point), 5, (0, 255, 0), -1)
        cv2.putText(
            out,
            label,
            tuple(point),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (0, 255, 0),
            1,
        )
    return out


def apply_bev(frame, cfg):
    src = np.float32(
        [
            cfg.roi_top_left,
            cfg.roi_top_right,
            cfg.roi_bottom_right,
            cfg.roi_bottom_left,
        ]
    )
    dst = np.float32(
        [
            [0, 0],
            [cfg.bev_width, 0],
            [cfg.bev_width, cfg.bev_height],
            [0, cfg.bev_height],
        ]
    )
    matrix = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(frame, matrix, (cfg.bev_width, cfg.bev_height))


def apply_clahe(image, cfg):
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(
        clipLimit=cfg.clahe_clip_limit,
        tileGridSize=(cfg.clahe_grid_size, cfg.clahe_grid_size),
    )
    l = clahe.apply(l)
    return cv2.cvtColor(cv2.merge([l, a, b]), cv2.COLOR_LAB2BGR)


def fit_panel(image, width=640, height=720):
    h, w = image.shape[:2]
    scale = min(width / max(1, w), height / max(1, h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    x0 = (width - nw) // 2
    y0 = (height - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def put_text(panel, title, details):
    cv2.rectangle(panel, (0, 0), (panel.shape[1], 68), (0, 0, 0), -1)
    cv2.putText(
        panel,
        title,
        (12, 26),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.68,
        (255, 255, 255),
        2,
        cv2.LINE_AA,
    )
    cv2.putText(
        panel,
        details,
        (12, 53),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.43,
        (220, 220, 220),
        1,
        cv2.LINE_AA,
    )


def resolve_video(video_name, video_path, config_path):
    presets = {
        "video_01": ("data/raw/test_video.mp4", "config/test_video_params.json"),
        "test_video": ("data/raw/test_video.mp4", "config/test_video_params.json"),
        "video_02": ("data/raw/video_02.mp4", "config/video_02_params.json"),
    }
    if video_path:
        if not config_path:
            raise ValueError("Ao usar --video-path, informe tambem --config.")
        return video_path, config_path
    if video_name not in presets:
        raise ValueError(f"Video desconhecido: {video_name}")
    default_video, default_config = presets[video_name]
    return default_video, config_path or default_config


def _coefficient_x_base(coefficients, height):
    if coefficients is None:
        return None
    return float(np.polyval(coefficients, height - 1))


def _lane_value(lane, attribute):
    if lane is None:
        return None
    return float(getattr(lane, attribute))


def _open_dataset_writer(path):
    if not path:
        return None, None
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    file_handle = output.open("w", newline="", encoding="utf-8")
    writer = csv.DictWriter(file_handle, fieldnames=VISION_DATASET_FIELDS)
    writer.writeheader()
    return file_handle, writer


def run(args):
    if not args.export_dataset:
        args.export_dataset = automatic_csv_path()
    video_path, config_path = resolve_video(args.video, args.video_path, args.config)

    if not Path(video_path).exists():
        raise FileNotFoundError(f"Video nao encontrado: {video_path}")
    if not Path(config_path).exists():
        raise FileNotFoundError(f"Configuracao nao encontrada: {config_path}")
    if not Path(args.checkpoint).exists():
        raise FileNotFoundError(f"Checkpoint nao encontrado: {args.checkpoint}")

    cfg = apply_roi_overrides(load_runtime_config(config_path), args)
    pseudo_left_offset, pseudo_right_offset = resolve_pseudo_offsets(args)
    if not np.isfinite(args.lane_width_m) or args.lane_width_m <= 0.0:
        raise ValueError("--lane-width-m deve ser positivo e finito")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, image_mean, image_std = load_checkpoint(args.checkpoint, device)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Nao foi possivel abrir: {video_path}")

    source_fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    validate_roi(cfg, frame_width, frame_height)
    eval_size = (args.eval_width, args.eval_height)

    tracker = None
    video_writer = None
    dataset_file = None
    dataset_writer = None
    live_fps = None
    paused = False
    processed_frames = 0
    mosaic = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
    window = None
    previous_frame_time = None
    display_data = None

    if args.output_video:
        output = Path(args.output_video)
        output.parent.mkdir(parents=True, exist_ok=True)
        video_writer = cv2.VideoWriter(
            str(output),
            cv2.VideoWriter_fourcc(*"mp4v"),
            source_fps if source_fps > 0 else 20.0,
            (WIDTH, HEIGHT),
        )

    dataset_file, dataset_writer = _open_dataset_writer(args.export_dataset)

    print(f"Video: {video_path}")
    print(f"Config base: {config_path}")
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")
    print(
        "ROI efetiva: "
        f"TL={cfg.roi_top_left} TR={cfg.roi_top_right} "
        f"BL={cfg.roi_bottom_left} BR={cfg.roi_bottom_right}"
    )
    print(
        f"Pseudo-lanes: esquerda=+{pseudo_left_offset:.1f}px | "
        f"direita=-{pseudo_right_offset:.1f}px"
    )
    print(f"Target LKAS: {args.target}")
    if args.export_dataset:
        print(f"Dataset CSV: {args.export_dataset}")
    print("Controles: Q/ESC=sair | ESPACO=pausar/continuar")

    try:
        window = VisionWindow()
        while True:
            if not paused:
                ok, frame = cap.read()
                if not ok:
                    break

                frame_index = int(cap.get(cv2.CAP_PROP_POS_FRAMES)) - 1
                timestamp_ms = float(cap.get(cv2.CAP_PROP_POS_MSEC) or 0.0)
                if timestamp_ms > 0:
                    timestamp_s = timestamp_ms / 1000.0
                elif source_fps > 0:
                    timestamp_s = frame_index / source_fps
                else:
                    timestamp_s = 0.0

                t0 = time.perf_counter()

                source_panel = draw_roi(frame, cfg)
                bev = apply_bev(frame, cfg)
                bev_clahe = apply_clahe(bev, cfg)

                if tracker is None:
                    tracker = LaneTemporalTracker(
                        bev_clahe.shape,
                        history_size=args.history,
                        max_missing=args.hold_frames,
                    )

                prior_left, prior_right = tracker.current()
                mask_small = infer_mask(
                    model,
                    bev_clahe,
                    eval_size,
                    device,
                    image_mean,
                    image_std,
                )
                mask = cv2.resize(
                    mask_small,
                    (bev_clahe.shape[1], bev_clahe.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )

                raw_left, raw_right = detect_lane_pixels(
                    mask,
                    min_rows=args.min_rows,
                    min_pixels_per_row=args.min_pixels_per_row,
                    prior_left=prior_left,
                    prior_right=prior_right,
                )
                left, right = tracker.update(raw_left, raw_right)

                error, target_x, command = calculate_target_guidance(
                    left,
                    right,
                    bev_clahe.shape[1],
                    target=args.target,
                    pseudo_left_offset_px=pseudo_left_offset,
                    pseudo_right_offset_px=pseudo_right_offset,
                    error_threshold_px=args.error_threshold,
                )

                # Usa a mesma linha de referencia (base da BEV) para erro e
                # distancia entre bordas. Sem ambas as bordas, nao ha escala.
                error_m = convert_error_px_to_m(
                    None if target_x is None else error,
                    None if left is None else left.x_base,
                    None if right is None else right.x_base,
                    lane_width_m=args.lane_width_m,
                )
                left_x = None if left is None else left.x_base
                right_x = None if right is None else right.x_base
                vehicle_x = bev_clahe.shape[1] / 2.0
                target_x_m = convert_error_px_to_m(
                    None if target_x is None or left_x is None else target_x - left_x,
                    left_x, right_x, args.lane_width_m,
                )
                vehicle_x_m = convert_error_px_to_m(
                    None if left_x is None else vehicle_x - left_x,
                    left_x, right_x, args.lane_width_m,
                )
                lane_width_px = None if left_x is None or right_x is None else right_x-left_x
                metric_fresh = error_m is not None and raw_left is not None and raw_right is not None and tracker.left_missing == 0 and tracker.right_missing == 0
                if args.print_error_m:
                    print(
                        f"ERROR_M={error_m:+.6f}"
                        if error_m is not None
                        else "ERROR_M=nan",
                        flush=True,
                    )

                setpoints = build_setpoint_coefficients(
                    left,
                    right,
                    pseudo_left_offset_px=pseudo_left_offset,
                    pseudo_right_offset_px=pseudo_right_offset,
                )

                result_panel = draw_overlay(
                    bev_clahe,
                    mask,
                    left,
                    right,
                    pseudo_left_offset_px=pseudo_left_offset,
                    pseudo_right_offset_px=pseudo_right_offset,
                    target=args.target,
                )

                elapsed = time.perf_counter() - t0
                processing_ms = elapsed * 1000.0
                inst_fps = 1.0 / elapsed if elapsed > 0 else 0.0
                live_fps = (
                    inst_fps
                    if live_fps is None
                    else 0.9 * live_fps + 0.1 * inst_fps
                )
                processed_frames += 1

                now = time.perf_counter()
                actual_fps = inst_fps if previous_frame_time is None else 1.0 / max(now-previous_frame_time, 1e-6)
                previous_frame_time = now
                status = (
                    "Sem escala: bordas indisponiveis ou invalidas" if error_m is None
                    else "Estimativa com historico: uma ou mais bordas nao foram atualizadas" if not metric_fresh
                    else "Medida estimada pela largura real da pista"
                )
                display_data = dict(
                    fps=actual_fps, source_fps=source_fps, target=args.target,
                    frame=frame_index, target_x=target_x, vehicle_x=vehicle_x,
                    target_x_m=target_x_m, vehicle_x_m=vehicle_x_m,
                    error_px=None if target_x is None else error,
                    error_m=error_m, status=status, paused=paused,
                )
                mosaic = window.render(source_panel, result_panel, display_data)

                if video_writer is not None:
                    video_writer.write(mosaic)

                if dataset_writer is not None:
                    dataset_writer.writerow(
                        {
                            "video": args.video if not args.video_path else Path(video_path).stem,
                            "video_path": video_path,
                            "config_path": config_path,
                            "frame": frame_index,
                            "timestamp_s": round(timestamp_s, 6),
                            "source_fps": round(source_fps, 6),
                            "bev_width": bev_clahe.shape[1],
                            "bev_height": bev_clahe.shape[0],
                            "target": args.target,
                            "target_available": int(target_x is not None),
                            "vehicle_center_x": round(bev_clahe.shape[1] / 2.0, 6),
                            "target_x": None if target_x is None else round(target_x, 6),
                            "error_px": None if target_x is None else round(error, 6),
                            "error_m": None if error_m is None else round(error_m, 6),
                            "target_x_m": None if target_x_m is None else round(target_x_m, 6),
                            "vehicle_center_x_m": None if vehicle_x_m is None else round(vehicle_x_m, 6),
                            "lane_width_px": lane_width_px,
                            "lane_width_m": args.lane_width_m,
                            "metric_available": int(error_m is not None),
                            "metric_fresh": int(metric_fresh),
                            "actual_fps": round(actual_fps, 6),
                            "error_threshold_px": round(abs(args.error_threshold), 6),
                            "command": command,
                            "pseudo_left_offset_px": round(pseudo_left_offset, 6),
                            "pseudo_right_offset_px": round(pseudo_right_offset, 6),
                            "raw_left_detected": int(raw_left is not None),
                            "raw_right_detected": int(raw_right is not None),
                            "left_detected": int(left is not None),
                            "right_detected": int(right is not None),
                            "left_x_base": _lane_value(left, "x_base"),
                            "right_x_base": _lane_value(right, "x_base"),
                            "pseudo_left_x_base": _coefficient_x_base(
                                setpoints["left"], bev_clahe.shape[0]
                            ),
                            "center_x_base": _coefficient_x_base(
                                setpoints["center"], bev_clahe.shape[0]
                            ),
                            "pseudo_right_x_base": _coefficient_x_base(
                                setpoints["right"], bev_clahe.shape[0]
                            ),
                            "left_confidence": _lane_value(left, "confidence"),
                            "right_confidence": _lane_value(right, "confidence"),
                            "left_curvature": _lane_value(left, "curvature"),
                            "right_curvature": _lane_value(right, "curvature"),
                            "processing_ms": round(processing_ms, 6),
                            "runtime_fps": round(inst_fps, 6),
                        }
                    )
                    dataset_file.flush()

            if paused and display_data is not None:
                display_data["paused"] = True
                mosaic = window.render(source_panel, result_panel, display_data)
            action, key = window.poll(mosaic, args.display_delay if not paused else 30)
            if action == "close":
                break
            if action == "pause" or key == 32:
                paused = not paused
                previous_frame_time = None
            if action in ("left", "center", "right"):
                args.target = action
                # A nova referencia vale a partir do proximo frame processado.
                paused = False
                previous_frame_time = None
    finally:
        cap.release()
        if video_writer is not None:
            video_writer.release()
        if dataset_file is not None:
            dataset_file.flush()
            dataset_file.close()
            print(
                f"Dataset salvo: {args.export_dataset} "
                f"({processed_frames} frames)"
            )
        if window is not None:
            window.close()
        cv2.destroyAllWindows()


def build_parser():
    parser = argparse.ArgumentParser(
        description="Runtime LKAS usando somente SegFormer-B0"
    )
    parser.add_argument(
        "--video",
        default="video_02",
        choices=["video_01", "test_video", "video_02"],
    )
    parser.add_argument(
        "--video-path",
        default=None,
        help="Caminho customizado; exige --config",
    )
    parser.add_argument(
        "--config",
        default=None,
        help="JSON base de ROI/BEV/CLAHE",
    )
    parser.add_argument(
        "--checkpoint",
        default="experiments/segformer_b0_final/best.pt",
    )

    parser.add_argument(
        "--roi-top-left",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        default=None,
    )
    parser.add_argument(
        "--roi-top-right",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        default=None,
    )
    parser.add_argument(
        "--roi-bottom-left",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        default=None,
    )
    parser.add_argument(
        "--roi-bottom-right",
        nargs=2,
        type=int,
        metavar=("X", "Y"),
        default=None,
    )

    parser.add_argument("--eval-width", type=int, default=384)
    parser.add_argument("--eval-height", type=int, default=256)
    parser.add_argument("--history", type=int, default=8)
    parser.add_argument("--hold-frames", type=int, default=10)
    parser.add_argument("--min-rows", type=int, default=30)
    parser.add_argument("--min-pixels-per-row", type=int, default=2)

    parser.add_argument(
        "--target",
        choices=["left", "center", "right"],
        default="center",
        help="Trajetoria seguida pelo LKAS",
    )
    parser.add_argument(
        "--lane-width-m",
        type=float,
        default=1.0,
        help="Largura real da pista em metros (padrao: 1.0)",
    )
    parser.add_argument(
        "--print-error-m",
        action="store_true",
        help="Imprime por frame ERROR_M=<valor> ou ERROR_M=nan; sem enviar comando de controle",
    )
    parser.add_argument(
        "--error-threshold",
        type=float,
        default=20.0,
        help="Zona morta do erro lateral em pixels",
    )

    parser.add_argument(
        "--pseudo-offset",
        type=float,
        default=None,
        help="Distancia comum das duas pseudo-lanes",
    )
    parser.add_argument(
        "--pseudo-left-offset",
        type=float,
        default=None,
        help="Distancia da lane esquerda para dentro (+X)",
    )
    parser.add_argument(
        "--pseudo-right-offset",
        type=float,
        default=None,
        help="Distancia da lane direita para dentro (-X)",
    )

    parser.add_argument("--mode", choices=["menu", "vision", "train"], default="menu",
                        help="Menu inicial ou acesso direto a visao/treinamento")
    parser.add_argument("--train-data", default="data/training_lanes",
                        help="Pasta com imagens BEV e mascaras anotadas")
    parser.add_argument("--train-stride", type=int, default=30)
    parser.add_argument("--train-epochs", type=int, default=10)
    parser.add_argument("--train-batch", type=int, default=2)
    parser.add_argument("--train-lr", type=float, default=3e-5)
    parser.add_argument("--train-mask-width", type=int, default=7,
                        help="Espessura da anotacao das faixas em pixels BEV")
    parser.add_argument("--display-delay", type=int, default=1)
    parser.add_argument("--output-video", default=None)
    parser.add_argument(
        "--export-dataset",
        default=None,
        help="Caminho CSV para exportar uma linha de dados por frame",
    )
    return parser


def main():
    args = build_parser().parse_args()
    source, config = resolve_video(args.video, args.video_path, args.config)
    mode = choose_mode(source, cv2.VideoCapture) if args.mode == "menu" else args.mode
    if mode == "vision":
        run(args)
    elif mode == "train":
        from .training import training_menu
        training_menu(args, source, config)

