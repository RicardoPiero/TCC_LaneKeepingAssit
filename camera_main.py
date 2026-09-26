from __future__ import annotations

import argparse
from contextlib import ExitStack
from copy import copy
from dataclasses import replace
import math
import os
from pathlib import Path
import sys
import time

from segformer_runtime.huateng_camera import Frame, HuatengCapture, list_cameras


def _positive_int(text):
    value = int(text)
    if value <= 0:
        raise argparse.ArgumentTypeError("Use um inteiro maior que zero.")
    return value


def _index(text):
    value = int(text)
    if value < 0:
        raise argparse.ArgumentTypeError("Use um inteiro nao negativo.")
    return value


def _positive_float(text):
    value = float(text)
    if not math.isfinite(value) or value <= 0:
        raise argparse.ArgumentTypeError("Use um numero finito maior que zero.")
    return value


def _add_camera_arguments(parser):
    group = parser.add_argument_group("Camera em tempo real")
    group.add_argument("--camera-backend", choices=("huateng", "opencv"), default="huateng")
    group.add_argument("--camera-count", type=int, choices=(1, 2), default=1)
    group.add_argument("--camera-index", type=_index, default=0)
    group.add_argument("--camera-serial", default=None, help="Serial da camera unica ou mestre")
    group.add_argument("--slave-index", type=_index, default=1)
    group.add_argument("--slave-serial", default=None)
    group.add_argument("--slave-config", default=None, help="ROI/BEV/CLAHE da segunda camera")
    group.add_argument("--slave-target", choices=("left", "center", "right"), default=None)
    group.add_argument("--camera-width", type=_positive_int, default=None,
                       help="Largura de entrada do LKAS; Huateng redimensiona a imagem inteira")
    group.add_argument("--camera-height", type=_positive_int, default=None)
    group.add_argument("--camera-fps", type=_positive_float, default=30.0)
    group.add_argument("--camera-sync", choices=("master_strobe", "dual_soft_trigger"),
                       default="master_strobe", help="Sincronismo quando --camera-count 2")
    group.add_argument("--exposure-us", type=_positive_float, default=None)
    group.add_argument("--gain", type=_index, default=None, help="Ganho raw do SDK, nao dB")
    group.add_argument("--strobe-polarity", type=int, choices=(0, 1), default=1)
    group.add_argument("--timeout-ms", type=_positive_int, default=2000)
    group.add_argument("--sdk-dir", type=Path, default=None, help="Pasta contendo mvsdk.py")
    group.add_argument("--list-cameras", action="store_true", help="Lista Huateng sem carregar o modelo")
    group.add_argument("--no-display", action="store_true")
    group.add_argument("--max-frames", type=_positive_int, default=None, help="Limita ciclos adquiridos")
    return parser


def build_parser():
    from segformer_runtime import pipeline_control as runtime
    return _add_camera_arguments(runtime.build_parser())


def _validate_args(parser, args):
    if args.video_path is not None:
        parser.error("Nao use --video-path com camera_main.py.")
    if not args.config:
        parser.error("Informe --config com ROI/BEV/CLAHE da camera.")
    if (args.camera_width is None) != (args.camera_height is None):
        parser.error("Informe --camera-width e --camera-height juntos.")
    if args.camera_count == 2:
        if args.camera_backend != "huateng":
            parser.error("Duas cameras exigem --camera-backend huateng.")
        if not args.slave_config:
            parser.error("Com duas cameras, informe tambem --slave-config.")
    elif args.slave_config or args.slave_serial or args.slave_target:
        parser.error("Opcoes da escrava exigem --camera-count 2.")
    if args.camera_backend == "opencv" and (
        args.camera_serial or args.sdk_dir or args.exposure_us is not None or args.gain is not None
    ):
        parser.error("Serial, SDK e ajustes MVSDK exigem --camera-backend huateng.")
    for name in (args.config, args.slave_config):
        if name and not Path(name).is_file():
            parser.error(f"Configuracao nao encontrada: {name}")


class OpenCVCapture:
    """Mantem a webcam comum como alternativa explicita, com a mesma interface."""

    def __init__(self, args):
        import cv2
        self.started_at = time.monotonic()
        self.serials = [f"opencv_{args.camera_index}"]
        self._cap = cv2.VideoCapture(
            args.camera_index, cv2.CAP_DSHOW if os.name == "nt" else cv2.CAP_ANY
        )
        try:
            if not self._cap.isOpened():
                raise RuntimeError(f"Nao foi possivel abrir a webcam {args.camera_index}.")
            if args.camera_width is not None:
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
            self._cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
            self._cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
            self.fps = float(self._cap.get(cv2.CAP_PROP_FPS) or args.camera_fps)
        except BaseException:
            self.close()
            raise

    def read(self):
        ok, image = self._cap.read()
        if not ok:
            raise RuntimeError("Falha ao adquirir imagem da webcam.")
        return [Frame(image, 0, time.monotonic())]

    def close(self):
        self._cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def open_capture(args):
    if args.camera_backend == "opencv":
        return OpenCVCapture(args)
    return HuatengCapture(
        count=args.camera_count, sync=args.camera_sync, sdk_dir=args.sdk_dir,
        master_serial=args.camera_serial, slave_serial=args.slave_serial,
        master_index=args.camera_index, slave_index=args.slave_index,
        fps=args.camera_fps, exposure_us=args.exposure_us, gain=args.gain,
        polarity=args.strobe_polarity, timeout_ms=args.timeout_ms,
    )


def _prepare_batch(batch, args):
    import cv2
    if len(batch) != args.camera_count:
        raise RuntimeError("Ciclo incompleto: faltou a imagem de uma camera.")
    prepared = []
    for frame in batch:
        image = frame.image
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        if args.camera_width is not None:
            # Preserva o campo de visao; nao solicita uma ROI ao SDK.
            image = cv2.resize(image, (args.camera_width, args.camera_height),
                               interpolation=cv2.INTER_AREA)
        prepared.append(replace(frame, image=image))
    return prepared


def _output_for_camera(path, label, count):
    if not path or count == 1:
        return path
    path = Path(path)
    return str(path.with_name(f"{path.stem}_{label}{path.suffix}"))


def _stream_args(args, index):
    result = copy(args)
    label = "master" if index == 0 else "slave"
    if index:
        result.config = args.slave_config
        result.target = args.slave_target or args.target
        # --roi-* ajusta apenas a mestre; a escrava usa seu proprio JSON.
        for name in ("roi_top_left", "roi_top_right", "roi_bottom_left", "roi_bottom_right"):
            setattr(result, name, None)
    result.output_video = _output_for_camera(args.output_video, label, args.camera_count)
    result.export_dataset = _output_for_camera(args.export_dataset, label, args.camera_count)
    return result


def run(args):
    import cv2
    from segformer_runtime import pipeline_control as runtime

    # O modelo e carregado apenas uma vez, compartilhado por todos os processadores.
    model_bundle = runtime.load_shared_model(args.checkpoint)
    try:
        with ExitStack() as resources:
            capture = resources.enter_context(open_capture(args))
            batch = _prepare_batch(capture.read(), args)
            processors = []
            windows = []
            for index, (serial, frame) in enumerate(zip(capture.serials, batch)):
                label = "master" if index == 0 else "slave"
                stream_args = _stream_args(args, index)
                source = f"{args.camera_backend}://{serial}_{label}"
                stream_args.video_path = source
                processor = resources.enter_context(runtime.FrameProcessor(
                    stream_args, stream_args.config, source,
                    frame.image.shape[1], frame.image.shape[0],
                    capture.fps, 0, model_bundle,
                ))
                processors.append(processor)
                window = f"LKAS - {label} - {serial}"
                windows.append(window)
                if not args.no_display:
                    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            print(f"Captura: {args.camera_backend} | Cameras: {capture.serials}")
            if args.camera_backend == "huateng" and args.camera_count == 2:
                print(f"Sincronismo: {args.camera_sync}")
                if not args.camera_serial or not args.slave_serial:
                    print("Confira a ordem mestre/escrava; prefira os numeros de serie.")
            print("Q/ESC=sair | ESPACO=pausar/continuar | Ctrl+C=encerrar")
            paused = False
            frame_index = 0
            while True:
                if not paused:
                    for index, (processor, frame) in enumerate(zip(processors, batch)):
                        timestamp_s = frame.received_monotonic - capture.started_at
                        mosaic = processor.process(frame.image, frame_index, timestamp_s)
                        if not args.no_display:
                            cv2.imshow(windows[index], mosaic)
                    frame_index += 1
                if not args.no_display:
                    key = cv2.waitKeyEx(args.display_delay if not paused else 30)
                    if key in (27, ord("q"), ord("Q")):
                        break
                    if any(cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1
                           for window in windows):
                        break
                    if key == 32:
                        paused = not paused
                if args.max_frames and frame_index >= args.max_frames:
                    break
                if not paused:
                    # Depois de uma pausa, o proximo ciclo Huateng produz imagens novas.
                    batch = _prepare_batch(capture.read(), args)
    finally:
        if not args.no_display:
            cv2.destroyAllWindows()


def main(argv=None):
    # Esta rota depende somente do SDK, sem importar OpenCV, torch ou transformers.
    preview = _add_camera_arguments(argparse.ArgumentParser(add_help=False))
    camera_args, _ = preview.parse_known_args(argv)
    if camera_args.list_cameras:
        if camera_args.camera_backend != "huateng":
            preview.error("--list-cameras lista os dispositivos Huateng/MVSDK.")
        devices = list_cameras(camera_args.sdk_dir)
        if not devices:
            raise RuntimeError("Nenhuma Huateng encontrada. Confira SDK e conexao USB3.")
        for index, name, serial in devices:
            print(f"[{index}] {name} | SN={serial}")
        return
    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(parser, args)
    run(args)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nCaptura encerrada pelo usuario.")
    except Exception as exc:
        print(f"ERRO: {exc}", file=sys.stderr)
        sys.exit(1)
