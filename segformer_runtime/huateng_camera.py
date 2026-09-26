"""Captura Huateng/MVSDK sem ROS. O SDK e mvsdk.py sao externos ao projeto."""
from __future__ import annotations

import ctypes
import importlib
import math
import platform
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path


def check(sdk, operation, *args):
    """Setters do mvsdk.py podem retornar erro sem lançar exceção."""
    status = getattr(sdk, operation)(*args)
    if status != sdk.CAMERA_STATUS_SUCCESS:
        raise RuntimeError("{}: código {} ({})".format(
            operation, status, sdk.CameraGetErrorString(status)))


def get_value(sdk, operation, *args):
    result = getattr(sdk, operation)(*args)
    status = sdk.GetLastError()
    if status != sdk.CAMERA_STATUS_SUCCESS:
        raise RuntimeError("{}: código {} ({})".format(
            operation, status, sdk.CameraGetErrorString(status)))
    return result


def device_text(device, field):
    value = getattr(device, field)
    if isinstance(value, bytes):
        return value.split(b"\x00", 1)[0].decode("utf-8", errors="replace")
    return str(value).rstrip("\x00")


def select_device(devices, serial, index):
    if serial is not None:
        matches = [i for i, dev in enumerate(devices)
                   if device_text(dev, "acSn") == serial]
        if len(matches) != 1:
            raise ValueError("Serial {!r} não identifica uma câmera. Use --list.".format(serial))
        return matches[0]
    if index < 0 or index >= len(devices):
        raise ValueError("Índice {} indisponível. Use --list.".format(index))
    return index


@dataclass
class Frame:
    image: object
    camera_timestamp_ticks: int
    received_monotonic: float


class Camera:
    """Uma câmera e um buffer de saída próprio; read() não é reentrante."""

    def __init__(self, sdk, device, width=0, height=0,
                 exposure_us=None, gain=None, auto_exposure=True):
        self.sdk = sdk
        self.handle = None
        self.buffer = None
        self.serial = device_text(device, "acSn")
        try:
            self.handle = sdk.CameraInit(device, -1, -1)
            cap = get_value(sdk, "CameraGetCapability", self.handle)
            self.mono = bool(cap.sIspCapacity.bMonoSensor)
            self.channels = 1 if self.mono else 3
            self.media_type = (sdk.CAMERA_MEDIA_TYPE_MONO8 if self.mono
                               else sdk.CAMERA_MEDIA_TYPE_BGR8)
            check(sdk, "CameraSetIspOutFormat", self.handle, self.media_type)
            if width and height:
                # ROI no sensor (origem 0,0), não é cv2.resize.
                check(sdk, "CameraSetImageResolutionEx", self.handle,
                      0xff, 0, 0, 0, 0, width, height, 0, 0)
            manual = exposure_us is not None or gain is not None
            check(sdk, "CameraSetAeState", self.handle, int(auto_exposure and not manual))
            if exposure_us is not None:
                check(sdk, "CameraSetExposureTime", self.handle, exposure_us)
            if gain is not None:
                # Unidade raw do SDK, não presumir dB.
                check(sdk, "CameraSetAnalogGain", self.handle, gain)
            self.buffer_size = (cap.sResolutionRange.iWidthMax *
                                cap.sResolutionRange.iHeightMax * self.channels)
            if self.buffer_size <= 0:
                raise RuntimeError("SDK retornou capacidade de imagem inválida.")
            self.buffer = sdk.CameraAlignMalloc(self.buffer_size, 16)
            if not self.buffer:
                raise MemoryError("Não foi possível alocar o buffer de imagem.")
        except BaseException:
            self.close()
            raise

    def start(self):
        check(self.sdk, "CameraPlay", self.handle)

    def trigger(self):
        check(self.sdk, "CameraSoftTrigger", self.handle)

    def read(self, timeout_ms=2000):
        import numpy as np
        sdk = self.sdk
        try:
            raw, head = sdk.CameraGetImageBuffer(self.handle, timeout_ms)
        except sdk.CameraException as exc:
            if exc.error_code == sdk.CAMERA_STATUS_TIME_OUT:
                raise TimeoutError("Câmera {} sem imagem em {} ms.".format(
                    self.serial, timeout_ms)) from exc
            raise
        received = time.monotonic()
        try:
            width, height = int(head.iWidth), int(head.iHeight)
            size = width * height * self.channels
            if width <= 0 or height <= 0 or size > self.buffer_size:
                raise RuntimeError("Dimensões recebidas excedem o buffer de saída.")
            check(sdk, "CameraImageProcess", self.handle, raw, self.buffer, head)
            if head.uiMediaType != self.media_type:
                raise RuntimeError("O SDK não entregou o formato de imagem solicitado.")
            if platform.system() == "Windows":
                # Convenção dos exemplos MVSDK para imagem processada no Windows.
                check(sdk, "CameraFlipFrameBuffer", self.buffer, head, 1)
            data = (ctypes.c_ubyte * size).from_address(self.buffer)
            shape = (height, width) if self.mono else (height, width, 3)
            # Cópia independente: a próxima leitura reutiliza self.buffer.
            image = np.frombuffer(data, dtype=np.uint8).reshape(shape).copy()
            return Frame(image, int(head.uiTimeStamp), received)
        finally:
            check(sdk, "CameraReleaseImageBuffer", self.handle, raw)

    def close(self):
        # Tenta liberar todos os recursos mesmo após uma falha parcial.
        if self.handle is not None:
            handle, self.handle = self.handle, None
            try:
                check(self.sdk, "CameraUnInit", handle)
            except Exception as exc:
                print("Aviso ao fechar câmera: {}".format(exc), file=sys.stderr)
        if self.buffer is not None:
            buffer, self.buffer = self.buffer, None
            try:
                self.sdk.CameraAlignFree(buffer)
            except Exception as exc:
                print("Aviso ao liberar buffer: {}".format(exc), file=sys.stderr)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


def configure_capture(sdk, cameras, mode, polarity=1):
    if mode == "single":
        check(sdk, "CameraSetTriggerCount", cameras[0].handle, 1)
        check(sdk, "CameraSetTriggerMode", cameras[0].handle, 1)
        return
    master, slave = cameras
    # Um frame por disparo; não depender de configurações persistidas no SDK.
    for camera in cameras:
        check(sdk, "CameraSetTriggerCount", camera.handle, 1)
    check(sdk, "CameraSetTriggerMode", master.handle, 1)
    if mode == "dual_soft_trigger":
        check(sdk, "CameraSetTriggerMode", slave.handle, 1)
    else:
        check(sdk, "CameraSetTriggerMode", slave.handle, 2)
        # 0 = STROBE_SYNC_WITH_TRIG_AUTO, conforme CameraDefine.h.
        check(sdk, "CameraSetStrobeMode", master.handle, 0)
        check(sdk, "CameraSetStrobePolarity", master.handle, polarity)
        edge = sdk.EXT_TRIG_LEADING_EDGE if polarity else sdk.EXT_TRIG_TRAILING_EDGE
        check(sdk, "CameraSetExtTrigSignalType", slave.handle, edge)
        # Mantém a atribuição física de GPO1=STROBE / GPI1=TRIGGER do README.
        # Se ela foi alterada no utilitário do fabricante, restaure-a lá.


def acquire_cycle(cameras, mode, pool, timeout_ms):
    """No máximo um disparo pendente. Falha de qualquer câmera aborta o ciclo."""
    cameras[0].trigger()
    if mode == "dual_soft_trigger":
        cameras[1].trigger()
    futures = [pool.submit(camera.read, timeout_ms) for camera in cameras]
    # Espera as duas leituras terminarem, inclusive se uma der erro.
    frames, errors = [], []
    for future in futures:
        try:
            frames.append(future.result())
        except Exception as exc:
            errors.append(exc)
    if errors:
        raise RuntimeError("Aquisição interrompida: {}. Verifique USB, exposição e trigger; "
                           "em master_strobe confira GPIO/polaridade e o circuito elétrico. "
                           "Nenhum par parcial será reutilizado.".format(errors[0])) from errors[0]
    return frames

def load_sdk(folder):
    if folder is not None:
        folder = Path(folder).expanduser().resolve()
        if not (folder / "mvsdk.py").is_file():
            raise RuntimeError("Não existe mvsdk.py em {}.".format(folder))
        sys.path.insert(0, str(folder))
    try:
        return importlib.import_module("mvsdk")
    except ImportError as exc:
        raise RuntimeError("Falta mvsdk.py do fabricante. Copie-o para esta pasta ou use --sdk-dir.") from exc
    except OSError as exc:
        raise RuntimeError("O mvsdk.py não carregou o SDK nativo. Instale libMVSDK.so (Linux) "
                           "ou o SDK Windows correspondente à arquitetura do Python. {}".format(exc)) from exc



def list_cameras(sdk_dir=None):
    sdk = load_sdk(sdk_dir)
    check(sdk, "CameraSdkInit", 0)
    devices = get_value(sdk, "CameraEnumerateDevice")
    return [(i, device_text(dev, "acFriendlyName"), device_text(dev, "acSn"))
            for i, dev in enumerate(devices)]


class HuatengCapture:
    """Uma ou duas cameras, com um unico ciclo de disparo pendente por vez."""

    def __init__(self, count=1, sync="master_strobe", sdk_dir=None,
                 master_serial=None, slave_serial=None, master_index=0,
                 slave_index=1, fps=30.0, exposure_us=None, gain=None,
                 polarity=1, timeout_ms=2000, sdk=None):
        if count not in (1, 2):
            raise ValueError("Use uma ou duas cameras.")
        if sync not in ("master_strobe", "dual_soft_trigger"):
            raise ValueError("Modo de sincronismo desconhecido.")
        if not math.isfinite(fps) or fps <= 0 or timeout_ms <= 0:
            raise ValueError("FPS e timeout devem ser positivos.")
        self._resources = ExitStack()
        self._closed = False
        self.fps = fps
        self.timeout_ms = timeout_ms
        self.mode = "single" if count == 1 else sync
        self._last_trigger = None
        self.started_at = time.monotonic()
        try:
            self.sdk = sdk if sdk is not None else load_sdk(sdk_dir)
            check(self.sdk, "CameraSdkInit", 0)
            devices = get_value(self.sdk, "CameraEnumerateDevice")
            if not devices:
                raise RuntimeError("Nenhuma Huateng encontrada. Confira SDK, USB3 e permissoes USB.")
            indices = [select_device(devices, master_serial, master_index)]
            if count == 2:
                indices.append(select_device(devices, slave_serial, slave_index))
                if indices[0] == indices[1]:
                    raise ValueError("Mestre e escrava precisam ser cameras diferentes.")
            self.cameras = [self._resources.enter_context(Camera(
                self.sdk, devices[index], exposure_us=exposure_us, gain=gain))
                for index in indices]
            self.serials = [camera.serial for camera in self.cameras]
            configure_capture(self.sdk, self.cameras, self.mode, polarity)
            for camera in reversed(self.cameras):
                camera.start()
            for camera in self.cameras:
                check(self.sdk, "CameraClearBuffer", camera.handle)
            self._pool = self._resources.enter_context(ThreadPoolExecutor(max_workers=count))
        except BaseException:
            self.close()
            raise

    def read(self):
        if self._closed:
            raise RuntimeError("A captura ja foi encerrada.")
        if self._last_trigger is not None:
            time.sleep(max(0.0, self._last_trigger + 1.0 / self.fps - time.monotonic()))
        self._last_trigger = time.monotonic()
        # Nao repete silenciosamente um ciclo incompleto: isso misturaria disparos.
        try:
            return acquire_cycle(self.cameras, self.mode, self._pool, self.timeout_ms)
        except BaseException:
            self.close()
            raise

    def close(self):
        if not self._closed:
            self._closed = True
            self._resources.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
