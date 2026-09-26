import ctypes
import unittest
from types import SimpleNamespace as NS

import numpy as np

from segformer_runtime.huateng_camera import Camera, HuatengCapture


class FakeSDK:
    CAMERA_STATUS_SUCCESS = 0
    CAMERA_STATUS_TIME_OUT = -12
    CAMERA_MEDIA_TYPE_MONO8 = 1
    CAMERA_MEDIA_TYPE_BGR8 = 3
    EXT_TRIG_LEADING_EDGE = 0
    EXT_TRIG_TRAILING_EDGE = 1

    class CameraException(Exception):
        def __init__(self, code):
            self.error_code = code
            super().__init__(str(code))

    def __init__(self, failed=None, missing=None, mono=False):
        self.failed, self.missing, self.mono = failed, missing, mono
        self.events, self.memory = [], {}
        self.counts = [0, 0]

    def CameraEnumerateDevice(self):
        return [NS(acSn=b'A', acFriendlyName=b'camera A'),
                NS(acSn=b'B', acFriendlyName=b'camera B')]

    def CameraInit(self, device, *_):
        index = 0 if device.acSn == b'A' else 1
        self.events.append(('open', (index,)))
        if self.failed == 'second_open' and index == 1:
            raise self.CameraException(-1)
        return index

    def CameraGetCapability(self, *_):
        return NS(sIspCapacity=NS(bMonoSensor=self.mono),
                  sResolutionRange=NS(iWidthMax=8, iHeightMax=6))

    def GetLastError(self):
        return 0

    def CameraGetErrorString(self, _):
        return 'erro simulado'

    def CameraAlignMalloc(self, size, _):
        array = (ctypes.c_ubyte * size)()
        ptr = ctypes.addressof(array)
        self.memory[ptr] = array
        return ptr

    def CameraAlignFree(self, ptr):
        del self.memory[ptr]

    def CameraGetImageBuffer(self, handle, _):
        if handle == self.missing:
            raise self.CameraException(-12)
        self.counts[handle] += 1
        return 100 + handle, NS(iWidth=8, iHeight=6, uiTimeStamp=self.counts[handle],
                                uiMediaType=1 if self.mono else 3)

    def CameraImageProcess(self, handle, raw, output, head):
        if self.failed == 'CameraImageProcess':
            return -1
        ctypes.memset(output, (handle + 1) * 40 + self.counts[handle],
                      48 if self.mono else 144)
        return 0

    def __getattr__(self, name):
        if name.startswith('Camera'):
            def call(*args):
                self.events.append((name, args))
                return -1 if name == self.failed else 0
            return call
        raise AttributeError(name)


class HuatengTests(unittest.TestCase):
    def test_single_trigger_returns_owned_frames(self):
        sdk = FakeSDK()
        with HuatengCapture(sdk=sdk, fps=10000) as capture:
            first = capture.read()[0].image
            second = capture.read()[0].image
            self.assertTrue(np.all(first == 41))
            self.assertTrue(np.all(second == 42))
        self.assertTrue(np.all(first == 41))
        self.assertEqual(sdk.memory, {})
        self.assertIn(('CameraUnInit', (0,)), sdk.events)
        self.assertEqual(sdk.events.count(('CameraSoftTrigger', (0,))), 2)

    def test_hardware_pair_matches_serials_and_only_triggers_master(self):
        sdk = FakeSDK()
        with HuatengCapture(count=2, sdk=sdk, master_serial='B', slave_serial='A') as capture:
            pair = capture.read()
            self.assertEqual(capture.serials, ['B', 'A'])
            self.assertTrue(np.all(pair[0].image == 81))
            self.assertTrue(np.all(pair[1].image == 41))
        self.assertIn(('CameraSetTriggerMode', (1, 1)), sdk.events)
        self.assertIn(('CameraSetTriggerMode', (0, 2)), sdk.events)
        self.assertIn(('CameraSoftTrigger', (1,)), sdk.events)
        self.assertNotIn(('CameraSoftTrigger', (0,)), sdk.events)

    def test_software_pair_triggers_both(self):
        sdk = FakeSDK()
        with HuatengCapture(count=2, sdk=sdk, sync='dual_soft_trigger') as capture:
            self.assertEqual(len(capture.read()), 2)
        self.assertIn(('CameraSoftTrigger', (0,)), sdk.events)
        self.assertIn(('CameraSoftTrigger', (1,)), sdk.events)

    def test_timeout_aborts_pair_and_releases_both_devices(self):
        sdk = FakeSDK(missing=1)
        with HuatengCapture(count=2, sdk=sdk) as capture:
            with self.assertRaisesRegex(RuntimeError, 'Nenhum par parcial'):
                capture.read()
            with self.assertRaisesRegex(RuntimeError, 'encerrada'):
                capture.read()
        self.assertIn(('CameraUnInit', (0,)), sdk.events)
        self.assertIn(('CameraUnInit', (1,)), sdk.events)
        self.assertEqual(sdk.memory, {})

    def test_second_open_failure_releases_first_device(self):
        sdk = FakeSDK(failed='second_open')
        with self.assertRaises(FakeSDK.CameraException):
            HuatengCapture(count=2, sdk=sdk)
        self.assertIn(('CameraUnInit', (0,)), sdk.events)
        self.assertEqual(sdk.memory, {})

    def test_failed_strobe_configuration_cannot_start_capture(self):
        sdk = FakeSDK(failed='CameraSetStrobeMode')
        with self.assertRaisesRegex(RuntimeError, 'CameraSetStrobeMode'):
            HuatengCapture(count=2, sdk=sdk)
        self.assertNotIn(('CameraPlay', (0,)), sdk.events)
        self.assertEqual(sdk.memory, {})

    def test_isp_error_releases_raw_and_output_buffers(self):
        sdk = FakeSDK(failed='CameraImageProcess')
        with HuatengCapture(sdk=sdk) as capture:
            with self.assertRaises(RuntimeError):
                capture.read()
        self.assertIn(('CameraReleaseImageBuffer', (0, 100)), sdk.events)
        self.assertEqual(sdk.memory, {})

    def test_duplicate_serial_rejected_before_opening(self):
        sdk = FakeSDK()
        with self.assertRaisesRegex(ValueError, 'diferentes'):
            HuatengCapture(count=2, sdk=sdk, master_serial='A', slave_serial='A')
        self.assertFalse(any(name == 'open' for name, _ in sdk.events))

    def test_monochrome_frame_keeps_single_channel(self):
        sdk = FakeSDK(mono=True)
        with HuatengCapture(sdk=sdk) as capture:
            image = capture.read()[0].image
        self.assertEqual(image.shape, (6, 8))
        self.assertEqual(image.dtype, np.uint8)


if __name__ == '__main__':
    unittest.main()
