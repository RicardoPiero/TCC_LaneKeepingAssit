import unittest

from segformer_runtime.setpoint import convert_error_px_to_m


class ConvertErrorPxToMTests(unittest.TestCase):
    def test_positive_error_maintains_sign(self):
        self.assertAlmostEqual(convert_error_px_to_m(30, 100, 340), 0.125)

    def test_negative_error_maintains_sign(self):
        self.assertAlmostEqual(convert_error_px_to_m(-15, 80, 380), -0.05)

    def test_zero_error(self):
        self.assertAlmostEqual(convert_error_px_to_m(0, 80, 380), 0.0)

    def test_custom_lane_width(self):
        self.assertAlmostEqual(convert_error_px_to_m(20, 100, 300, 1.5), 0.15)

    def test_unavailable_border_means_unknown_scale(self):
        self.assertIsNone(convert_error_px_to_m(10, None, 300))
        self.assertIsNone(convert_error_px_to_m(10, 100, None))
        self.assertIsNone(convert_error_px_to_m(None, 100, 300))

    def test_invalid_pixel_width(self):
        self.assertIsNone(convert_error_px_to_m(10, 300, 100))
        self.assertIsNone(convert_error_px_to_m(10, 100, 101))
        self.assertIsNone(convert_error_px_to_m(float("nan"), 100, 300))

    def test_real_lane_width_must_be_positive(self):
        with self.assertRaises(ValueError):
            convert_error_px_to_m(10, 100, 300, 0)
        with self.assertRaises(ValueError):
            convert_error_px_to_m(10, 100, 300, float("nan"))


if __name__ == "__main__":
    unittest.main()
