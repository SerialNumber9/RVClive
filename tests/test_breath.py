"""Regression checks for breath detection and unvoiced synthesis."""
import unittest

import numpy as np
from scipy.signal import butter, sosfilt

from rvclive.engines.rvc_v2_infer import _air_mask, _render_air


class BreathTests(unittest.TestCase):
    def test_false_pitch_on_air_and_voiced_onset(self):
        rng = np.random.default_rng(17)
        wave = rng.standard_normal(12800, dtype=np.float32)
        wave[6400:] = np.sin(2 * np.pi * 180 * np.arange(6400) / 16000)
        mask = _air_mask(wave, np.full(78, 180.0))
        self.assertEqual(mask.shape, (78,))
        self.assertTrue(np.all((0 <= mask) & (mask <= 1)))
        self.assertGreater(mask[5:30].mean(), 0.95)
        self.assertLess(mask[45:70].max(), 0.01)

    def test_continuous_air_across_cuts(self):
        sos = butter(2, [190, 9500], btype="bandpass", fs=48000, output="sos")
        source = np.random.default_rng(42).standard_normal(48000, dtype=np.float32)
        reference = sosfilt(sos, source)
        for ms in (40, 80, 160):
            n = 48 * ms
            silence = np.zeros(2 * n, dtype=np.float32)
            self.assertFalse(_render_air(silence, n, n, sos).any())
            for start in range(9600, len(source) - n, n):
                block = _render_air(source, start, n, sos)
                np.testing.assert_allclose(block, reference[start:start+n], atol=1e-6)
