"""Regression checks for breath detection and unvoiced synthesis."""
import unittest

import numpy as np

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

    def test_silent_and_noisy_blocks(self):
        rng = np.random.default_rng(42)
        for ms in (40, 80, 160):
            silence = np.zeros(48 * (ms + 20), np.float32)
            self.assertFalse(_render_air(silence, silence, 480, rng).any())
            noise = rng.standard_normal(len(silence), dtype=np.float32)
            out = _render_air(noise, noise, 480, rng)
            self.assertEqual(out.shape, silence.shape)
            self.assertTrue(np.isfinite(out).all())
            self.assertLess(abs(np.corrcoef(noise, out)[0, 1]), 0.15)
