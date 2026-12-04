"""An all-zero live interval must still produce a plot instead of raising.

The live stream really emits all-zero windows (before the array is up, or during
an interruption). The colour scale used to be LogNorm(p10, p99.5), which becomes
LogNorm(0.001, 0.0) for such a window; matplotlib then raised
"Invalid vmin or vmax" while drawing the colorbar, and because the live loop did
not advance its chunk index on failure the whole day stopped plotting.
"""
import os
import tempfile
import unittest

import numpy as np

import plot_npz


def make_npz(path, *, zeros, ntime=60, nfreq=768):
    data = np.zeros((ntime, nfreq, 2), dtype=np.float32)
    if not zeros:
        data[:, :, 0] = np.linspace(1.0, 10.0, nfreq)[None, :]
        data[:, :, 1] = 0.1 * data[:, :, 0]
    mjd = (61000.0 + np.arange(ntime) / 86400.0)[:, None]
    freq = np.linspace(14.36, 87.83, nfreq)
    np.savez(path, data=data, mjd=mjd, freq=freq,
             archive_version=np.array(1, dtype=np.int16),
             normalization_factor=np.array(240000.0))
    return path


class PlotNpzNoSignalTests(unittest.TestCase):
    def test_all_zero_interval_writes_a_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = make_npz(os.path.join(tmp, "2026-12-04_14_57_32.npz"), zeros=True)
            out = os.path.join(tmp, "zero_plot.png")
            _figure, saved = plot_npz.plot_spectrums([npz], save_plot=True, show_plot=False,
                                                     output_path=out)
            self.assertTrue(os.path.isfile(saved))
            self.assertGreater(os.path.getsize(saved), 1000)

    def test_normal_interval_still_writes_a_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            npz = make_npz(os.path.join(tmp, "2026-12-04_18_53_47.npz"), zeros=False)
            out = os.path.join(tmp, "good_plot.png")
            _figure, saved = plot_npz.plot_spectrums([npz], save_plot=True, show_plot=False,
                                                     output_path=out)
            self.assertTrue(os.path.isfile(saved))
            self.assertGreater(os.path.getsize(saved), 1000)

    def test_mixed_chunk_with_one_zero_file_writes_a_plot(self):
        with tempfile.TemporaryDirectory() as tmp:
            zero = make_npz(os.path.join(tmp, "2026-12-04_14_57_32.npz"), zeros=True)
            good = make_npz(os.path.join(tmp, "2026-12-04_15_02_40.npz"), zeros=False)
            out = os.path.join(tmp, "mixed_plot.png")
            _figure, saved = plot_npz.plot_spectrums([zero, good], save_plot=True, show_plot=False,
                                                     output_path=out)
            self.assertTrue(os.path.isfile(saved))


if __name__ == "__main__":
    unittest.main()
