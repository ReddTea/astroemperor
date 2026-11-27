"""Plot output and bounded-worker regression checks, without sampling."""

from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import matplotlib.pyplot as plt
import numpy as np

from astroemperor import canvas
from test_vectorised import peg_simulation


class CanvasRefactoringTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_rv_plot_with_and_without_histograms(self):
        """Both layouts render; the histogram panels retain shared bins."""
        from matplotlib.axes import Axes
        original_hist = Axes.hist
        histogram_calls = []

        def record_histogram(axis, values, *args, **kwargs):
            histogram_calls.append(kwargs['bins'])
            return original_hist(axis, values, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory:
            for histograms in (False, True):
                with self.subTest(histograms=histograms):
                    output = Path(directory) / str(histograms)
                    (output / 'plots/models').mkdir(parents=True)
                    sim = peg_simulation()
                    for parameter, value in zip(
                            [p for block in sim.model for p in block],
                            [4.23, 55., 1., .05, .8, 0., 1.]):
                        parameter.value = value
                    options = {**sim.plot_all, **sim.plot_keplerian_model,
                               'saveloc': str(output), 'common_t': sim.my_data_common_t,
                               'hist': histograms}
                    with patch.object(Axes, 'hist', record_histogram):
                        canvas.plot_KeplerianModel(sim.model, options=options)
                    for name in ('KeplerianModel', 'KeplerianBlock_1'):
                        self.assertTrue((output / 'plots/models' / (name + '.png')).is_file())
        self.assertEqual(len(histogram_calls), 4)
        self.assertEqual(histogram_calls[0], histogram_calls[1])
        self.assertEqual(histogram_calls[2], histogram_calls[3])

    def test_complete_and_partial_batches_process_each_plot_once(self):
        for count, batches in ((0, 0), (4, 1), (5, 2), (8, 2)):
            with self.subTest(count=count), tempfile.TemporaryDirectory() as directory:
                blocks = [SimpleNamespace(ndim_=1) for _ in range(count)]
                options = {'saveloc': directory, 'temps': [0], 'modes': []}
                with patch.object(canvas, 'Pool') as pool, \
                        patch.object(canvas, 'make_block_plot') as draw, \
                        patch.object(canvas, 'tqdm', lambda values, **kwargs: values):
                    worker = pool.return_value.__enter__.return_value
                    worker.imap_unordered.side_effect = lambda function, tasks: [
                        function(task) for task in tasks]
                    canvas.super_plots([np.empty((2, count))], [np.zeros(2)],
                                       options, blocks, ncores=1)
                    self.assertEqual(pool.call_count, batches)
                    self.assertEqual(draw.call_count, count)
                    self.assertEqual([call.args[0][2] for call in draw.call_args_list],
                                     list(range(count)))
                    # Keep the established four-worker override in this refactor.
                    self.assertTrue(all(call.args == (4,) for call in pool.call_args_list))
                    self.assertTrue(all(0 < len(call.args[1]) <= 4
                                        for call in worker.imap_unordered.call_args_list))

    def test_worker_failure_closes_the_pool_and_figures(self):
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(canvas, 'Pool') as pool:
            plt.figure()
            worker = pool.return_value.__enter__.return_value
            worker.imap_unordered.side_effect = RuntimeError('worker failed')
            options = {'saveloc': directory, 'temps': [0], 'modes': []}
            with self.assertRaisesRegex(RuntimeError, 'worker failed'):
                canvas.super_plots([np.ones((2, 1))], [np.zeros(2)], options,
                                   [SimpleNamespace(ndim_=1)])
            pool.return_value.__exit__.assert_called_once()
            self.assertEqual(plt.get_fignums(), [])

    def test_output_directory_errors_are_not_suppressed(self):
        with tempfile.TemporaryDirectory() as directory:
            blocked = Path(directory) / 'file'
            blocked.write_text('not a directory')
            with self.assertRaises(OSError):
                canvas.super_plots(options={'saveloc': str(blocked),
                                            'temps': [0], 'modes': [0]}, my_model=[])

    def test_histogram_numerical_failure_logs_and_keeps_output(self):
        sim = peg_simulation()
        chains = np.full((100, sim.model.ndim__), np.nan)
        with tempfile.TemporaryDirectory() as directory:
            options = {'saveloc': directory, 'temps': [0], 'format': 'png'}
            with self.assertLogs('astroemperor.canvas', level='WARNING') as messages:
                canvas.plot_histograms([chains], [np.zeros(100)], options, [sim.model[1]])
            self.assertIn('Histogram data unavailable', messages.output[0])
            self.assertTrue(list((Path(directory) / 'plots/histograms/0_temp').glob('*.png')))

    def test_histogram_save_failure_propagates(self):
        sim = peg_simulation()
        chains = np.repeat(np.linspace(.1, 2., 100)[:, None], sim.model.ndim__, axis=1)
        with tempfile.TemporaryDirectory() as directory:
            options = {'saveloc': directory, 'temps': [0], 'format': 'png'}
            with patch.object(canvas.pl, 'savefig', side_effect=OSError('cannot save')):
                with self.assertRaisesRegex(OSError, 'cannot save'):
                    canvas.plot_histograms([chains], [np.zeros(100)], options, [sim.model[1]])

    def test_legacy_entry_points_delegate_without_changing_arguments(self):
        options = {'format': 'png'}
        cases = ((canvas.plot_trace, 'plot_trace', (None, 'engine', None, options)),
                 (canvas.plot_KeplerianModel_old, 'plot_KeplerianModel_old',
                  (None, None, [], 10, options)),
                 (canvas.plot_periodogram_old, 'plot_periodogram_old', (None, options, 'tail')))
        for entry_point, name, arguments in cases:
            with self.subTest(name=name), patch('astroemperor.legacy_canvas.' + name) as legacy:
                self.assertIs(entry_point(*arguments), legacy.return_value)
                legacy.assert_called_once_with(*arguments)


if __name__ == '__main__':
    unittest.main()
