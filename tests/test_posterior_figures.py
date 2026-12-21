"""Cold posterior figure defaults, block coordinates and paired sampling."""
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from astroemperor import Simulation, canvas


class PosteriorFigureTests(unittest.TestCase):
    def test_cold_scatter_defaults_and_aligned_subsampling(self):
        sim = Simulation()
        options = sim.plot_posteriors
        self.assertEqual(options['modes'], [0])
        self.assertEqual(options['temps'], [0])
        values = np.arange(256.)[:, None]
        scores = -values.ravel()
        options['max_points'] = 32
        draws, posts = canvas._posterior_points(values, scores, options)
        self.assertEqual(len(draws), 32)
        np.testing.assert_array_equal(draws[:, 0], -posts)
        np.testing.assert_array_equal(draws, canvas._posterior_points(values, scores, options)[0])
        self.assertTrue(np.all(np.diff(draws[:, 0]) > 0))
        options['modes'] = [0, 3]
        self.assertEqual(len(canvas._posterior_points(values, scores, options)[0]), len(values))
        self.assertEqual(Simulation().plot_posteriors['modes'], [0])

    def test_corner_skips_fixed_blocks_and_indexes_free_coordinates(self):
        import corner
        values = np.random.default_rng(123).normal(size=(512, 3))
        sampler = Mock()
        sampler.get_chain.return_value = values
        class Block:
            ndim_ = 2
            bnumber_ = 2
            name_ = 'Mixed'
            C_ = np.array([0, 2])
            cpointer = np.array([1, 2])
            def __getitem__(self, item):
                return np.array([SimpleNamespace(mininame=n) for n in ('X', 'Fixed', 'Y')])[item]

        with tempfile.TemporaryDirectory() as directory, patch.object(
                corner, 'corner', wraps=corner.corner) as draw:
            options = dict(saveloc=directory, burnin=10, thin=2, format='png')
            canvas.plot_corner_dfm(sampler, 'reddemcee', [SimpleNamespace(ndim_=0), Block()], options)
            sampler.get_chain.assert_called_once_with(flat=True, discard=10, thin=2)
            self.assertEqual(draw.call_count, 1)
            np.testing.assert_array_equal(draw.call_args.args[0], values[:, 1:])
            self.assertEqual(draw.call_args.kwargs['labels'], ['X', 'Y'])
            self.assertTrue((Path(directory) / 'plots/arviz/corner Mixed.png').is_file())
