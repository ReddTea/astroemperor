"""Contracts shared by generated models, batch models and block factories."""

import io
import unittest

import numpy as np
import pandas as pd

from astroemperor import param_repo
from astroemperor.block_repo import (
    AstrometryOffsetBlock, JitterBlock, MOAVBlock, OffsetBlock, SAIBlock, SmartSetter,
)
from astroemperor.emp_model import Parameter, Parameter_Block, ReddModel
from astroemperor.param_repo import ParameterLayout


class ParameterLayoutTests(unittest.TestCase):
    def test_interleaved_fixed_parameters_expand_scalar_and_batches(self):
        layout = ParameterLayout([2., None, -3., None])
        free = np.array([[7., 8.], [9., 10.]])
        expected = np.array([[2., 7., -3., 8.], [2., 9., -3., 10.]])
        np.testing.assert_array_equal(layout.expand(free), expected)
        np.testing.assert_array_equal(layout.expand(free[0]), expected[0])
        np.testing.assert_array_equal(free, [[7., 8.], [9., 10.]])
        self.assertEqual(layout.expand(free[:0]).shape, (0, 4))

    def test_full_vectors_are_optional_and_preserve_supplied_values(self):
        layout = ParameterLayout([2., None])
        full = np.array([5., 7.])
        np.testing.assert_array_equal(layout.expand(full), full)
        with self.assertRaises(ValueError):
            layout.expand(full, allow_full=False)
        for invalid in (1., np.zeros((2, 2, 2)), np.zeros(3)):
            with self.subTest(shape=np.shape(invalid)), self.assertRaises(ValueError):
                layout.expand(invalid)

    def test_empty_free_axes_and_all_free_layouts(self):
        fixed = ParameterLayout([2., -3.])
        np.testing.assert_array_equal(fixed.expand(np.empty(0)), [2., -3.])
        np.testing.assert_array_equal(fixed.expand(np.empty((2, 0))), [[2., -3.]] * 2)
        self.assertEqual(fixed.expand(np.empty((0, 0))).shape, (0, 2))
        free = ParameterLayout([None, None])
        self.assertEqual(free.expand(np.empty((0, 2))).shape, (0, 2))

    def test_scalar_dtype_can_preserve_extended_precision(self):
        fixed = np.longdouble('1.0000000000000000001')
        free = np.array([np.longdouble('2.0000000000000000001')])
        expanded = ParameterLayout([fixed, None]).expand(free, dtype=None)
        self.assertEqual(expanded.dtype, free.dtype)
        np.testing.assert_array_equal(expanded, np.insert(free, 0, fixed))


class ParameterFactoryTests(unittest.TestCase):
    def test_astrometry_offset_defaults_respect_reference_and_poles(self):
        for dec, parallax in ((89.999999, 2.), (-89.999999, -2.)):
            with self.subTest(dec=dec, parallax=parallax):
                block = AstrometryOffsetBlock(5)
                setter = SmartSetter(None, {'fit_reference': {'dec': dec, 'parallax': parallax}})
                setter(block)
                self.assertEqual(block[0].limits, [-10., 10.])
                self.assertLess(block[2].limits[1], parallax)
                self.assertGreater(parallax - block[2].limits[1], 0.)
                low, high = block[1].limits
                self.assertGreater(dec - high / 3_600_000., -90.)
                self.assertLess(dec - low / 3_600_000., 90.)
        block = AstrometryOffsetBlock(5)
        SmartSetter(None, {'fit_reference': {'dec': 0., 'parallax': 18.025}})(block)
        self.assertEqual(block[2].limits, [-10., np.nextafter(18.025, -np.inf)])
        SmartSetter(None, {'fit_reference': {'dec': 0., 'parallax': -11.}})(block)
        self.assertEqual(block[2].limits[0], -31.)
        self.assertLess(block[2].limits[1], -11.)

    def test_parameter_instances_own_default_lists_and_keep_metadata(self):
        first = param_repo.make_parameter(param_repo.dPhase)
        second = param_repo.make_parameter(param_repo.dPhase)
        first['limits'][0] = 12.
        self.assertEqual(second['limits'], [None, None])
        self.assertEqual(param_repo.dEmpty['limits'], [None, None])
        self.assertTrue(first['is_circular'])
        self.assertFalse(first['is_hou'])
        self.assertTrue(param_repo.dAmp_sin['is_hou'])

    def test_prior_preparation_respects_additional_prior_flag(self):
        def parameter(prior, limits, prargs=None, **extra):
            return Parameter(param_repo.make_parameter(dict(
                name='test', prior=prior, limits=limits, prargs=prargs, **extra)))

        ordinary = parameter('Normal', [-2., 2.], [0., 1.])
        included = parameter('Normal', [-2., 2.], [0., 1.], has_prior=True)
        excluded = parameter('Uniform', [-2., 2.], has_prior=False)
        block = Parameter_Block([ordinary], dict(name_='test'))
        block.additional_parameters.extend([included, excluded])
        block._check_prargs()
        block._check_additional_prargs()
        np.testing.assert_array_equal(ordinary.prargs, included.prargs)
        self.assertIsNone(excluded.prargs)
        original = list(ordinary.prargs)
        block._check_prargs()
        np.testing.assert_array_equal(ordinary.prargs, original)

    def test_attribute_collection_shapes_and_errors(self):
        block = OffsetBlock(2)
        np.testing.assert_array_equal(block.get_attr('name'), ['Offset 1', 'Offset 2'])
        self.assertEqual(block.get_attr(['name']), [['Offset 1', 'Offset 2']])
        with self.assertRaises(TypeError):
            block.get_attr(12)
        with self.assertRaises(AttributeError):
            block.get_attr('unknown_attribute')

    def test_instrument_blocks_support_more_than_nine_segments(self):
        for factory in (OffsetBlock, JitterBlock):
            with self.subTest(factory=factory.__name__):
                block = factory(15)
                self.assertEqual(len(block), 15)
                self.assertTrue(block[9].name.endswith(' 10'))
                self.assertTrue(block[9].mininame.endswith('₁₀'))
                self.assertTrue(block[14].mininame.endswith('₁₅'))
                self.assertTrue(block[14].texname.endswith('_{15}'))
                self.assertEqual(len({p.name for p in block}), 15)

    def test_derived_parameters_keep_order_numbering_and_prior_arguments(self):
        block = OffsetBlock(2)
        setter = SmartSetter(None)
        setter.ecc_w_add_additional(block, prargs=[0., .1])
        setter.sma_minmass_add_additional(block)
        self.assertEqual([p.name for p in block.additional_parameters],
                         ['Eccentricity 2', 'Longitude 2',
                          'Semi-Major Axis 2', 'Minimum Mass 2'])
        self.assertEqual(block.additional_parameters[0].prior, 'Normal')
        self.assertEqual(block.additional_parameters[0].prargs, [0., .1])
        self.assertEqual([p.has_prior for p in block.additional_parameters],
                         [True, False, False, False])

    def test_repeated_rv_rendering_keeps_block_metadata(self):
        data = pd.DataFrame(dict(BJD=[0., 1.], RV=[1., -1.], eRV=[.1, .1], Flag=[1, 2]))
        blocks = [OffsetBlock(2), JitterBlock(2), SAIBlock(2, sa=[1, 2]),
                  MOAVBlock(2, {'order': 1, 'global': False})]
        model = ReddModel(blocks, data_RV=data)
        model.nins__ = 2
        model.cornums = [1, 2]
        start = 0
        for block in blocks:
            block.slice = slice(start, start + len(block))
            start += len(block)
        original_numbers = [block.number_ for block in blocks]
        outputs = []
        for _ in range(2):
            stream = io.StringIO()
            model._write_model_RV(stream, 'my_model')
            outputs.append(stream.getvalue())
            self.assertEqual([block.number_ for block in blocks], original_numbers)
        self.assertEqual(outputs[0], outputs[1])


if __name__ == '__main__':
    unittest.main()
