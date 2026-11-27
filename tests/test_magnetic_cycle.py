"""Independent configuration of the magnetic cycle's two phases."""

import contextlib
import io
import unittest

from astroemperor import Simulation
from astroemperor.block_repo import MagneticCycleBlock


class MagneticCycleConfigurationTests(unittest.TestCase):
    def test_phase_conditions_apply_to_each_harmonic_independently(self):
        with contextlib.redirect_stdout(io.StringIO()):
            sim = Simulation()
            block = MagneticCycleBlock(True)
            sim.blocks__ = [block]
            sim.add_condition(['Phase S1', 'init_pos', [0.1, 0.2]])
            sim.add_condition(['Phase S2', 'init_pos', [2.0, 3.0]])
            sim.apply_conditions()
        self.assertEqual(block[3].init_pos, [0.1, 0.2])
        self.assertEqual(block[4].init_pos, [2.0, 3.0])
        self.assertEqual(sim.conds, [])


if __name__ == '__main__':
    unittest.main()
