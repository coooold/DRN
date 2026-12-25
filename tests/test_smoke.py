"""Exercise the Metal path without opening a checkpoint or corpus."""

import unittest

from drn.core import Network


class MetalSmokeTest(unittest.TestCase):
    def test_sensory_step(self):
        with Network(seed=17) as network:
            output = network.step("A")
            self.assertEqual(output.shape, (100,))
            self.assertEqual(network.time, 1)
            network.audit()
