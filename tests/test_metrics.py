import unittest
from analyze import first_at


class MetricTest(unittest.TestCase):
    def test_non_monotonic_grid(self):
        rates = {1: 100, 2: 189, 4: 200, 8: 191}
        self.assertEqual(first_at(rates, 95), 4)
        self.assertEqual(first_at(rates, 90), 2)

    def test_threshold_inclusive(self):
        self.assertEqual(first_at({1: 95, 2: 100}, 95), 1)
