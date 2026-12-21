"""Offline checks. Use fit.py check for the original public data and tokenizer."""

import unittest
from fractions import Fraction

from inputs import HERE, dump, message, parse_formula, read_csv, sha, targets


class TestInputs(unittest.TestCase):
    def test_positions(self):
        prompt, values = message("Цена 10 000, скидка 12,5%, затем 12,5%.")
        self.assertEqual(values, [10000, Fraction(25, 2), Fraction(25, 2)])
        self.assertTrue(prompt["content"].endswith("Цена [A=10000], скидка [B=25/2]%, затем [C=25/2]%."))

    def test_program(self):
        self.assertEqual(parse_formula("A*(1-B/100)", 2), "A 1 B 100 / - *")
        self.assertEqual(parse_formula("-A", 1), "0 A -")
        for bad in ("A+Z", "A**2", "A//B", "A +", "A(B)"):
            self.assertEqual(parse_formula(bad, 2), "")

    def test_curated_data(self):
        labels = targets()
        self.assertEqual(len(set(labels["proof"]) | set(labels["point"])), 1286)
        for path, digest in [
            ("targets.csv", "d7a2585819a98400cc0d1b0df4247545edc74f608abc3e772332d931ccf68ca7"),
            ("queries.csv", "20f01ba4891afb5065f37404d446263eb87deda9bb0eab7f1bbcd5c0c574b496"),
        ]:
            self.assertEqual(sha(dump(read_csv(HERE / path))), digest)


if __name__ == "__main__":
    unittest.main()
