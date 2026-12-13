import unittest

from scripts.recount import load_rows, summarize


class RecountTests(unittest.TestCase):
    def test_transfer(self):
        for model, expected in (
            ("smol", (287, [37, 445], [122, 504], 9, 6)),
            ("qwen", (593, [160, 605], [326, 587], 10, 4)),
        ):
            result = summarize(load_rows(model, False))
            self.assertEqual(
                (
                    result["old"],
                    result["counts"]["states"],
                    result["counts"]["choices"],
                    result["improved"],
                    result["joint_gain"],
                ),
                expected,
            )

    def test_bad_paired_counts(self):
        rows = load_rows("smol", False)
        rows[0]["outcomes"]["joint"]["lost"] += 1
        with self.assertRaises(ValueError):
            summarize(rows)
