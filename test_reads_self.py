"""Audit 2026-12-03 P7: FROM self is found in any spacing or case, quoted or not."""

import unittest

import brill_postmortem_service as service


class ReadsSelfTests(unittest.TestCase):
    def test_from_self_in_any_spacing(self) -> None:
        for sql in ("SELECT Board FROM self", "SELECT Board\nFROM\n  self\nLIMIT 1", "SELECT Board FROM  self",
                    'SELECT Board FROM "self"', "WITH t AS (SELECT * FROM self) SELECT * FROM t"):
            with self.subTest(sql=sql):
                self.assertTrue(service._READS_SELF.search(sql))
        for sql in ("SELECT Board", "SELECT * FROM selfish", "SELECT * FROM myself"):
            with self.subTest(sql=sql):
                self.assertFalse(service._READS_SELF.search(sql))


if __name__ == "__main__":
    unittest.main()
