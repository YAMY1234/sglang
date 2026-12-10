"""CPU-only checks for temporary benchmark constructor configuration."""

import importlib.util
import os
from pathlib import Path
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location("f3ho_arm_cpu", Path(__file__).with_name("f3ho_arm.py"))
adapter = importlib.util.module_from_spec(spec)
spec.loader.exec_module(adapter)
KEY = "K31PF_F3HO_BSMS"


class ConstructorEnvironmentTest(unittest.TestCase):
    def test_unset_is_restored_after_each_arm(self):
        with patch.dict(os.environ):
            os.environ.pop(KEY, None)
            for count in (96, 128, 176):
                with adapter._temporary_b_sm_count(count) as value:
                    self.assertEqual(value, str(count))
                    self.assertEqual(os.environ[KEY], str(count))
                self.assertNotIn(KEY, os.environ)

    def test_existing_value_is_restored_on_failure(self):
        with patch.dict(os.environ, {KEY: "150,176"}):
            with self.assertRaisesRegex(RuntimeError, "constructor failure"):
                with adapter._temporary_b_sm_count(128):
                    self.assertEqual(os.environ[KEY], "128")
                    raise RuntimeError("constructor failure")
            self.assertEqual(os.environ[KEY], "150,176")

    def test_default_keeps_explicit_configuration(self):
        with patch.dict(os.environ, {KEY: "150"}):
            with adapter._temporary_b_sm_count(None) as value:
                self.assertEqual(value, "150")
                self.assertEqual(os.environ[KEY], "150")
            self.assertEqual(os.environ[KEY], "150")

    def test_invalid_count_does_not_mutate_environment(self):
        with patch.dict(os.environ, {KEY: "150"}):
            for count in (0, -2, 95, "128"):
                with self.assertRaises(ValueError):
                    with adapter._temporary_b_sm_count(count):
                        self.fail("invalid override entered")
                self.assertEqual(os.environ[KEY], "150")


if __name__ == "__main__":
    unittest.main()
