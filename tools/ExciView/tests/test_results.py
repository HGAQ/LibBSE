import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from exciview.results import _publish_files, write_result_bundle


class ResultTransactionTests(unittest.TestCase):
    def _fail_json_publish_once(self, failure=None):
        real_replace = os.replace
        failed = False
        failure = failure or OSError("injected JSON publish failure")

        def replace(source, destination):
            nonlocal failed
            if Path(destination).suffix == ".json" and not failed:
                failed = True
                raise failure
            return real_replace(source, destination)

        return replace

    def test_late_failure_leaves_no_partial_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            staged = directory / "staged.txt"
            staged.write_text("new auxiliary output")
            prefix = directory / "result"
            output = directory / "analysis.txt"

            with mock.patch(
                "exciview.results.os.replace", side_effect=self._fail_json_publish_once()
            ):
                with self.assertRaisesRegex(OSError, "injected"):
                    write_result_bundle(
                        prefix,
                        {"schema_version": 1},
                        {"values": np.array([1.0])},
                        staged_files=[(staged, output)],
                    )

            self.assertFalse(output.exists())
            self.assertFalse(prefix.with_suffix(".npz").exists())
            self.assertFalse(prefix.with_suffix(".json").exists())

    def test_force_late_failure_restores_previous_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            prefix = directory / "result"
            output = directory / "analysis.txt"
            npz = prefix.with_suffix(".npz")
            json = prefix.with_suffix(".json")
            output.write_bytes(b"old analysis")
            npz.write_bytes(b"old npz")
            json.write_bytes(b"old json")
            staged = directory / "staged.txt"
            staged.write_text("new auxiliary output")

            with mock.patch(
                "exciview.results.os.replace", side_effect=self._fail_json_publish_once()
            ):
                with self.assertRaisesRegex(OSError, "injected"):
                    write_result_bundle(
                        prefix,
                        {"schema_version": 1},
                        {"values": np.array([1.0])},
                        force=True,
                        staged_files=[(staged, output)],
                    )

            self.assertEqual(output.read_bytes(), b"old analysis")
            self.assertEqual(npz.read_bytes(), b"old npz")
            self.assertEqual(json.read_bytes(), b"old json")
            self.assertEqual(list(directory.glob(".*.backup.*")), [])

    def test_keyboard_interrupt_restores_previous_outputs(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            prefix = directory / "result"
            prefix.with_suffix(".npz").write_bytes(b"old npz")
            prefix.with_suffix(".json").write_bytes(b"old json")

            with mock.patch(
                "exciview.results.os.replace",
                side_effect=self._fail_json_publish_once(KeyboardInterrupt()),
            ):
                with self.assertRaises(KeyboardInterrupt):
                    write_result_bundle(
                        prefix,
                        {"schema_version": 1},
                        {"values": np.array([1.0])},
                        force=True,
                    )

            self.assertEqual(prefix.with_suffix(".npz").read_bytes(), b"old npz")
            self.assertEqual(prefix.with_suffix(".json").read_bytes(), b"old json")
            self.assertEqual(list(directory.glob(".*.backup.*")), [])

    def test_force_rejects_directory_destination(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "result"
            prefix.with_suffix(".json").mkdir()
            with self.assertRaisesRegex(ValueError, "not a regular file"):
                write_result_bundle(
                    prefix,
                    {"schema_version": 1},
                    {"values": np.array([1.0])},
                    force=True,
                )
            self.assertTrue(prefix.with_suffix(".json").is_dir())
            self.assertFalse(prefix.with_suffix(".npz").exists())

    def test_dangling_symlink_counts_as_existing_output(self):
        with tempfile.TemporaryDirectory() as directory:
            prefix = Path(directory) / "result"
            prefix.with_suffix(".json").symlink_to(Path(directory) / "missing")
            with self.assertRaisesRegex(ValueError, "already exists"):
                write_result_bundle(
                    prefix,
                    {"schema_version": 1},
                    {"values": np.array([1.0])},
                )

    def test_rejects_overlapping_source_and_destination_paths(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            first = directory / "first"
            second = directory / "second"
            third = directory / "third"
            first.write_text("first")
            second.write_text("second")
            with self.assertRaisesRegex(ValueError, "must not overlap"):
                _publish_files([(first, second), (second, third)], force=True)
            self.assertEqual(first.read_text(), "first")
            self.assertEqual(second.read_text(), "second")
            self.assertFalse(third.exists())

    def test_rejects_non_file_source_before_mutation(self):
        with tempfile.TemporaryDirectory() as directory:
            directory = Path(directory)
            source = directory / "source"
            destination = directory / "destination"
            source.mkdir()
            destination.write_text("old")
            with self.assertRaisesRegex(ValueError, "source is not a regular file"):
                _publish_files([(source, destination)], force=True)
            self.assertTrue(source.is_dir())
            self.assertEqual(destination.read_text(), "old")


if __name__ == "__main__":
    unittest.main()
