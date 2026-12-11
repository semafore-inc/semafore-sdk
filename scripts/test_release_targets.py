"""Release selection refuses malformed or ambiguous registry intent."""

import json
import tempfile
import unittest
from pathlib import Path

from release_targets import targets


class ReleaseTargets(unittest.TestCase):
    """The checked-in registry selection is explicit and finite."""

    def parse(self, value):
        """Parse one temporary release policy."""
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "targets.json"
            path.write_text(json.dumps(value))
            return targets(path)

    def test_python_only_and_all_registries(self):
        """Both supported publication selections validate."""
        self.assertEqual(self.parse({"registries": ["pypi"]}), ["pypi"])
        self.assertEqual(len(self.parse({"registries": ["pypi", "npm", "crates-io"]})), 3)

    def test_ambiguous_unknown_and_empty_intent_refused(self):
        """Malformed selections cannot accidentally publish another registry."""
        for value in [
            None,
            [],
            {},
            {"registries": []},
            {"registries": "pypi"},
            {"registries": ["pypi", "pypi"]},
            {"registries": ["other"]},
            {"registries": [{}]},
            {"registries": ["pypi"], "publish": True},
        ]:
            with self.subTest(value=value), self.assertRaises(ValueError):
                self.parse(value)
