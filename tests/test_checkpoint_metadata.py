"""Validate model-format contracts without downloading weights."""
import unittest

from tripmind.preference_model import validate_checkpoint_metadata
from tripmind.preference_prompt import PROMPT_VERSION


class CheckpointMetadataTests(unittest.TestCase):
    def test_current_checkpoint_contract(self):
        validate_checkpoint_metadata({"schema_version": 1, "prompt_version": PROMPT_VERSION})

    def test_explicitly_incompatible_contracts(self):
        for metadata in ({"schema_version": 2}, {"prompt_version": "unrelated-format"}):
            with self.assertRaises(ValueError):
                validate_checkpoint_metadata(metadata)
