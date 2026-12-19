import unittest
from openaerialai.registry import Source


class SourceTests(unittest.TestCase):
    def test_review_needs_metadata(self):
        raw = dict(source_id="example", name="Example", url="https://example.org/",
                   declared_terms="Example terms", status="reviewed", attribution="Example",
                   revision=None, reviewed_by=None, approved_scope=None)
        with self.assertRaises(ValueError):
            Source.from_dict(raw)

    def test_candidate_is_not_reviewed(self):
        raw = dict(source_id="example", name="Example", url="https://example.org/",
                   declared_terms="Example terms", status="candidate", attribution="Example",
                   revision=None, reviewed_by=None, approved_scope=None)
        self.assertFalse(Source.from_dict(raw).is_reviewed)
