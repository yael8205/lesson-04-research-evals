import unittest
from unittest.mock import patch

from evals.claims import Claim
from evals.judges import claim_checks, coverage


class ClaimChecksTests(unittest.TestCase):
    def test_metrics_use_claims_pairs_and_grounded_sources(self):
        parsed_claims = [
            Claim("range claim", [1, 4], False),
            Claim("battery claim", [2], False),
            Claim("uncited claim", [], False),
        ]
        citations = [
            {"n": 1, "doc_id": "of-e5", "url": "https://docs.ofek-cars.example/of-e5"},
            {"n": 4, "doc_id": "forum-e5-battery", "url": "https://forum.carfans.example/thread"},
            {"n": 2, "doc_id": "forum-e5-battery", "url": "https://forum.carfans.example/thread"},
        ]
        with patch("evals.judges.claims", return_value=parsed_claims), \
                patch("evals.judges.excerpt_for", return_value="source excerpt"), \
                patch("evals.judges.judge_claim", side_effect=[
                    {"verdict": "SUPPORTED"}, {"verdict": "PARTIAL"}, {"verdict": "SUPPORTED"},
                ]) as judge:
            results = claim_checks(output={"report": "report", "citations": citations,
                                           "fetched": ["of-e5", "forum-e5-battery"]})

        values = {result.name: result.value for result in results}
        self.assertEqual(values["citation_recall"], 0.6667)
        self.assertEqual(values["citation_precision"], 0.8333)
        self.assertEqual(values["groundedness"], 0.3333)
        self.assertEqual(judge.call_count, 3)

    def test_no_real_claims_returns_no_evaluations(self):
        with patch("evals.judges.claims", return_value=[Claim("not found", [], True)]):
            self.assertEqual(claim_checks(output={"report": "not found", "citations": []}), [])


class CoverageTests(unittest.TestCase):
    def test_coverage_weights_vital_facts_and_lists_missing_ones(self):
        expected = {"must_cover": [
            {"id": "n1", "text": "first fact", "vital": True},
            {"id": "n2", "text": "second fact", "vital": True},
            {"id": "n3", "text": "optional fact", "vital": False},
        ]}
        with patch("evals.judges.judge_nugget", side_effect=[
            {"verdict": "YES"}, {"verdict": "PARTIAL"}, {"verdict": "NO"},
        ]) as judge:
            results = coverage(output={"report": "answer"}, expected_output=expected)

        values = {result.name: result for result in results}
        self.assertEqual(values["coverage"].value, 0.6)
        self.assertEqual(values["vital_covered"].value, 0.0)
        self.assertEqual(values["vital_covered"].comment, "missing vital nuggets: n2")
        self.assertEqual(judge.call_count, 3)

    def test_no_must_cover_facts_returns_no_evaluations(self):
        self.assertEqual(coverage(output={"report": "answer"}, expected_output={"must_cover": []}), [])


if __name__ == "__main__":
    unittest.main()