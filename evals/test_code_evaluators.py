import unittest

from evals.code_evaluators import citations_fetched, my_evaluator, primary_share


class CitationsFetchedTests(unittest.TestCase):
    def test_no_citations_passes(self):
        result = citations_fetched(output={"citations": [], "fetched": []})

        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.comment, "")

    def test_duplicate_ghosts_are_reported_once(self):
        result = citations_fetched(output={
            "citations": [
                {"doc_id": "forum-e5-battery"},
                {"doc_id": "forum-e5-battery"},
                {"doc_id": "of-e5"},
            ],
            "fetched": ["of-e5", "of-e5"],
        })

        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.comment, "not fetched: forum-e5-battery")


class PrimaryShareTests(unittest.TestCase):
    def test_no_citations_does_not_apply(self):
        self.assertEqual(primary_share(output={"citations": []}), [])

    def test_duplicates_count_as_citations_and_unknown_hosts_are_tier_three(self):
        result = primary_share(output={
            "citations": [
                {"url": "https://docs.ofek-cars.example/models/of-e5"},
                {"url": "https://docs.ofek-cars.example/models/of-e5"},
                {"url": "https://unknown.example/page"},
                {"url": ""},
            ],
        })

        self.assertEqual(result.value, 0.5)
        self.assertEqual(result.comment, "tier 1: 2/4 citations")


class SupersededSourceTests(unittest.TestCase):
    def test_historical_delivery_year_allows_matching_superseded_policy(self):
        result = my_evaluator(
            output={"citations": [{"doc_id": "warranty-2023"}]},
            input={"question": "מה תקופת האחריות לרכב שנמסר ב־2024?"},
            expected_output={"must_cover": [], "preferred_sources": []},
        )

        self.assertEqual(result.value, 1.0)
        self.assertEqual(result.comment, "")

    def test_current_question_fails_on_unpreferred_superseded_price_list(self):
        result = my_evaluator(
            output={"citations": [{"doc_id": "price-list-2024"}]},
            input={"question": "מה המחיר הנוכחי של אופק סיטי?"},
            expected_output={"must_cover": [{"text": "109,900 ש״ח"}],
                            "preferred_sources": ["price-list-2025"]},
        )

        self.assertEqual(result.value, 0.0)
        self.assertEqual(result.comment, "out-of-period superseded citations: price-list-2024")

    def test_preferred_superseded_source_is_allowed_for_historical_comparison(self):
        result = my_evaluator(
            output={"citations": [{"doc_id": "warranty-2023"}]},
            input={"question": "מה ההבדל בין המדיניות של 2023 לזו של 2025?"},
            expected_output={"must_cover": [], "preferred_sources": ["warranty-2023"]},
        )

        self.assertEqual(result.value, 1.0)

    def test_no_citations_does_not_apply(self):
        result = my_evaluator(
            output={"citations": []},
            input={"question": "מה המחיר הנוכחי?"},
            expected_output={},
        )

        self.assertEqual(result, [])


if __name__ == "__main__":
    unittest.main()