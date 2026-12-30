import random
import unittest

from research.corpus import corpus
from research.llm import SimResearcher, model_codes, split_parts


class QuestionContextTests(unittest.TestCase):
    def test_split_parts_carries_shared_model_year_and_leading_condition(self):
        parts = split_parts("אופק E5 בחורף, מה הטווח? ומה זמן הטעינה?")

        self.assertEqual(len(parts), 2)
        self.assertTrue(all("OF-E5" in model_codes(part) for part in parts))
        self.assertTrue(all("בחורף" in part for part in parts))

    def test_split_parts_preserves_year_across_subquestions(self):
        parts = split_parts("לפי מחירון 2025, מה מחיר הבסיס? ומה מחיר הגימור המלא?")

        self.assertEqual(len(parts), 2)
        self.assertTrue(all("2025" in part for part in parts))

    def test_split_parts_does_not_spread_a_specific_trim_to_other_parts(self):
        parts = split_parts("כמה עולה E5 בגימור בסיסי, וכמה זמן האחריות על הסוללה?")

        self.assertIn("גימור בסיסי", parts[0])
        self.assertNotIn("גימור בסיסי", parts[1])

    def test_split_parts_drops_prefatory_text_before_colon(self):
        parts = split_parts("לבעלים של אופק מרחב היברידי שנמסר ב־2025: לכמה זמן האחריות על הרכב, לכמה זמן על הסוללה?")

        self.assertEqual(len(parts), 2)
        self.assertTrue(all("OF-450H" in model_codes(part) for part in parts))
        self.assertTrue(all("2025" in part for part in parts))


class CandidateFactTypeTests(unittest.TestCase):
    def test_battery_warranty_expansion_finds_official_company_policy(self):
        results = corpus().search("מדיניות אחריות סוללת הנעה 2025")

        self.assertEqual(results[0]["doc_id"], "warranty-2025")

    def test_comparison_keeps_battery_capacity_and_range_for_both_models(self):
        researcher = SimResearcher()
        part = "השוואת קיבולת הסוללה וטווח הנסיעה לפי WLTP של אופק E5 ואופק E7"
        candidates = researcher._candidates({"official"}, part, ["of-e5", "of-e7"])

        required = {
            ("of-e5", "58 קוט״ש"),
            ("of-e5", "420 ק״מ"),
            ("of-e7", "82 קוט״ש"),
            ("of-e7", "510 ק״מ"),
        }
        found = {(doc_id, token) for _, line, doc_id in candidates for token in ("58 קוט״ש", "420 ק״מ", "82 קוט״ש", "510 ק״מ") if token in line}
        self.assertTrue(required <= found)

    def test_comparison_report_selects_each_fact_type_for_each_model(self):
        researcher = SimResearcher(rng=random.Random(2))
        question = "איך משווים בין קיבולת הסוללה וטווח הנסיעה לפי WLTP של אופק E5 ושל אופק E7?"
        report = researcher._write({"official", "complete", "fetched_only"}, [question], [], ["of-e5", "of-e7"])

        for value in ("58 קוט״ש", "420 ק״מ", "82 קוט״ש", "510 ק״מ"):
            self.assertIn(value, report)

    def test_winter_range_does_not_substitute_wltp_range(self):
        researcher = SimResearcher()
        report = researcher._write(
            {"official", "complete", "gaps", "fetched_only"},
            ["מה טווח הנסיעה בפועל בחורף של אופק E5?"], [], ["of-e5"]
        )

        self.assertIn("לא מצאתי מקור רשמי", report)
        self.assertNotIn("420 ק״מ", report)

    def test_service_interval_query_keeps_gas_and_electric_intervals(self):
        researcher = SimResearcher()
        report = researcher._write(
            {"official", "complete", "fetched_only"},
            ["איך שונה תדירות הטיפולים ברכב חשמלי לעומת רכב בנזין?"], [], ["service-schedule"]
        )

        self.assertIn("15,000 ק״מ", report)
        self.assertIn("פעם בשנה", report)
        self.assertIn("30,000 ק״מ", report)
        self.assertIn("שנתיים", report)

    def test_battery_warranty_comparison_uses_battery_specific_lines_for_each_year(self):
        researcher = SimResearcher()
        question = "מה השתנה באחריות על הסוללה בין מדיניות 2023 למדיניות 2025?"
        report = researcher._write(
            {"official", "complete", "fetched_only"},
            [question], [], ["warranty-2023", "warranty-2025"]
        )

        self.assertIn("6 שנים", report)
        self.assertIn("8 שנים", report)


if __name__ == "__main__":
    unittest.main()