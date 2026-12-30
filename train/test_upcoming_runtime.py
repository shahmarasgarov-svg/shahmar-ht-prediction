import unittest
from unittest.mock import patch

from api import upcoming


class UpcomingCoverageTests(unittest.TestCase):
    def test_non_top_five_league_does_not_get_fabricated_model_output(self):
        fixture = {
            "league": "netherlands1",
            "home_team": "Ajax",
            "away_team": "PSV",
            "date": "2026-12-30",
        }
        with patch.object(
            upcoming, "build_features",
            side_effect=AssertionError("unsupported league must not enter model pipeline"),
        ):
            result = upcoming.analyze_fixture(fixture, {})

        self.assertFalse(result["statistics_available"])
        self.assertIsNone(result["w8"])
        self.assertIsNone(result["w7"])
        self.assertIn("tarixi model bazası yoxdur", result["statistics_note"])
        self.assertEqual(result["home_team"], "Ajax")
        self.assertEqual(result["away_team"], "PSV")

    def test_supported_leagues_are_exactly_historical_top_five(self):
        self.assertEqual(
            upcoming.SUPPORTED_MODEL_LEAGUES,
            {"premier", "spain1", "italy1", "germany1", "france1"},
        )

    def test_australia_is_handled_by_its_separate_model(self):
        fixture = {
            "league": "australia1",
            "home_team": "Sydney FC",
            "away_team": "Melbourne Victory",
            "date": "2026-12-30",
        }
        fake = {
            "available": False,
            "note": "test: no historical sample",
        }
        with patch.object(upcoming, "predict_australia", return_value=fake):
            result = upcoming.analyze_fixture(fixture, {})
        self.assertFalse(result["statistics_available"])
        self.assertIn("test: no historical sample", result["statistics_note"])


if __name__ == "__main__":
    unittest.main()
