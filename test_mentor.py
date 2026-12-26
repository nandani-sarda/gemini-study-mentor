"""Unit tests for StudyMentor (offline, mocked Gemini SDK)."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

if "google.genai" not in sys.modules:
    google_pkg = sys.modules.setdefault("google", types.ModuleType("google"))
    genai_mod = types.ModuleType("google.genai")
    genai_mod.Client = MagicMock()
    google_pkg.genai = genai_mod
    sys.modules["google.genai"] = genai_mod

from mentor import EvaluationResult, StudyMentor


def _make_stream_events(tokens: list[str], interaction_id: str = "int_123"):
    events = [
        SimpleNamespace(
            event_type="step.delta",
            delta=SimpleNamespace(type="text", text=t),
        )
        for t in tokens
    ]
    events.append(
        SimpleNamespace(
            event_type="interaction.completed",
            interaction=SimpleNamespace(id=interaction_id),
        )
    )
    return events


class TestStudyMentor(unittest.TestCase):
    @patch("mentor.genai.Client")
    def test_ask_streams_and_tracks_interaction_id(self, mock_client_cls):
        mock_client = MagicMock()
        mock_decision_client = MagicMock()
        mock_client_cls.side_effect = [mock_client, mock_decision_client]

        mock_client.interactions.create.side_effect = [
            _make_stream_events(["Hello", " world!"], "int_1"),
            _make_stream_events(["Follow-up", " answer."], "int_2"),
        ]

        mentor = StudyMentor(api_key="test-key")
        collected: list[str] = []

        first = mentor.ask("Explain OOP", on_token=collected.append)
        self.assertEqual(first, "Hello world!")
        self.assertEqual(collected, ["Hello", " world!"])
        self.assertEqual(mentor.last_interaction_id, "int_1")

        second = mentor.ask("Give a Python example")
        self.assertEqual(second, "Follow-up answer.")
        self.assertEqual(mentor.last_interaction_id, "int_2")

        second_call_kwargs = mock_client.interactions.create.call_args_list[1].kwargs
        self.assertEqual(second_call_kwargs["previous_interaction_id"], "int_1")

    @patch("mentor.genai.Client")
    def test_evaluate_answer_returns_calibrated_scores(self, mock_client_cls):
        mock_client = MagicMock()
        mock_decision_client = MagicMock()
        mock_client_cls.side_effect = [mock_client, mock_decision_client]

        mock_decision_client.decisions.create.return_value = SimpleNamespace(
            answers={
                "conceptually_accurate": SimpleNamespace(noul=0.92, confidence=0.88),
                "clarity_rubric": SimpleNamespace(score=4, confidence=0.81),
            }
        )

        mentor = StudyMentor(api_key="test-key")
        res = mentor.evaluate_answer(
            topic="Binary Search",
            student_answer="Binary search halves a sorted array each step for O(log n) time.",
        )

        self.assertIsInstance(res, EvaluationResult)
        self.assertAlmostEqual(res.conceptually_accurate_prob, 0.92)
        self.assertAlmostEqual(res.accuracy_confidence, 0.88)
        self.assertEqual(res.clarity_score, 4)
        self.assertAlmostEqual(res.clarity_confidence, 0.81)

    @patch("mentor.genai.Client")
    def test_reset_session_clears_interaction_id(self, mock_client_cls):
        mock_client_cls.side_effect = [MagicMock(), MagicMock()]
        mentor = StudyMentor(api_key="test-key")
        mentor.last_interaction_id = "int_99"
        mentor.reset_session()
        self.assertIsNone(mentor.last_interaction_id)


if __name__ == "__main__":
    unittest.main()
