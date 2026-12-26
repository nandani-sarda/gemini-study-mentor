"""Gemini Study & Code Mentor using the Interactions API and Decisions API."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Callable, Optional

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover - optional in minimal test environments
    def load_dotenv() -> bool:
        return False

from google import genai


@dataclass
class EvaluationResult:
    """Structured result from the Decisions API rubric evaluation."""

    conceptually_accurate_prob: float
    accuracy_confidence: float
    clarity_score: Optional[int]
    clarity_confidence: float


class StudyMentor:
    """Stateful AI study mentor powered by Gemini Interactions & Decisions APIs."""

    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "gemini-helium",
        decision_model: str = "gemini-decision-2",
    ) -> None:
        load_dotenv()
        resolved_key = api_key or os.getenv("GEMINI_API_KEY")
        if not resolved_key:
            raise ValueError(
                "GEMINI_API_KEY is required. Set it in your environment or .env file."
            )

        self.model = model
        self.decision_model = decision_model
        self.client = genai.Client(api_key=resolved_key)
        self.decision_client = genai.Client(
            api_key=resolved_key,
            http_options={"api_version": "v1beta"},
        )
        self.last_interaction_id: Optional[str] = None

    def reset_session(self) -> None:
        """Clear conversation state to start a fresh topic."""
        self.last_interaction_id = None

    def ask(
        self,
        prompt: str,
        on_token: Optional[Callable[[str], None]] = None,
    ) -> str:
        """Send a multi-turn prompt with streaming and retain server-side state."""
        kwargs: dict = {
            "model": self.model,
            "input": prompt,
            "system_instruction": (
                "You are a concise, encouraging CS & AI/ML study mentor. "
                "Explain concepts clearly with intuition first, then code or examples."
            ),
            "stream": True,
        }
        if self.last_interaction_id:
            kwargs["previous_interaction_id"] = self.last_interaction_id

        chunks: list[str] = []
        for event in self.client.interactions.create(**kwargs):
            if event.event_type == "step.delta" and event.delta.type == "text":
                text = event.delta.text or ""
                chunks.append(text)
                if on_token:
                    on_token(text)
            elif event.event_type == "interaction.completed" and event.interaction:
                self.last_interaction_id = event.interaction.id

        return "".join(chunks)

    def evaluate_answer(self, topic: str, student_answer: str) -> EvaluationResult:
        """Evaluate a student's explanation using calibrated Decisions API scoring."""
        combined_input = f"Topic: {topic}\n\nStudent explanation:\n{student_answer}"
        result = self.decision_client.decisions.create(
            model=self.decision_model,
            input=combined_input,
            questions={
                "conceptually_accurate": {
                    "type": "noul",
                    "instructions": (
                        "Is the student's explanation conceptually accurate "
                        "with no major technical misconceptions?"
                    ),
                },
                "clarity_rubric": {
                    "type": "score",
                    "instructions": "Rate the clarity and completeness of the explanation.",
                    "criteria": [
                        "1 - Incorrect or mostly unrelated",
                        "2 - Vague with significant gaps",
                        "3 - Partially correct, missing key details",
                        "4 - Clear and accurate with minor omissions",
                        "5 - Crisp, accurate, and well-structured",
                    ],
                },
            },
        )

        acc = result.answers["conceptually_accurate"]
        clarity = result.answers["clarity_rubric"]
        return EvaluationResult(
            conceptually_accurate_prob=float(acc.noul),
            accuracy_confidence=float(acc.confidence),
            clarity_score=getattr(clarity, "score", None),
            clarity_confidence=float(clarity.confidence),
        )


def main() -> None:
    """Interactive CLI for chatting with the mentor and testing understanding."""
    print("Gemini Study & Code Mentor (Interactions API + Decisions API)")
    print("Commands: /eval <topic> | /reset | /quit\n")

    mentor = StudyMentor()

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue
        if user_input == "/quit":
            print("Goodbye!")
            break
        if user_input == "/reset":
            mentor.reset_session()
            print("Session reset.\n")
            continue
        if user_input.startswith("/eval"):
            topic = user_input[len("/eval"):].strip() or "the current topic"
            answer = input("Your explanation: ").strip()
            if not answer:
                print("Skipped evaluation.\n")
                continue
            eval_res = mentor.evaluate_answer(topic=topic, student_answer=answer)
            print(
                f"\n[Evaluation] Accuracy P(yes)={eval_res.conceptually_accurate_prob:.2f} "
                f"(conf={eval_res.accuracy_confidence:.2f}) | "
                f"Clarity={eval_res.clarity_score}/5 (conf={eval_res.clarity_confidence:.2f})\n"
            )
            continue

        print("Mentor: ", end="", flush=True)
        mentor.ask(user_input, on_token=lambda tok: print(tok, end="", flush=True))
        print("\n")


if __name__ == "__main__":
    main()
