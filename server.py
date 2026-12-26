"""Minimal web server for Gemini Study & Code Mentor."""

from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional

from mentor import StudyMentor

STATIC_INDEX = Path(__file__).parent / "static" / "index.html"
_mentor: Optional[StudyMentor] = None


def get_mentor() -> StudyMentor:
    """Lazily initialize the shared StudyMentor instance."""
    global _mentor
    if _mentor is None:
        _mentor = StudyMentor()
    return _mentor


class MentorHandler(BaseHTTPRequestHandler):
    """HTTP handler serving the web UI and JSON API endpoints."""

    def _send_json(self, status: int, payload: dict) -> None:
        body = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _read_json(self) -> dict:
        length = int(self.headers.get("Content-Length", "0"))
        raw = self.rfile.read(length) if length > 0 else b"{}"
        return json.loads(raw.decode("utf-8"))

    def do_GET(self) -> None:  # noqa: N802
        if self.path in ("/", "/index.html"):
            html = STATIC_INDEX.read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self._send_json(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        try:
            if self.path == "/api/ask":
                data = self._read_json()
                prompt = str(data.get("prompt", "")).strip()
                if not prompt:
                    self._send_json(400, {"error": "prompt is required"})
                    return
                mentor = get_mentor()
                reply = mentor.ask(prompt)
                self._send_json(200, {"reply": reply, "interaction_id": mentor.last_interaction_id})
                return

            if self.path == "/api/eval":
                data = self._read_json()
                topic = str(data.get("topic", "General CS")).strip()
                answer = str(data.get("answer", "")).strip()
                if not answer:
                    self._send_json(400, {"error": "answer is required"})
                    return
                res = get_mentor().evaluate_answer(topic=topic, student_answer=answer)
                self._send_json(
                    200,
                    {
                        "conceptually_accurate_prob": res.conceptually_accurate_prob,
                        "accuracy_confidence": res.accuracy_confidence,
                        "clarity_score": res.clarity_score,
                        "clarity_confidence": res.clarity_confidence,
                    },
                )
                return

            if self.path == "/api/reset":
                get_mentor().reset_session()
                self._send_json(200, {"status": "reset"})
                return

            self._send_json(404, {"error": "Not found"})
        except ValueError as exc:
            self._send_json(400, {"error": str(exc)})
        except Exception as exc:  # pragma: no cover
            self._send_json(500, {"error": str(exc)})


def main(host: str = "127.0.0.1", port: int = 8000) -> None:
    """Start the local web UI server."""
    server = ThreadingHTTPServer((host, port), MentorHandler)
    print(f"Gemini Study & Code Mentor UI running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.")
        server.server_close()


if __name__ == "__main__":
    main()
