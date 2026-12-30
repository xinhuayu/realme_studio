"""Model-free checks. Run with python server/check_server.py."""
import os
import sys
import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import qwen3_tts_server as server


class Checks(unittest.TestCase):
    def test_numbers(self):
        self.assertEqual(server.prepare_sentences("50,800 deaths. ZIP code: 55455.", "en"),
                         ["fifty thousand eight hundred deaths.", "ZIP code: five five four five five."])
        self.assertEqual(server.prepare_sentences("Grant no. 1234567.", "en"),
                         ["Grant no. one two three four five six seven."])
        self.assertEqual(server.prepare_sentences("50,800", "en", False), ["50,800"])
        self.assertEqual(server.prepare_sentences("50,800", "fr"), ["50,800"])

    def test_profile(self):
        with patch.dict(os.environ, {"QWEN3_TTS_TALK_V_TIME": "0"}, clear=True):
            flags = server.set_engine_defaults(False, 4, studio_cpu=True)
            self.assertEqual(flags["QWEN3_TTS_TALK_V_TIME"], "0")
            self.assertEqual(flags["QWEN3_TTS_CP_STEPS"], "12")

    def test_rejections(self):
        for a in ([], [0.0], [float("inf")], [float("nan")], array("f", [0.1]) * 240000):
            self.assertTrue(server.take_fault("Yes.", a))

    def test_retry(self):
        class Voice:
            calls = []

            def get(self, name):
                return []

            def speak(self, texts, *args):
                self.calls.append(texts)
                return [[0.1], [0.0]] if len(texts) == 2 else [[0.2]]

        voice = Voice()
        worker = server.Recorder(voice, voice, 4)
        job = worker.submit(server.Job(["First.", "Second."], "test", "en", None))
        worker.start()
        self.assertTrue(job.done.wait(5))
        self.assertEqual(voice.calls, [["First.", "Second."], ["Second."]])
        self.assertEqual(job.result, [[0.1], [0.2]])


if __name__ == "__main__":
    unittest.main()
