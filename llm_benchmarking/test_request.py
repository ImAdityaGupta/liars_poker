"""Offline checks: hidden information, sparse distributions, and the real SDK."""
import contextlib
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import run_request as app
from setup_key import save_key

import httpx
from openai import OpenAI


def completion(content, finish_reason="stop"):
    return {
        "id": "offline-test", "object": "chat.completion", "created": 0,
        "model": "test/model", "provider": "test/provider",
        "choices": [{"index": 0, "finish_reason": finish_reason,
                     "message": {"role": "assistant", "content": content}}],
        "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
    }


def client(handler):
    return OpenAI(api_key="offline-test-not-a-real-key", base_url=app.BASE_URL,
                  max_retries=0, http_client=httpx.Client(transport=httpx.MockTransport(handler)))


class DistributionTests(unittest.TestCase):
    legal = ["CALL", "Trips:1", "Trips:4"]

    def test_sparse_and_single_actions(self):
        self.assertEqual(app.parse_distribution(
            '{"actions":[{"action":"CALL","probability":1}]}', self.legal), {"CALL": 1})
        self.assertEqual(app.parse_distribution(
            '{"actions":[{"action":"CALL","probability":0.25},'
            '{"action":"Trips:4","probability":0.75}]}', self.legal),
            {"CALL": 0.25, "Trips:4": 0.75})

    def test_invalid_distributions_fail_instead_of_selecting_a_move(self):
        cases = [
            'not json', '[]', '{"actions":[]}',
            '{"actions":[{"action":"Pair:1","probability":1}]}',
            '{"actions":[{"action":"CALL","probability":true}]}',
            '{"actions":[{"action":"CALL","probability":"1"}]}',
            '{"actions":[{"action":"CALL","probability":NaN}]}',
            '{"actions":[{"action":"CALL","probability":Infinity}]}',
            '{"actions":[{"action":"CALL","probability":0}]}',
            '{"actions":[{"action":"CALL","probability":-1}]}',
            '{"actions":[{"action":"CALL","probability":1.2}]}',
            '{"actions":[{"action":"CALL","probability":0.7}]}',
            '{"actions":[{"action":"CALL","probability":0.5},'
            '{"action":"CALL","probability":0.5}]}',
            '{"actions":[{"action":"CALL","probability":1,"advice":"x"}]}',
            '{"actions":[],"actions":[{"action":"CALL","probability":1}]}',
        ]
        for content in cases:
            with self.subTest(content=content), self.assertRaises(app.RequestError):
                app.parse_distribution(content, self.legal)

    def test_rounding_is_allowed_but_missing_probability_is_not(self):
        raw = json.dumps({"actions": [{"action": a, "probability": 0.333333} for a in self.legal]})
        self.assertAlmostEqual(sum(app.parse_distribution(raw, self.legal).values()), 1)

    def test_sampler_uses_the_distribution_not_argmax(self):
        rng = random.Random(14)
        calls = sum(app.sample_action({"CALL": 0.25, "Trips:4": 0.75}, rng) == "CALL"
                    for _ in range(10000))
        self.assertAlmostEqual(calls / 10000, 0.25, delta=0.02)


class ObservationTests(unittest.TestCase):
    def test_hidden_hand_cannot_change_the_request(self):
        states = []
        for hidden in ((1, 1), (4, 4)):
            env = app.Env(app.SPEC)
            env.reset(hands=(hidden, (2, 3)))
            env.step(env.parse_action("Pair:4"))
            states.append(app.observation(env))
        self.assertEqual(states[0], states[1])
        self.assertEqual(set(states[0]), {"you", "hand_sizes", "your_cards", "history", "legal_actions"})

    def test_legality_preserves_bluffs_and_disallows_opening_call(self):
        env = app.Env(app.SPEC)
        env.reset(hands=((1, 1), (2, 2)))
        state = app.observation(env)
        self.assertEqual(len(state["legal_actions"]), 18)
        self.assertNotIn("CALL", state["legal_actions"])
        self.assertIn("Trips:4", state["legal_actions"])
        env.step(env.parse_action("Trips:4"))
        self.assertEqual(app.observation(env)["legal_actions"], ["CALL"])

    def test_prompt_claim_order_matches_engine(self):
        prompt = (app.HERE / "prompt.md").read_text(encoding="utf-8")
        order = prompt.split("from lowest to highest, is:\n", 1)[1].split("\n\n", 1)[0]
        env = app.Env(app.SPEC)
        expected = [env.render_action(i) for i in range(18)]
        self.assertEqual(order.replace("\n", " ").rstrip(".").split(", "), expected)


class ApiTests(unittest.TestCase):
    def test_missing_key_is_actionable(self):
        with tempfile.TemporaryDirectory(dir=app.HERE / ".local") as tmp:
            with patch.object(app, "HERE", Path(tmp)), patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
                with self.assertRaisesRegex(app.RequestError, "https://openrouter.ai/keys"):
                    app.create_client()

    def test_local_key_setup_and_load_without_windows_variable(self):
        with tempfile.TemporaryDirectory(dir=app.HERE / ".local") as tmp:
            folder = Path(tmp)
            (folder / ".env").write_text("ANOTHER_SETTING=keep\n", encoding="utf-8")
            save_key("offline-test-not-a-real-key", folder / ".env")
            with patch.object(app, "HERE", folder), patch.dict(os.environ, {"OPENROUTER_API_KEY": ""}):
                self.assertEqual(app.load_api_key(), "offline-test-not-a-real-key")
                self.assertEqual(os.environ["OPENROUTER_API_KEY"], "")
                save_key("offline-replacement-key", folder / ".env")
                self.assertEqual(app.load_api_key(), "offline-replacement-key")
                self.assertIn("ANOTHER_SETTING=keep", (folder / ".env").read_text())
            with self.assertRaises(ValueError):
                save_key("bad\nkey", folder / ".env")

    def test_real_sdk_request_to_sampling_and_engine_step(self):
        seen = []

        def handler(request):
            self.assertEqual(str(request.url), app.BASE_URL + "/chat/completions")
            body = json.loads(request.content)
            seen.append(body)
            self.assertEqual(body["reasoning"], {"effort": "low", "exclude": False})
            self.assertEqual(body["provider"], {"require_parameters": True, "allow_fallbacks": False,
                                               "order": ["test/provider"]})
            state = json.loads(body["messages"][1]["content"])
            self.assertEqual(body["response_format"]["json_schema"]["schema"]["properties"]
                             ["actions"]["items"]["properties"]["action"]["enum"], state["legal_actions"])
            content = '{"actions":[{"action":"CALL","probability":0.25},' \
                      '{"action":"Trips:4","probability":0.75}]}'
            payload = completion(content)
            payload["choices"][0]["message"].update(
                reasoning="Example provider reasoning text.",
                reasoning_details=[{"type": "reasoning.summary", "summary": "Example summary."},
                                   {"type": "reasoning.encrypted", "data": "opaque-example-data"}])
            payload["future_provider_field"] = {"retain": True}
            return httpx.Response(200, json=payload)

        local = app.HERE / ".local"
        local.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=local) as tmp:
            folder = Path(tmp)
            (folder / "prompt.md").write_text((app.HERE / "prompt.md").read_text(encoding="utf-8"), encoding="utf-8")
            with patch.object(app, "HERE", folder), patch.object(app, "create_client", side_effect=lambda: client(handler)):
                with contextlib.redirect_stdout(io.StringIO()):
                    for _ in range(2):
                        self.assertEqual(app.main(["--model", "test/model", "--provider", "test/provider"]), 0)
            runs = list((folder / ".local" / "requests").iterdir())
            self.assertEqual(len(runs), 2)
            run = runs[0]
            text = "\n".join(p.read_text(encoding="utf-8") for p in run.iterdir())
            record = json.loads((run / "result.json").read_text(encoding="utf-8"))
            self.assertEqual(record["sampled_action"], "CALL")
            self.assertTrue(record["terminal"])
            self.assertEqual(record["provider"], "test/provider")
            self.assertEqual(record["usage"]["total_tokens"], 120)
            self.assertIn("Example provider reasoning text.", (run / "reasoning.txt").read_text())
            self.assertIn("Example summary.", (run / "reasoning.txt").read_text())
            self.assertIn("opaque-example-data", (run / "response.json").read_text())
            self.assertIn("future_provider_field", (run / "response.json").read_text())
            self.assertEqual(json.loads((run / "metadata.json").read_text())["status"], "completed")
            self.assertEqual(json.loads((run / "request.json").read_text()), seen[0])
            self.assertNotIn("offline-test-not-a-real-key", text)
            self.assertNotIn("Authorization", text)
        self.assertEqual(len(seen), 2)

    def test_failed_attempts_retain_requests_and_responses(self):
        prompt = (app.HERE / "prompt.md").read_text(encoding="utf-8")
        cases = [
            (429, {"error": {"message": "failure echo: offline-test-not-a-real-key"}}),
            (200, completion('{"actions":[]}', "stop")),
            (200, completion(None, "length")),
        ]
        for code, payload in cases:
            with self.subTest(code=code, payload=payload):
                with tempfile.TemporaryDirectory(dir=app.HERE / ".local") as tmp:
                    folder = Path(tmp)
                    (folder / "prompt.md").write_text(prompt, encoding="utf-8")
                    sdk = client(lambda request: httpx.Response(code, json=payload))
                    with patch.object(app, "HERE", folder), patch.object(app, "create_client", return_value=sdk):
                        with contextlib.redirect_stderr(io.StringIO()):
                            self.assertEqual(app.main(["--model", "test/model"]), 1)
                    run, = (folder / ".local" / "requests").iterdir()
                    self.assertTrue((run / "request.json").exists())
                    self.assertTrue((run / "response.txt").exists())
                    self.assertTrue((run / "response.json").exists())
                    self.assertFalse((run / "result.json").exists())
                    self.assertEqual(json.loads((run / "metadata.json").read_text())["status"], "error")
                    self.assertNotIn("offline-test-not-a-real-key", "".join(p.read_text() for p in run.iterdir()))

    def test_timeout_retains_attempt_without_inventing_response(self):
        def handler(request):
            raise httpx.ReadTimeout("test timeout", request=request)

        prompt = (app.HERE / "prompt.md").read_text(encoding="utf-8")
        with tempfile.TemporaryDirectory(dir=app.HERE / ".local") as tmp:
            folder = Path(tmp)
            (folder / "prompt.md").write_text(prompt, encoding="utf-8")
            with patch.object(app, "HERE", folder), patch.object(app, "create_client", return_value=client(handler)):
                with contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(app.main(["--model", "test/model"]), 1)
            run, = (folder / ".local" / "requests").iterdir()
            self.assertTrue((run / "request.json").exists())
            self.assertFalse((run / "response.txt").exists())
            self.assertEqual(json.loads((run / "metadata.json").read_text())["status"], "error")

    def test_api_errors_are_safe_and_not_retried(self):
        for status in (400, 401, 402, 429, 503):
            seen = []

            def handler(request):
                seen.append(request)
                return httpx.Response(status, json={"error": {"message": "secret-response-detail"}})

            with self.subTest(status=status), client(handler) as sdk:
                with self.assertRaises(app.RequestError) as caught:
                    state = app.observation(app.demo_env())
                    app.request_distribution(sdk, app.make_request(state, model="test/model"), state["legal_actions"])
                self.assertIn(str(status), str(caught.exception))
                self.assertNotIn("secret-response-detail", str(caught.exception))
                self.assertEqual(len(seen), 1)

    def test_truncated_and_invalid_model_outputs_are_rejected(self):
        for content, reason in [('{}', 'length'), ('{}', 'stop'),
                                ('{"actions":[{"action":"Pair:1","probability":1}]}', 'stop')]:
            with self.subTest(content=content, reason=reason):
                with client(lambda req: httpx.Response(200, json=completion(content, reason))) as sdk:
                    state = app.observation(app.demo_env())
                    with self.assertRaises(app.RequestError):
                        app.request_distribution(sdk, app.make_request(state, model="test/model"), state["legal_actions"])


if __name__ == "__main__":
    unittest.main()
