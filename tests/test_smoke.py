import spark  # load the pinned vLLM tree
import base64
import contextlib
import io
import unittest
import zlib

import smoke


class SmokeTest(unittest.TestCase):
    def test_synthetic_image(self):
        png = base64.b64decode(smoke.image()["image_url"]["url"].split(",")[1])
        self.assertEqual(png[37:41], b"IDAT")
        self.assertEqual(zlib.decompress(png[41:-16]), (bytes(1)+b"\xff\0\0"*280+b"\0\0\xff"*280)*560)

    def test_quality_failures(self):
        def replay(answers, scores):
            salts = set()
            def post(path, **body):
                if path == "/generative_scoring":
                    self.assertNotIn(body["cache_salt"], salts)
                    salts.add(body["cache_salt"])
                    return {"data": [{"index": n, "score": p} for n,p in enumerate(next(scores))]}
                message = next(answers)
                return {"usage": {"prompt_tokens": 2, "completion_tokens": 1},
                        "choices": [{"message": message, "text": message.get("content")}]}
            return post
        calls = [{"function": {"name": "get_weather", "arguments": '{"city":"'+city+'"}'}} for city in ("Lyon","Porto")]
        answers = [{"content": "391"}, {"content": "21"}, {"tool_calls": calls},
                   {"content": "Red, blue"}, {"content": "2 3 5"}]
        scores = [[.2, .5], [.8, .5]]
        with contextlib.redirect_stdout(io.StringIO()):
            smoke.check(replay(iter(answers), iter(scores)))
            for i, err in enumerate([{"content":"392"}, {"content":"20"}, {"tool_calls": calls[:1]},
                                     {"content":"Blue then red"}, {"content":""}]):
                with self.assertRaises(ValueError):
                    smoke.check(replay(iter(answers[:i]+[err]+answers[i+1:]), iter(scores)))
            with self.assertRaises(ValueError):
                smoke.check(replay(iter(answers), iter([scores[0]]*2)))
            with self.assertRaises(ValueError):
                smoke.check(replay(iter(answers), iter([[.2, .5], [.7955, .5]])))

    def test_binary_normalization(self):
        import math
        from vllm.entrypoints.generate.generative_scoring.serving import ServingGenerativeScoring
        compute = ServingGenerativeScoring._compute_probabilities
        for x, y in ((-1, -30), (-8.1234, -7.01), (-1200, -1200), (-1e-9, -3)):
            a = compute(None, {7: x, 3: y}, True)
            b = compute(None, {3: y, 7: x}, True)
            self.assertEqual(a[7] + b[3], 1)
            self.assertEqual(a, b)
            self.assertAlmostEqual(a[7], 1 / (1 + math.exp(y-x)), places=14)
            self.assertEqual(compute(None, {7: x}, False)[7], math.exp(x))
        multi = compute(None, {12: -24, 15: -23, 16: -20}, True)
        self.assertAlmostEqual(sum(multi.values()), 1)
        self.assertGreater(multi[16], multi[15])

if __name__ == "__main__":
    unittest.main()
