"""Serial PPL gate on deliberately unequal continuation lengths."""
from contextlib import redirect_stderr, redirect_stdout
import io
import json
import math
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/gate"))
try:
    import ppl
finally:
    sys.path.pop(0)


class PPLTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=ROOT / ".work.nosync")
        self.addCleanup(temp.cleanup)
        folder = Path(temp.name)
        self.tokens = folder / "tokens"
        self.ref = folder / "bf16"
        self.cand = folder / "candidate"
        self.tokens.write_text("".join(json.dumps(dict(id=k, prompt_ids=[2, 4], gen_ids=[7] * n))
                                       + "\n" for k, n in [("s", 1), ("l", 2029)]))
        self.digest = ppl.gatelib.file_sha256(self.tokens)
        self.capture("bf16", self.ref, 1.09078)

    def cli(self, *args):
        buf = io.StringIO()
        argv = ["ppl", str(self.tokens), self.digest, *map(str, args)]
        with patch.object(sys, "argv", argv), redirect_stderr(buf), redirect_stdout(buf):
            code = ppl.main()
        return code, buf.getvalue()

    def capture(self, role, out, target):
        def reply(url, path, body, key):
            self.assertEqual(path, "/v1/completions")
            self.assertEqual(body["prompt"][:2], [2, 4])
            entry = {"7": {"logprob": -math.log(target), "rank": 1}}
            positions = [None, None] + [entry] * (len(body["prompt"]) - 2)
            return {"choices": [{"prompt_logprobs": positions}]}
        with patch.object(ppl.gatelib, "post", reply):
            self.assertEqual(self.cli("capture", role, "offline", "/dev/null", out,
                                      "--label", role), (0, ""))

    def test_wave_one_and_boundary(self):
        for target, code in [(1.09193, 1), (1.09345, 1), (1.09078 * 1.0008, 0),
                             (1.09078 * 1.00080001, 1), (1.09078 * 1.0015, 1)]:
            self.capture("candidate", self.cand, target)
            status, report = self.cli("compare", self.ref, self.cand)
            self.assertEqual(status, code, report)
            self.assertAlmostEqual(json.loads(report)["candidate"], target)
            self.cand.unlink()

    def test_tp3_boundary_and_prior_live_results(self):
        for tp, change, expected in ((4, .000569, 0), (4, .00118, 1), (3, .001840, 1), (3, .00168, 1), (3, .0015, 0), (3, .00150001, 1),
                                     (4, .00124, 1), (3, .00263, 1)):
            self.capture("candidate", self.cand, 1.09078 * (1 + change))
            status, report = self.cli("compare", self.ref, self.cand, "--tp", tp)
            self.assertEqual(status, expected, report)
            self.assertEqual(json.loads(report)["tp"], tp)
            self.cand.unlink()

    def test_one_nat_tail_cannot_hide_behind_a_better_mean(self):
        self.capture("candidate", self.cand, 1.08)
        record = json.loads(self.cand.read_bytes())
        for count in (1, 5, 6):
            for token in record["scores"]["l"][:count]:
                token[1] = -1.2
            self.cand.write_text(json.dumps(record))
            status, report = self.cli("compare", self.ref, self.cand)
            self.assertEqual(status, 1)
            self.assertEqual(json.loads(report)["over_one_nat"], count)

    def test_token_weighting_and_invalidation(self):
        self.capture("candidate", self.cand, 1.09078)
        record = json.loads(self.cand.read_bytes())
        record["scores"]["s"][0][1] -= 2
        self.cand.write_text(json.dumps(record))
        status, report = self.cli("compare", self.ref, self.cand)
        self.assertEqual(status, 1, report)
        self.assertAlmostEqual(json.loads(report)["paired_pct"], 100 * math.expm1(2 / 2030))
        for bad in [[8, -1], [7, True], [7, 0.1], [7, math.nan], [7, -math.inf]]:
            record["scores"]["s"][0] = bad
            self.cand.write_text(json.dumps(record))
            self.assertEqual(self.cli("compare", self.ref, self.cand)[0], 2)

    def test_provenance(self):
        self.capture("candidate", self.cand, 1.09078)
        self.assertEqual(self.cli("compare", self.ref, self.ref)[0], 2)
        ref = json.loads(self.ref.read_bytes())
        ref["scores"]["l"][0][1] -= 1
        self.ref.write_text(json.dumps(ref))
        self.assertEqual(self.cli("compare", self.ref, self.cand)[0], 2)
        self.tokens.write_text(self.tokens.read_text().splitlines()[0])
        with self.assertRaisesRegex(ValueError, "untrusted"):
            ppl.cases(self.tokens, self.digest)
        with self.assertRaisesRegex(ValueError, "2030"):
            ppl.cases(self.tokens, ppl.gatelib.file_sha256(self.tokens))


if __name__ == "__main__":
    unittest.main()
