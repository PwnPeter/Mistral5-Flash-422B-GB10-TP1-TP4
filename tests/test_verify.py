"""What VERIFY_GB10.md relies on: the test of the ring, the measured step, and the guide's own commands."""

import json
import os
import re
import shlex
import subprocess
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from threading import Thread
from unittest import mock

import fakes
from patched import site_packages
from test_launch import LAYOUTS, RANKS, ROOT, WIFI, Case, is_start, launch, option


class FabricTest(Case):
    def runs(self):
        return [entry for entry in self.cluster.log() if "sparknet.probe.collectives" in entry["args"]]

    def test_the_ring_is_tested_as_the_ranks_will_use_it(self):
        out, why = self.launch("fabric")
        self.assertEqual(why, "", out)
        self.assertIn("| 10 KiB | 19.0 us |", out)  # the median of the slowest rank
        self.assertEqual(self.launch("start")[1], "")
        ranks = {entry["node"]: entry for entry in self.cluster.log() if is_start(entry)}
        self.assertEqual({entry["node"] for entry in self.runs()}, {*RANKS})
        for entry in self.runs():
            with self.subTest(entry["node"]):
                args, rank = entry["args"], ranks[entry["node"]]
                for name in ("--cgroup-parent", "--master-addr", "--master-port"):
                    self.assertEqual(option(args, name), option(rank["args"], name))
                self.assertEqual(option(args, "--rank"), option(rank["args"], "--node-rank"))
                settings = {line for line in rank["stdin"].splitlines() if not line.startswith("NCCL_DEBUG")}
                self.assertEqual(settings - {*args}, set())
                self.assertIsNone(WIFI.search(json.dumps(args)))
                self.assertNotIn(fakes.MODEL_DIR, json.dumps(args))  # it loads no weights

    def test_a_bad_ring_is_reported(self):
        self.cluster.set("spark-node-c", sum="decaf")
        out, why = self.launch("fabric")
        self.assertIn("did not get the same bits", why)
        self.assertNotIn("KiB", out)
        self.cluster.set("spark-node-d", ring_error="Traceback\nRuntimeError: rank 2 waited 10 s for rank 3")
        out, why = self.launch("fabric")
        self.assertIn("spark-node-d:\nTraceback\nRuntimeError: rank 2 waited 10 s for rank 3", why)
        self.assertNotIn("KiB", out)

    def test_it_leaves_production_alone(self):
        self.cluster.set("spark-node-b", gpu="4242, VLLM::Worker")
        self.assertIn("spark-node-b: the GPU is in use", self.launch("fabric")[1])
        self.assertEqual(self.runs(), [])


class SpeedTest(Case):
    def measure(self, command, counted, adds, context=1 << 20):
        """What the launcher prints and why it ends, and the requests it makes, if each adds ``adds(request)`` to the counters
        of a server that takes prompts of ``context`` tokens."""
        asked = []

        class Server(BaseHTTPRequestHandler):
            def do_GET(self):
                self.answer("".join(f'vllm:{name}{{engine="0",model_name="mistral-5-flash"}} {value}\n' for name, value in counted.items()))

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                asked.append((self.path, self.headers["Authorization"], request))
                if len(request["prompt"]) / 4 > context:
                    self.answer(f"This model's maximum context length is {context} tokens.", 400)
                    return
                for name, more in zip(counted, adds(request), strict=True):
                    counted[name] += more
                self.answer("{}")

            def answer(self, text, status=200):
                self.send_response(status)
                self.end_headers()
                self.wfile.write(text.encode())

            def log_message(self, *_):
                pass

        with HTTPServer(("127.0.0.1", 0), Server) as server:
            Thread(target=server.serve_forever, daemon=True).start()
            with mock.patch.dict(os.environ, VLLM_API_KEY="sesame"), mock.patch.object(launch, "API_PORT", server.server_port), \
                    mock.patch.object(launch, "load_nodes", lambda chosen: [{"management_ip": "127.0.0.1"}]):  # fmt: skip
                out, why = self.launch(command)
            server.shutdown()
        self.assertEqual({(path, key) for path, key, _ in asked}, {("/v1/completions", "Bearer sesame")})
        return (out, why), [request for _, _, request in asked]

    def test_the_step_comes_from_the_servers_counters(self):
        """400 steps of 40 ms with 2 drafts, 1.5 of them accepted, on top of what was counted before."""
        names = ("request_decode_time_seconds_sum", "spec_decode_num_drafts_total", "spec_decode_num_draft_tokens_total", "spec_decode_num_accepted_tokens_total")
        out, asked = self.measure("step", dict(zip(names, (100.0, 1e7, 3e7, 5.0))), lambda request: (16.0, 400, 800, 600.0))
        self.assertEqual(out, ("40.0 ms a step with 2.00 drafts, 2.50 tokens a step, 62.5 tokens a second\n", ""))
        self.assertEqual([request["ignore_eos"] for request in asked], [True])

    def test_exact_25k_sequence_stays_on_one_server_and_checks_progress(self):
        counters = {"request_prefill_kv_computed_tokens_sum": 0., "request_prefill_time_seconds_sum": 0., "generation_tokens_total": 0.}
        (out, why), asked = self.measure("prefill25", counters, lambda request: (len(request["prompt"]), 1., request["max_tokens"]))
        self.assertEqual(why, "")
        self.assertEqual(out.count("cold tokens"), 4)
        self.assertEqual([len(req["prompt"]) for req in asked], [6500, 25600, 25600, 64])
        self.assertEqual([req["max_tokens"] for req in asked], [1, 1, 1, 8])
        self.assertEqual(len({req["cache_salt"] for req in asked}), 4)
        self.assertNotEqual(asked[1]["prompt"], asked[2]["prompt"])
        with mock.patch.object(launch, "measured", return_value=(0, 0, 1)) as run:
            with self.assertRaisesRegex(SystemExit, "expected a cold"):
                launch.prefill25("unused")
            run.assert_called_once()

    def test_so_does_the_prefill(self):
        """At 4 characters a token and 2,000 tokens a second."""
        names = ("request_prefill_kv_computed_tokens_sum", "request_prefill_time_seconds_sum")
        out, asked = self.measure("prefill", dict(zip(names, (7.0, 3.5))), lambda request: (n := len(request["prompt"]) / 4, n / 2000))
        lines = [f"{n:,} tokens in {n / 2000:.2f} s, 2,000 tokens a second\n" for n in (6500, 25500, 51000, 102000)]
        self.assertEqual(out, ("".join(lines), ""))
        self.assertEqual({request["max_tokens"] for request in asked}, {1})
        self.assertEqual(len({request["cache_salt"] for request in asked}), 4)  # nothing is found in the prefix cache
        # One Spark takes 64K tokens. The last prompt is longer, and the server says so.
        (out, why), _ = self.measure("prefill", dict(zip(names, (7.0, 3.5))), lambda request: (n := len(request["prompt"]) / 4, n / 2000), 65536)
        self.assertEqual((out, why), ("".join(lines[:3]), "the server refused: This model's maximum context length is 65536 tokens."))


class GuideTest(Case):
    """VERIFY_GB10.md can only be followed on the Sparks. That its commands and settings exist is checked here."""

    guide = (ROOT / "VERIFY_GB10.md").read_text()

    def test_the_shell_and_the_launcher_accept_its_commands(self):
        commands = {name: mock.Mock() for name in ("check", "start", "pack", "step", "prefill", "status", "stop")}
        for block in re.findall(r"```sh\n(.*?)```", self.guide, re.S):
            done = subprocess.run(["bash", "-n"], input=block, capture_output=True, text=True)
            self.assertEqual(done.returncode, 0, done.stderr)
            for line in re.findall(r"\./launch\.sh ([^;\n]+)", block.replace("\\\n", "")):
                with self.subTest(line), mock.patch.multiple(launch, **commands):
                    out, why = self.launch(*shlex.split(re.sub(r"\$\w+", "/1", line)))
                    self.assertEqual(why, "", out)
        self.assertEqual([name for name, command in commands.items() if not command.called], [])

    def test_each_local_example_has_an_explicit_profile(self):
        blocks = re.findall(r"```sh\n(.*?)```", self.guide, re.S)
        rows = [line for block in blocks for line in block.splitlines() if line.startswith("./launch.sh ")]
        self.assertGreaterEqual(len(rows), 9)
        self.assertTrue(all("--local" in line and "--tp" in line for line in rows))
        self.assertEqual({int(re.search(r"--tp (\d)", line)[1]) for line in rows}, {1, 2, 3, 4})

    def test_the_guide_never_touches_production_or_changes_the_network(self):
        for block in re.findall(r"```sh\n(.*?)```", self.guide, re.S):
            self.assertNotRegex(block, r"\b(?:ssh|systemctl|ifconfig|sudo|sysctl|ethtool|nft)\b|docker (?:kill|stop|rm)")
        self.assertIn("./build_gb10.sh --local", self.guide)
        self.assertIn("ml5-spark:latest", self.guide)

    def test_where_each_choice_answers(self):
        table = re.findall(r"^\|.*?\| `(--tp [^`]+)`[^|]*\| ([ABCD, ]+) \| `([\d.]+):8010` \|$", self.guide, re.M)
        choices = {(choice, ", ".join(ranks).upper(), next(iter(ranks.values()))) for choice, ranks in LAYOUTS.items()}
        self.assertEqual({*table}, choices)

    def test_targets_are_consistent_and_labeled(self):
        for file in ("ARCHITECTURE.md", "VERIFY_GB10.md"):
            doc = (ROOT / file).read_text()
            with self.subTest(file=file):
                for goal in ("33.4 ms", "47.0 ms", "132 s", "4,120", "3,280", "4,060", "3,120", "3,920", "3,100", "3,720", "2,920",
                             "≥ 205", "≥ 165", "≥ 135", "≥ 112", "0.08%", "0.15%", "0.00%", "40/40",
                             "12/12", "276/276", "4/4", "108 GiB", "24.4 GiB", "14.3 GiB"):
                    self.assertIn(goal, doc)
                self.assertIn("targets", doc.lower())
                self.assertIn("ml5-spark-cache:/cache", doc)
                self.assertIn("ml5-spark:latest", doc)
                self.assertNotIn("ml5-spark-legacy:latest", doc)


    def test_the_engine_reads_every_setting_it_names(self):
        names = {*re.findall(r"-e (\w+)=", self.guide)}
        self.assertGreater(len(names), 10)
        for source in (site_packages(), ROOT / "ml5_spark", ROOT / "third_party/sparknet/sparknet"):
            for file in source.rglob("*.py"):
                if file.name != "launch.py":  # that one only sets them
                    text = file.read_text()
                    names -= {name for name in names if f'"{name}"' in text}
        self.assertEqual(names, set())


if __name__ == "__main__":
    unittest.main()
