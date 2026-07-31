from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
TOOLS_DIR = ROOT / "tools" / "internlm"
sys.path.insert(0, str(TOOLS_DIR))

from construction.common.batch_runner import run_batched_inference  # noqa: E402


class FailingBatchClient:
    def __init__(self) -> None:
        self.batch_calls = 0
        self.single_calls = []

    def chat_text_batch(self, prompts):
        self.batch_calls += 1
        raise RuntimeError("batch OOM")

    def chat_text(self, prompt):
        self.single_calls.append(prompt)
        return json.dumps({"value": prompt})


class BatchRunnerUtilsTests(unittest.TestCase):
    def test_batch_level_failure_falls_back_to_per_item_inference(self) -> None:
        client = FailingBatchClient()
        with tempfile.TemporaryDirectory() as tmp_dir_str:
            output_dir = Path(tmp_dir_str)

            summary = run_batched_inference(
                jobs=[{"prompt": "a"}, {"prompt": "b"}],
                build_prompt_fn=lambda job, **kwargs: job["prompt"],
                parse_fn=json.loads,
                validate_fn=lambda parsed, job: {"id": job["prompt"], **parsed},
                infer_one_fn=lambda job, errors, previous_response: client.chat_text(
                    job["prompt"]
                ),
                build_raw_audit_record_fn=lambda job, **kwargs: {
                    "id": job["prompt"],
                    **kwargs,
                },
                runtime_payload_fn=lambda runtime, elapsed: {
                    "elapsed_seconds": elapsed
                },
                client=client,
                output_dir=output_dir,
                canonical_filename="canonical.jsonl",
                raw_filename="raw.jsonl",
                runtime=object(),
                retries=0,
                batch_size=2,
            )

            canonical = [
                json.loads(line)
                for line in (output_dir / "canonical.jsonl")
                .read_text(encoding="utf-8")
                .splitlines()
            ]

        self.assertEqual(summary.succeeded, 2)
        self.assertEqual(summary.failed, 0)
        self.assertEqual(client.batch_calls, 1)
        self.assertEqual(client.single_calls, ["a", "b"])
        self.assertEqual([record["id"] for record in canonical], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
