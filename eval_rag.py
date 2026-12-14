import asyncio
import os
import time
from pathlib import Path
import json
from datetime import datetime
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    FaithfulnessMetric,
)
from deepeval.models.base_model import DeepEvalBaseLLM
from deepeval.test_case import LLMTestCase
from dotenv import load_dotenv
from fastapi.testclient import TestClient
from openai import AsyncOpenAI, OpenAI
from deepeval.evaluate import AsyncConfig, CacheConfig
from app.main import app
from deepeval.test_run.cache import global_test_run_cache_manager

global_test_run_cache_manager.cache_test_case = lambda *args, **kwargs: None

env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path, override=True)

API_KEY = os.getenv("GROQ_KEY", "").strip()
# Using a separate judge model avoids sharing the 10 RPM cap with /ask
JUDGE_MODEL = os.getenv("JUDGE_MODEL", "openai/gpt-oss-20b").strip()

if not API_KEY:
    raise RuntimeError("GROQ_KEY is missing from your .env file.")


def _clean_json(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].rsplit("```", 1)[0].strip()
    return cleaned


class GroqJudge(DeepEvalBaseLLM):
    """Rate-limited Groq judge that spaces calls to stay under 10 RPM."""

    def __init__(self, model_name: str, api_key: str, min_interval_sec: float = 6.5):
        self.model_name = model_name
        self.min_interval_sec = min_interval_sec
        self.sync_client = OpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            max_retries=8,
        )
        self.async_client = AsyncOpenAI(
            base_url="https://api.groq.com/openai/v1",
            api_key=api_key,
            max_retries=8,
        )

    def load_model(self):
        return self.sync_client

    def generate(self, prompt: str, schema=None):
        time.sleep(self.min_interval_sec)
        res = self.sync_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=2048,
        )
        content = res.choices[0].message.content or ""
        return schema.model_validate_json(_clean_json(content)) if schema else content

    async def a_generate(self, prompt: str, schema=None):
        await asyncio.sleep(self.min_interval_sec)
        res = await self.async_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=2048,
        )
        content = res.choices[0].message.content or ""
        return schema.model_validate_json(_clean_json(content)) if schema else content

    def get_model_name(self) -> str:
        return self.model_name


GOLDEN_DATASET = [
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "How many learned layers, parameters, and neurons does the network contain?",
        "expected_output": (
            "The network contains 8 learned layers (5 convolutional layers and 3 fully-connected "
            "layers with a final 1000-way softmax), 60 million parameters, and 650,000 neurons."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "How were variable-resolution ImageNet images preprocessed before training?",
        "expected_output": (
            "Rectangular images were rescaled so the shorter side had length 256, the central "
            "256x256 patch was cropped out, and the mean activity over the training set was "
            "subtracted from each pixel to leave centered raw RGB values."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "Why did the authors choose ReLU neurons over tanh or sigmoid, and how much faster did they train on CIFAR-10?",
        "expected_output": (
            "Non-saturating ReLU neurons f(x) = max(0, x) train several times faster with gradient "
            "descent than saturating tanh or sigmoid units; on a four-layer CNN tested on CIFAR-10, "
            "ReLUs reached a 25% training error rate six times faster than tanh neurons."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "How was the model split across two GTX 580 GPUs, and how did the first-layer kernels specialize?",
        "expected_output": (
            "Half of the kernels were placed on each 3GB GTX 580 GPU with inter-GPU communication "
            "restricted to certain layers (such as layer 3 taking input from all layer 2 maps, "
            "while layers 2, 4, and 5 connect only to maps on the same GPU). GPU 1 learned largely "
            "color-agnostic kernels while GPU 2 learned largely color-specific kernels."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "What hyperparameters were used for Local Response Normalization and overlapping pooling, and how much did each reduce error rates?",
        "expected_output": (
            "Local Response Normalization used k = 2, n = 5, alpha = 1e-4, and beta = 0.75, "
            "reducing top-1 and top-5 error rates by 1.4% and 1.2%. Overlapping pooling used "
            "stride s = 2 and grid size z = 3, reducing top-1 and top-5 error rates by 0.4% and 0.3%."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "What two forms of data augmentation and what dropout setting were used to combat overfitting?",
        "expected_output": (
            "The authors used random 224x224 patch extraction and horizontal reflections from 256x256 "
            "images (increasing the dataset by a factor of 2048) and PCA-based RGB intensity shifts "
            "with Gaussian noise (std 0.1), plus dropout with probability 0.5 in the first two "
            "fully-connected layers."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "What SGD hyperparameters, learning rate schedule, and training duration were used?",
        "expected_output": (
            "The model was trained with SGD using batch size 128, momentum 0.9, weight decay 0.0005, "
            "and an initial learning rate of 0.01 divided by 10 three times when validation error "
            "plateaued, running for roughly 90 cycles over 5 to 6 days on two NVIDIA GTX 580 3GB GPUs."
        ),
    },
    {
        "filename": "AlexNet-DL_paper.pdf",
        "question": "What Batch Normalization momentum and ResNet skip-connection dimensions are used in this paper?",
        "expected_output": "The uploaded document does not contain information to answer this question.",
    },
]

def save_results_to_json(eval_result, output_dir: str = "eval_results") -> Path:
    """Serializes DeepEval's EvaluationResult into a timestamped JSON report."""
    out_path = Path(__file__).resolve().parent / output_dir
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = out_path / f"rag_eval_{timestamp}.json"

    serialized_cases = []
    for idx, case in enumerate(eval_result.test_results, start=1):
        metrics_summary = []
        for metric in case.metrics_data or []:
            metrics_summary.append(
                {
                    "name": metric.name,
                    "score": round(metric.score, 4) if metric.score is not None else None,
                    "threshold": metric.threshold,
                    "passed": metric.success,
                    "reason": metric.reason,
                }
            )

        serialized_cases.append(
            {
                "case_number": idx,
                "passed_all_metrics": case.success,
                "question": case.input,
                "actual_answer": case.actual_output,
                "expected_answer": case.expected_output,
                "retrieved_chunks": case.retrieval_context,
                "metrics": metrics_summary,
            }
        )

    payload = {
        "timestamp": datetime.now().isoformat(),
        "judge_model": JUDGE_MODEL,
        "total_cases": len(serialized_cases),
        "cases_passed": sum(1 for c in serialized_cases if c["passed_all_metrics"]),
        "results": serialized_cases,
    }

    report_file.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    return report_file

def run_evaluation():
    judge = GroqJudge(model_name=JUDGE_MODEL, api_key=API_KEY, min_interval_sec=6.5)
    test_cases: list[LLMTestCase] = []

    # Run the first 4 questions to conserve daily free-tier requests (change to GOLDEN_DATASET[4:] for the rest)
    batch = GOLDEN_DATASET[:4]

    with TestClient(app) as api_client:
        for idx, item in enumerate(batch, start=1):
            print(f"[{idx}/{len(batch)}] Querying /ask: {item['question']}")
            res = api_client.post(
                "/ask",
                json={
                    "question": item["question"],
                    "top_k": 3,
                    "filename": item["filename"],
                },
            )
            if res.status_code != 200:
                raise RuntimeError(
                    f"/ask failed on Q{idx} ({res.status_code}): {res.text}"
                )

            data = res.json()
            test_cases.append(
                LLMTestCase(
                    input=item["question"],
                    actual_output=data["answer"],
                    expected_output=item["expected_output"],
                    retrieval_context=[c["excerpt"] for c in data["citations"]],
                )
            )
            time.sleep(6.5)

    # include_reason=False cuts judge LLM calls by ~33% while keeping exact scores
    metrics = [
        FaithfulnessMetric(threshold=0.75, model=judge, include_reason=False),
        AnswerRelevancyMetric(threshold=0.80, model=judge, include_reason=False),
        ContextualPrecisionMetric(threshold=0.70, model=judge, include_reason=False),
    ]

    eval_result = evaluate(
        test_cases=test_cases,
        metrics=metrics,
        async_config=AsyncConfig(run_async=False),
        cache_config=CacheConfig(write_cache=False),
    )

    saved_path = save_results_to_json(eval_result)
    print(f"\nSaved evaluation report to: {saved_path}")



if __name__ == "__main__":
    run_evaluation()