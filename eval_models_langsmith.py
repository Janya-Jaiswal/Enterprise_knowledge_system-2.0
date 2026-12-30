import argparse
import json
import os
import re
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
load_dotenv(override=True)

from langchain_core.messages import HumanMessage
from langchain_google_genai import ChatGoogleGenerativeAI
from langsmith import Client, evaluate

from src.embeddings import EmbeddingManager
from src.pipeline import GroqLLM
from src.rag_architectures import RAGArchitectureSuite
from src.vectorstore import VectorStore

DATASET_NAME = "handbook_rag_eval"


class GeminiLLM:
    """Thin wrapper matching GroqLLM's `.llm` interface for ChatGoogleGenerativeAI."""

    def __init__(self, model_name: str = "gemini-3.5-flash-lite", api_key: str | None = None):
        self.model_name = model_name
        self.api_key = api_key or os.environ.get("GEMINI_API_KEY")
        if not self.api_key:
            raise ValueError("GEMINI_API_KEY is required.")
        self.llm = ChatGoogleGenerativeAI(
            model=self.model_name,
            google_api_key=self.api_key,
            temperature=0.1,
            max_output_tokens=1024,
            max_retries=4,
        )
        print(f"Initialized Gemini LLM with model: {self.model_name}")


def _judge_json(judge_llm: GeminiLLM, prompt: str) -> Dict[str, float]:
    for attempt in range(5):
        try:
            resp = judge_llm.llm.invoke([HumanMessage(content=prompt)])
            text = resp.content if isinstance(resp.content, str) else "".join(
                p.get("text", "") if isinstance(p, dict) else str(p) for p in resp.content
            )
            m = re.search(r"\{[\s\S]*\}", text)
            if m:
                data = json.loads(m.group(0))
                return {
                    "correctness": max(0.0, min(1.0, float(data.get("correctness", 0.0)))),
                    "faithfulness": max(0.0, min(1.0, float(data.get("faithfulness", 0.0)))),
                    "answer_relevance": max(0.0, min(1.0, float(data.get("answer_relevance", 0.0)))),
                }
            return {"correctness": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}
        except Exception as e:
            if "429" in str(e) or "rate" in str(e).lower() or "quota" in str(e).lower():
                time.sleep(6 * (attempt + 1))
                continue
            raise
    return {"correctness": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--only", nargs="*", default=None)
    args = parser.parse_args()

    client = Client()
    datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
    if not datasets:
        raise RuntimeError(f"Dataset '{DATASET_NAME}' not found on LangSmith.")
    print(f"Using LangSmith dataset: {DATASET_NAME} ({datasets[0].example_count} examples)")

    vs = VectorStore()
    em = EmbeddingManager()
    judge_llm = GeminiLLM(model_name="gemini-3.5-flash-lite")

    def llm_judge_all(inputs: dict, outputs: dict, reference_outputs: dict) -> List[dict]:
        contexts = outputs.get("contexts", [])
        answer = outputs.get("answer", "")
        ctx_text = "\n---\n".join(c[:800] for c in contexts[:4]) if contexts else "(No contexts retrieved)"
        prompt = (
            "Evaluate the candidate answer on three metrics from 0.0 to 1.0:\n"
            "1. correctness: factual match against reference_answer (if both state the handbook does not specify, score 1.0).\n"
            "2. faithfulness: answer ONLY states facts supported by the provided context (if no context and answer declines, score 1.0).\n"
            "3. answer_relevance: answer directly addresses the question.\n"
            'Reply ONLY with JSON: {"correctness": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}\n\n'
            f"Question: {inputs['question']}\n"
            f"Reference: {reference_outputs['reference_answer']}\n"
            f"Context:\n{ctx_text}\n\n"
            f"Candidate Answer: {answer}"
        )
        scores = _judge_json(judge_llm, prompt)
        return [
            {"key": "correctness", "score": scores["correctness"]},
            {"key": "faithfulness", "score": scores["faithfulness"]},
            {"key": "answer_relevance", "score": scores["answer_relevance"]},
        ]

    def citation_accuracy(inputs: dict, outputs: dict, reference_outputs: dict) -> dict:
        sources = outputs.get("sources", [])
        answer = outputs.get("answer", "")
        cited_nums = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
        declined = any(
            p in answer.lower()
            for p in ("could not find", "does not specify", "not contain enough information", "no relevant information")
        )
        if declined:
            return {"key": "citation_accuracy", "score": 1.0 if not sources else 0.5}
        if not sources:
            return {"key": "citation_accuracy", "score": 0.0}
        valid = bool(cited_nums) and all(1 <= idx <= len(sources) for idx in cited_nums)
        return {"key": "citation_accuracy", "score": 1.0 if valid else 0.5}

    model_configs = [
        ("groq-gpt-oss-120b", GroqLLM(model_name="openai/gpt-oss-120b")),
        ("groq-gpt-oss-20b", GroqLLM(model_name="openai/gpt-oss-20b")),
        ("groq-qwen3.8-27b", GroqLLM(model_name="qwen/qwen3.8-27b")),
        ("gemini-3.5-flash-lite", GeminiLLM(model_name="gemini-3.5-flash-lite")),
    ]
    if args.only:
        model_configs = [(k, m) for k, m in model_configs if k in args.only]

    # Reuse one BM25/Chroma suite and swap its LLM per experiment
    suite = RAGArchitectureSuite(vector_store=vs, embedding_manager=em, llm=model_configs[0][1])
    summary: List[Dict[str, Any]] = []

    for label, model_wrapper in model_configs:
        if hasattr(model_wrapper.llm, "max_retries"):
            model_wrapper.llm.max_retries = 4
        suite.llm = model_wrapper
        print(f"\n=== Evaluating hybrid_rerank_rag with {label} ===")
        latencies: List[float] = []
        token_totals: List[int] = []

        def target(inputs: dict, _suite=suite, _label=label) -> dict:
            if _label.startswith("groq-"):
                time.sleep(8)
            else:
                time.sleep(2)
            t0 = time.perf_counter()
            res = _suite.run_hybrid_reranker(inputs["question"], top_k=3)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            token_totals.append(res.get("tokens", {}).get("total", 0))
            return res

        exp_results = evaluate(
            target,
            data=DATASET_NAME,
            evaluators=[llm_judge_all, citation_accuracy],
            experiment_prefix=f"eks-rerank-{label}",
            max_concurrency=1,
        )

        metric_buckets: Dict[str, List[float]] = {
            "correctness": [],
            "faithfulness": [],
            "answer_relevance": [],
            "citation_accuracy": [],
        }
        for r in exp_results._results:
            eval_res = r.get("evaluation_results", {}).get("results", [])
            for er in eval_res:
                if er.key in metric_buckets and er.score is not None:
                    metric_buckets[er.key].append(float(er.score))

        def _avg(vals: List[float]) -> float:
            return round(sum(vals) / len(vals), 3) if vals else 0.0

        row = {
            "model": label,
            "correctness": _avg(metric_buckets["correctness"]),
            "faithfulness": _avg(metric_buckets["faithfulness"]),
            "answer_relevance": _avg(metric_buckets["answer_relevance"]),
            "citation_accuracy": _avg(metric_buckets["citation_accuracy"]),
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "avg_tokens": round(sum(token_totals) / max(len(token_totals), 1), 1),
        }
        summary.append(row)
        print("Summary row:", row)

    print("\n=== FINAL MULTI-LLM BENCHMARK (hybrid_rerank_rag) ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
