import argparse
import json
import os
import re
import time
from typing import Any, Dict, List

from dotenv import load_dotenv
load_dotenv(override=True)

from langchain_core.messages import HumanMessage
from langsmith import Client, evaluate

from src.embeddings import EmbeddingManager
from src.pipeline import GroqLLM
from src.rag_architectures import RAGArchitectureSuite
from src.vectorstore import VectorStore

DATASET_NAME = "handbook_rag_eval"


def _judge_json(judge_llm: GroqLLM, prompt: str) -> Dict[str, float]:
    for attempt in range(5):
        try:
            resp = judge_llm.llm.invoke([HumanMessage(content=prompt)])
            m = re.search(r"\{[\s\S]*\}", resp.content)
            if m:
                data = json.loads(m.group(0))
                return {
                    "correctness": max(0.0, min(1.0, float(data.get("correctness", 0.0)))),
                    "faithfulness": max(0.0, min(1.0, float(data.get("faithfulness", 0.0)))),
                    "answer_relevance": max(0.0, min(1.0, float(data.get("answer_relevance", 0.0)))),
                }
            return {"correctness": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}
        except Exception as e:
            if "429" in str(e) or "rate_limit" in str(e).lower():
                time.sleep(6 * (attempt + 1))
                continue
            raise
    return {"correctness": 0.0, "faithfulness": 0.0, "answer_relevance": 0.0}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        nargs="*",
        default=None,
        help="Subset of architectures to run",
    )
    args = parser.parse_args()

    client = Client()
    datasets = list(client.list_datasets(dataset_name=DATASET_NAME))
    if not datasets:
        raise RuntimeError(f"Dataset '{DATASET_NAME}' not found on LangSmith.")
    print(f"Using LangSmith dataset: {DATASET_NAME} ({datasets[0].example_count} examples)")

    vs = VectorStore()
    em = EmbeddingManager()
    model_name = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
    llm = GroqLLM(model_name=model_name)
    llm.llm.max_retries = 4
    judge_llm = GroqLLM(model_name=os.getenv("GROQ_JUDGE_MODEL", "openai/gpt-oss-20b"))
    judge_llm.llm.max_retries = 4

    suite = RAGArchitectureSuite(vector_store=vs, embedding_manager=em, llm=llm)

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

    all_architectures = {
        "basic_rag": suite.run_basic,
        "vectorless_rag": suite.run_vectorless,
        "hybrid_rag": lambda q: suite.run_hybrid(q, top_k=3),
        "hybrid_reranker_rag": lambda q: suite.run_hybrid_reranker(q, top_k=3),
        "agentic_hybrid_rag": suite.run_agentic_hybrid,
    }

    selected = (
        {k: v for k, v in all_architectures.items() if k in args.only}
        if args.only
        else all_architectures
    )

    summary: List[Dict[str, Any]] = []

    for name, fn in selected.items():
        print(f"\n=== Running LangSmith Evaluation: {name} ===")
        latencies: List[float] = []
        token_totals: List[int] = []

        def target(inputs: dict, _fn=fn) -> dict:
            time.sleep(10)
            t0 = time.perf_counter()
            res = _fn(inputs["question"])
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            latencies.append(elapsed_ms)
            token_totals.append(res.get("tokens", {}).get("total", 0))
            return res

        exp_results = evaluate(
            target,
            data=DATASET_NAME,
            evaluators=[llm_judge_all, citation_accuracy],
            experiment_prefix=f"eks-{name}",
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
            "architecture": name,
            "correctness": _avg(metric_buckets["correctness"]),
            "faithfulness": _avg(metric_buckets["faithfulness"]),
            "answer_relevance": _avg(metric_buckets["answer_relevance"]),
            "citation_accuracy": _avg(metric_buckets["citation_accuracy"]),
            "avg_latency_ms": round(sum(latencies) / max(len(latencies), 1), 1),
            "avg_tokens": round(sum(token_totals) / max(len(token_totals), 1), 1),
        }
        summary.append(row)
        print("Summary row:", row)

    print("\n=== FINAL BENCHMARK SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
