#!/usr/bin/env python3
"""
Full ShopCART Test-Set Benchmark (~1,149 Causal Steps): Bayesian Action-RAG Agent
---------------------------------------------------------------------------------
- Evaluates on the COMPLETE official NEU-HAI/ShopCART `test` split (1,506 raw rows ->
  all ~1,149 causal transitions with action_id >= 1), strictly disjoint from the
  official `train` split (0 session overlap).
- Baseline (M1) AND Stage 2 DOM Grounding BOTH use the exact verbatim ShopCART
  Appendix A prompt (with `# Rationale` removed & "four"->"three" typo fixed).
- Zero hand-crafted shopping bias rules in ANY prompt.
- Identical hyperparameters across all arms: Qwen2.5-7B-Instruct (Q4_K_M),
  temperature=0.0, num_ctx=6144, max_tokens=220, history[-5:], Compact HTML.
- Runs in strict 50-item batches (M1 Baseline FIRST), with per-item JSONL flush,
  full breakpoint resume, and per-batch progress logging in progress.md.

7 Controlled LLM Agent Arms (no pure kNN alpha=1.0):
  M1:  Zero-Shot Baseline (Verbatim Appendix A, No Reasoning)
  M2:  Two-Stage LLM Agent (alpha = 0.0, No RAG)
  M3:  Random-RAG Agent (alpha = 0.5, placebo control)
  M4a: Semantic-RAG Agent (alpha = 0.5)
  M4b: Semantic-RAG Agent (alpha = 0.7)
  M5:  Action-Code RAG Agent (alpha = 0.5)
  M6:  Action-Code RAG Agent (alpha = 0.7)
"""

import argparse
import concurrent.futures
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from tqdm import tqdm

from run_shopcart_full_test import (
    CATEGORIES,
    build_transitions,
    chat_call,
    embed_texts,
    evaluate_prediction,
    fetch_shopcart_rows,
    filter_compact_for_stage2,
    mcnemar_pvalue,
    paired_session_macro_p,
    parse_json_response,
    retrieve_top_k_diverse,
    summarize_official,
    unload_ollama_model,
)

# Exact verbatim ShopCART Appendix A prompt (with `# Rationale` removed & "four"->"three" fixed)
# Used by BOTH M1 (Zero-Shot Baseline) and Stage-2 DOM Grounding for maximum consistency.
APPENDIX_A_NO_REASON = """<IMPORTANT>
Your task is to predict the next action based on the previous actions and context.
You need to pretend that you are a user, browsing one of the largest e-commerce platforms globally and searching for a product to purchase.
The history action (with details described below) and context will be provided to you.
You need to predict the next action.
</IMPORTANT>

# Action Space
An action is represented in JSON format, and there are three primary types of actions:

#### 1. `type_and_submit`:
Type text into an input field and immediately submit the form. Equivalent to typing text into an input and pressing enter key.
{
    "type": "type_and_submit",
    "name": "input_name",
    "text": "search_text"
}

#### 2. `click`:
Click on a button or clickable element identified by `name`.
{
    "type": "click",
    "name": "clickable_name"
}

#### 3. `terminate`:
When you are unsatisfied with the current search result and you don't want to buy anything, use `terminate` to indicate that you want to close the browser window and terminate the task.
{
    "type": "terminate"
}

# Context
Your context will be a simplified version of the raw HTML of the one of the largest e-commerce platforms globally page you are looking at. Some interactable elements have a unique "name" attribute, which you can use to identify the element to interact with (click or type_and_submit).

# Output Format
You need to predict the next action. Your output should follow a strict JSON form:
{
    "action": {
        "type": "<type>",
        ...
    }
}

<IMPORTANT>
OUTPUT A SINGLE JSON OBJECT, NOTHING ELSE.
</IMPORTANT>"""

# 100% neutral Stage-1 probability estimation prompt (zero domain bias hints)
STAGE1_PROB_PROMPT = """<IMPORTANT>
Your task is to estimate the probability distribution over the user's next action category based on the previous actions and current webpage state.
You need to pretend that you are a user browsing one of the largest e-commerce platforms globally.
</IMPORTANT>

# Action Categories
Estimate a non-negative probability (summing to 1.0) for each of the five categories:
- "search": submit a search query into `search_input`
- "product_click": click a product link, pagination link, or product page element
- "filter": click a refinement/filter checkbox
- "purchase": click a purchase / buy_now button (set to 0.0 if `has_buy_now` is false)
- "terminate": close the browser window without purchasing

# Output Format
Output ONLY a single valid JSON object with numeric probabilities summing to 1.0, nothing else:
{
    "probs": {
        "search": 0.20,
        "product_click": 0.40,
        "filter": 0.10,
        "purchase": 0.10,
        "terminate": 0.20
    }
}"""


def normalize_llm_probs(parsed: Optional[Dict[str, Any]], has_buy_now: bool, eps: float = 0.02) -> Dict[str, float]:
    raw = parsed.get("probs") if (parsed and isinstance(parsed.get("probs"), dict)) else (parsed or {})
    probs: Dict[str, float] = {}
    for c in CATEGORIES:
        try:
            v = max(0.0, float(raw.get(c, 0.0)))
        except Exception:
            v = 0.0
        probs[c] = v + eps
    if not has_buy_now:
        probs["purchase"] = 0.0
    tot = sum(probs.values())
    if tot <= 0:
        return {c: (0.0 if (c == "purchase" and not has_buy_now) else 0.25) for c in CATEGORIES}
    return {c: probs[c] / tot for c in CATEGORIES}


def compute_rag_probs(nbrs: List[Dict[str, Any]], has_buy_now: bool, smooth: float = 0.25) -> Dict[str, float]:
    counts = Counter(x["gt_category"] for x in nbrs)
    probs = {c: counts.get(c, 0) + smooth for c in CATEGORIES}
    if not has_buy_now:
        probs["purchase"] = 0.0
    tot = sum(probs.values()) or 1.0
    return {c: probs[c] / tot for c in CATEGORIES}


def fuse_probs(p_llm: Dict[str, float], p_rag: Dict[str, float], alpha: float, has_buy_now: bool) -> Tuple[str, Dict[str, float]]:
    fused: Dict[str, float] = {}
    for c in CATEGORIES:
        if c == "purchase" and not has_buy_now:
            fused[c] = 0.0
            continue
        if alpha <= 0.0:
            fused[c] = p_llm[c]
        else:
            fused[c] = (max(p_llm[c], 1e-6) ** (1.0 - alpha)) * (max(p_rag[c], 1e-6) ** alpha)
    tot = sum(fused.values()) or 1.0
    fused = {c: fused[c] / tot for c in CATEGORIES}
    return max(CATEGORIES, key=lambda c: fused[c]), fused


def run_m1_zeroshot(client: OpenAI, model: str, idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
    hist_str = json.dumps([{"step": h["action_id"], "action": h["action"]} for h in item["history"][-5:]], ensure_ascii=False)
    user_p = (
        f"# History Actions\n{hist_str}\n\n"
        f"# Current Context\n{item['compact_html']}\n\n"
        f"Predict the next action as a single JSON object."
    )
    t0 = time.time()
    raw = chat_call(client, model, APPENDIX_A_NO_REASON, user_p, max_tokens=220)
    dt = time.time() - t0
    parsed = parse_json_response(raw)
    act_obj = parsed.get("action") if (parsed and isinstance(parsed.get("action"), dict)) else parsed
    ev = evaluate_prediction(act_obj, item["gt_action"], set(item["valid_names"]))
    return {
        "arm": "M1: Zero-Shot (App.A, No Reason)",
        "idx": idx,
        "session_id": item["session_id"],
        "action_id": item["action_id"],
        "gt_category": item["gt_category"],
        "gt_action": item["gt_action"],
        "ret_maj_hit": None,
        "eval": ev,
        "latency_s": round(dt, 3),
    }


def run_stage1_probs(client: OpenAI, model: str, idx: int, item: Dict[str, Any]) -> Dict[str, Any]:
    ps = item["page_summary"]
    hist_str = json.dumps([{"step": h["action_id"], "action": h["action"]} for h in item["history"][-5:]], ensure_ascii=False)
    top_prods_str = "; ".join(ps["top_products"]) if ps["top_products"] else "(product detail or no list)"
    user_p = (
        f"# Current Session State\n"
        f"- Page: {ps['page_type']} | Title: \"{ps['title']}\"\n"
        f"- Query: \"{ps['query']}\" | Results: {ps['n_results']} | has_buy_now: {ps['has_buy_now']}\n"
        f"- Top Products: {top_prods_str}\n"
        f"- History Actions: {hist_str}\n\n"
        f"Estimate the probability distribution over the 5 next-action categories as JSON."
    )
    t0 = time.time()
    raw = chat_call(client, model, STAGE1_PROB_PROMPT, user_p, max_tokens=110)
    dt = time.time() - t0
    parsed = parse_json_response(raw)
    probs = normalize_llm_probs(parsed, ps["has_buy_now"])
    return {"idx": idx, "probs": probs, "latency_s": round(dt, 3)}


def run_stage2_ground(client: OpenAI, model: str, idx: int, category: str, item: Dict[str, Any]) -> Dict[str, Any]:
    """Reuses the exact verbatim APPENDIX_A_NO_REASON system prompt for DOM grounding."""
    ps = item["page_summary"]
    if category == "terminate":
        return {"idx": idx, "category": category, "pred_act": {"type": "terminate"}, "latency_s": 0.0}
    if category == "purchase" and len(ps["buy_names"]) == 1:
        return {"idx": idx, "category": category, "pred_act": {"type": "click", "name": ps["buy_names"][0]}, "latency_s": 0.0}

    hist_str = json.dumps([{"step": h["action_id"], "action": h["action"]} for h in item["history"][-5:]], ensure_ascii=False)
    focused = filter_compact_for_stage2(item["compact_html"], category)
    cat_hint = {
        "search": 'Selected action category: "search" (use type_and_submit on `search_input`).',
        "product_click": 'Selected action category: "product_click" (use click on an exact product/UI `name` from Context).',
        "filter": 'Selected action category: "filter" (use click on an exact refinement `name` from Context).',
        "purchase": 'Selected action category: "purchase" (use click on an exact buy_now/checkout `name` from Context).',
    }.get(category, f'Selected action category: "{category}".')

    user_p = (
        f"{cat_hint}\n\n"
        f"# History Actions\n{hist_str}\n\n"
        f"# Current Context\n{focused}\n\n"
        f"Predict the next action as a single JSON object."
    )
    t0 = time.time()
    raw = chat_call(client, model, APPENDIX_A_NO_REASON, user_p, max_tokens=220)
    dt = time.time() - t0
    parsed = parse_json_response(raw) or {}
    pred_act = parsed.get("action") if isinstance(parsed.get("action"), dict) else parsed
    return {"idx": idx, "category": category, "pred_act": pred_act, "latency_s": round(dt, 3)}


def per_category_exact(recs: List[Dict[str, Any]]) -> Dict[str, str]:
    out = {}
    for c in CATEGORIES:
        sub = [r for r in recs if r["gt_category"] == c]
        if sub:
            ok = sum(int(r["eval"]["exact_match"]) for r in sub)
            out[c] = f"{ok}/{len(sub)} ({100.0*ok/len(sub):.1f}%)"
    return out


def append_progress(path: Path, line: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with path.open("a", encoding="utf-8") as f:
        f.write(f"- [{ts}] {line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Full ShopCART Test-Set Bayesian Action-RAG Benchmark")
    parser.add_argument("--llm-model", default="qwen2.5:7b")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--train-rows", type=int, default=4000)
    parser.add_argument("--max-test", type=int, default=0, help="0 = full official test split (~1,149 steps)")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=15)
    parser.add_argument("--cache-dir", default="results_full_1149/cache")
    parser.add_argument("--out-dir", default="results_full_1149")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = Path(args.cache_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    progress_path = out_dir / "progress.md"
    m1_log = out_dir / "m1_zeroshot.jsonl"
    s1_log = out_dir / "stage1_probs.jsonl"
    s2_log = out_dir / "stage2_ground.jsonl"
    client = OpenAI(base_url=args.base_url, api_key="ollama")

    # 1. Load cached Train DB and FULL Official Test Split
    train_cache = cache_dir / f"shopcart_train_{args.train_rows}.json"
    test_cache = cache_dir / "shopcart_test_FULL.json"

    if train_cache.exists():
        train_db = json.loads(train_cache.read_text(encoding="utf-8"))
    else:
        train_rows = fetch_shopcart_rows("train", args.train_rows)
        train_db = build_transitions(train_rows, max_html_chars=9000, keep_full_names=False)
        train_cache.write_text(json.dumps(train_db), encoding="utf-8")

    train_sids = {x["session_id"] for x in train_db}
    if test_cache.exists():
        test_items = json.loads(test_cache.read_text(encoding="utf-8"))
    else:
        test_rows = fetch_shopcart_rows("test", 1600)
        test_items = [
            x for x in build_transitions(test_rows, max_html_chars=9000, keep_full_names=True)
            if x["session_id"] not in train_sids
        ]
        test_cache.write_text(json.dumps(test_items), encoding="utf-8")

    if args.max_test > 0:
        test_items = test_items[: args.max_test]

    n_total = len(test_items)
    n_sess = len({x["session_id"] for x in test_items})
    gt_dist = Counter(x["gt_category"] for x in test_items)
    click_items = [x for x in test_items if x["gt_action"]["type"] == "click"]
    cov_pct = 100.0 * sum(1 for x in click_items if (x["gt_action"].get("name") or "") in x["compact_html"]) / max(len(click_items), 1)
    print(f"[1/4] TrainDB={len(train_db)} ({len(train_sids)} sess) | FULL Test={n_total} steps ({n_sess} sess, overlap=0)")
    print(f"      GT={dict(gt_dist)} | CompactHTML click coverage={cov_pct:.1f}%")
    append_progress(
        progress_path,
        f"**[Full ShopCART 1149 Start]** TrainDB={len(train_db)}, Test={n_total} ({n_sess} sessions, overlap=0), GT={dict(gt_dist)}, ClickCov={cov_pct:.1f}%",
    )

    # 2. Embeddings (.npz cached, then unload nomic-embed-text)
    emb_cache = cache_dir / f"shopcart_full_embs_{args.train_rows}_{n_total}.npz"
    if emb_cache.exists():
        npz = np.load(emb_cache)
        db_vec_act, db_vec_sem = npz["db_act"], npz["db_sem"]
        q_vec_act, q_vec_sem = npz["q_act"], npz["q_sem"]
    else:
        db_vec_act = embed_texts(client, args.embed_model, [x["code_action_only"] for x in train_db])
        db_vec_sem = embed_texts(client, args.embed_model, [x["code_semantic"] for x in train_db])
        q_vec_act = embed_texts(client, args.embed_model, [x["code_action_only"] for x in test_items])
        q_vec_sem = embed_texts(client, args.embed_model, [x["code_semantic"] for x in test_items])
        np.savez_compressed(emb_cache, db_act=db_vec_act, db_sem=db_vec_sem, q_act=q_vec_act, q_sem=q_vec_sem)
    unload_ollama_model(args.base_url, args.embed_model)

    rng = random.Random(args.seed)
    rand_nbrs = [rng.sample(train_db, args.top_k) for _ in test_items]
    sem_nbrs = [retrieve_top_k_diverse(q_vec_sem[i], db_vec_sem, train_db, args.top_k) for i in range(n_total)]
    act_nbrs = [retrieve_top_k_diverse(q_vec_act[i], db_vec_act, train_db, args.top_k) for i in range(n_total)]

    # 3. PHASE A: Run M1 Zero-Shot Baseline FIRST (50 items/batch)
    m1_done: Dict[int, Dict[str, Any]] = {}
    if m1_log.exists():
        for line in m1_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                m1_done[r["idx"]] = r

    n_batches = math.ceil(n_total / args.batch_size)
    print(f"[2/4] Running M1 Zero-Shot Baseline FIRST ({n_total} steps, {n_batches} batches of {args.batch_size})...")
    for b in range(n_batches):
        s, e = b * args.batch_size, min((b + 1) * args.batch_size, n_total)
        pending = [i for i in range(s, e) if i not in m1_done]
        if not pending:
            continue
        t0 = time.time()
        with m1_log.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_m1_zeroshot, client, args.llm_model, i, test_items[i]): i for i in pending}
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(pending), desc=f"M1 Zero-Shot [B{b+1}/{n_batches}]"):
                    r = fut.result()
                    m1_done[r["idx"]] = r
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
        sm = summarize_official("M1: Zero-Shot (App.A, No Reason)", [m1_done[i] for i in range(e)])
        append_progress(
            progress_path,
            f"`M1 Zero-Shot` B{b+1}/{n_batches} ({e}/{n_total}) in {time.time()-t0:.0f}s | "
            f"Macro={sm['macro_acc']}%, Micro={sm['micro_acc']}%, F1={sm['outcome_f1']}%, Cat={sm['cat_acc']}%, Ill={sm['illegal_rate']}%, JSD={sm['jsd']}",
        )

    m1_full_sum = summarize_official("M1: Zero-Shot (App.A, No Reason)", [m1_done[i] for i in range(n_total)])
    m1_full_sum["per_cat_exact"] = per_category_exact([m1_done[i] for i in range(n_total)])
    (out_dir / "m1_baseline_summary.json").write_text(json.dumps(m1_full_sum, indent=2), encoding="utf-8")
    append_progress(progress_path, f"**[M1 BASELINE COMPLETED]** Macro={m1_full_sum['macro_acc']}%, Micro={m1_full_sum['micro_acc']}%, F1={m1_full_sum['outcome_f1']}%, JSD={m1_full_sum['jsd']}")

    # 4. PHASE B: Run Stage-1 Neutral P_LLM ONCE per step (50 items/batch)
    s1_done: Dict[int, Dict[str, Any]] = {}
    if s1_log.exists():
        for line in s1_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                s1_done[r["idx"]] = r

    print(f"[3/4] Running Stage-1 Neutral P_LLM Estimation ({n_total} steps, {n_batches} batches)...")
    for b in range(n_batches):
        s, e = b * args.batch_size, min((b + 1) * args.batch_size, n_total)
        pending = [i for i in range(s, e) if i not in s1_done]
        if not pending:
            continue
        t0 = time.time()
        with s1_log.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_stage1_probs, client, args.llm_model, i, test_items[i]): i for i in pending}
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(pending), desc=f"Stage-1 P_LLM [B{b+1}/{n_batches}]"):
                    r = fut.result()
                    s1_done[r["idx"]] = r
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
        append_progress(progress_path, f"`Stage-1 P_LLM` B{b+1}/{n_batches} ({e}/{n_total}) done in {time.time()-t0:.0f}s")

    # 6 Pure LLM Agent Fusion Arms (no alpha=1.0 pure kNN!)
    fusion_arms = [
        ("M2: 2-Stage Agent (alpha=0.0, No RAG)", rand_nbrs, 0.0),
        ("M3: Random-RAG Agent (alpha=0.5)", rand_nbrs, 0.5),
        ("M4a: Semantic-RAG Agent (alpha=0.5)", sem_nbrs, 0.5),
        ("M4b: Semantic-RAG Agent (alpha=0.7)", sem_nbrs, 0.7),
        ("M5: Action-Code Agent (alpha=0.5)", act_nbrs, 0.5),
        ("M6: Action-Code Agent (alpha=0.7)", act_nbrs, 0.7),
    ]

    arm_decisions: Dict[str, List[str]] = {}
    unique_stage2_jobs = set()
    for arm_name, nbrs_list, alpha in fusion_arms:
        cats = []
        for i in range(n_total):
            has_buy = test_items[i]["page_summary"]["has_buy_now"]
            p_llm = s1_done[i]["probs"]
            p_rag = compute_rag_probs(nbrs_list[i], has_buy)
            cat, _ = fuse_probs(p_llm, p_rag, alpha, has_buy)
            cats.append(cat)
            unique_stage2_jobs.add((i, cat))
        arm_decisions[arm_name] = cats

    # 5. PHASE C: Run deduplicated Stage-2 DOM Grounding (50 items/batch, reusing APPENDIX_A_NO_REASON)
    s2_done: Dict[Tuple[int, str], Dict[str, Any]] = {}
    if s2_log.exists():
        for line in s2_log.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                s2_done[(r["idx"], r["category"])] = r

    pending_s2 = sorted(j for j in unique_stage2_jobs if j not in s2_done)
    print(f"[4/4] Running deduplicated Stage-2 DOM Grounding ({len(pending_s2)} unique (item, cat) pairs)...")
    s2_batches = math.ceil(len(pending_s2) / args.batch_size) if pending_s2 else 0
    for b in range(s2_batches):
        chunk = pending_s2[b * args.batch_size : (b + 1) * args.batch_size]
        t0 = time.time()
        with s2_log.open("a", encoding="utf-8") as fout:
            with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(run_stage2_ground, client, args.llm_model, i, cat, test_items[i]): (i, cat) for i, cat in chunk}
                for fut in tqdm(concurrent.futures.as_completed(futs), total=len(chunk), desc=f"Stage-2 Ground [B{b+1}/{s2_batches}]"):
                    r = fut.result()
                    s2_done[(r["idx"], r["category"])] = r
                    fout.write(json.dumps(r, ensure_ascii=False) + "\n")
                    fout.flush()
        append_progress(progress_path, f"`Stage-2 Ground` B{b+1}/{s2_batches} ({min((b+1)*args.batch_size, len(pending_s2))}/{len(pending_s2)}) in {time.time()-t0:.0f}s")

    # Assemble complete per-arm records, official metrics, per-category exact breakdown, and pairwise p-values
    recs_by_arm: Dict[str, List[Dict[str, Any]]] = {}
    m1_name = "M1: Zero-Shot (App.A, No Reason)"
    recs_by_arm[m1_name] = [m1_done[i] for i in range(n_total)]

    for arm_name, nbrs_list, alpha in fusion_arms:
        recs = []
        for i in range(n_total):
            cat = arm_decisions[arm_name][i]
            s2_r = s2_done[(i, cat)]
            ev = evaluate_prediction(s2_r["pred_act"], test_items[i]["gt_action"], set(test_items[i]["valid_names"]))
            lat = s1_done[i]["latency_s"] + s2_r["latency_s"]
            ret_hit = (Counter(x["gt_category"] for x in nbrs_list[i]).most_common(1)[0][0] == test_items[i]["gt_category"]) if alpha > 0 else None
            recs.append({
                "arm": arm_name,
                "idx": i,
                "session_id": test_items[i]["session_id"],
                "action_id": test_items[i]["action_id"],
                "gt_category": test_items[i]["gt_category"],
                "gt_action": test_items[i]["gt_action"],
                "ret_maj_hit": ret_hit,
                "stage1_cat": cat,
                "eval": ev,
                "latency_s": round(lat, 3),
            })
        recs_by_arm[arm_name] = recs

    all_arm_names = [m1_name] + [a[0] for a in fusion_arms]
    summary = []
    for arm_name in all_arm_names:
        recs = recs_by_arm[arm_name]
        s = summarize_official(arm_name, recs)
        s["per_cat_exact"] = per_category_exact(recs)
        for ref_lbl, ref_name in [
            ("M1", m1_name),
            ("M2", fusion_arms[0][0]),
            ("M3", fusion_arms[1][0]),
            ("M4a", fusion_arms[2][0]),
            ("M4b", fusion_arms[3][0]),
        ]:
            if arm_name != ref_name:
                ref_recs = recs_by_arm[ref_name]
                s[f"p_micro_vs_{ref_lbl}"] = round(
                    mcnemar_pvalue([r["eval"]["exact_match"] for r in ref_recs], [r["eval"]["exact_match"] for r in recs]), 6
                )
                s[f"p_macro_vs_{ref_lbl}"] = round(paired_session_macro_p(ref_recs, recs), 6)
        summary.append(s)

    (out_dir / "full_1149_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    unload_ollama_model(args.base_url, args.llm_model)
    append_progress(progress_path, "**[FULL 1149 BENCHMARK COMPLETED]** Saved `full_1149_summary.json`.")

    print("\n=== FULL ShopCART Test-Set Results (~1,149 Steps, Official Metrics) ===")
    hdr = f"{'Method':<40} | {'Macro':>6} | {'Micro':>6} | {'OutF1':>6} | {'FinEx':>6} | {'Cat%':>5} | {'Ill%':>5} | {'JSD↓':>6} | {'Buy%':>5} | {'Trm%':>5}"
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        print(
            f"{s['arm']:<40} | {s['macro_acc']:5.2f}% | {s['micro_acc']:5.2f}% | {s['outcome_f1']:5.2f}% | "
            f"{s['final_exact']:5.2f}% | {s['cat_acc']:4.1f}% | {s['illegal_rate']:4.1f}% | "
            f"{s['jsd']:6.4f} | {s['buy_rate']:4.1f}% | {s['term_rate']:4.1f}%"
        )
        print("   per-cat exact:", s["per_cat_exact"])


if __name__ == "__main__":
    main()
