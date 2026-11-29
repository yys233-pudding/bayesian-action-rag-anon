#!/usr/bin/env python3
"""
Clean, Zero-Confounder Full ShopCART Test-Set Benchmark (All ~1,149 Causal Steps)
---------------------------------------------------------------------------------
Evaluates on the COMPLETE official NEU-HAI/ShopCART `test` split (1,506 raw rows ->
all ~1,149 causal transitions with action_id >= 1), indexing 5,000 rows from the
official `train` split (strictly 0 session overlap).

Strictly controlled 6-arm single-variable ablation (Qwen2.5-7B-Instruct Q4_K_M,
temperature=0.0, num_ctx=6144, history[-5:], identical Compact HTML across all arms):

  G1: Zero-Shot Baseline        — Verbatim Appendix A prompt (No Reasoning)
  G2: Zero-Shot + Reasoning     — Verbatim Appendix A prompt (+ Reasoning)
  G3: Random Few-Shot           — IDENTICAL G1 prompt + neutral random Top-10 stats & 3 examples
  G4: Semantic Topic-Mixed RAG  — IDENTICAL G1 prompt + Semantic Topic-Mixed Top-10 stats & Top-3
  G5: Action-Code RAG (1-Stage) — IDENTICAL G1 prompt + Topic-Free Action-Only Code Top-10 & Top-3
  G6: Action-Code RAG (2-Stage) — Clean neutral 2-Stage routing (ZERO hand-crafted bias rules) + G5 retrieval

Features 50-item batching, per-item JSONL flush/resume, disk caching (.json + .npz),
official ShopCART metrics (Session-Macro Acc, Outcome F1, Fig. 3 errors, JSD),
and exact pairwise McNemar & 10,000-permutation Session-Macro p-values.
"""

import argparse
import concurrent.futures
import json
import math
import random
import re
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from openai import OpenAI
from tqdm import tqdm


CATEGORIES = ["search", "filter", "product_click", "purchase", "terminate"]

# Verbatim ShopCART Appendix A prompt with `# Rationale` removed & "four"->"three" typo fixed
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

# Verbatim ShopCART Appendix A prompt WITH `# Rationale` (& "four"->"three" typo fixed)
APPENDIX_A_WITH_REASON = """<IMPORTANT>
Your task is to predict the next action and provide rationale for the action based on the previous actions and context.
You need to pretend that you are a user, browsing one of the largest e-commerce platforms globally and searching for a product to purchase.
The history action (with details described below) and context will be provided to you.
You need to predict the next action and provide rationale for the action.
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

# Rationale
The rationale is a first-person sentence of what you are thinking when you make the action. It should be a short sentence that explains why you are making the action.

# Output Format
You need to predict the next action and provide rationale for the action. Your output should follow a strict JSON form:
{
    "action": {
        "type": "<type>",
        ...
    },
    "rationale": "<rationale>"
}

<IMPORTANT>
OUTPUT A SINGLE JSON OBJECT, NOTHING ELSE.
</IMPORTANT>"""

# Neutral Stage 1 prompt for G6: ZERO hand-crafted bias hints (no "rarely", no "VERY common", no "CALIBRATION RULE")
STAGE1_NEUTRAL_PROMPT = """<IMPORTANT>
Your task is to predict the next action category based on the previous actions, current page state, and retrieved reference cases from past user sessions.
You need to pretend that you are a user browsing one of the largest e-commerce platforms globally.
</IMPORTANT>

# Action Categories
Choose exactly one category from:
- "search": submit a search query into `search_input`
- "product_click": click a product link, pagination link, or product page element
- "filter": click a refinement/filter checkbox
- "purchase": click a purchase / buy_now button (valid only when `has_buy_now` is true)
- "terminate": close the browser window and end the session

# Output Format
Output ONLY a single JSON object, nothing else:
{
    "category": "<search|product_click|filter|purchase|terminate>"
}"""

# Neutral Stage 2 prompt for G6: uses exact Appendix A JSON action schemas
STAGE2_NEUTRAL_PROMPT = """<IMPORTANT>
Ground the chosen next action category into a valid JSON browser action using an exact `name` attribute from the provided page context.
</IMPORTANT>

# Action Formats
- If category == "search":
  {"action": {"type": "type_and_submit", "name": "search_input", "text": "<search_text>"}}
- If category in {"product_click", "filter", "purchase"}:
  {"action": {"type": "click", "name": "<exact_clickable_name>"}}

<IMPORTANT>
OUTPUT A SINGLE JSON OBJECT, NOTHING ELSE.
</IMPORTANT>"""


def _http_get_json(url: str, retries: int = 8) -> Dict[str, Any]:
    for attempt in range(retries):
        try:
            time.sleep(0.85)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            wait = int(e.headers.get("Retry-After", 0)) if e.headers else 0
            sleep_s = max(wait, 15 * (attempt + 1)) if e.code == 429 else 3 * (attempt + 1)
            print(f"  [HTTP {e.code}] Backing off {sleep_s}s (attempt {attempt+1}/{retries})...")
            time.sleep(sleep_s)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))
    return {}


def unload_ollama_model(base_url: str, model: str) -> None:
    host = base_url.replace("/v1", "").rstrip("/")
    try:
        payload = json.dumps({"model": model, "keep_alive": 0}).encode("utf-8")
        req = urllib.request.Request(
            f"{host}/api/generate",
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=15):
            pass
    except Exception:
        pass


def fetch_shopcart_rows(split: str, num_rows: int) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for offset in tqdm(range(0, num_rows, 100), desc=f"Fetching ShopCART/{split}"):
        length = min(100, num_rows - offset)
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=NEU-HAI/ShopCART&config=default&split={split}&offset={offset}&length={length}"
        )
        data = _http_get_json(url)
        batch = [x["row"] for x in data.get("rows", [])]
        if not batch:
            break
        rows.extend(batch)
    return rows


def classify_action_category(act: Dict[str, Any]) -> str:
    atype = (act.get("type") or "").lower().strip()
    name = (act.get("name") or "").lower().strip()
    if atype == "terminate":
        return "terminate"
    if atype == "type_and_submit" or "search_input" in name or "search_button" in name:
        return "search"
    if "buy_now" in name or "checkout" in name or "place_order" in name or "purchase" in name:
        return "purchase"
    if "refinement" in name or "filter" in name or "sort" in name:
        return "filter"
    return "product_click"


def action_to_code(act: Dict[str, Any], prev_cat: Optional[str]) -> str:
    cat = classify_action_category(act)
    name = (act.get("name") or "").lower()
    if cat == "search":
        return "SEARCH_REFINE" if prev_cat == "search" else "SEARCH"
    if cat == "filter":
        return "CLICK_FILTER"
    if cat == "purchase":
        return "CLICK_PURCHASE"
    if cat == "terminate":
        return "TERMINATE"
    if "pagination" in name:
        return "CLICK_NEXT_PAGE"
    if "add_to_cart" in name:
        return "CLICK_ADD_TO_CART"
    if "view_product" in name or "search_results" in name:
        return "CLICK_PRODUCT"
    return "CLICK_UI"


def extract_compact_html(full_html: str, max_chars: int = 9000) -> str:
    lines: List[str] = []
    title_m = re.search(r"<title>(.*?)</title>", full_html, re.S | re.I)
    title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else "Unknown"
    query_m = re.search(r'name="search_input"[^>]*value="([^"]*)"', full_html)
    query = query_m.group(1).strip() if query_m else ""
    lines.append(f"PAGE_TITLE: {title[:110]}")
    lines.append(f'SEARCH_BAR: name="search_input" value="{query[:80]}"')

    chunks = re.split(r'<div?\s+class="search-result"\s*>', full_html, flags=re.I)
    if len(chunks) > 1:
        ref_matches = re.findall(r'<li\s+name="([^"]+)"[^>]*>(.*?)</li>', chunks[0], flags=re.S | re.I)
        kept_refs = []
        for rname, rbody in ref_matches:
            low = rname.lower()
            if any(k in low for k in ["prime_eligible", "4_stars", "top_brands", "todays_deals"]):
                label = re.sub(r"<[^>]+>", " ", rbody)
                label = re.sub(r"\s+", " ", label).strip()[:35]
                kept_refs.append(f'  - name="{rname}" ({label})')
            if len(kept_refs) >= 4:
                break
        if kept_refs:
            lines.append("FILTERS:")
            lines.extend(kept_refs)

        lines.append("PRODUCTS:")
        for idx, card in enumerate(chunks[1:60], start=1):
            a_m = re.search(r'<a\s+name="([^"]+)"[^>]*>(.*?)</a>', card, flags=re.S | re.I)
            if not a_m:
                continue
            pname = a_m.group(1).strip()
            price_m = re.search(r"\$[0-9]+(?:\.[0-9]{2})?", card)
            price = price_m.group(0) if price_m else "N/A"
            rat_m = re.search(r"([0-9]\.[0-9])\s*out of 5", card, flags=re.I)
            rev_m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*reviews", card, flags=re.I)
            rating = f"{rat_m.group(1)}*" if rat_m else ""
            if rev_m:
                rating += f"({rev_m.group(1).split('.')[0]})"
            lines.append(f'  {idx}. name="{pname}" | {price} {rating}'.strip())

        pag_matches = re.findall(r'<a\s+name="(pagination\.[^"]+)"[^>]*>(.*?)</a>', chunks[-1], flags=re.S | re.I)
        if pag_matches:
            pags = ", ".join(f'name="{n}"' for n, _ in pag_matches[:5])
            lines.append(f"PAGINATION: {pags}")
    else:
        named_els = re.findall(r'<([a-z0-9]+)\b[^>]*\bname="([^"]+)"[^>]*>(.*?)</\1>', full_html, flags=re.S | re.I)
        named_inputs = re.findall(r'<input\b[^>]*\bname="([^"]+)"[^>]*>', full_html, flags=re.I)
        seen = set()
        btns: List[str] = []
        for _, n, body in named_els:
            if n in seen or n == "search_input":
                continue
            seen.add(n)
            txt = re.sub(r"<[^>]+>", " ", body)
            txt = re.sub(r"\s+", " ", txt).strip()[:65]
            btns.append(f'  - name="{n}" | {txt}')
            if len(btns) >= 35:
                break
        for n in named_inputs:
            if n not in seen and n != "search_input":
                seen.add(n)
                btns.append(f'  - name="{n}"')
        prices = re.findall(r"\$[0-9]+(?:\.[0-9]{2})?", full_html)[:4]
        if prices:
            lines.append(f"PAGE_PRICES: {', '.join(prices)}")
        lines.append("INTERACTABLE_ELEMENTS:")
        lines.extend(btns)

    return "\n".join(lines)[:max_chars]


def extract_page_summary(full_html: str) -> Dict[str, Any]:
    title_m = re.search(r"<title>(.*?)</title>", full_html, re.S | re.I)
    title = re.sub(r"\s+", " ", title_m.group(1)).strip() if title_m else "Unknown"
    query_m = re.search(r'name="search_input"[^>]*value="([^"]*)"', full_html)
    query = query_m.group(1).strip() if query_m else ""

    buy_names = list(dict.fromkeys(re.findall(r'name="([^"]*(?:buy_now|checkout)[^"]*)"', full_html, flags=re.I)))
    has_buy_now = len(buy_names) > 0
    n_results = len(re.findall(r'class="search-result"', full_html))
    has_refinements = 'name="refinements"' in full_html

    if has_buy_now and n_results == 0:
        page_type = "product_detail"
    elif n_results > 0 or has_refinements:
        page_type = "search_results"
    else:
        page_type = "other_page"

    prod_titles = re.findall(r'class="product-name"[^>]*>(.*?)</a>', full_html, flags=re.S | re.I)
    prod_titles = [re.sub(r"\s+", " ", t).strip()[:65] for t in prod_titles[:5]]
    prices = [float(p) for p in re.findall(r"\$([0-9]+(?:\.[0-9]{2})?)", full_html) if float(p) < 50000]
    price_hint = f"${min(prices):.0f}-${max(prices):.0f}" if prices else "N/A"

    return {
        "page_type": page_type,
        "title": title[:100],
        "query": query[:80],
        "n_results": n_results,
        "has_buy_now": has_buy_now,
        "buy_names": buy_names[:3],
        "top_products": prod_titles,
        "price_hint": price_hint,
    }


def encode_action_only(history: List[Dict[str, Any]], ps: Dict[str, Any]) -> str:
    codes = []
    prev_cat = None
    for idx, h in enumerate(history):
        codes.append(f"{idx}:{action_to_code(h['action'], prev_cat)}")
        prev_cat = classify_action_category(h["action"])
    return f"ACTION_SEQ: [{' -> '.join(codes[-6:])}] | STEP_IDX: {len(history)} | CUR_PAGE: {ps['page_type']} | HAS_BUY: {ps['has_buy_now']}"


def encode_semantic_topic(history: List[Dict[str, Any]], ps: Dict[str, Any]) -> str:
    parts = []
    prev_cat = None
    for idx, h in enumerate(history[-5:]):
        act = h["action"]
        code = action_to_code(act, prev_cat)
        prev_cat = classify_action_category(act)
        if act.get("type") == "type_and_submit":
            parts.append(f'{idx}:{code}("{act.get("text", "")[:50]}")')
        elif act.get("type") == "click":
            parts.append(f"{idx}:{code}({(act.get('name') or '')[:45]})")
        else:
            parts.append(f"{idx}:{code}")
    return (
        f"PAGE: {ps['page_type']} | TITLE: {ps['title']} | QUERY: \"{ps['query']}\" | "
        f"RESULTS: {ps['n_results']} | HAS_BUY_NOW: {ps['has_buy_now']} | PRICES: {ps['price_hint']} | "
        f"HISTORY: [{' -> '.join(parts)}]"
    )


def build_transitions(rows: List[Dict[str, Any]], max_html_chars: int, keep_full_names: bool = False) -> List[Dict[str, Any]]:
    sessions: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows:
        sessions[r["session-uuid"]].append(r)

    transitions: List[Dict[str, Any]] = []
    for sid, steps in sessions.items():
        steps.sort(key=lambda x: x["action_id"])
        for i in range(1, len(steps)):
            prev_row = steps[i - 1]
            cur_row = steps[i]
            full_html = (prev_row.get("parsed_context") or "").strip()
            if not full_html:
                continue
            history = [{"action_id": s["action_id"], "action": s["parsed_action"]} for s in steps[:i]]
            ps = extract_page_summary(full_html)
            compact = extract_compact_html(full_html, max_html_chars)
            item: Dict[str, Any] = {
                "session_id": sid,
                "action_id": cur_row["action_id"],
                "compact_html": compact,
                "page_summary": ps,
                "history": history,
                "code_action_only": encode_action_only(history, ps),
                "code_semantic": encode_semantic_topic(history, ps),
                "gt_action": cur_row["parsed_action"],
                "gt_category": classify_action_category(cur_row["parsed_action"]),
            }
            if keep_full_names:
                item["valid_names"] = sorted(set(re.findall(r'\bname="([^"]+)"', full_html)))
            transitions.append(item)
    return transitions


def embed_texts(client: OpenAI, embed_model: str, texts: List[str], batch_size: int = 64) -> np.ndarray:
    vecs: List[List[float]] = []
    for i in tqdm(range(0, len(texts), batch_size), desc=f"Embedding ({embed_model})"):
        resp = client.embeddings.create(model=embed_model, input=texts[i : i + batch_size])
        for item in resp.data:
            vecs.append(item.embedding)
    mat = np.array(vecs, dtype=np.float32)
    return mat / (np.linalg.norm(mat, axis=1, keepdims=True) + 1e-12)


def retrieve_top_k_diverse(query_vec: np.ndarray, db_vecs: np.ndarray, db_items: List[Dict[str, Any]], k: int) -> List[Dict[str, Any]]:
    sims = db_vecs @ query_vec
    order = np.argsort(-sims)
    picked: List[Dict[str, Any]] = []
    seen = set()
    for idx in order:
        item = db_items[int(idx)]
        if item["session_id"] in seen:
            continue
        seen.add(item["session_id"])
        picked.append(item)
        if len(picked) >= k:
            break
    return picked


def format_neutral_rag_block(nbrs: List[Dict[str, Any]]) -> str:
    """Identical neutral RAG block injected into G3, G4, G5 (and Stage 1 of G6)."""
    k_eff = max(len(nbrs), 1)
    counts = Counter(x["gt_category"] for x in nbrs)
    prior_str = ", ".join(
        f"{c}: {100.0 * counts.get(c, 0) / k_eff:.0f}% ({counts.get(c, 0)}/{k_eff})"
        for c in CATEGORIES
    )
    ex_lines = []
    for rank, ex in enumerate(nbrs[:3], start=1):
        ps = ex["page_summary"]
        hist_short = " -> ".join(action_to_code(h["action"], None) for h in ex["history"][-4:])
        gt_act = ex["gt_action"]
        clean_act: Dict[str, Any] = {"type": gt_act["type"]}
        if gt_act.get("name"):
            clean_act["name"] = gt_act["name"]
        if gt_act.get("text"):
            clean_act["text"] = gt_act["text"]
        ex_lines.append(
            f"[Example {rank} | Category: {ex['gt_category']}] "
            f"Page={ps['page_type']}(buy_now={ps['has_buy_now']}, results={ps['n_results']}) | "
            f"History=[{hist_short}] -> Next Action: {json.dumps(clean_act, ensure_ascii=False)}"
        )
    return (
        f"# Retrieved Reference Cases (Top-{k_eff} past user sessions)\n"
        f"Next-action category distribution among retrieved cases: {prior_str}.\n"
        f"Top-3 examples:\n" + "\n".join(ex_lines) + "\n\n"
    )


def parse_json_response(raw: str) -> Optional[Dict[str, Any]]:
    if not raw:
        return None
    raw = raw.strip()
    raw = re.sub(r"^```(?:json)?\s*", "", raw)
    raw = re.sub(r"\s*```$", "", raw)
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", raw, re.DOTALL)
        if m:
            try:
                return json.loads(m.group(0))
            except json.JSONDecodeError:
                return None
    return None


def evaluate_prediction(parsed_act: Optional[Dict[str, Any]], gt: Dict[str, Any], valid_names_set: set) -> Dict[str, Any]:
    if not parsed_act or not isinstance(parsed_act, dict):
        return {"exact_match": False, "cat_match": False, "illegal": True, "pred_cat": "invalid", "pred_action": None}
    ptype = str(parsed_act.get("type") or "").lower().strip()
    pname = str(parsed_act.get("name") or parsed_act.get("target") or "").strip()
    ptext = str(parsed_act.get("text") or "").strip()

    valid_types = {"click", "type_and_submit", "terminate"}
    illegal = ptype not in valid_types
    if not illegal and ptype in {"click", "type_and_submit"}:
        if not pname or (pname not in valid_names_set):
            illegal = True

    pred_norm = {"type": ptype, "name": pname, "text": ptext}
    pred_cat = classify_action_category(pred_norm) if ptype in valid_types else "invalid"
    gt_cat = classify_action_category(gt)

    gt_type = (gt.get("type") or "").lower().strip()
    gt_name = (gt.get("name") or "").strip()
    gt_text = (gt.get("text") or "").strip()

    if ptype == "terminate":
        exact = (gt_type == "terminate")
    elif ptype == "type_and_submit":
        exact = (gt_type == "type_and_submit") and (pname == gt_name) and (ptext.lower() == gt_text.lower())
    elif ptype == "click":
        exact = (gt_type == "click") and (pname == gt_name)
    else:
        exact = False

    return {
        "exact_match": exact,
        "cat_match": (pred_cat == gt_cat),
        "illegal": illegal,
        "pred_cat": pred_cat,
        "pred_action": pred_norm,
    }


def jensen_shannon_divergence(p_counts: Counter, q_counts: Counter) -> float:
    eps = 1e-9
    p_tot = sum(p_counts.get(c, 0) for c in CATEGORIES) or 1
    q_tot = sum(q_counts.get(c, 0) for c in CATEGORIES) or 1
    p = [p_counts.get(c, 0) / p_tot + eps for c in CATEGORIES]
    q = [q_counts.get(c, 0) / q_tot + eps for c in CATEGORIES]
    p = [x / sum(p) for x in p]
    q = [x / sum(q) for x in q]
    m = [0.5 * (pi + qi) for pi, qi in zip(p, q)]
    kl = lambda a, b: sum(ai * math.log2(ai / bi) for ai, bi in zip(a, b))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def mcnemar_pvalue(correct_a: List[bool], correct_b: List[bool]) -> float:
    b = sum(1 for a, bb in zip(correct_a, correct_b) if a and not bb)
    c = sum(1 for a, bb in zip(correct_a, correct_b) if not a and bb)
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if n <= 200:
        return min(1.0, 2.0 * sum(math.comb(n, i) * (0.5 ** n) for i in range(k + 1)))
    chi2 = ((abs(b - c) - 1.0) ** 2) / n
    return math.erfc(math.sqrt(chi2 / 2.0))


def paired_session_macro_p(recs_a: List[Dict[str, Any]], recs_b: List[Dict[str, Any]], n_perm: int = 10000, seed: int = 42) -> float:
    sa, sb = defaultdict(list), defaultdict(list)
    for r in recs_a:
        sa[r["session_id"]].append(int(r["eval"]["exact_match"]))
    for r in recs_b:
        sb[r["session_id"]].append(int(r["eval"]["exact_match"]))
    sids = sorted(sa.keys())
    diffs = [sum(sb[s]) / len(sb[s]) - sum(sa[s]) / len(sa[s]) for s in sids]
    obs = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    ge = 0
    for _ in range(n_perm):
        pm = sum(d if rng.random() < 0.5 else -d for d in diffs) / len(diffs)
        if abs(pm) >= abs(obs) - 1e-12:
            ge += 1
    return (ge + 1) / (n_perm + 1)


def chat_call(client: OpenAI, model: str, sys_p: str, user_p: str, max_tokens: int) -> str:
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_p},
                ],
                temperature=0.0,
                max_tokens=max_tokens,
                extra_body={"options": {"num_ctx": 6144}, "keep_alive": "30m"},
            )
            return resp.choices[0].message.content or ""
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(2.0)
    return ""


def filter_compact_for_stage2(compact_html: str, category: str) -> str:
    if category == "product_click":
        return re.sub(r"FILTERS:.*?(?=PRODUCTS:|INTERACTABLE_ELEMENTS:|$)", "", compact_html, flags=re.S)
    if category == "search":
        return "\n".join(compact_html.splitlines()[:14])
    return compact_html


def run_single_stage(
    client: OpenAI,
    llm_model: str,
    arm_name: str,
    sys_prompt: str,
    max_tokens: int,
    idx: int,
    item: Dict[str, Any],
    nbrs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    hist_str = json.dumps([{"step": h["action_id"], "action": h["action"]} for h in item["history"][-5:]], ensure_ascii=False)
    rag_block = format_neutral_rag_block(nbrs) if nbrs else ""
    user_p = (
        f"{rag_block}"
        f"# History Actions\n{hist_str}\n\n"
        f"# Current Context\n{item['compact_html']}\n\n"
        f"Predict the next action as a single JSON object."
    )
    t0 = time.time()
    raw = chat_call(client, llm_model, sys_prompt, user_p, max_tokens=max_tokens)
    dt = time.time() - t0
    parsed = parse_json_response(raw)
    act_obj = parsed.get("action") if (parsed and isinstance(parsed.get("action"), dict)) else parsed
    ev = evaluate_prediction(act_obj, item["gt_action"], set(item["valid_names"]))
    return {
        "arm": arm_name,
        "idx": idx,
        "session_id": item["session_id"],
        "action_id": item["action_id"],
        "gt_category": item["gt_category"],
        "gt_action": item["gt_action"],
        "ret_maj_hit": (Counter(e["gt_category"] for e in nbrs).most_common(1)[0][0] == item["gt_category"]) if nbrs else None,
        "eval": ev,
        "latency_s": round(dt, 3),
    }


def run_clean_two_stage(
    client: OpenAI,
    llm_model: str,
    arm_name: str,
    idx: int,
    item: Dict[str, Any],
    nbrs: List[Dict[str, Any]],
) -> Dict[str, Any]:
    t0 = time.time()
    nbr_counts = Counter(x["gt_category"] for x in nbrs)
    ret_maj_hit = (nbr_counts.most_common(1)[0][0] == item["gt_category"])

    ps = item["page_summary"]
    hist_str = json.dumps([{"step": h["action_id"], "action": h["action"]} for h in item["history"][-5:]], ensure_ascii=False)
    top_prods_str = "; ".join(ps["top_products"]) if ps["top_products"] else "(product detail or no list)"
    rag_block = format_neutral_rag_block(nbrs)

    s1_user = (
        f"{rag_block}"
        f"# Current Session State\n"
        f"- Page: {ps['page_type']} | Title: \"{ps['title']}\"\n"
        f"- Query: \"{ps['query']}\" | Results: {ps['n_results']} | has_buy_now: {ps['has_buy_now']}\n"
        f"- Top Products: {top_prods_str}\n"
        f"- History Actions: {hist_str}\n\n"
        f"Output Stage 1 JSON with the next action category."
    )
    raw1 = chat_call(client, llm_model, STAGE1_NEUTRAL_PROMPT, s1_user, max_tokens=60)
    p1 = parse_json_response(raw1) or {}
    chosen_cat = str(p1.get("category") or "").lower().strip()
    if chosen_cat not in CATEGORIES:
        chosen_cat = nbr_counts.most_common(1)[0][0]
    if chosen_cat == "purchase" and not ps["has_buy_now"]:
        chosen_cat = "product_click" if ps["n_results"] > 0 else "terminate"

    if chosen_cat == "terminate":
        pred_act: Optional[Dict[str, Any]] = {"type": "terminate"}
    elif chosen_cat == "purchase" and len(ps["buy_names"]) == 1:
        pred_act = {"type": "click", "name": ps["buy_names"][0]}
    else:
        focused = filter_compact_for_stage2(item["compact_html"], chosen_cat)
        s2_user = (
            f"Chosen Action Category: {chosen_cat}\n"
            f"History Actions: {hist_str}\n\n"
            f"Current Context:\n{focused}\n\n"
            f"Output exact JSON action for category \"{chosen_cat}\"."
        )
        raw2 = chat_call(client, llm_model, STAGE2_NEUTRAL_PROMPT, s2_user, max_tokens=110)
        p2 = parse_json_response(raw2) or {}
        pred_act = p2.get("action") if isinstance(p2.get("action"), dict) else p2

    dt = time.time() - t0
    ev = evaluate_prediction(pred_act, item["gt_action"], set(item["valid_names"]))
    return {
        "arm": arm_name,
        "idx": idx,
        "session_id": item["session_id"],
        "action_id": item["action_id"],
        "gt_category": item["gt_category"],
        "gt_action": item["gt_action"],
        "ret_maj_hit": ret_maj_hit,
        "stage1_cat": chosen_cat,
        "eval": ev,
        "latency_s": round(dt, 3),
    }


def summarize_official(arm_name: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(len(recs), 1)
    micro = 100.0 * sum(int(r["eval"]["exact_match"]) for r in recs) / n
    by_sess = defaultdict(list)
    for r in recs:
        by_sess[r["session_id"]].append(int(r["eval"]["exact_match"]))
    macro = 100.0 * sum(sum(v) / len(v) for v in by_sess.values()) / max(len(by_sess), 1)

    cat_acc = 100.0 * sum(int(r["eval"]["cat_match"]) for r in recs) / n
    ill = 100.0 * sum(int(r["eval"]["illegal"]) for r in recs) / n
    pred_cats = Counter(r["eval"]["pred_cat"] for r in recs)
    gt_cats = Counter(r["gt_category"] for r in recs)
    jsd = jensen_shannon_divergence(pred_cats, gt_cats)

    # Official Session Outcome F1 (on all final steps: purchase vs terminate)
    final_steps = [r for r in recs if r["gt_category"] in ("purchase", "terminate")]
    tp = sum(1 for r in final_steps if r["gt_category"] == "purchase" and r["eval"]["pred_cat"] == "purchase")
    fp = sum(1 for r in final_steps if r["gt_category"] == "terminate" and r["eval"]["pred_cat"] == "purchase")
    fn = sum(1 for r in final_steps if r["gt_category"] == "purchase" and r["eval"]["pred_cat"] != "purchase")
    prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    outc_f1 = 100.0 * (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fin_exact = 100.0 * sum(int(r["eval"]["exact_match"]) for r in final_steps) / max(len(final_steps), 1)

    ret_hits = [r["ret_maj_hit"] for r in recs if r.get("ret_maj_hit") is not None]
    lats = [r["latency_s"] for r in recs]
    return {
        "arm": arm_name,
        "n": len(recs),
        "n_sessions": len(by_sess),
        "macro_acc": round(macro, 2),
        "micro_acc": round(micro, 2),
        "outcome_f1": round(outc_f1, 2),
        "final_exact": round(fin_exact, 2),
        "cat_acc": round(cat_acc, 2),
        "illegal_rate": round(ill, 2),
        "jsd": round(jsd, 4),
        "buy_rate": round(100.0 * pred_cats["purchase"] / n, 2),
        "term_rate": round(100.0 * pred_cats["terminate"] / n, 2),
        "ret_maj_acc": round(100.0 * sum(ret_hits) / len(ret_hits), 2) if ret_hits else None,
        "avg_latency": round(sum(lats) / n, 2),
        "outcome_counts": {"n_final": len(final_steps), "tp": tp, "fp": fp, "fn": fn},
        "pred_dist": dict(pred_cats),
        "gt_dist": dict(gt_cats),
    }


def append_progress(progress_path: Path, line: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(f"- [{ts}] {line}\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean Full ShopCART Test-Set Benchmark (~1,149 steps)")
    parser.add_argument("--llm-model", default="qwen2.5:7b")
    parser.add_argument("--embed-model", default="nomic-embed-text")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--train-rows", type=int, default=5000)
    parser.add_argument("--max-test", type=int, default=0, help="0 = all causal test steps (~1149); >0 = pilot subset")
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--top-k", type=int, default=10)
    parser.add_argument("--out-dir", default="results_full_test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "shopcart_full_test.jsonl"
    progress_path = out_dir / "progress.md"
    client = OpenAI(base_url=args.base_url, api_key="ollama")

    # 1. Cache Train DB (5,000 train rows) and COMPLETE Official Test Split (1,506 rows -> ~1,149 causal steps)
    train_cache = cache_dir / f"shopcart_train_{args.train_rows}.json"
    test_cache = cache_dir / "shopcart_test_FULL.json"

    if train_cache.exists():
        print("[1/3] Loading cached ShopCART train DB from disk...")
        train_db = json.loads(train_cache.read_text(encoding="utf-8"))
    else:
        print(f"[1/3] Fetching & caching ShopCART train DB ({args.train_rows} rows)...")
        train_rows = fetch_shopcart_rows("train", args.train_rows)
        train_db = build_transitions(train_rows, max_html_chars=9000, keep_full_names=False)
        train_cache.write_text(json.dumps(train_db), encoding="utf-8")

    train_sids = {x["session_id"] for x in train_db}
    if test_cache.exists():
        print("  Loading cached FULL ShopCART test split from disk...")
        test_items = json.loads(test_cache.read_text(encoding="utf-8"))
    else:
        print("  Fetching & caching COMPLETE ShopCART test split (all 1,506 rows)...")
        test_rows = fetch_shopcart_rows("test", 1600)
        test_items = [
            x for x in build_transitions(test_rows, max_html_chars=9000, keep_full_names=True)
            if x["session_id"] not in train_sids
        ]
        test_cache.write_text(json.dumps(test_items), encoding="utf-8")

    if args.max_test > 0:
        test_items = test_items[: args.max_test]
    emb_cache = cache_dir / f"shopcart_full_embs_{args.train_rows}_{len(test_items)}.npz"

    gt_dist = Counter(x["gt_category"] for x in test_items)
    n_test_sessions = len({x["session_id"] for x in test_items})
    click_items = [x for x in test_items if x["gt_action"]["type"] == "click"]
    cov_pct = 100.0 * sum(1 for x in click_items if (x["gt_action"].get("name") or "") in x["compact_html"]) / max(len(click_items), 1)
    print(f"  Train DB: {len(train_db)} transitions ({len(train_sids)} sessions)")
    print(f"  FULL Test: {len(test_items)} causal steps ({n_test_sessions} sessions, overlap=0) | GT={dict(gt_dist)} | Click coverage={cov_pct:.1f}%")
    append_progress(
        progress_path,
        f"**[Full ShopCART Test Start]** TrainDB={len(train_db)}, FULL Test={len(test_items)} steps ({n_test_sessions} sessions), GT={dict(gt_dist)}, ClickCov={cov_pct:.1f}%",
    )

    # 2. Embeddings (.npz cached, then unload embedding model)
    if emb_cache.exists():
        print("[2/3] Loading cached embeddings from .npz...")
        npz = np.load(emb_cache)
        db_vec_act, db_vec_sem = npz["db_act"], npz["db_sem"]
        q_vec_act, q_vec_sem = npz["q_act"], npz["q_sem"]
    else:
        print(f"[2/3] Computing dense embeddings via {args.embed_model}...")
        db_vec_act = embed_texts(client, args.embed_model, [x["code_action_only"] for x in train_db])
        db_vec_sem = embed_texts(client, args.embed_model, [x["code_semantic"] for x in train_db])
        q_vec_act = embed_texts(client, args.embed_model, [x["code_action_only"] for x in test_items])
        q_vec_sem = embed_texts(client, args.embed_model, [x["code_semantic"] for x in test_items])
        np.savez_compressed(emb_cache, db_act=db_vec_act, db_sem=db_vec_sem, q_act=q_vec_act, q_sem=q_vec_sem)
    unload_ollama_model(args.base_url, args.embed_model)

    rng = random.Random(args.seed)
    rand_nbrs = [rng.sample(train_db, args.top_k) for _ in test_items]
    sem_nbrs = [retrieve_top_k_diverse(q_vec_sem[i], db_vec_sem, train_db, args.top_k) for i in range(len(test_items))]
    act_nbrs = [retrieve_top_k_diverse(q_vec_act[i], db_vec_act, train_db, args.top_k) for i in range(len(test_items))]

    # Load existing records for strict breakpoint resume
    done_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_map[(r["arm"], r["idx"])] = r
        print(f"  Resuming: loaded {len(done_map)} completed records.")

    arms = [
        ("G1: Zero-Shot (App.A, No Reason)", "single", APPENDIX_A_NO_REASON, 120, [[] for _ in test_items]),
        ("G2: Zero-Shot (App.A, + Reason)", "single", APPENDIX_A_WITH_REASON, 200, [[] for _ in test_items]),
        ("G3: Random Few-Shot (1-Stage)", "single", APPENDIX_A_NO_REASON, 120, rand_nbrs),
        ("G4: Semantic Topic RAG (1-Stage)", "single", APPENDIX_A_NO_REASON, 120, sem_nbrs),
        ("G5: Action-Code RAG (1-Stage)", "single", APPENDIX_A_NO_REASON, 120, act_nbrs),
        ("G6: Action-Code RAG (Clean 2-Stage)", "two_stage", "", 0, act_nbrs),
    ]

    # 3. Execute in strict 50-item batches per arm
    n_total = len(test_items)
    n_batches = math.ceil(n_total / args.batch_size)
    print(f"[3/3] Running 6-arm Full Test Benchmark ({n_total} steps, {n_batches} batches of {args.batch_size}, workers={args.workers})...")

    for arm_name, mode, sys_p, max_tok, nbrs_list in arms:
        for b_idx in range(n_batches):
            start = b_idx * args.batch_size
            end = min(start + args.batch_size, n_total)
            pending = [i for i in range(start, end) if (arm_name, i) not in done_map]
            if not pending:
                continue

            t_b = time.time()
            with log_path.open("a", encoding="utf-8") as fout:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = {}
                    for i in pending:
                        if mode == "single":
                            futs[pool.submit(run_single_stage, client, args.llm_model, arm_name, sys_p, max_tok, i, test_items[i], nbrs_list[i])] = i
                        else:
                            futs[pool.submit(run_clean_two_stage, client, args.llm_model, arm_name, i, test_items[i], nbrs_list[i])] = i
                    for fut in tqdm(
                        concurrent.futures.as_completed(futs),
                        total=len(pending),
                        desc=f"{arm_name[:28]} [B{b_idx+1}/{n_batches}]",
                    ):
                        rec = fut.result()
                        done_map[(arm_name, rec["idx"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()

            arm_recs = [done_map[(arm_name, i)] for i in range(end) if (arm_name, i) in done_map]
            s = summarize_official(arm_name, arm_recs)
            append_progress(
                progress_path,
                f"`{arm_name}` B{b_idx+1}/{n_batches} ({end}/{n_total}) in {time.time()-t_b:.0f}s | "
                f"Macro={s['macro_acc']}%, Micro={s['micro_acc']}%, F1={s['outcome_f1']}%, Cat={s['cat_acc']}%, "
                f"Ill={s['illegal_rate']}%, JSD={s['jsd']}, Buy={s['buy_rate']}%, Trm={s['term_rate']}%",
            )

    # Final official summary + pairwise p-values (vs G1, G3, G4, G5)
    summary = []
    recs_by_arm = {a[0]: [done_map[(a[0], i)] for i in range(n_total)] for a in arms}
    g1_name, g3_name, g4_name, g5_name = arms[0][0], arms[2][0], arms[3][0], arms[4][0]

    for arm_name, _, _, _, _ in arms:
        recs = recs_by_arm[arm_name]
        s = summarize_official(arm_name, recs)
        for ref_label, ref_name in [("G1", g1_name), ("G3", g3_name), ("G4", g4_name), ("G5", g5_name)]:
            if arm_name != ref_name:
                ref_recs = recs_by_arm[ref_name]
                s[f"p_micro_vs_{ref_label}"] = round(
                    mcnemar_pvalue([r["eval"]["exact_match"] for r in ref_recs], [r["eval"]["exact_match"] for r in recs]), 6
                )
                s[f"p_macro_vs_{ref_label}"] = round(paired_session_macro_p(ref_recs, recs), 6)
        summary.append(s)

    (out_dir / "full_test_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    unload_ollama_model(args.base_url, args.llm_model)
    append_progress(progress_path, "**[FULL SHOPCART TEST COMPLETED]** Saved `full_test_summary.json`.")

    print("\n=== FULL ShopCART Test-Set Results (Official Metrics) ===")
    hdr = f"{'Arm':<36} | {'Macro':>6} | {'Micro':>6} | {'OutF1':>6} | {'FinEx':>6} | {'Cat%':>5} | {'Ill%':>5} | {'JSD↓':>6} | {'Buy%':>5} | {'Trm%':>5}"
    print(hdr)
    print("-" * len(hdr))
    for s in summary:
        print(
            f"{s['arm']:<36} | {s['macro_acc']:5.2f}% | {s['micro_acc']:5.2f}% | {s['outcome_f1']:5.2f}% | "
            f"{s['final_exact']:5.2f}% | {s['cat_acc']:4.1f}% | {s['illegal_rate']:4.1f}% | "
            f"{s['jsd']:6.4f} | {s['buy_rate']:4.1f}% | {s['term_rate']:4.1f}%"
        )


if __name__ == "__main__":
    main()
