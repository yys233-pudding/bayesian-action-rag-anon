#!/usr/bin/env python3
"""
Full 2x2 VLM Controlled Ablation on NEU-HAI/OPeRA (N=500, Batched & Resumable)
------------------------------------------------------------------------------
- Pre-downloads and caches all 500 paired OPeRA screenshots (resized to max_side=768
  to cut ViT patch tokens by ~44% and prevent HF signed URL expiration).
- Splits N=500 into 10 batches of 50 with per-item JSONL checkpointing and
  per-batch progress logging in results_500/progress.md.
- Computes McNemar's test p-values across the 2x2 conditions.
"""

import argparse
import base64
import concurrent.futures
import io
import json
import math
import re
import time
import urllib.error
import urllib.request
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
from PIL import Image
from tqdm import tqdm


SYSTEM_PROMPT_BASE = """You are simulating a real human shopper browsing an e-commerce website.
Based on the previous actions and the current webpage observation, predict the exact next action the human user will take.

# Action Space
Output a single JSON object with an "action" field using one of three types:
1. "click": {"type": "click", "target": "<semantic_id from HTML>"}
2. "input": {"type": "input", "target": "<semantic_id from HTML>", "text": "<typed query>"}
3. "terminate": {"type": "terminate"}

Rules:
- For "click" or "input", "target" MUST match an existing semantic_id/name attribute in the provided simplified HTML.
- Output ONLY a valid JSON object, nothing else."""

OUTPUT_FMT_NO_REASON = '\nOutput format:\n{"action": {"type": "<click|input|terminate>", "target": "<optional>", "text": "<optional>"}}'
OUTPUT_FMT_REASON = (
    '\nFirst explain your first-person shopping thought in 1-2 short sentences ("rationale"), then output the corresponding "action".\n'
    'Output format:\n{"rationale": "<short first-person reasoning>", "action": {"type": "<click|input|terminate>", "target": "<optional>", "text": "<optional>"}}'
)


def _http_get_json(url: str, retries: int = 8) -> Dict[str, Any]:
    for attempt in range(retries):
        try:
            time.sleep(0.8)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=45) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if attempt == retries - 1:
                raise
            wait = int(e.headers.get("Retry-After", 0)) if e.headers else 0
            sleep_s = max(wait, 12 * (attempt + 1)) if e.code == 429 else 3 * (attempt + 1)
            print(f"  [HTTP {e.code}] Backing off {sleep_s}s...")
            time.sleep(sleep_s)
        except Exception:
            if attempt == retries - 1:
                raise
            time.sleep(3.0 * (attempt + 1))
    return {}


def download_and_resize(img_src: str, save_path: Path, max_side: int = 768) -> bool:
    for attempt in range(5):
        try:
            time.sleep(0.25)
            req = urllib.request.Request(img_src, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as resp:
                img = Image.open(io.BytesIO(resp.read())).convert("RGB")
            w, h = img.size
            if max(w, h) > max_side:
                scale = max_side / max(w, h)
                img = img.resize((int(w * scale), int(h * scale)), Image.LANCZOS)
            img.save(save_path, format="JPEG", quality=85)
            return True
        except urllib.error.HTTPError as e:
            time.sleep(10 * (attempt + 1) if e.code == 429 else 2.0)
        except Exception:
            time.sleep(2.0)
    return False


def normalize_gt_action(row: Dict[str, Any]) -> Dict[str, str]:
    raw_type = (row.get("action_type") or "").lower().strip()
    click_type = (row.get("click_type") or "").lower().strip()
    target = (row.get("semantic_id") or "").strip()
    text = (row.get("input_text") or "").strip()
    if "terminate" in raw_type or "close" in raw_type:
        return {"type": "terminate", "target": "", "text": "", "click_type": click_type}
    if "input" in raw_type or "type" in raw_type or text:
        return {"type": "input", "target": target, "text": text, "click_type": click_type}
    return {"type": "click", "target": target, "text": "", "click_type": click_type}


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


def evaluate_prediction(parsed: Optional[Dict[str, Any]], gt: Dict[str, str], html: str) -> Dict[str, Any]:
    if not parsed or not isinstance(parsed.get("action"), dict):
        return {"exact_match": False, "type_match": False, "illegal": True, "pred_type": "invalid", "is_purchase_pred": False}
    act = parsed["action"]
    pred_type = str(act.get("type", "")).lower().strip()
    pred_target = str(act.get("target", "") or act.get("name", "")).strip()
    pred_text = str(act.get("text", "")).strip()

    valid_types = {"click", "input", "terminate"}
    illegal = pred_type not in valid_types
    if not illegal and pred_type in {"click", "input"}:
        if not pred_target or (pred_target not in html):
            illegal = True

    type_match = (pred_type == gt["type"])
    if pred_type == "terminate":
        exact = type_match
    elif pred_type == "input":
        exact = type_match and pred_target == gt["target"] and pred_text.lower() == gt["text"].lower()
    else:
        exact = type_match and pred_target == gt["target"]

    is_purchase = pred_type == "click" and any(k in pred_target.lower() for k in ["buy", "checkout", "place_order", "purchase"])
    return {
        "exact_match": exact,
        "type_match": type_match,
        "illegal": illegal,
        "pred_type": pred_type,
        "pred_target": pred_target,
        "is_purchase_pred": is_purchase,
    }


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


def append_progress(progress_path: Path, line: str) -> None:
    ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    with progress_path.open("a", encoding="utf-8") as f:
        f.write(f"- [{ts}] {line}\n")


def prepare_opera_cache(cache_dir: Path, max_samples: int, max_html_chars: int, max_side: int) -> List[Dict[str, Any]]:
    meta_path = cache_dir / f"opera_test_{max_samples}.json"
    img_dir = cache_dir / "opera_imgs"
    img_dir.mkdir(parents=True, exist_ok=True)
    if meta_path.exists():
        print(f"[1/2] Loading cached {max_samples} paired OPeRA samples from disk...")
        return json.loads(meta_path.read_text(encoding="utf-8"))

    print("[1/2] Indexing all OPeRA test screenshots (filtered_image/train)...")
    img_src_map: Dict[str, str] = {}
    for offset in range(0, 900, 100):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=NEU-HAI/OPeRA&config=filtered_image&split=train&offset={offset}&length=100"
        )
        rows = _http_get_json(url).get("rows", [])
        if not rows:
            break
        for item in rows:
            r = item["row"]
            img_src_map[r["image_name"]] = r["image"]["src"]

    print(f"  Indexed {len(img_src_map)} screenshots. Fetching filtered_action/test...")
    session_history: Dict[str, List[Dict[str, str]]] = {}
    candidates: List[Dict[str, Any]] = []
    for offset in range(0, 1000, 100):
        url = (
            "https://datasets-server.huggingface.co/rows?"
            f"dataset=NEU-HAI/OPeRA&config=filtered_action&split=test&offset={offset}&length=100"
        )
        rows = _http_get_json(url).get("rows", [])
        if not rows:
            break
        for item in rows:
            row = item["row"]
            sid = row["session_id"]
            gt = normalize_gt_action(row)
            hist = session_history.setdefault(sid, [])
            img_name = (row.get("image") or "").strip()
            html = (row.get("simplified_html") or "").strip()
            if len(hist) >= 1 and img_name in img_src_map and html:
                candidates.append({
                    "session_id": sid,
                    "action_id": row.get("action_id", ""),
                    "history": list(hist[-5:]),
                    "html": html[:max_html_chars],
                    "image_name": img_name,
                    "image_path": str(img_dir / img_name),
                    "gt_action": gt,
                })
            hist.append({"type": gt["type"], "target": gt["target"], "text": gt["text"]})

    selected = candidates[:max_samples]
    print(f"  Downloading & caching {len(selected)} screenshots (max_side={max_side}) in parallel...")

    def _dl(item: Dict[str, Any]) -> bool:
        p = Path(item["image_path"])
        if p.exists():
            return True
        return download_and_resize(img_src_map[item["image_name"]], p, max_side=max_side)

    paired = []
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(tqdm(pool.map(_dl, selected), total=len(selected), desc="Caching screenshots"))
    for item, ok in zip(selected, results):
        if ok:
            paired.append(item)

    meta_path.write_text(json.dumps(paired), encoding="utf-8")
    print(f"  Cached {len(paired)} paired OPeRA test steps.")
    return paired


def run_one_vlm(
    client: OpenAI,
    model: str,
    cond_name: str,
    use_img: bool,
    use_reas: bool,
    idx: int,
    sample: Dict[str, Any],
) -> Dict[str, Any]:
    sys_p = SYSTEM_PROMPT_BASE + (OUTPUT_FMT_REASON if use_reas else OUTPUT_FMT_NO_REASON)
    hist_str = json.dumps(sample["history"], ensure_ascii=False)
    user_text = (
        f"## Previous Actions\n{hist_str}\n\n"
        f"## Current Simplified HTML\n{sample['html']}\n\n"
        f"Predict the next human action now."
    )
    if use_img:
        b64 = base64.b64encode(Path(sample["image_path"]).read_bytes()).decode("utf-8")
        user_content: Any = [
            {"type": "text", "text": user_text},
            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
        ]
    else:
        user_content = user_text

    t0 = time.time()
    raw = ""
    for attempt in range(3):
        try:
            resp = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": sys_p},
                    {"role": "user", "content": user_content},
                ],
                temperature=0.0,
                max_tokens=220 if use_reas else 110,
                extra_body={"options": {"num_ctx": 4096}, "keep_alive": "30m"},
            )
            raw = resp.choices[0].message.content or ""
            break
        except Exception as e:
            raw = f"ERROR: {e}"
            time.sleep(2.0)
    dt = time.time() - t0
    parsed = parse_json_response(raw)
    ev = evaluate_prediction(parsed, sample["gt_action"], sample["html"])
    return {
        "condition": cond_name,
        "idx": idx,
        "session_id": sample["session_id"],
        "gt_action": sample["gt_action"],
        "eval": ev,
        "latency_s": round(dt, 3),
    }


def summarize_vlm(cond_name: str, recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = max(len(recs), 1)
    return {
        "condition": cond_name,
        "n": len(recs),
        "exact_acc": round(100.0 * sum(int(r["eval"]["exact_match"]) for r in recs) / n, 2),
        "type_acc": round(100.0 * sum(int(r["eval"]["type_match"]) for r in recs) / n, 2),
        "illegal_rate": round(100.0 * sum(int(r["eval"]["illegal"]) for r in recs) / n, 2),
        "purchase_rate": round(100.0 * sum(int(r["eval"]["is_purchase_pred"]) for r in recs) / n, 2),
        "avg_latency": round(sum(r["latency_s"] for r in recs) / n, 2),
        "pred_types": dict(Counter(r["eval"]["pred_type"] for r in recs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="500-Sample Batched 2x2 VLM Ablation on OPeRA")
    parser.add_argument("--model", default="qwen2.5vl:3b")
    parser.add_argument("--base-url", default="http://localhost:11434/v1")
    parser.add_argument("--samples", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=50)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-html-chars", type=int, default=4800)
    parser.add_argument("--max-side", type=int, default=768)
    parser.add_argument("--out-dir", default="results_500")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    cache_dir = out_dir / "cache"
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir.mkdir(parents=True, exist_ok=True)

    log_path = out_dir / "vlm_500.jsonl"
    progress_path = out_dir / "progress.md"
    client = OpenAI(base_url=args.base_url, api_key="ollama")

    samples = prepare_opera_cache(cache_dir, args.samples, args.max_html_chars, args.max_side)
    gt_types = Counter(s["gt_action"]["type"] for s in samples)
    append_progress(progress_path, f"**[VLM 2x2 Start]** Model={args.model}, N={len(samples)}, GT={dict(gt_types)}, img_max_side={args.max_side}")

    done_map: Dict[Tuple[str, int], Dict[str, Any]] = {}
    if log_path.exists():
        for line in log_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            done_map[(r["condition"], r["idx"])] = r
        print(f"  Resuming: loaded {len(done_map)} already-completed VLM records.")

    conditions = [
        ("C1: Text-Only (No Reasoning)", False, False),
        ("C2: Text-Only (+ Reasoning)", False, True),
        ("C3: Text + Image (No Reasoning)", True, False),
        ("C4: Text + Image (+ Reasoning)", True, True),
    ]

    print(f"[2/2] Running 2x2 VLM ablation ({len(samples)} steps, batch={args.batch_size}, workers={args.workers})...")
    for cond_name, use_img, use_reas in conditions:
        n_total = len(samples)
        n_batches = math.ceil(n_total / args.batch_size)
        for b_idx in range(n_batches):
            start = b_idx * args.batch_size
            end = min(start + args.batch_size, n_total)
            pending = [i for i in range(start, end) if (cond_name, i) not in done_map]
            if not pending:
                continue

            t_b = time.time()
            with log_path.open("a", encoding="utf-8") as fout:
                with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
                    futs = {
                        pool.submit(run_one_vlm, client, args.model, cond_name, use_img, use_reas, i, samples[i]): i
                        for i in pending
                    }
                    for fut in tqdm(
                        concurrent.futures.as_completed(futs),
                        total=len(pending),
                        desc=f"{cond_name[:28]} [B{b_idx+1}/{n_batches}]",
                    ):
                        rec = fut.result()
                        done_map[(cond_name, rec["idx"])] = rec
                        fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        fout.flush()

            recs_so_far = [done_map[(cond_name, i)] for i in range(end) if (cond_name, i) in done_map]
            s = summarize_vlm(cond_name, recs_so_far)
            append_progress(
                progress_path,
                f"`{cond_name}` Batch {b_idx+1}/{n_batches} ({end}/{n_total}) done in {time.time()-t_b:.0f}s | "
                f"Exact={s['exact_acc']}%, Type={s['type_acc']}%, Ill={s['illegal_rate']}%, Buy={s['purchase_rate']}%, Lat={s['avg_latency']}s",
            )

    summary = []
    c1_exact = [done_map[(conditions[0][0], i)]["eval"]["exact_match"] for i in range(len(samples))]
    c2_exact = [done_map[(conditions[1][0], i)]["eval"]["exact_match"] for i in range(len(samples))]
    for cond_name, _, _ in conditions:
        recs = [done_map[(cond_name, i)] for i in range(len(samples))]
        s = summarize_vlm(cond_name, recs)
        s["p_exact_vs_C1"] = round(mcnemar_pvalue(c1_exact, [r["eval"]["exact_match"] for r in recs]), 6)
        s["p_exact_vs_C2"] = round(mcnemar_pvalue(c2_exact, [r["eval"]["exact_match"] for r in recs]), 6)
        summary.append(s)

    (out_dir / "vlm_500_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    append_progress(progress_path, "**[VLM 2x2 500 COMPLETED]** Saved `vlm_500_summary.json`.")

    print("\n=== Final 500-Sample VLM 2x2 Results ===")
    for s in summary:
        print(
            f"{s['condition']:<34} | Exact={s['exact_acc']:5.2f}% | Type={s['type_acc']:5.2f}% | "
            f"Ill={s['illegal_rate']:5.2f}% | Buy={s['purchase_rate']:4.1f}% | Lat={s['avg_latency']:4.1f}s"
        )


if __name__ == "__main__":
    main()
