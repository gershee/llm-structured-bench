"""Config-driven PEFT LoRA supervised fine-tuning for E2E structured extraction."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import random
import subprocess
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import peft
import psutil
import torch
import transformers
from peft import LoraConfig, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from llm_bench.tasks import get_task  # noqa: E402
from llm_bench.tasks.base import Task, TaskExample  # noqa: E402

DEFAULT_CONFIG = REPO_ROOT / "finetune" / "config_qwen0.5b_cpu.json"
REQUIRED_KEYS: frozenset[str] = frozenset({
    "base_model", "base_revision", "train_file", "dev_file", "output_dir", "seed",
    "max_length", "lora_r", "lora_alpha", "lora_dropout", "target_modules", "learning_rate",
    "warmup_ratio", "num_epochs", "max_steps", "per_device_batch_size", "grad_accum",
    "n_train_limit", "n_dev_eval", "torch_threads", "log_every", "merge_and_save",
})


def resolve_path(value: str | Path) -> Path:
    """Resolve a path relative to the repository root if not already absolute."""
    path = Path(value)
    return path if path.is_absolute() else REPO_ROOT / path


def sha256_file(path: Path) -> str:
    """Return the hex SHA-256 digest of a file."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def current_rss_mb() -> float:
    """Return current process resident set size in megabytes."""
    return float(psutil.Process(os.getpid()).memory_info().rss) / (1024.0 * 1024.0)


def detect_cpu_brand() -> str:
    """Return CPU brand string via sysctl on macOS, else platform.processor()."""
    if sys.platform == "darwin":
        try:
            cmd = ["sysctl", "-n", "machdep.cpu.brand_string"]
            if out := subprocess.check_output(cmd, text=True, stderr=subprocess.DEVNULL).strip():
                return out
        except Exception:
            pass
    return platform.processor() or "unknown"


def load_jsonl(path: Path, limit: int | None = None) -> list[dict[str, Any]]:
    """Load rows from a JSONL file, optionally capped at `limit`."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if stripped := line.strip():
                rows.append(json.loads(stripped))
                if limit is not None and len(rows) >= limit:
                    break
    return rows


def append_jsonl(path: Path, payload: dict[str, Any]) -> None:
    """Append a JSON object line to a JSONL log file."""
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(payload, ensure_ascii=False) + "\n")


def encode_examples(
    rows: Sequence[dict[str, Any]], task: Task, tokenizer: Any, max_length: int
) -> tuple[list[tuple[list[int], list[int]]], int]:
    """Tokenize prompt+completion pairs with completion-only labels and truncation checks."""
    im_end = tokenizer.convert_tokens_to_ids("<|im_end|>")
    in_vocab = "<|im_end|>" in tokenizer.get_vocab()
    if isinstance(im_end, int) and im_end != tokenizer.unk_token_id and in_vocab:
        end_id = im_end
    elif tokenizer.eos_token_id is not None:
        end_id = int(tokenizer.eos_token_id)
    else:
        raise ValueError("Tokenizer defines neither '<|im_end|>' nor eos_token_id.")

    encoded: list[tuple[list[int], list[int]]] = []
    truncations = 0
    for row in rows:
        ex = TaskExample(
            example_id=str(row["example_id"]),
            source_format=str(row["source_format"]),
            raw_text=str(row["raw_text"]),
            expected=dict(row["expected"]),
        )
        msgs = [
            {"role": "system", "content": task.system_prompt},
            {"role": "user", "content": task.user_prompt(ex)},
        ]
        p_out = tokenizer.apply_chat_template(msgs, add_generation_prompt=True, tokenize=True)
        prompt_ids = list(p_out["input_ids"] if isinstance(p_out, dict) else p_out)
        target_str = json.dumps({k: ex.expected[k] for k in task.field_names}, ensure_ascii=False)
        target_ids = list(tokenizer.encode(target_str, add_special_tokens=False)) + [end_id]

        input_ids = prompt_ids + target_ids
        labels = [-100] * len(prompt_ids) + target_ids
        if len(input_ids) > max_length:
            truncations += 1
            assert max(0, max_length - len(prompt_ids)) == len(target_ids), (
                f"Example {ex.example_id} truncated in completion "
                f"(prompt={len(prompt_ids)}, target={len(target_ids)}, max_length={max_length})."
            )
            input_ids, labels = input_ids[:max_length], labels[:max_length]
        encoded.append((input_ids, labels))
    return encoded, truncations


def collate_batch(
    batch: Sequence[tuple[list[int], list[int]]], pad_id: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dynamically right-pad a batch of `(input_ids, labels)` pairs."""
    max_len = max(len(ids) for ids, _ in batch)
    ids_b = [ids + [pad_id] * (max_len - len(ids)) for ids, _ in batch]
    mask_b = [[1] * len(ids) + [0] * (max_len - len(ids)) for ids, _ in batch]
    lbls_b = [lbls + [-100] * (max_len - len(lbls)) for _, lbls in batch]
    return (
        torch.tensor(ids_b, dtype=torch.long, device=device),
        torch.tensor(mask_b, dtype=torch.long, device=device),
        torch.tensor(lbls_b, dtype=torch.long, device=device),
    )


def evaluate_dev_loss(
    model: Any, dev_data: Sequence[tuple[list[int], list[int]]], bs: int, pad_id: int,
    device: torch.device,
) -> float:
    """Compute token-weighted mean completion loss over dev examples."""
    model.eval()
    loss_sum, total_tokens = 0.0, 0
    with torch.no_grad():
        for start in range(0, len(dev_data), bs):
            ids, mask, lbls = collate_batch(dev_data[start : start + bs], pad_id, device)
            out = model(input_ids=ids, attention_mask=mask, labels=lbls)
            n_tok = int((lbls[:, 1:] != -100).sum().item())
            if n_tok > 0:
                loss_sum += float(out.loss.item()) * n_tok
                total_tokens += n_tok
    return loss_sum / total_tokens if total_tokens > 0 else float("nan")


def resolve_base_revision(model: Any, base_model: str, revision: str | None) -> str | None:
    """Resolve the exact Hugging Face commit hash for the loaded base model."""
    if isinstance(commit := getattr(model.config, "_commit_hash", None), str) and commit:
        return commit
    try:
        from huggingface_hub import model_info

        if sha := model_info(base_model, revision=revision).sha:
            return str(sha)
    except Exception:
        pass
    return revision


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for LoRA fine-tuning."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="Path to JSON config.")
    p.add_argument("--max-steps", type=int, default=None, help="Override config max_steps.")
    p.add_argument("--dry-run", action="store_true", help="Force max_steps=5 and skip merge.")
    p.add_argument("--output-dir", type=str, default=None, help="Override config output_dir.")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    """Run deterministic PEFT LoRA fine-tuning and write logs, artifacts, and summary."""
    args = parse_args(argv)
    start_ts = datetime.now(UTC).isoformat()

    cfg_path = resolve_path(args.config)
    cfg: dict[str, Any] = json.loads(cfg_path.read_text(encoding="utf-8"))
    if missing := sorted(REQUIRED_KEYS - set(cfg.keys())):
        raise ValueError(f"Missing required config keys in {cfg_path}: {missing}")
    if args.output_dir is not None:
        cfg["output_dir"] = args.output_dir
    if args.max_steps is not None:
        cfg["max_steps"] = args.max_steps
    if args.dry_run:
        cfg["max_steps"] = 5

    seed = int(cfg["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.set_num_threads(int(cfg["torch_threads"]))

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    train_path, dev_path = resolve_path(cfg["train_file"]), resolve_path(cfg["dev_file"])
    output_dir = resolve_path(cfg["output_dir"])
    output_dir.mkdir(parents=True, exist_ok=True)
    log_path = output_dir / "train_log.jsonl"
    log_path.write_text("", encoding="utf-8")

    train_sha, task = sha256_file(train_path), get_task("e2e_restaurant")
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"], revision=cfg["base_revision"])
    raw_pad = tokenizer.pad_token_id
    pad_id = int(raw_pad if raw_pad is not None else tokenizer.eos_token_id)

    max_len = int(cfg["max_length"])
    train_data, tr_t = encode_examples(
        load_jsonl(train_path, limit=cfg["n_train_limit"]), task, tokenizer, max_len
    )
    dev_data, dv_t = encode_examples(
        load_jsonl(dev_path, limit=int(cfg["n_dev_eval"])), task, tokenizer, max_len
    )
    trunc_count = tr_t + dv_t
    print(
        f"Encoded {len(train_data)} train / {len(dev_data)} dev (truncs={trunc_count}).",
        flush=True,
    )

    base = AutoModelForCausalLM.from_pretrained(
        cfg["base_model"], revision=cfg["base_revision"], torch_dtype=dtype
    )
    resolved_rev = resolve_base_revision(base, cfg["base_model"], cfg["base_revision"])
    base.config.use_cache = False
    lora_cfg = LoraConfig(
        task_type="CAUSAL_LM", r=int(cfg["lora_r"]), lora_alpha=int(cfg["lora_alpha"]),
        lora_dropout=float(cfg["lora_dropout"]), target_modules=list(cfg["target_modules"]),
    )
    model = get_peft_model(base, lora_cfg).to(device)
    model.print_trainable_parameters()

    bs, grad_accum = int(cfg["per_device_batch_size"]), int(cfg["grad_accum"])
    peak_rss = current_rss_mb()

    def log_dev(step_idx: int, elapsed_s: float) -> float:
        nonlocal peak_rss
        loss = evaluate_dev_loss(model, dev_data, bs, pad_id, device)
        rss = current_rss_mb()
        peak_rss = max(peak_rss, rss)
        row = {
            "event": "dev_eval", "step": step_idx, "dev_loss": round(loss, 6),
            "elapsed_s": round(elapsed_s, 3), "rss_mb": round(rss, 2),
        }
        append_jsonl(log_path, row)
        print(f"step={step_idx} dev_loss={loss:.4f}", flush=True)
        return loss

    dev_loss_before = log_dev(0, 0.0)
    steps_per_ep = math.ceil(math.ceil(len(train_data) / bs) / grad_accum)
    max_steps = int(cfg["max_steps"])
    total_steps = max_steps if max_steps > 0 else steps_per_ep * int(cfg["num_epochs"])
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=float(cfg["learning_rate"]), weight_decay=0.0)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(total_steps * float(cfg["warmup_ratio"])), total_steps
    )

    gen, step, ex_seen, tok_seen = torch.Generator().manual_seed(seed), 0, 0, 0
    win_losses: list[float] = []
    log_every = max(1, int(cfg["log_every"]))
    model.train()
    optimizer.zero_grad(set_to_none=True)
    t0 = time.perf_counter()

    while step < total_steps:
        perm = torch.randperm(len(train_data), generator=gen).tolist()
        batches = [[train_data[i] for i in perm[p : p + bs]] for p in range(0, len(perm), bs)]
        for g_start in range(0, len(batches), grad_accum):
            if step >= total_steps:
                break
            group = batches[g_start : g_start + grad_accum]
            step_loss = 0.0
            for mb in group:
                ids, mask, lbls = collate_batch(mb, pad_id, device)
                out = model(input_ids=ids, attention_mask=mask, labels=lbls)
                (out.loss / len(group)).backward()
                step_loss += float(out.loss.item()) / len(group)
                ex_seen += len(mb)
                tok_seen += int(mask.sum().item())
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            step_lr = float(optimizer.param_groups[0]["lr"])
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            win_losses.append(step_loss)
            rss = current_rss_mb()
            peak_rss = max(peak_rss, rss)
            if step % log_every == 0 or step == total_steps:
                mean_loss, elapsed = sum(win_losses) / len(win_losses), time.perf_counter() - t0
                append_jsonl(log_path, {
                    "step": step, "loss": round(mean_loss, 6), "lr": step_lr,
                    "elapsed_s": round(elapsed, 3), "examples_seen": ex_seen,
                    "tokens_seen": tok_seen, "rss_mb": round(rss, 2),
                })
                print(
                    f"step={step}/{total_steps} loss={mean_loss:.4f} lr={step_lr:.2e} "
                    f"elapsed={elapsed:.1f}s examples={ex_seen} tokens={tok_seen} rss={rss:.1f}MB",
                    flush=True,
                )
                win_losses.clear()

    train_wall_s = time.perf_counter() - t0
    dev_loss_after = log_dev(step, train_wall_s)

    adapter_dir = output_dir / "adapter"
    model.save_pretrained(adapter_dir)
    tokenizer.save_pretrained(adapter_dir)
    if bool(cfg["merge_and_save"]) and not args.dry_run:
        merged_dir = output_dir / "merged"
        merged = model.merge_and_unload()
        merged.config.use_cache = True
        merged.save_pretrained(merged_dir, safe_serialization=True)
        tokenizer.save_pretrained(merged_dir)

    summary: dict[str, Any] = {
        "config": cfg, "resolved_base_model_revision": resolved_rev,
        "versions": {
            "torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "python": platform.python_version(),
        },
        "platform": platform.platform(), "cpu_brand": detect_cpu_brand(),
        "logical_cores": os.cpu_count(),
        "ram_gb": round(psutil.virtual_memory().total / (1024.0**3), 2),
        "device": str(device), "n_train_examples": len(train_data), "optimizer_steps": step,
        "tokens_seen": tok_seen, "train_wall_clock_s": round(train_wall_s, 3),
        "peak_rss_mb": round(peak_rss, 2), "dev_loss_before": round(dev_loss_before, 6),
        "dev_loss_after": round(dev_loss_after, 6), "truncation_count": trunc_count,
        "train_file_sha256": train_sha, "dry_run": bool(args.dry_run),
        "start_time_utc": start_ts, "end_time_utc": datetime.now(UTC).isoformat(),
    }
    (output_dir / "run_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    print(f"Summary written to {output_dir / 'run_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
