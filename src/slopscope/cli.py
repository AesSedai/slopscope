"""Unified 5-command SlopScope CLI centered on one `--run` directory + `run.json` manifest.

Golden path:
    1. slopscope discover MODEL --input corpus.jsonl [--reference ref.jsonl] --run runs/gemma4
       (or `--prompts prompts.jsonl --endpoint http://127.0.0.1:8000/v1 --served-model ...`)
    2. slopscope audit    runs/gemma4 --lens strong [--judge-protocol systemone]
    3. slopscope review   runs/gemma4  (keep or drop latents; saved to review.json)
    4. slopscope build    runs/gemma4 [--approved review.json]
    5. slopscope score    runs/gemma4 --input rollouts.jsonl --out scored.jsonl
       (or `slopscope score runs/gemma4 --serve --port 10592`)
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from slopscope.manifest import (
    RunLayout,
    init_or_validate_run_manifest,
    load_run_manifest,
    record_stage,
    save_run_manifest,
)


def _parse_int_list(raw: str | None) -> list[int] | None:
    if not raw:
        return None
    out: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part and not part.startswith("-"):
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def _resolve_bank_and_model(target: Path, explicit_model: str | None) -> tuple[Path, str | None]:
    if target.is_file() or target.suffix == ".safetensors":
        return target, explicit_model
    layout = RunLayout(target)
    if layout.bank_path.is_file():
        manifest = load_run_manifest(target) if layout.manifest_path.is_file() else {}
        return layout.bank_path, explicit_model or manifest.get("model_id")
    raise FileNotFoundError(
        f"No bank at {layout.bank_path}. Run `slopscope build {target}` or pass a .safetensors bank."
    )


def _compile_and_capture(
    *,
    stage_label: str,
    run_dir: Path,
    input_paths: list[Path],
    compiled_dir: Path,
    out_dir: Path,
    model_id: str,
    source: str,
    layers: list[int] | None,
    min_words: int,
    skip_first: bool,
    limit: int | None,
    args: argparse.Namespace,
) -> dict[str, Any]:
    from slopscope.capture.corpus import compile_corpus_jsonl
    from slopscope.capture.extractor import extract_activations

    cstats = compile_corpus_jsonl(
        input_paths,
        compiled_dir,
        default_source=source,
        min_words=min_words,
    )
    estats = extract_activations(
        model_id=model_id,
        jobs_path=Path(cstats["jobs_path"]),
        out_dir=out_dir,
        layers=layers,
        dtype=args.dtype,
        device_map=args.device_map,
        trust_remote_code=args.trust_remote_code,
        limit=limit,
        max_tokens=args.max_tokens,
        shard_size=args.shard_size,
        skip_first_token=skip_first,
        allow_lossy_windowing=args.allow_lossy_windowing,
        gpus=_parse_int_list(args.gpus),
    )
    record_stage(run_dir, stage_label, {"compile": cstats, "capture": estats})
    print(json.dumps({stage_label: {k: v for k, v in estats.items() if k != "layers"}}))
    if int(estats.get("errors", 0)) > 0 and not args.allow_partial_capture:
        raise RuntimeError(
            f"{stage_label} had {estats['errors']} failed job(s). See {out_dir / 'failed_jobs.jsonl'}."
        )
    return estats


def _cmd_discover(args: argparse.Namespace) -> None:
    from slopscope.discover.dedupe import dedupe_sae_directory
    from slopscope.sae.train import plan_holdout, train_sae_microscope

    run_dir = Path(args.run)
    layout = RunLayout(run_dir)
    ref_dir = layout.root / "reference_activations"
    req_layers = _parse_int_list(args.layers)
    skip_first = not args.keep_first_token

    input_paths: list[Path] = [Path(p) for p in (args.input or [])]
    ref_paths: list[Path] = [Path(p) for p in (args.reference or [])]

    manifest = init_or_validate_run_manifest(
        run_dir,
        model_id=args.model,
        min_words=args.min_words,
        skip_first_token=skip_first,
        seed=args.seed,
        n_latents=args.n_latents,
        k=args.k,
        layers=req_layers,
        holdout=args.holdout,
        force=args.force,
    )
    eff_layers = req_layers if req_layers is not None else manifest.get("layers")

    generated_rollouts = False
    if args.prompts:
        if not args.endpoint:
            raise ValueError("--endpoint is required when using --prompts to generate rollouts.")
        from slopscope.rollout import generate_rollouts

        rstats = generate_rollouts(
            prompts_jsonl=Path(args.prompts),
            out_jsonl=layout.rollouts_path,
            vllm_urls=list(args.endpoint),
            model_name=args.served_model or args.model,
            n_samples=args.samples,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.rollout_max_tokens,
            workers=args.rollout_workers,
            api_key=args.endpoint_api_key,
            source_label="target",
            seed=args.seed,
            limit=args.limit,
        )
        record_stage(run_dir, "rollout", rstats)
        print(json.dumps({"rollout": rstats}, indent=2))
        input_paths.append(layout.rollouts_path)
        generated_rollouts = True

    if not input_paths and any(layout.activations_dir.glob(".slopscope_workers_*/gpu_*/manifest.json")):
        raise ValueError("Unmerged capture results found. Repeat discover with the original --input files to resume.")
    if not input_paths and not (layout.activations_dir / "manifest.json").is_file():
        raise ValueError("Provide --input corpus.jsonl (or --prompts + --endpoint) for `slopscope discover`.")
    if args.stop_after == "rollout":
        return

    capture_limit = None if generated_rollouts else args.limit
    act_sources: list[tuple[str, Path]] = []
    if input_paths:
        estats = _compile_and_capture(
            stage_label="capture_target",
            run_dir=run_dir,
            input_paths=input_paths,
            compiled_dir=layout.compiled_dir / "target",
            out_dir=layout.activations_dir,
            model_id=args.model,
            source="target",
            layers=eff_layers,
            min_words=args.min_words,
            skip_first=skip_first,
            limit=capture_limit,
            args=args,
        )
        manifest = load_run_manifest(run_dir)
        if estats.get("layers"):
            manifest["layers"] = [int(x) for x in estats["layers"]]
            eff_layers = manifest["layers"]
        save_run_manifest(run_dir, manifest)
    act_sources.append(("target", layout.activations_dir))

    if ref_paths:
        _compile_and_capture(
            stage_label="capture_reference",
            run_dir=run_dir,
            input_paths=ref_paths,
            compiled_dir=layout.compiled_dir / "reference",
            out_dir=ref_dir,
            model_id=args.model,
            source="reference",
            layers=eff_layers,
            min_words=args.min_words,
            skip_first=skip_first,
            limit=capture_limit,
            args=args,
        )
        act_sources.append(("reference", ref_dir))
    elif (ref_dir / "manifest.json").is_file():
        act_sources.append(("reference", ref_dir))

    if args.stop_after == "capture":
        return

    manifest = load_run_manifest(run_dir)
    split = manifest["holdout"]
    if split["fraction"] and "groups" not in split:
        split.update(plan_holdout(
            layout.activations_dir, fraction=split["fraction"], seed=args.seed, min_words=args.min_words
        ))
        save_run_manifest(run_dir, manifest)
    probe_groups = set(split.get("groups", []))
    if probe_groups:
        print(
            f"[discover] Target sentences · {split['train_sentences']:,} train · "
            f"{split['probe_sentences']:,} probe ({len(probe_groups):,} groups)", flush=True
        )
    elif split["fraction"]:
        print("[discover] No whole group fits the holdout. Training on all rows. Use audit --probe for new replies.")
    sae_rows = train_sae_microscope(
        act_sources,
        layout.sae_dir,
        layers=manifest.get("layers") or eff_layers,
        n_latents=args.n_latents,
        k=args.k,
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        min_words=args.min_words,
        min_fires=args.min_fires,
        min_groups=args.min_groups,
        device=args.sae_device,
        gpus=_parse_int_list(args.gpus),
        seed=args.seed,
        layer_chunk_size=args.layer_chunk_size,
        exclude_groups=probe_groups,
    )
    stats = {"layers_ready": len(sae_rows)}
    record_stage(run_dir, "train_sae", stats)
    print(json.dumps({"train_sae": {**stats, "sae_dir": str(layout.sae_dir)}}, indent=2))
    if args.stop_after == "train-sae":
        return

    capture = json.loads((layout.activations_dir / "manifest.json").read_text(encoding="utf-8"))
    dstats = dedupe_sae_directory(
        layout.sae_dir,
        layout.discovery_dir,
        min_shared_merge=args.min_shared_merge,
        min_groups=args.min_groups,
        boundary_tokens=capture.get("special_tokens", []),
    )
    record_stage(run_dir, "discover", dstats)
    print(json.dumps({"discover": dstats}, indent=2))


def _review_path(layout: RunLayout, approved: str | None) -> Path:
    path = Path(approved) if approved else layout.review_json_path
    if not path.is_file():
        raise FileNotFoundError(
            f"No review found at {path}. Run `slopscope review {layout.root}` and keep latents there; "
            f"each decision is saved to {layout.review_json_path}. Or pass --approved FILE."
        )
    return path


def _default_probe(layout: RunLayout, manifest: dict[str, Any]) -> tuple[Path, set[str] | None]:
    groups = manifest.get("holdout", {}).get("groups")
    if groups:
        return layout.activations_dir, set(groups)
    if (layout.probe_dir / "manifest.json").is_file():
        return layout.probe_dir, None
    raise FileNotFoundError("This run has no held-out groups. Use audit --probe with fresh replies.")


def _cmd_audit(args: argparse.Namespace) -> None:
    from slopscope.audit.calibration import load_approval_allowlist
    from slopscope.audit.judge import create_judge_client
    from slopscope.audit.purity import audit_candidate_latents
    from slopscope.sae.calibration import require_calibration

    run_dir = Path(args.run)
    layout = RunLayout(run_dir)
    manifest = load_run_manifest(run_dir)

    if args.lens:
        from slopscope.explorer.builder import lens_latents

        selected = lens_latents(layout.resolve_sae_mode_dir(), layout.discovery_dir, args.lens)
        if not selected:
            raise ValueError(f"No families match --lens {args.lens}. Try a different lens or use review.json.")
        print(f"[audit] {args.lens} · {len(selected):,} latents (one per family)", flush=True)
    else:
        selected = load_approval_allowlist(_review_path(layout, args.approved))
    judge = None
    if args.judge_protocol:
        judge = create_judge_client(
            protocol=args.judge_protocol,
            base_url=args.judge_url,
            model=args.judge_model,
            api_key=args.judge_api_key,
        )
    elif args.judge_url or args.judge_model or args.judge_api_key:
        raise ValueError("Specify --judge-protocol systemone or --judge-protocol openai to enable judging.")

    require_calibration(layout.resolve_sae_mode_dir(), (layer for layer, _ in selected))
    if args.redpen is not None and not args.redpen.is_dir():
        raise FileNotFoundError(f"--redpen expects a local model directory. Could not find {args.redpen}.")
    probe_input = Path(args.probe) if args.probe else None
    probe_act_dir = layout.probe_dir
    probe_groups = None
    if probe_input is not None:
        if probe_input.is_dir() and (probe_input / "manifest.json").is_file():
            probe_act_dir = probe_input.resolve()
        else:
            _compile_and_capture(
                stage_label="capture_probe",
                run_dir=run_dir,
                input_paths=[probe_input],
                compiled_dir=layout.compiled_dir / "probe",
                out_dir=probe_act_dir,
                model_id=args.model or manifest["model_id"],
                source="probe",
                layers=manifest.get("layers"),
                min_words=int(manifest.get("min_words", 3)),
                skip_first=bool(manifest.get("skip_first_token", True)),
                limit=None,
                args=args,
            )
    else:
        probe_act_dir, probe_groups = _default_probe(layout, manifest)

    highlight = None
    gpus = _parse_int_list(args.gpus)
    if gpus:
        from functools import partial

        from slopscope.audit.highlights import add_highlights

        if probe_act_dir.resolve() == layout.activations_dir.resolve():
            source = "target"
        elif probe_act_dir.resolve() == layout.probe_dir.resolve():
            source = "probe"
        else:
            raise ValueError("For external activation directories, omit --gpus or supply the probe JSONL.")
        jobs = layout.compiled_dir / source / "compiled_jobs.jsonl"
        if not jobs.is_file():
            raise FileNotFoundError(f"Highlights need {jobs}. Omit --gpus for an activation-only audit.")
        capture = json.loads((probe_act_dir / "manifest.json").read_text(encoding="utf-8"))
        highlight = partial(
            add_highlights,
            mode_dir=layout.resolve_sae_mode_dir(),
            jobs_path=jobs,
            model=args.model or capture.get("model_id") or manifest["model_id"],
            dtype=args.dtype,
            trust_remote_code=args.trust_remote_code,
            gpus=gpus,
            window_size=args.max_tokens if args.allow_lossy_windowing else None,
            log_dir=run_dir / "logs" / "highlights",
        )

    result = audit_candidate_latents(
        candidates=[{"layer": layer, "latent_id": lid} for layer, lid in selected],
        lens=args.lens,
        probe_act_dir=probe_act_dir,
        probe_groups=probe_groups,
        layout=layout,
        judge=judge,
        redpen_dir=args.redpen,
        out_path=layout.audit_path,
        min_words=int(manifest.get("min_words", 3)),
        min_hi_hits=args.min_hi_hits,
        workers=args.workers,
        layer_chunk_size=args.layer_chunk_size,
        highlight=highlight,
    )
    external_probe = None if probe_groups else str(probe_act_dir.resolve())
    record_stage(run_dir, "audit", {**result["summary"], "probe_act_dir": external_probe})
    print(json.dumps(result["summary"], indent=2))


def _cmd_review(args: argparse.Namespace) -> None:
    from slopscope.explorer.builder import build_explorer
    from slopscope.explorer.ui.serve import serve_explorer

    run_dir = Path(args.run)
    layout = RunLayout(run_dir)
    report = build_explorer(
        layout.sae_dir,
        layout.review_site_dir,
        dedup_dir=layout.discovery_dir,
        audit_path=layout.audit_path,
        highlight_layers=_parse_int_list(args.highlight_layers),
    )
    if layout.manifest_path.is_file():
        record_stage(run_dir, "review_build", {"layers": report["layers"]})
    print(json.dumps(report, indent=2))
    if not args.build_only:
        serve_explorer(layout.review_site_dir, host=args.host, port=args.port, review_out=layout.review_json_path)


def _cmd_build(args: argparse.Namespace) -> None:
    from slopscope.audit.bank import build_audited_bank

    run_dir = Path(args.run)
    layout = RunLayout(run_dir)
    manifest = load_run_manifest(run_dir)

    approved_path = _review_path(layout, args.approved)

    _bank, bank_manifest = build_audited_bank(
        audit_path=layout.audit_path if layout.audit_path.is_file() else None,
        layout=layout,
        out_path=Path(args.out) if args.out else layout.bank_path,
        out_manifest=Path(args.manifest) if args.manifest else layout.bank_manifest_path,
        approved_json=approved_path,
        min_words=int(manifest.get("min_words", 3)),
        min_hi_hits=args.min_hi_hits,
        allow_weak_evidence=args.allow_weak_evidence,
        model_id=manifest.get("model_id"),
        skip_first_token=bool(manifest.get("skip_first_token", True)),
    )
    record_stage(run_dir, "build", bank_manifest["meta"])
    print(json.dumps(bank_manifest["meta"], indent=2))


def _cmd_score(args: argparse.Namespace) -> None:
    if args.serve and (args.input or args.out or args.limit is not None):
        raise ValueError("Remove --serve to use --input, --out or --limit for batch scoring.")
    if not args.serve:
        if args.exclude_latents:
            raise ValueError("--exclude-latents requires --serve.")
        if not args.input or not args.out:
            raise ValueError("Batch scoring requires --input and --out. Use --serve for HTTP scoring.")

    bank_path, model_id = _resolve_bank_and_model(Path(args.target), args.model)
    options = {
        "model_id": model_id,
        "bank_path": bank_path,
        "dtype": args.dtype,
        "device_map": args.device_map,
        "trust_remote_code": args.trust_remote_code,
        "min_words": args.min_words,
        "skip_first_token": False if args.keep_first_token else None,
        "z_cap": args.z_cap,
    }
    if args.serve:
        from slopscope.score.server import serve_frozen_scorer

        serve_frozen_scorer(host=args.host, port=args.port, exclude_latents=args.exclude_latents, **options)
        return

    from slopscope.score.scorer import score_jsonl_with_bank

    summary = score_jsonl_with_bank(
        input_jsonl=Path(args.input), out_jsonl=Path(args.out), limit=args.limit, **options,
    )
    print(json.dumps(summary, indent=2))


def _latent_pairs(raw: str) -> set[tuple[int, int]]:
    pairs = set()
    for part in raw.split(","):
        layer, _, latent = part.strip().removeprefix("L").partition(":")
        if not layer.isdecimal() or not latent.isdecimal():
            raise argparse.ArgumentTypeError("Expected layer:latent pairs, e.g. L18:619,L20:42.")
        pairs.add((int(layer), int(latent)))
    return pairs


def _add_hf_args(p) -> None:
    p.add_argument("--dtype", default="bfloat16", help="Model precision (default bfloat16).")
    p.add_argument("--device-map", default="auto", help="Hugging Face device placement (default auto).")
    p.add_argument("--trust-remote-code", action="store_true", help="Allow code from the model repository.")


def _add_capture_args(p) -> None:
    _add_hf_args(p)
    p.add_argument("--max-tokens", type=int, default=8192, help="Maximum tokens per forward pass (default 8192).")
    p.add_argument("--shard-size", type=int, default=512, help="Target sentences per activation shard.")
    p.add_argument("--allow-lossy-windowing", action="store_true",
                   help="Allow shorter context windows for chats over --max-tokens.")
    p.add_argument("--allow-partial-capture", action="store_true", help="Continue even if some chats fail.")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="slopscope",
        description="Mechanistic slop discovery, auditing, visualization, and scoring for LLMs.",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    # discover
    p_disc = sub.add_parser("discover", help="Capture activations, train Top-K SAEs, and discover trope families.")
    p_disc.add_argument("model", help="HuggingFace model ID or local checkpoint path.")
    p_disc.add_argument("--run", required=True, help="Run directory (stores run.json and stage artifacts).")
    p_disc.add_argument("--force", action="store_true", help="Allow overriding model_id/layers in an existing --run dir.")
    p_disc.add_argument("--input", nargs="+", help="Completed chat JSONL files (id and messages, with assistant replies).")
    p_disc.add_argument(
        "--holdout", type=float, metavar="FRACTION",
        help="Reserve whole groups for the probe (default 0.05 of target sentences, 0 disables).",
    )
    p_disc.add_argument("--reference", nargs="+", help="Optional reference corpus JSONL file(s) for contrast lift.")
    generation = p_disc.add_argument_group("Optional reply generation")
    generation.add_argument("--prompts", default=None, help="Chat JSONL (id and messages ending with a user turn) for --endpoint.")
    generation.add_argument("--endpoint", action="append", default=None, help="OpenAI-compatible vLLM /v1 URL (repeatable).")
    generation.add_argument("--served-model", default=None)
    generation.add_argument("--endpoint-api-key", default=None)
    generation.add_argument("--samples", type=int, default=1)
    generation.add_argument("--temperature", type=float, default=0.9)
    generation.add_argument("--top-p", type=float, default=0.95)
    generation.add_argument("--rollout-max-tokens", type=int, default=2048)
    generation.add_argument("--rollout-workers", type=int, default=16)
    capture = p_disc.add_argument_group("Activation capture")
    capture.add_argument("--layers", default=None, help="Layers to hook (e.g. '21-57' or '20,28,36').")
    capture.add_argument("--gpus", default=None, help="GPU IDs for capture, SAE training and calibration (e.g. 0-7 or 1,3).")
    _add_capture_args(capture)
    capture.add_argument("--min-words", type=int, default=3)
    capture.add_argument("--limit", type=int, default=None)
    capture.add_argument("--keep-first-token", action="store_true")
    training = p_disc.add_argument_group("SAE training and families")
    training.add_argument("--n-latents", type=int, default=2048)
    training.add_argument("--k", type=int, default=16)
    training.add_argument("--epochs", type=int, default=12)
    training.add_argument("--batch-size", type=int, default=2048)
    training.add_argument("--lr", type=float, default=4e-4)
    training.add_argument("--min-fires", type=int, default=20)
    training.add_argument("--min-groups", type=int, default=5)
    training.add_argument("--sae-device", help="Train all SAE layers on this one device instead of the --gpus selection (e.g. cpu or cuda:1).")
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--layer-chunk-size", type=int, default=4, help="Layers loaded at once across SAE workers, with at least one per worker.")
    training.add_argument("--min-shared-merge", type=int, default=3,
                          help="Distinct shared examples for a pair to match across chains (default 3).")
    p_disc.add_argument("--stop-after", choices=("rollout", "capture", "train-sae", "discover"),
                        help="Stop after this stage. The train-sae stage includes calibration.")
    p_disc.set_defaults(func=_cmd_discover)

    # audit
    from slopscope.explorer.lenses import LENSES

    p_aud = sub.add_parser("audit", help="Check an Explorer lens or a saved selection on held-out replies.")
    p_aud.add_argument("run", help="Run directory created by `slopscope discover`.")
    p_aud.add_argument("--probe", help="Override the discovery holdout with completed chat JSONL or an activation directory.")
    source = p_aud.add_mutually_exclusive_group()
    source.add_argument("--lens", choices=list(LENSES), help="Audit one latent per matching family before review.")
    source.add_argument("--approved", help="Saved selection (defaults to <run>/review.json without --lens).")
    p_aud.add_argument(
        "--redpen", type=Path, metavar="PATH",
        help="Compare against dempfi/redpen-slop-11m (local, CC BY-NC 4.0).",
    )
    p_aud.add_argument(
        "--judge-protocol", choices=("systemone", "openai"),
        help="Send examples to a SystemOne noul or OpenAI-compatible chat judge. Off by default.",
    )
    p_aud.add_argument("--judge-url", help="Judge server URL, with or without /v1 (SLOPSCOPE_JUDGE_URL).")
    p_aud.add_argument("--judge-model", help="Served judge model name (SLOPSCOPE_JUDGE_MODEL).")
    p_aud.add_argument("--judge-api-key", help="Bearer token for the judge (SLOPSCOPE_JUDGE_API_KEY).")
    p_aud.add_argument("--min-hi-hits", type=int, default=4,
                        help="Strong hits required to send a feature to the judge (default 4).")
    p_aud.add_argument("--workers", type=int, default=16, help="Concurrent judge requests (default 16).")
    probe = p_aud.add_argument_group("Token highlights and separate probe capture")
    probe.add_argument("--model", help="Override the model path saved in the run.")
    probe.add_argument("--gpus", help="GPU IDs for token highlights and optional --probe JSONL capture.")
    _add_capture_args(probe)
    p_aud.add_argument("--layer-chunk-size", type=int, default=4, help="Layers loaded together (default 4).")
    p_aud.set_defaults(func=_cmd_audit)

    # review
    p_rev = sub.add_parser("review", help="Read latent examples and probe hits, and keep or drop latents (saved to review.json).")
    p_rev.add_argument("run", help="Run directory created by `slopscope discover`.")
    p_rev.add_argument("--host", default="127.0.0.1")
    p_rev.add_argument("--port", type=int, default=8777)
    p_rev.add_argument("--highlight-layers", help="Highlight these layers in Overview, e.g. 21-25,40.")
    p_rev.add_argument("--build-only", action="store_true", help="Write Explorer files without serving them.")
    p_rev.set_defaults(func=_cmd_review)

    # build
    p_bld = sub.add_parser("build", help="Export selected features to a .safetensors bank and JSON manifest.")
    p_bld.add_argument("run", help="Run directory created by `slopscope discover`.")
    p_bld.add_argument("--approved", default=None, help="Saved selection (defaults to <run>/review.json).")
    p_bld.add_argument("--out", help="Bank file (default <run>/bank/bank.safetensors).")
    p_bld.add_argument("--manifest", help="JSON summary (default <run>/bank/manifest.json).")
    p_bld.add_argument("--min-hi-hits", type=int, default=4,
                       help="Minimum strong hits for each audited latent (default 4).")
    p_bld.add_argument("--allow-weak-evidence", action="store_true", help="Skip the minimum hit check.")
    p_bld.set_defaults(func=_cmd_build)

    # score
    p_sc = sub.add_parser("score", help="Score completed chats in a JSONL file or serve an HTTP scorer.")
    p_sc.add_argument("target", help="Run directory or standalone .safetensors bank.")
    batch = p_sc.add_argument_group("Batch scoring")
    batch.add_argument("--input", metavar="JSONL", help="Completed chats to score.")
    batch.add_argument("--out", metavar="JSONL", help="Write scored chats and a sibling .summary.json file.")
    batch.add_argument("--limit", type=int, help="Score only the first N chats.")
    server = p_sc.add_argument_group("HTTP scoring")
    server.add_argument("--serve", action="store_true", help="Serve /health and /score_batch.")
    server.add_argument("--host", default="127.0.0.1", help="Bind address (default 127.0.0.1).")
    server.add_argument("--port", type=int, default=10592, help="Listen port (default 10592).")
    server.add_argument("--exclude-latents", type=_latent_pairs, metavar="LAYER:ID,...",
                        help="Omit these latents from filtered scores, e.g. L18:619,L20:42.")
    model = p_sc.add_argument_group("Model and scoring")
    model.add_argument("--model", help="Override the model ID or path saved with the bank.")
    _add_hf_args(model)
    model.add_argument("--min-words", type=int, help="Override the bank's minimum sentence length.")
    model.add_argument("--keep-first-token", action="store_true", help="Include the reply's opening token.")
    model.add_argument("--z-cap", type=float, default=3.0, help="Severity cap and Huber threshold (default 3).")
    p_sc.set_defaults(func=_cmd_score)

    return ap


def main(argv: Sequence[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (ValueError, FileNotFoundError) as exc:
        if argv is not None:  # Python callers can handle the original exception.
            raise
        parser.exit(2, f"slopscope {args.command}: {exc}\n")


if __name__ == "__main__":
    main()
