#!/usr/bin/env python3
"""
从 gensim FastText 模型（`gensim_fasttext.model`）导出 `embeddings.w2v`

典型用法::

    py -3 scripts/fasttext_export/run_pipeline.py

或仅导出::

    py -3 scripts/fasttext_export/export_word_vectors.py \\
      --model resources/build/gensim_fasttext.model \\
      --lexicon resources/build/export_lexicon.txt \\
      --compact-dir backend/data

写好 `embeddings.w2v` 后可用 `npm run validate:word-vectors`、`npm run test:simulate` 校验。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Iterable, cast

from gensim.models import FastText
import numpy as np


def _normalize_token(tok: str) -> str:
    return tok.strip().lower()


def _read_lexicon_plain(path: Path) -> list[str]:
    """纯文本词表：逐行，支持 ``#`` 注释，保序去重。"""
    tokens: list[str] = []
    seen: set[str] = set()
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        t = line.split("#", 1)[0].strip()
        if not t:
            continue
        n = _normalize_token(t)
        if n not in seen:
            seen.add(n)
            tokens.append(n)
    return tokens


def _tokens_from_existing_word_vectors(path: Path) -> list[str]:
    """从 JSON 的 ``tokenEmbeddings`` 项里提取 token 列表（保序去重）。"""
    raw = json.loads(path.read_text(encoding="utf-8"))
    embeddings = raw.get("tokenEmbeddings")
    if not isinstance(embeddings, list):
        return []
    tokens: list[str] = []
    seen: set[str] = set()
    for row in embeddings:
        if isinstance(row, dict) and isinstance(row.get("token"), str):
            n = _normalize_token(row["token"])
            if n not in seen:
                seen.add(n)
                tokens.append(n)
    return tokens


def _load_engine_embedding_meta(path: Path) -> tuple[int, list[str]]:
    """返回 `(canonicalDim, colorNearestTokens 规范化列表)`；缺省维度 128"""
    if not path.is_file():
        return (128, [])
    raw = json.loads(path.read_text(encoding="utf-8"))
    embedding = raw.get("embedding") or {}
    dim = embedding.get("canonicalDim")
    canonical = int(dim) if isinstance(dim, (int, float)) and dim == int(dim) else 128
    nearest = embedding.get("colorNearestTokens") or []
    palette: list[str] = []
    if isinstance(nearest, list):
        for t in nearest:
            if isinstance(t, str):
                palette.append(_normalize_token(t))
    return canonical, palette


def _merge_unique(order: Iterable[str]) -> list[str]:
    """按遍历顺序去重，全部小写规范化。"""
    seen: set[str] = set()
    out: list[str] = []
    for tok in order:
        n = _normalize_token(tok)
        if not n or n in seen:
            continue
        seen.add(n)
        out.append(n)
    return out


def _load_gensim_fasttext(model_path: Path) -> FastText:
    mp = Path(model_path)
    if not mp.is_file():
        raise SystemExit(f"gensim FastText model not found: {mp}")
    return cast(FastText, FastText.load(str(mp)))


def _embedding_from_lexicon(ft: FastText, tok: str) -> np.ndarray:
    """子词感知查表；对罕见词比纯 word2vec 更稳，行为接近官方 FastText"""
    return np.array(ft.wv.get_vector(tok, norm=False), dtype=np.float64)


def _rounded_vector(vec: np.ndarray, decimals: int) -> list[float]:
    flat = vec.astype(np.float64).tolist()
    if decimals >= 0:
        return [round(float(x), decimals) for x in flat]
    return flat


def write_embeddings_w2v(
    compact_root: Path,
    *,
    canonical_dim: int,
    token_emb: list[dict[str, Any]],
) -> str:
    """写出类 word2vec 文本"""
    compact_root.mkdir(parents=True, exist_ok=True)
    emb_file = compact_root / "embeddings.w2v"

    header = f"{len(token_emb)} {canonical_dim}\n"
    chunks = [header]
    for row in token_emb:
        tok = row["token"]
        vec = row["vector"]
        flat = [str(float(v)) for v in vec]
        chunks.append(f"{tok} " + " ".join(flat) + "\n")
    emb_file.write_text("".join(chunks), encoding="utf-8")

    return str(emb_file)


def export(
    *,
    model_path: Path,
    lexicon_tokens: list[str],
    compact_dir: Path | None,
    legacy_json_out: Path | None,
    canonical_dim: int,
    engine_color_palette: list[str],
    decimals: int,
    strict_lexicon_subset: bool,
) -> dict[str, Any]:
    """对词表取向量，写入 `embeddings.w2v`；可选写出仅含 tokenEmbeddings 的 JSON"""
    ft = _load_gensim_fasttext(model_path)
    model_dim = int(ft.wv.vector_size)
    if model_dim != canonical_dim:
        raise SystemExit(
            f"gensim FastText vector_size is {model_dim} but canonicalDim is {canonical_dim}. "
            f"Retrain with vector_size={canonical_dim} or change engine embedding config."
        )

    token_emb: list[dict[str, Any]] = []
    missing_engine_palette: list[str] = []

    for tok in lexicon_tokens:
        vec = _embedding_from_lexicon(ft, tok)
        token_emb.append({"token": tok, "vector": _rounded_vector(vec, decimals)})

    for p in engine_color_palette:
        if not any(row["token"] == p for row in token_emb):
            missing_engine_palette.append(p)

    if strict_lexicon_subset and missing_engine_palette:
        raise SystemExit(
            "Strict mode: `--lexicon` is missing ENGINE palette tokens: "
            + ", ".join(missing_engine_palette)
        )

    if missing_engine_palette:
        print(
            "[warn] colorNearestTokens not all present in exported tokenEmbeddings: "
            + ", ".join(missing_engine_palette)
            + " (append them to your lexicon and re-run)",
            file=sys.stderr,
        )

    meta: dict[str, Any] = {"token_count": len(token_emb)}

    if compact_dir is not None:
        meta["compact_embeddings_file"] = write_embeddings_w2v(
            Path(compact_dir),
            canonical_dim=canonical_dim,
            token_emb=token_emb,
        )

    if legacy_json_out is not None:
        lp = Path(legacy_json_out)
        lp.parent.mkdir(parents=True, exist_ok=True)
        lp.write_text(
            json.dumps({"tokenEmbeddings": token_emb}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        meta["legacy_json"] = str(lp)

    return meta


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", type=Path, required=True, help="gensim FastText 的 .model 路径")
    p.add_argument("--lexicon", type=Path, help="换行分隔词表，可用 # 注释，词会小写")
    p.add_argument(
        "--lexicon-from-word-vectors",
        type=Path,
        metavar="PATH",
        help="从 JSON 的 tokenEmbeddings 项并集取词",
    )
    p.add_argument(
        "--compact-dir",
        type=Path,
        default=Path("backend/data"),
        help="写入 embeddings.w2v 的目录",
    )
    p.add_argument("--legacy-json", type=Path, default=None, help="可选：写出仅含 tokenEmbeddings 的 JSON")
    p.add_argument(
        "--engine-config",
        type=Path,
        default=Path("backend/config/engine.config.json"),
        help="读取 canonicalDim、colorNearestTokens（默认 backend/config/engine.config.json）",
    )
    p.add_argument("--canonical-dim", type=int, default=None, help="覆盖维度（默认取引擎配置）")
    p.add_argument("--decimals", type=int, default=8, help="写入向量时保留的小数位")
    p.add_argument("--strict", action="store_true", help="词表缺任一 colorNearestToken 则非零退出")
    return p


def main() -> None:
    args = build_arg_parser().parse_args()

    canon_from_cfg, palette = _load_engine_embedding_meta(Path(args.engine_config))

    canonical_dim = int(args.canonical_dim if args.canonical_dim is not None else canon_from_cfg)

    tokens: list[str] = []

    if args.lexicon_from_word_vectors:
        tokens.extend(_tokens_from_existing_word_vectors(Path(args.lexicon_from_word_vectors)))

    if args.lexicon:
        tokens.extend(_read_lexicon_plain(Path(args.lexicon)))

    tokens.extend(palette)

    tokens = _merge_unique(tokens)

    if not tokens:
        raise SystemExit("No tokens resolved — pass `--lexicon` and/or `--lexicon-from-word-vectors`.")

    meta = export(
        model_path=Path(args.model),
        lexicon_tokens=tokens,
        compact_dir=args.compact_dir,
        legacy_json_out=args.legacy_json,
        canonical_dim=canonical_dim,
        engine_color_palette=palette,
        decimals=args.decimals,
        strict_lexicon_subset=bool(args.strict),
    )

    print(json.dumps({"ok": True, **meta}, indent=2))


if __name__ == "__main__":
    main()
