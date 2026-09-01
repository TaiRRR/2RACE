from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
import zipfile
from pathlib import Path
from typing import Any

import requests
from pypdf import PdfReader

ROOT = Path("paper_bundle")
DIST = Path("dist")
CACHE = Path("paper_cache")

SECTIONS: list[dict[str, Any]] = [
    {
        "folder": "04_Single-Agent_MBRL_Foundations",
        "zip": "Section_04_Single-Agent_MBRL_Foundations.zip",
        "title_cn": "第四部分：单智能体 Model-Based RL / 世界模型基础论文",
        "papers": [
            {
                "num": "01",
                "short": "PETS",
                "title": "Deep Reinforcement Learning in a Handful of Trials using Probabilistic Dynamics Models",
                "venue": "NeurIPS 2018",
                "key": "arxiv-1805.12114",
                "urls": ["https://arxiv.org/pdf/1805.12114.pdf", "https://export.arxiv.org/pdf/1805.12114.pdf"],
            },
            {
                "num": "02",
                "short": "PlaNet",
                "title": "Learning Latent Dynamics for Planning from Pixels",
                "venue": "ICML 2019",
                "key": "arxiv-1811.04551",
                "urls": ["https://arxiv.org/pdf/1811.04551.pdf", "https://export.arxiv.org/pdf/1811.04551.pdf"],
            },
            {
                "num": "03",
                "short": "MBPO",
                "title": "When to Trust Your Model: Model-Based Policy Optimization",
                "venue": "NeurIPS 2019",
                "key": "arxiv-1906.08253",
                "urls": ["https://arxiv.org/pdf/1906.08253.pdf", "https://export.arxiv.org/pdf/1906.08253.pdf"],
            },
            {
                "num": "04",
                "short": "Dreamer",
                "title": "Dream to Control: Learning Behaviors by Latent Imagination",
                "venue": "ICLR 2020",
                "key": "arxiv-1912.01603",
                "urls": ["https://arxiv.org/pdf/1912.01603.pdf", "https://export.arxiv.org/pdf/1912.01603.pdf"],
            },
            {
                "num": "05",
                "short": "MuZero",
                "title": "Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model",
                "venue": "Nature 2020",
                "key": "arxiv-1911.08265",
                "urls": ["https://arxiv.org/pdf/1911.08265.pdf", "https://export.arxiv.org/pdf/1911.08265.pdf"],
            },
            {
                "num": "06",
                "short": "DreamerV3",
                "title": "Mastering Diverse Domains through World Models",
                "venue": "2023",
                "key": "arxiv-2301.04104",
                "urls": ["https://arxiv.org/pdf/2301.04104.pdf", "https://export.arxiv.org/pdf/2301.04104.pdf"],
            },
            {
                "num": "07",
                "short": "M2AC",
                "title": "Trust the Model When It Is Confident: Masked Model-based Actor-Critic",
                "venue": "NeurIPS 2020",
                "key": "arxiv-2010.04893",
                "urls": ["https://arxiv.org/pdf/2010.04893.pdf", "https://export.arxiv.org/pdf/2010.04893.pdf"],
            },
        ],
    },
    {
        "folder": "05_Model-Based_MARL_Foundations",
        "zip": "Section_05_Model-Based_MARL_Foundations.zip",
        "title_cn": "第五部分：Model-Based MARL 基础必读论文",
        "papers": [
            {
                "num": "01",
                "short": "AORPO",
                "title": "Model-based Multi-agent Policy Optimization with Adaptive Opponent-wise Rollouts",
                "venue": "IJCAI 2021",
                "key": "arxiv-2105.03363",
                "urls": ["https://arxiv.org/pdf/2105.03363.pdf", "https://export.arxiv.org/pdf/2105.03363.pdf"],
            },
            {
                "num": "02A",
                "short": "MAMBPO",
                "title": "MAMBPO: Sample-efficient Multi-robot Reinforcement Learning using Learned World Models",
                "venue": "IROS 2021",
                "key": "arxiv-2103.03662",
                "urls": ["https://arxiv.org/pdf/2103.03662.pdf", "https://export.arxiv.org/pdf/2103.03662.pdf"],
            },
            {
                "num": "02B",
                "short": "Cooperative_Prioritized_Sweeping",
                "title": "Model-Based Multi-Agent Reinforcement Learning with Cooperative Prioritized Sweeping",
                "venue": "2020 preprint",
                "key": "arxiv-2001.07527",
                "urls": ["https://arxiv.org/pdf/2001.07527.pdf", "https://export.arxiv.org/pdf/2001.07527.pdf"],
            },
            {
                "num": "03",
                "short": "MAMBA",
                "title": "Scalable Multi-Agent Model-Based Reinforcement Learning",
                "venue": "AAMAS 2022",
                "key": "arxiv-2205.15023",
                "urls": ["https://arxiv.org/pdf/2205.15023.pdf", "https://export.arxiv.org/pdf/2205.15023.pdf"],
            },
            {
                "num": "04",
                "short": "MBVD",
                "title": "Mingling Foresight with Imagination: Model-Based Cooperative Multi-Agent Reinforcement Learning",
                "venue": "NeurIPS 2022",
                "key": "arxiv-2204.09418",
                "urls": ["https://arxiv.org/pdf/2204.09418.pdf", "https://export.arxiv.org/pdf/2204.09418.pdf"],
            },
            {
                "num": "05",
                "short": "MBOM",
                "title": "Model-Based Opponent Modeling",
                "venue": "NeurIPS 2022",
                "key": "arxiv-2108.01843",
                "urls": ["https://arxiv.org/pdf/2108.01843.pdf", "https://export.arxiv.org/pdf/2108.01843.pdf"],
            },
            {
                "num": "06",
                "short": "MAG",
                "title": "Models as Agents: Optimizing Multi-Step Predictions of Interactive Local Models in Model-Based Multi-Agent Reinforcement Learning",
                "venue": "AAAI 2023",
                "key": "arxiv-2303.17984",
                "urls": ["https://arxiv.org/pdf/2303.17984.pdf", "https://export.arxiv.org/pdf/2303.17984.pdf"],
            },
            {
                "num": "07",
                "short": "MABL",
                "title": "MABL: Bi-Level Latent-Variable World Model for Sample-Efficient Multi-Agent Reinforcement Learning",
                "venue": "AAMAS 2024",
                "key": "arxiv-2304.06011",
                "urls": ["https://arxiv.org/pdf/2304.06011.pdf", "https://export.arxiv.org/pdf/2304.06011.pdf"],
            },
            {
                "num": "08",
                "short": "MAZero",
                "title": "Efficient Multi-Agent Reinforcement Learning by Planning",
                "venue": "ICLR 2024",
                "key": "arxiv-2405.11778",
                "urls": ["https://arxiv.org/pdf/2405.11778.pdf", "https://export.arxiv.org/pdf/2405.11778.pdf", "https://openreview.net/pdf?id=CpnKq3UJwp"],
            },
        ],
    },
    {
        "folder": "06_Recent_Code-Available_Model-Based_MARL_Papers",
        "zip": "Section_06_Recent_Code-Available_Model-Based_MARL_Papers.zip",
        "title_cn": "第六部分：近三年有公开代码、可继续拓展的论文",
        "papers": [
            {
                "num": "01",
                "short": "Model-Based_Sparse_Communication",
                "title": "Model-Based Sparse Communication in Multi-Agent Reinforcement Learning",
                "venue": "AAMAS 2023",
                "key": "aamas2023-p439",
                "urls": ["https://www.ifaamas.org/Proceedings/aamas2023/pdfs/p439.pdf", "https://dspace.library.uu.nl/bitstream/handle/1874/428765/Model_based_sparse_communication_in_multi_agent_reinforcement_learning.pdf"],
                "code": "https://github.com/shan0126/Model-Based-Communication",
            },
            {
                "num": "02",
                "short": "MAZero",
                "title": "Efficient Multi-Agent Reinforcement Learning by Planning",
                "venue": "ICLR 2024",
                "key": "arxiv-2405.11778",
                "urls": ["https://arxiv.org/pdf/2405.11778.pdf", "https://export.arxiv.org/pdf/2405.11778.pdf", "https://openreview.net/pdf?id=CpnKq3UJwp"],
                "code": "https://github.com/liuqh16/MAZero",
            },
            {
                "num": "03",
                "short": "MOMA-PPO",
                "title": "A Model-Based Solution to the Offline Multi-Agent Reinforcement Learning Coordination Problem",
                "venue": "AAMAS 2024",
                "key": "arxiv-2305.17198",
                "urls": ["https://arxiv.org/pdf/2305.17198.pdf", "https://export.arxiv.org/pdf/2305.17198.pdf"],
                "code": "https://github.com/PBarde/moma-ppo",
            },
            {
                "num": "04",
                "short": "MACD",
                "title": "Aligning Credit for Multi-Agent Cooperation via Model-based Counterfactual Imagination",
                "venue": "AAMAS 2024",
                "key": "aamas2024-p281",
                "urls": ["https://www.ifaamas.org/Proceedings/aamas2024/pdfs/p281.pdf", "https://dl.acm.org/doi/pdf/10.5555/3635637.3662876"],
                "code": "https://github.com/James0618/MACD",
            },
            {
                "num": "05",
                "short": "COMBO",
                "title": "COMBO: Compositional World Models for Embodied Multi-Agent Cooperation",
                "venue": "ICLR 2025",
                "key": "arxiv-2404.10775",
                "urls": ["https://arxiv.org/pdf/2404.10775.pdf", "https://export.arxiv.org/pdf/2404.10775.pdf"],
                "code": "https://github.com/UMass-Embodied-AGI/COMBO",
            },
            {
                "num": "06",
                "short": "MARIE",
                "title": "Decentralized Transformers with Centralized Aggregation are Sample-Efficient Multi-Agent World Models",
                "venue": "TMLR 2025",
                "key": "arxiv-2406.15836",
                "urls": ["https://arxiv.org/pdf/2406.15836.pdf", "https://export.arxiv.org/pdf/2406.15836.pdf", "https://openreview.net/pdf?id=4E0lCxBD0U"],
                "code": "https://github.com/breez3young/MARIE",
            },
            {
                "num": "07",
                "short": "DIMA",
                "title": "Revisiting Multi-Agent World Modeling from a Diffusion-Inspired Perspective",
                "venue": "NeurIPS 2025",
                "key": "arxiv-2505.20922",
                "urls": ["https://arxiv.org/pdf/2505.20922.pdf", "https://export.arxiv.org/pdf/2505.20922.pdf"],
                "code": "https://github.com/breez3young/DIMA",
            },
            {
                "num": "08",
                "short": "M3W",
                "title": "Learning and Planning Multi-Agent Tasks via an MoE-based World Model",
                "venue": "NeurIPS 2025",
                "key": "openreview-fi24ry0BX5",
                "urls": ["https://openreview.net/pdf?id=fi24ry0BX5", "https://openreview.net/attachment?id=fi24ry0BX5&name=pdf"],
                "code": "https://github.com/zhaozijie2022/m3w-marl",
            },
            {
                "num": "09",
                "short": "SeqWM",
                "title": "Empowering Multi-Robot Cooperation via Sequential World Models",
                "venue": "ICLR 2026",
                "key": "arxiv-2509.13095",
                "urls": ["https://arxiv.org/pdf/2509.13095.pdf", "https://export.arxiv.org/pdf/2509.13095.pdf", "https://openreview.net/pdf?id=IvUM6UwYCJ"],
                "code": "https://github.com/zhaozijie2022/seqwm",
            },
            {
                "num": "10",
                "short": "DMAWM",
                "title": "Learning Disentangled Multi-Agent World Model for Decentralized Control",
                "venue": "ICML 2026",
                "key": "openreview-nYyfpPubnW",
                "urls": ["https://openreview.net/pdf?id=nYyfpPubnW", "https://openreview.net/attachment?id=nYyfpPubnW&name=pdf"],
                "code": "https://github.com/DiXue98/DMAWM",
            },
        ],
    },
]


def safe_name(text: str) -> str:
    allowed = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_.")
    value = "_".join(text.replace(":", " ").replace("/", " ").split())
    return "".join(ch if ch in allowed else "_" for ch in value)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_pdf(path: Path) -> int:
    if path.stat().st_size < 10_000:
        raise ValueError(f"file too small: {path.stat().st_size} bytes")
    with path.open("rb") as f:
        head = f.read(1024)
    if b"%PDF" not in head:
        raise ValueError(f"not a PDF; first bytes={head[:120]!r}")
    reader = PdfReader(str(path), strict=False)
    pages = len(reader.pages)
    if pages < 1:
        raise ValueError("PDF has no pages")
    return pages


def download_to_cache(paper: dict[str, Any]) -> tuple[Path, str, int]:
    CACHE.mkdir(parents=True, exist_ok=True)
    cached = CACHE / f"{safe_name(paper['key'])}.pdf"
    if cached.exists():
        return cached, "cache", validate_pdf(cached)

    headers = {
        "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/124 Safari/537.36 research-paper-archiver/1.0",
        "Accept": "application/pdf,text/html;q=0.9,*/*;q=0.8",
    }
    errors: list[str] = []
    for url in paper["urls"]:
        for attempt in range(1, 4):
            tmp = cached.with_suffix(".part")
            try:
                print(f"Downloading {paper['short']} from {url} (attempt {attempt})", flush=True)
                with requests.get(url, headers=headers, stream=True, timeout=(30, 240), allow_redirects=True) as response:
                    response.raise_for_status()
                    with tmp.open("wb") as f:
                        for chunk in response.iter_content(chunk_size=1024 * 1024):
                            if chunk:
                                f.write(chunk)
                pages = validate_pdf(tmp)
                tmp.replace(cached)
                time.sleep(1.0)
                return cached, url, pages
            except Exception as exc:  # noqa: BLE001
                errors.append(f"{url} attempt {attempt}: {type(exc).__name__}: {exc}")
                tmp.unlink(missing_ok=True)
                time.sleep(2.0 * attempt)
    raise RuntimeError("\n".join(errors))


def write_readme(records: list[dict[str, Any]]) -> None:
    lines = [
        "# Model-Based MARL 论文原文合集",
        "",
        "本资料包严格按前一轮回答的第四、第五、第六部分分组。相同论文若同时属于不同部分，会在对应文件夹中各保留一份，便于按阅读路线使用。",
        "",
        "## 两处书目更正",
        "",
        "1. 之前第五部分 5.2 把两篇不同论文的标题混在了一起。本资料包分别收录：MAMBPO，以及 Model-Based Multi-Agent Reinforcement Learning with Cooperative Prioritized Sweeping。",
        "2. 之前第五部分 5.6 对 MAG 的标题表述不准确。MAG 的正式题目是 Models as Agents: Optimizing Multi-Step Predictions of Interactive Local Models in Model-Based Multi-Agent Reinforcement Learning。",
        "",
        "## 文件校验",
        "",
        "所有 PDF 均已检查 PDF 文件头，并使用 pypdf 成功解析页数。SHA-256、页数、文件大小和实际下载源见 manifest.csv。",
        "",
    ]
    for section in SECTIONS:
        lines.extend([f"## {section['title_cn']}", ""])
        for paper in section["papers"]:
            matching = next(r for r in records if r["section"] == section["folder"] and r["number"] == paper["num"])
            lines.append(f"- {paper['num']}. **{paper['short']}** — {paper['title']} ({paper['venue']})；{matching['pages']} 页")
        lines.append("")
    (ROOT / "README_CN.md").write_text("\n".join(lines), encoding="utf-8")


def zip_path(source: Path, target: Path, include_root: bool = True) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(target, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        if source.is_dir():
            base = source.parent if include_root else source
            for path in sorted(source.rglob("*")):
                if path.is_file():
                    zf.write(path, path.relative_to(base))
        else:
            zf.write(source, source.name)


def main() -> None:
    shutil.rmtree(ROOT, ignore_errors=True)
    shutil.rmtree(DIST, ignore_errors=True)
    ROOT.mkdir(parents=True)
    DIST.mkdir(parents=True)

    records: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []

    for section in SECTIONS:
        folder = ROOT / section["folder"]
        folder.mkdir(parents=True, exist_ok=True)
        for paper in section["papers"]:
            filename = f"{paper['num']}_{safe_name(paper['short'])}_{safe_name(paper['title'])}.pdf"
            destination = folder / filename
            try:
                cached, source_used, pages = download_to_cache(paper)
                shutil.copy2(cached, destination)
                record = {
                    "section": section["folder"],
                    "number": paper["num"],
                    "short_name": paper["short"],
                    "title": paper["title"],
                    "venue": paper["venue"],
                    "filename": filename,
                    "pages": pages,
                    "bytes": destination.stat().st_size,
                    "sha256": sha256_file(destination),
                    "source_used": source_used,
                    "code_url": paper.get("code", ""),
                }
                records.append(record)
                print(f"OK: {destination} ({pages} pages, {record['bytes']} bytes)", flush=True)
            except Exception as exc:  # noqa: BLE001
                failure = {
                    "section": section["folder"],
                    "paper": paper["title"],
                    "error": str(exc),
                }
                failures.append(failure)
                print(f"FAILED: {failure}", flush=True)

    fieldnames = [
        "section",
        "number",
        "short_name",
        "title",
        "venue",
        "filename",
        "pages",
        "bytes",
        "sha256",
        "source_used",
        "code_url",
    ]
    with (ROOT / "manifest.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    report = {
        "expected_entries": sum(len(s["papers"]) for s in SECTIONS),
        "successful_entries": len(records),
        "failures": failures,
    }
    (ROOT / "download_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if failures:
        raise SystemExit(f"{len(failures)} paper downloads failed; see paper_bundle/download_report.json")

    write_readme(records)

    for section in SECTIONS:
        zip_path(ROOT / section["folder"], DIST / section["zip"], include_root=True)

    with zipfile.ZipFile(DIST / "Model-Based_MARL_Paper_Collection_All.zip", "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for path in sorted(ROOT.rglob("*")):
            if path.is_file():
                zf.write(path, path.relative_to(ROOT.parent))

    for extra in ["README_CN.md", "manifest.csv", "download_report.json"]:
        shutil.copy2(ROOT / extra, DIST / extra)

    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)
    for path in sorted(DIST.iterdir()):
        print(f"ARTIFACT: {path} {path.stat().st_size} bytes", flush=True)


if __name__ == "__main__":
    main()
