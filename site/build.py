#!/usr/bin/env python3
"""Zero-dependency static docsite builder for eutactic.

Compiles canonical repository Markdown in `docs/*.md` into Lattice-themed HTML
under `site/dist/docs/`, copies landing page + assets, builds `search-index.json`,
and optionally mounts a Trunk WebGPU build into `site/dist/app/`.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
DOCS_DIR = ROOT / "docs"

# Ordered navigation groups: (group_title, [(source_md_name, slug, nav_title, short_desc)])
NAV_GROUPS = [
    (
        "Core Guides",
        [
            (
                "PHYSICS.md",
                "physics",
                "Real-Time Atomistic Physics",
                "Phases 1–4, Trust Contract, Δ-NN pair LUTs, 6-DOF DLM, modal elasticity & fluids.",
            ),
            (
                "BENCHMARKS.md",
                "benchmarks",
                "Head-to-Head Benchmarks",
                "Reproducible scorecard vs. LAMMPS CH.airebo, ORB-v3 + PBE-D3(BJ), UMA & SAMSON Web: hybrid-DFT barriers, µs/atom, 6-DOF bearings, EFIRE001 & 828 KB raw / 564 KB gzipped footprint.",
            ),
            (
                "NEURAL_SOLVERS.md",
                "neural-solvers",
                "Neural Δ-Solvers & Training",
                "Two-scale ACE-MLP architecture, ORB-v3 + PBE-D3(BJ) & AIREBO training pipelines, single-well constraints & verification gates.",
            ),
            (
                "DENOISER.md",
                "denoiser",
                "WGSL Path-Tracer Denoiser",
                "Compact 79.7 KB f16 WebGPU U-Net denoiser, G-buffer demodulation, live path-traced viewport & opt-out controls.",
            ),
            (
                "CAVITY_AO.md",
                "cavity-ao",
                "Learned Multi-Bounce Cavity AO",
                "2.58 KB WebGPU directional cavity-AO shader + live 64³ multi-scale GPU density grid for dynamic moving contact shadows.",
            ),
            (
                "FIRE_WARMSTART.md",
                "fire-warmstart",
                "Neural FIRE Warm-Starter",
                "13.55 KB O(3)-equivariant SPD Hessian-Laplacian preconditioner, EFIRE001 codec, opt-out controls & self-supervised MLX training.",
            ),
            (
                "POLAR_CHARGES.md",
                "polar-charges",
                "Polar Surface Physics (DFT)",
                "15.02 KB PBE/def2-SVP DFT-trained O(3)-invariant bond-transfer partial charges, Surface Charge lens & opt-out controls.",
            ),
            (
                "REACTIVE_MECHANOSYNTH.md",
                "reactive-mechanosynth",
                "Offline Reactive Mechanosynthesis NN",
                "180.6 KB topology-free ZBL + 1-hop ACE-MLP (C, H, Ge) distilled from UKS ωB97M-D3(BJ) hybrid DFT (2.5× better radical barriers than ORB-v3) with embedded Spectral Mahalanobis OOD guard for offline & WebGPU DCB6Ge/GeH₃ strokes and M12 Factory verification.",
            ),
            (
                "CHEMICAL_YIELD.md",
                "chemical-yield",
                "Chemical Yield & Side-Reaction Risk (DFM/CAM)",
                "36.06 KB O(3)-invariant hybrid-DFT-trained advisory chemical yield predictor with embedded Spectral Mahalanobis OOD guard upgrading Atomic DFM heatmaps & CAM build-order ranking.",
            ),
            (
                "DESIGN_SWEEP_SURROGATE.md",
                "design-sweep-surrogate",
                "Design-Sweep GP Surrogate & Bayes Opt",
                "0 KB runtime pure-Rust ARD Matérn-5/2 Gaussian Process, 2D trade-space previews, Constrained Expected Improvement & eutactic sweep CLI.",
            ),
            (
                "RECIPES.md",
                "recipes",
                "Declarative Recipes",
                "Schema v1 for .eutactic.toml parts, mates, drives, modal elasticity & fluid zones.",
            ),
            (
                "CLI_AND_INTEROP.md",
                "cli-and-interop",
                "CLI & Production Interop",
                "Headless eutactic CLI, LAMMPS/SAMSON exports, relaxed round-trip & steric PDKs.",
            ),
        ],
    ),
    (
        "Architecture & Specs",
        [
            (
                "M1_SPEC.md",
                "m1-spec",
                "Kernel & Impostor Spec",
                "64-byte Atom IR, analytic crystal clipping, passivation, Atomic DRC & impostors.",
            ),
            (
                "MLIP_ADAPTER.md",
                "mlip-adapter",
                "MLIP HTTP/JSON Adapter",
                "Localhost protocol for MACE / ORB / UMA reactive sub-box coupling.",
            ),
            (
                "UI_DESIGN_SYSTEM.md",
                "ui-design-system",
                "Lattice UI Design System",
                "Optical-bench palette, lumina-ui invariants, and layout verification gates.",
            ),
            (
                "ROADMAP.md",
                "roadmap",
                "Roadmap & Hardware Ceilings",
                "Completed M1–M12 & Physics Parity milestones, workstation limits, and non-goals.",
            ),
            (
                "PRIOR_ART_AUDIT.md",
                "prior-art-audit",
                "Prior-Art Audit",
                "Architectural lessons from atomCAD, NanoEngineer-1, and SAMSON.",
            ),
        ],
    ),
]

MD_TO_SLUG = {
    src: slug for _, items in NAV_GROUPS for (src, slug, _, _) in items
}
ORDERED_PAGES = [item for _, items in NAV_GROUPS for item in items]


def slugify(text: str) -> str:
    plain = re.sub(r"`([^`]*)`", r"\1", text)
    plain = re.sub(r"\*\*([^*]+)\*\*", r"\1", plain)
    plain = re.sub(r"\*([^*]+)\*", r"\1", plain)
    plain = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", plain)
    plain = re.sub(r"<[^>]+>", "", plain)
    s = re.sub(r"[^a-z0-9]+", "-", plain.lower()).strip("-")
    return s or "section"


def strip_md(text: str) -> str:
    t = re.sub(r"`([^`]*)`", r"\1", text)
    t = re.sub(r"\*\*([^*]+)\*\*", r"\1", t)
    t = re.sub(r"\*([^*]+)\*", r"\1", t)
    t = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", t)
    t = re.sub(r"\$\$?([^$]+)\$\$?", r"\1", t)
    return re.sub(r"\s+", " ", t).strip()


def rewrite_href(url: str) -> str:
    if url.startswith(("http://", "https://", "mailto:", "#")):
        return url
    # Handle internal doc links like `PHYSICS.md#anchor` or `docs/RECIPES.md`
    base, frag = (url.split("#", 1) + [""])[:2]
    clean = base.removeprefix("./").removeprefix("docs/")
    if clean in MD_TO_SLUG:
        out = f"./{MD_TO_SLUG[clean]}.html"
        return f"{out}#{frag}" if frag else out
    if clean.startswith("assets/"):
        return f"../{clean}"
    if clean in ("AGENTS.md", "LICENSE-MIT", "LICENSE-APACHE", "THIRD_PARTY_NOTICES.md") or clean.startswith(("examples/", "training/", "crates/")):
        return f"https://github.com/fenwyk/eutactic/blob/main/{clean}"
    return url


def render_inline(raw: str) -> str:
    # Protect inline code & KaTeX math spans before HTML escaping / formatting.
    tokens: list[str] = []

    def stash(html_str: str) -> str:
        idx = len(tokens)
        tokens.append(html_str)
        return f"\x00T{idx}\x00"

    # Inline code: `...`
    s = re.sub(
        r"`([^`]+)`",
        lambda m: stash(f"<code>{html.escape(m.group(1))}</code>"),
        raw,
    )
    # Display or inline LaTeX math: $$...$$ or $...$
    s = re.sub(
        r"\$\$(.+?)\$\$",
        lambda m: stash(f"\\[{html.escape(m.group(1))}\\]"),
        s,
    )
    s = re.sub(
        r"(?<!\\)\$([^$\n]+?)(?<!\\)\$",
        lambda m: stash(f"\\({html.escape(m.group(1))}\\)"),
        s,
    )

    # Images: ![alt](src)
    def repl_img(m: re.Match[str]) -> str:
        alt = html.escape(m.group(1))
        src = html.escape(rewrite_href(m.group(2).strip()))
        return stash(f'<img src="{src}" alt="{alt}" loading="lazy" />')

    s = re.sub(r"!\[([^\]]*)\]\(([^)]+)\)", repl_img, s)

    # Links: [label](href)
    def repl_link(m: re.Match[str]) -> str:
        label = render_inline(m.group(1))
        href = rewrite_href(m.group(2).strip())
        extra = ' target="_blank" rel="noopener"' if href.startswith(("http://", "https://")) else ""
        return stash(f'<a href="{html.escape(href)}"{extra}>{label}</a>')

    s = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", repl_link, s)

    s = html.escape(s)
    # Restore unescaped backslash-escaped characters like \|
    s = s.replace(r"\|", "|")
    # Bold + italic
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<em>\1</em>", s)

    for idx, val in enumerate(tokens):
        s = s.replace(f"\x00T{idx}\x00", val)
    return s


def split_table_row(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|"):
        s = s[:-1]
    # Split on unescaped pipes
    return [c.strip() for c in re.split(r"(?<!\\)\|", s)]


def is_table_sep(line: str) -> bool:
    s = line.strip()
    if "|" not in s:
        return False
    cells = split_table_row(s)
    return bool(cells) and all(re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) for c in cells)


def render_markdown(md: str) -> tuple[str, list[tuple[int, str, str]], list[tuple[str, str, str]]]:
    """Returns (html_body, toc_headings[(level, id, title)], search_chunks[(heading_id, heading_title, excerpt)])."""
    lines = md.splitlines()
    out: list[str] = []
    toc: list[tuple[int, str, str]] = []
    seen_ids: dict[str, int] = {}
    search_chunks: list[tuple[str, str, str]] = []
    cur_heading_id = ""
    cur_heading_title = ""
    cur_text_buf: list[str] = []

    def flush_search() -> None:
        if cur_heading_title and cur_text_buf:
            excerpt = " ".join(cur_text_buf)[:180].strip()
            search_chunks.append((cur_heading_id, cur_heading_title, excerpt))

    i = 0
    n = len(lines)
    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        # Fenced code blocks
        if stripped.startswith("```"):
            lang = stripped[3:].strip() or "text"
            code_lines: list[str] = []
            i += 1
            while i < n and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1  # consume closing fence
            code_html = html.escape("\n".join(code_lines))
            out.append(
                f'<div class="code-block"><div class="code-head"><span>{html.escape(lang)}</span>'
                f'<button type="button" class="copy-btn" aria-label="Copy {html.escape(lang)} snippet">Copy</button></div>'
                f'<pre><code class="language-{html.escape(lang)}">{code_html}</code></pre></div>'
            )
            continue

        # Multi-line display math block $$ ... $$
        if stripped == "$$":
            math_lines: list[str] = []
            i += 1
            while i < n and lines[i].strip() != "$$":
                math_lines.append(lines[i])
                i += 1
            i += 1
            body = html.escape("\n".join(math_lines))
            out.append(f'<div class="math-block">\\[\n{body}\n\\]</div>')
            continue

        # Horizontal rule
        if re.fullmatch(r"[-*_]{3,}", stripped):
            out.append("<hr />")
            i += 1
            continue

        # Headings (h1-h6)
        hm = re.match(r"^(#{1,6})\s+(.*)$", line)
        if hm:
            flush_search()
            cur_text_buf = []
            level = len(hm.group(1))
            raw_title = hm.group(2).strip()
            base_id = slugify(raw_title)
            count = seen_ids.get(base_id, 0)
            seen_ids[base_id] = count + 1
            hid = base_id if count == 0 else f"{base_id}-{count}"
            plain_title = strip_md(raw_title)
            if level in (2, 3):
                toc.append((level, hid, plain_title))
            cur_heading_id = hid
            cur_heading_title = plain_title
            out.append(f'<h{level} id="{hid}">{render_inline(raw_title)}</h{level}>')
            i += 1
            continue

        # Blockquote
        if stripped.startswith(">"):
            bq_lines: list[str] = []
            while i < n and lines[i].strip().startswith(">"):
                bq_lines.append(re.sub(r"^>\s?", "", lines[i].strip()))
                i += 1
            inner_html = "<p>" + " ".join(render_inline(l) for l in bq_lines if l) + "</p>"
            out.append(f"<blockquote>{inner_html}</blockquote>")
            cur_text_buf.append(strip_md(" ".join(bq_lines)))
            continue

        # GFM Table
        if "|" in line and i + 1 < n and is_table_sep(lines[i + 1]):
            headers = split_table_row(line)
            aligns_raw = split_table_row(lines[i + 1])
            aligns: list[str] = []
            for a in aligns_raw:
                if a.startswith(":") and a.endswith(":"):
                    aligns.append("center")
                elif a.endswith(":"):
                    aligns.append("right")
                else:
                    aligns.append("left")
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip() and "|" in lines[i]:
                rows.append(split_table_row(lines[i]))
                i += 1
            thead = "".join(
                f'<th style="text-align:{aligns[c] if c < len(aligns) else "left"}">{render_inline(h)}</th>'
                for c, h in enumerate(headers)
            )
            tbody_rows: list[str] = []
            for r in rows:
                tds = "".join(
                    f'<td style="text-align:{aligns[c] if c < len(aligns) else "left"}">{render_inline(cell)}</td>'
                    for c, cell in enumerate(r)
                )
                tbody_rows.append(f"<tr>{tds}</tr>")
                cur_text_buf.append(strip_md(" ".join(r)))
            out.append(
                f'<div class="table-wrap tabular"><table><thead><tr>{thead}</tr></thead>'
                f'<tbody>{"".join(tbody_rows)}</tbody></table></div>'
            )
            continue

        # Unordered or ordered list (supports nested 2-space/4-space items cleanly)
        if re.match(r"^(\s*)([-*+]|\d+\.)\s+", line):
            ordered = bool(re.match(r"^\s*\d+\.\s+", line))
            tag = "ol" if ordered else "ul"
            items: list[str] = []
            while i < n and lines[i].strip():
                lm = re.match(r"^(\s*)([-*+]|\d+\.)\s+(.*)$", lines[i])
                if lm:
                    items.append(lm.group(3).strip())
                    i += 1
                elif lines[i].startswith(("  ", "\t")) and items:
                    items[-1] += " " + lines[i].strip()
                    i += 1
                else:
                    break
            li_html = "".join(f"<li>{render_inline(it)}</li>" for it in items)
            out.append(f"<{tag}>{li_html}</{tag}>")
            cur_text_buf.append(strip_md(" ".join(items)))
            continue

        # Paragraph
        para_lines: list[str] = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "```", ">", "$$"))
            and not re.match(r"^(\s*)([-*+]|\d+\.)\s+", lines[i])
            and not re.fullmatch(r"[-*_]{3,}", lines[i].strip())
            and not ("|" in lines[i] and i + 1 < n and is_table_sep(lines[i + 1]))
        ):
            para_lines.append(lines[i].strip())
            i += 1
        para_text = " ".join(para_lines)
        cur_text_buf.append(strip_md(para_text))
        out.append(f"<p>{render_inline(para_text)}</p>")

    flush_search()
    return "\n".join(out), toc, search_chunks


def render_doc_page(
    slug: str,
    title: str,
    desc: str,
    body_html: str,
    toc: list[tuple[int, str, str]],
    prev_page: tuple[str, str, str, str] | None,
    next_page: tuple[str, str, str, str] | None,
) -> str:
    sidebar_parts: list[str] = []
    for group_title, items in NAV_GROUPS:
        links = "".join(
            '<a class="sidebar-link'
            + (' active" aria-current="page"' if s == slug else '"')
            + f' href="./{s}.html">{html.escape(t)}</a>'
            for (_, s, t, _) in items
        )
        sidebar_parts.append(
            f'<div class="sidebar-group"><div class="sidebar-group-title">{html.escape(group_title)}</div>{links}</div>'
        )
    sidebar_html = "\n".join(sidebar_parts)

    toc_items = "".join(
        f'<li><a class="toc-h{lvl}" href="#{hid}">{html.escape(htitle)}</a></li>'
        for (lvl, hid, htitle) in toc
    )

    pager_html = ""
    if prev_page or next_page:
        prev_card = (
            f'<a class="pager-card prev" href="./{prev_page[1]}.html">'
            f'<span class="pager-label">← Previous</span>'
            f'<span class="pager-title">{html.escape(prev_page[2])}</span></a>'
            if prev_page
            else "<div></div>"
        )
        next_card = (
            f'<a class="pager-card next" href="./{next_page[1]}.html">'
            f'<span class="pager-label">Next →</span>'
            f'<span class="pager-title">{html.escape(next_page[2])}</span></a>'
            if next_page
            else "<div></div>"
        )
        pager_html = f'<nav class="doc-pager" aria-label="Pagination">{prev_card}{next_card}</nav>'

    def nav_active(target: str) -> str:
        return ' class="active" aria-current="page"' if slug == target else ""

    return f"""<!DOCTYPE html>
<html lang="en" data-theme="dark" data-base="../">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)} — eutactic Docs</title>
  <meta name="description" content="{html.escape(desc)}" />
  <link rel="icon" type="image/svg+xml" href="../favicon.svg" />
  <link rel="stylesheet" href="../style.css" />
  <link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css" crossorigin="anonymous" />
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js" crossorigin="anonymous"></script>
  <script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js" crossorigin="anonymous"
    onload="renderMathInElement(document.body, {{delimiters:[{{left:'\\\\[',right:'\\\\]',display:true}},{{left:'\\\\(',right:'\\\\)',display:false}}],throwOnError:false}});"></script>
</head>
<body>
  <a class="skip-link" href="#main-content">Skip to main content</a>
  <header class="topbar">
    <div class="topbar-inner">
      <button type="button" class="icon-btn mobile-menu-btn" id="mobile-menu-btn" aria-label="Toggle navigation" aria-expanded="false" aria-controls="docs-sidebar">Menu</button>
      <a class="brand" href="../">
        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">
          <polygon points="12 2 21 7 21 17 12 22 3 17 3 7 12 2" stroke="#38C6D4" />
          <line x1="12" y1="2" x2="12" y2="22" stroke="#38C6D4" stroke-opacity="0.7" />
          <line x1="3" y1="7" x2="21" y2="17" stroke="#38C6D4" stroke-opacity="0.55" />
          <line x1="21" y1="7" x2="3" y2="17" stroke="#38C6D4" stroke-opacity="0.55" />
        </svg>
        <span>eutactic</span>
      </a>
      <nav class="nav-links" aria-label="Primary">
        <a href="./physics.html"{nav_active("physics")}>Physics</a>
        <a href="./recipes.html"{nav_active("recipes")}>Recipes</a>
        <a href="./cli-and-interop.html"{nav_active("cli-and-interop")}>CLI &amp; Interop</a>
        <a href="./m1-spec.html"{nav_active("m1-spec")}>Architecture</a>
        <a href="./roadmap.html"{nav_active("roadmap")}>Roadmap</a>
      </nav>
      <div class="topbar-spacer"></div>
      <div class="topbar-actions">
        <button type="button" class="icon-btn" id="search-open-btn" aria-label="Search documentation">
          <span>Search</span><kbd>⌘K</kbd>
        </button>
        <button type="button" class="icon-btn" id="theme-toggle-btn">Light</button>
        <a class="icon-btn" href="https://github.com/fenwyk/eutactic" target="_blank" rel="noopener">GitHub<span class="sr-only"> (opens in a new tab)</span></a>
        <a class="btn btn-primary btn-sm" href="../app/">Launch WebGPU App →</a>
      </div>
    </div>
  </header>

  <div class="docs-shell">
    <aside class="docs-sidebar" id="docs-sidebar" aria-label="Documentation navigation">
      {sidebar_html}
    </aside>
    <main class="docs-main" id="main-content" tabindex="-1">
      <article class="prose">
        {body_html}
      </article>
      {pager_html}
    </main>
    <aside class="docs-toc" aria-label="On this page">
      <div class="toc-title">On This Page</div>
      <ul class="toc-list">
        {toc_items}
      </ul>
    </aside>
  </div>

  <div class="search-backdrop" id="search-backdrop" role="dialog" aria-modal="true" aria-label="Search documentation" aria-hidden="true">
    <div class="search-modal">
      <div class="search-input-row">
        <label class="sr-only" for="search-input">Search documentation</label>
        <input type="search" id="search-input" placeholder="Search physics, recipes, CLI, LAMMPS, fluids…" autocomplete="off" />
        <kbd aria-hidden="true">Esc</kbd>
      </div>
      <div id="search-status" class="sr-only" role="status" aria-live="polite"></div>
      <div class="search-results" id="search-results"></div>
    </div>
  </div>
  <div id="site-live-region" class="sr-only" role="status" aria-live="polite"></div>

  <script src="../site.js"></script>
</body>
</html>
"""


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the eutactic static landing & docs site.")
    parser.add_argument("--out", type=Path, default=SITE_DIR / "dist", help="Output directory")
    parser.add_argument("--web-dist", type=Path, default=None, help="Optional Trunk web/dist directory to copy into <out>/app/")
    args = parser.parse_args()

    out_dir: Path = args.out.resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "docs").mkdir(parents=True, exist_ok=True)

    # Copy landing page & static files
    for fname in ("index.html", "gift.html", "style.css", "site.js", "favicon.svg"):
        shutil.copy2(SITE_DIR / fname, out_dir / fname)

    # Copy shared visual assets from docs/assets/
    assets_src = DOCS_DIR / "assets"
    if assets_src.exists():
        shutil.copytree(assets_src, out_dir / "assets")

    # Build Markdown documentation pages + search index
    search_index: list[dict[str, str]] = []
    for idx, (src_name, slug, title, desc) in enumerate(ORDERED_PAGES):
        md_path = DOCS_DIR / src_name
        if not md_path.exists():
            raise FileNotFoundError(f"Missing doc source: {md_path}")
        body_html, toc, chunks = render_markdown(md_path.read_text(encoding="utf-8"))
        prev_page = ORDERED_PAGES[idx - 1] if idx > 0 else None
        next_page = ORDERED_PAGES[idx + 1] if idx + 1 < len(ORDERED_PAGES) else None
        page_html = render_doc_page(slug, title, desc, body_html, toc, prev_page, next_page)
        (out_dir / "docs" / f"{slug}.html").write_text(page_html, encoding="utf-8")

        search_index.append(
            {
                "title": title,
                "section": "Guide",
                "href": f"docs/{slug}.html",
                "excerpt": desc,
            }
        )
        for hid, htitle, excerpt in chunks:
            if htitle.lower() == title.lower():
                continue
            search_index.append(
                {
                    "title": htitle,
                    "section": title,
                    "href": f"docs/{slug}.html#{hid}",
                    "excerpt": excerpt,
                }
            )

    # Redirect /docs/ -> /docs/physics.html
    (out_dir / "docs" / "index.html").write_text(
        '<!DOCTYPE html><meta charset="utf-8"><meta http-equiv="refresh" content="0;url=./physics.html"><a href="./physics.html">Physics Docs</a>',
        encoding="utf-8",
    )

    (out_dir / "search-index.json").write_text(
        json.dumps(search_index, ensure_ascii=False), encoding="utf-8"
    )

    # Mount Trunk WebGPU workbench at /app/ if provided
    app_out = out_dir / "app"
    if args.web_dist and args.web_dist.exists():
        shutil.copytree(args.web_dist, app_out)
    else:
        app_out.mkdir(parents=True, exist_ok=True)
        (app_out / "index.html").write_text(
            '<!DOCTYPE html><html lang="en"><meta charset="utf-8"><title>eutactic WebGPU Workbench</title>'
            '<body style="background:#0B0F14;color:#E6EDF3;font-family:system-ui;padding:48px;max-width:620px;margin:auto;">'
            '<h1>WebGPU Workbench (Local Build Required)</h1>'
            '<p>Run <code>(cd web &amp;&amp; trunk build --release --public-url ./)</code> and re-run '
            '<code>python3 site/build.py --web-dist web/dist</code> to bundle the WASM app into <code>/app/</code>.</p>'
            '<p><a href="../" style="color:#38C6D4;">← Back to Overview</a></p></body></html>',
            encoding="utf-8",
        )

    (out_dir / ".nojekyll").write_text("", encoding="utf-8")
    print(f"Built eutactic docsite ({len(ORDERED_PAGES)} docs, {len(search_index)} search entries) -> {out_dir}")


if __name__ == "__main__":
    main()
