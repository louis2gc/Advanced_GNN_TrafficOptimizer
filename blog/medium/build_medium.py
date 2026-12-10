"""Build a Medium-ready version of blog/blog.md.

Medium renders neither LaTeX, markdown tables nor in-page anchor links, and it only keeps images it can fetch.
This script:
  1. renders every display equation ($$...$$) and every markdown table to a transparent PNG in blog/medium/img/,
  2. rewrites inline math ($...$) as Unicode text,
  3. turns in-page anchor links into plain text,
  4. writes blog/medium/blog_medium.md and, with pandoc, blog/medium/blog_medium.html.

Open the HTML in a browser, select all, and paste into the Medium editor: headings, bold, links, lists, code blocks
and quotes carry over. Images are carried over only if Medium can download them, so either pass
--image-base with a public URL (e.g. the raw GitHub path of blog/, after pushing) or drag the PNGs in by hand.

  python blog/medium/build_medium.py
  python blog/medium/build_medium.py --image-base https://raw.githubusercontent.com/<user>/<repo>/main/blog
"""
import argparse
import re
import shutil
import subprocess
import textwrap
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

BLOG = Path(__file__).resolve().parents[1]
OUT = BLOG / "medium"
IMG = OUT / "img"
INK, INK2, RULE = "#0b0b0b", "#52514e", "#c3c2b7"
SANS = ["Arial", "Helvetica", "DejaVu Sans"]
MONO = ["Menlo", "DejaVu Sans Mono"]
DPI = 200

# ------------------------------------------------------------------ equations
# matplotlib mathtext has no \operatorname, \Big or \! : the blog's LaTeX is translated here, one entry per $$ block
# in order of appearance. A new or edited equation needs a matching entry (the build stops if the count differs).
EQUATIONS = [
    [r"$\alpha_{ji} = \mathrm{softmax}_{j \in \mathcal{N}(i)}\left(\frac{(W_q\, h_i)^{\top}\, W_k\,[h_j \,\|\, e_{ji}]}{\sqrt{d_k}}\right)$",
     r"$m_i = \sum_{j \in \mathcal{N}(i)} \alpha_{ji}\; W_v\,[h_j \,\|\, e_{ji}]$"],
    [r"$h_i^{(k+1)} = \mathrm{LayerNorm}\left(h_i^{(k)} + \mathrm{ReLU}\left(W_s\, h_i^{(k)} + m_i^{\mathrm{fwd}} + m_i^{\mathrm{rev}}\right)\right)$"],
    [r"$r_t = -\,\frac{W^{\mathrm{fleet}}_t + \lambda\, W^{\mathrm{bg}}_t}{N \cdot 5\ \mathrm{s}}$"],
]


def render_equation(lines, path):
    fig = plt.figure(figsize=(8, 0.9 * len(lines) + 0.3))
    for k, line in enumerate(lines):
        fig.text(0.5, 1 - (k + 0.55) / len(lines), line, ha="center", va="center", fontsize=21, color=INK,
                 math_fontfamily="cm")
    fig.savefig(path, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.12)
    plt.close(fig)


# ------------------------------------------------------------------ tables
WRAP = 34                                    # characters per line before a cell wraps


def parse_cell(raw):
    """Cell -> list of (line, weight, family). `code` cells use a monospace font; **bold** spans are bold.
    A cell that starts with a bold span puts that span on its own line(s)."""
    raw = raw.strip()
    m = re.match(r"\*\*(.+?)\*\*\s*(.*)", raw)
    parts = [(m.group(1), "bold"), (m.group(2), "normal")] if m else [(raw, "normal")]
    out = []
    for text, weight in parts:
        if not text:
            continue
        if text.startswith("**") and text.endswith("**"):
            text, weight = text[2:-2], "bold"
        family = MONO if text.startswith("`") else SANS
        text = text.replace("`", "").replace("**", "")
        for line in textwrap.wrap(text, WRAP) or [""]:
            out.append((line, weight, family))
    return out


def render_table(rows, path, header_rule=True):
    cells = [[parse_cell(c) for c in r] for r in rows]
    ncol = len(rows[0])
    fig = plt.figure(figsize=(10, 4))
    r = fig.canvas.get_renderer()
    fs = 13

    def size(line, weight, family):
        t = fig.text(0, 0, line or " ", fontsize=fs, fontweight=weight, family=family)
        bb = t.get_window_extent(r)
        t.remove()
        return bb.width, bb.height

    line_h = size("Ag", "normal", SANS)[1] * 1.45
    widths = [max(size(*ln)[0] for row in cells for ln in row[c]) for c in range(ncol)]
    padx, pady = 18, 10
    col_x = [0]
    for w in widths:
        col_x.append(col_x[-1] + w + 2 * padx)
    row_h = [max(len(c) for c in row) * line_h + 2 * pady for row in cells]
    W, H = col_x[-1], sum(row_h)
    fig.set_size_inches(W / fig.dpi, H / fig.dpi)
    y = H
    for i, row in enumerate(cells):
        top = y
        for c, cell in enumerate(row):
            for k, (line, weight, family) in enumerate(cell):
                x = col_x[c] + padx if c == 0 else col_x[c] + padx + (widths[c] - size(line, weight, family)[0]) / 2
                if ncol == 2:                # text-heavy table: left-align everything
                    x = col_x[c] + padx
                fig.text(x / W, (top - pady - (k + 0.78) * line_h) / H, line, fontsize=fs,
                         fontweight="bold" if i == 0 else weight, family=family, color=INK2 if i == 0 else INK)
        y -= row_h[i]
        lw = 1.4 if (i == 0 and header_rule) else 0.6
        fig.add_artist(plt.Line2D([0, 1], [y / H, y / H], color=RULE, lw=lw))
    fig.add_artist(plt.Line2D([0, 1], [1 - 0.5 / H, 1 - 0.5 / H], color=RULE, lw=1.4))
    fig.savefig(path, dpi=DPI, transparent=True, bbox_inches="tight", pad_inches=0.08)
    plt.close(fig)


# ------------------------------------------------------------------ inline math -> Unicode
INLINE = {
    r"h_i^{(0)}": "hᵢ⁽⁰⁾", r"e_{ji}": "eⱼᵢ", r"K_e e": "Kₑ·e", r"V_e e": "Vₑ·e",
    r"K_e = V_e": "Kₑ = Vₑ", r"V_e = K_e": "Vₑ = Kₑ", r"N \cdot 5\text{ s}": "N · 5 s", r"N = 45": "N = 45", "W": "W",
}


def inline_math(m):
    tex = m.group(1)
    if tex not in INLINE:
        raise SystemExit(f"no Unicode rendering for inline math ${tex}$: add it to INLINE")
    return INLINE[tex]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image-base", default=None,
                    help="public URL of the blog/ folder, so Medium can fetch the images when you paste")
    a = ap.parse_args()
    md = (BLOG / "blog.md").read_text()
    if IMG.exists():
        shutil.rmtree(IMG)
    IMG.mkdir(parents=True)

    # display equations
    blocks = re.findall(r"\$\$\n(.*?)\n\$\$", md, flags=re.S)
    if len(blocks) != len(EQUATIONS):
        raise SystemExit(f"blog.md has {len(blocks)} display equations, EQUATIONS has {len(EQUATIONS)}")
    for k, lines in enumerate(EQUATIONS, 1):
        render_equation(lines, IMG / f"eq{k}.png")
    it = iter(range(1, len(EQUATIONS) + 1))
    md = re.sub(r"\$\$\n.*?\n\$\$", lambda m: f"![](medium/img/eq{next(it)}.png)", md, flags=re.S)

    # tables
    n = 0

    def table(m):
        nonlocal n
        n += 1
        lines = [l for l in m.group(0).strip().split("\n") if not re.match(r"^\|[\s:|-]+\|$", l)]
        rows = [[c for c in l.strip().strip("|").split("|")] for l in lines]
        render_table(rows, IMG / f"table{n}.png")
        return f"![](medium/img/table{n}.png)\n"
    md = re.sub(r"(?:^\|.*\|[ \t]*\n)+", table, md, flags=re.M)

    md = re.sub(r"(?<![\\$])\$([^$\n]+?)\$", inline_math, md)                    # inline math
    md = re.sub(r"\[([^\]]+)\]\(#[^)]+\)", r"\1", md)                             # anchor links -> text

    # image + italic caption line -> one figure, so Medium gets a real caption (pandoc implicit_figures)
    md = re.sub(r"!\[[^\]]*\]\(([^)]+)\)\n\*(Figure [^\n]+)\*\n", lambda m: f"![{m.group(2)}]({m.group(1)})\n", md)
    base = (a.image_base.rstrip("/") + "/") if a.image_base else "../"
    md = re.sub(r"!\[([^\]]*)\]\((?!https?://)([^)]+)\)", lambda m: f"![{m.group(1)}]({base}{m.group(2)})", md)
    (OUT / "blog_medium.md").write_text(md)
    print("wrote", (OUT / "blog_medium.md").relative_to(BLOG.parent), f"({len(EQUATIONS)} equations, {n} tables)")

    if shutil.which("pandoc"):
        css = OUT / "medium.css"
        css.write_text("body{max-width:720px;margin:40px auto;font-family:Georgia,serif;font-size:20px;line-height:1.6}"
                       "img{max-width:100%}figcaption{font-size:15px;color:#666;text-align:center}"
                       "pre{background:#f2f2f2;padding:12px;overflow-x:auto;font-size:15px}")
        subprocess.run(["pandoc", str(OUT / "blog_medium.md"), "-f", "markdown-tex_math_dollars", "-t", "html5", "--standalone",
                        "--metadata", "title=Blog (Medium copy)", "--css", "medium.css",
                        "-o", str(OUT / "blog_medium.html")], check=True)
        print("wrote", (OUT / "blog_medium.html").relative_to(BLOG.parent))


if __name__ == "__main__":
    main()
