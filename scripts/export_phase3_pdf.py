#!/usr/bin/env python
"""Task 4: Export reports/final/XView_Audit_Report.md to A4 PDF via headless Chromium.

Converts Markdown + inline HTML figure rows into print-styled HTML (written to
reports/final/_render.html temporarily or removed cleanly after rendering) and
invokes Chrome/Edge --headless --print-to-pdf to build XView_Audit_Report.pdf.
"""
from __future__ import annotations

import html
import re
import subprocess
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
_FINAL = _REPO / "reports" / "final"
_MD_PATH = _FINAL / "XView_Audit_Report.md"
_HTML_PATH = _FINAL / "_xview_audit_render.html"
_PDF_PATH = _FINAL / "XView_Audit_Report.pdf"

_BROWSERS = [
    Path(r"C:\Program Files\Google\Chrome\Application\chrome.exe"),
    Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"),
]


def _inline_md(text: str) -> str:
    # Extract inline code spans first so inner symbols are preserved verbatim
    code_tokens: list[str] = []

    def _save_code(m: re.Match[str]) -> str:
        code_tokens.append(f"<code>{html.escape(m.group(1))}</code>")
        return f"\x00CODE{len(code_tokens) - 1}\x00"

    text = re.sub(r"`([^`]+)`", _save_code, text)

    # Convert markdown links [label](href)
    def _link(m: re.Match[str]) -> str:
        label = m.group(1)
        href = html.escape(m.group(2), quote=True)
        return f'<a href="{href}">{label}</a>'

    text = html.escape(text, quote=False)
    # Restore links after escaping plain text (escape only href; run link pattern on escaped label)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", _link, text)
    # Bold & italic
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)

    for idx, tok in enumerate(code_tokens):
        text = text.replace(f"\x00CODE{idx}\x00", tok)
    return text


def _split_table_row(line: str) -> list[str]:
    stripped = line.strip()
    if stripped.startswith("|"):
        stripped = stripped[1:]
    if stripped.endswith("|") and not stripped.endswith("\\|"):
        stripped = stripped[:-1]
    cells: list[str] = []
    cur: list[str] = []
    in_code = False
    i = 0
    while i < len(stripped):
        ch = stripped[i]
        if ch == "\\" and i + 1 < len(stripped) and stripped[i + 1] == "|":
            cur.append("|")
            i += 2
            continue
        if ch == "`":
            in_code = not in_code
            cur.append(ch)
        elif ch == "|" and not in_code:
            cells.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
        i += 1
    cells.append("".join(cur).strip())
    return cells


def _is_sep_row(line: str) -> bool:
    cells = _split_table_row(line)
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", c) for c in cells)


def _alignments(sep_line: str) -> list[str]:
    out = []
    for c in _split_table_row(sep_line):
        if c.startswith(":") and c.endswith(":"):
            out.append("center")
        elif c.endswith(":"):
            out.append("right")
        else:
            out.append("left")
    return out


def md_to_html_body(md_text: str) -> str:
    lines = md_text.splitlines()
    out: list[str] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            i += 1
            continue

        if stripped == "---":
            out.append("<hr />")
            i += 1
            continue

        # Pass through raw HTML blocks (<div class="fig-row"> ... </div>)
        if stripped.startswith("<div"):
            depth = stripped.count("<div") - stripped.count("</div>")
            buf = [line]
            i += 1
            while i < n and depth > 0:
                buf.append(lines[i])
                depth += lines[i].count("<div") - lines[i].count("</div>")
                i += 1
            out.append("\n".join(buf))
            continue

        # Headings
        hm = re.match(r"^(#{1,4})\s+(.*)$", stripped)
        if hm:
            lvl = len(hm.group(1))
            out.append(f"<h{lvl}>{_inline_md(hm.group(2))}</h{lvl}>")
            i += 1
            continue

        # Markdown pipe table
        if stripped.startswith("|") and i + 1 < n and _is_sep_row(lines[i + 1]):
            headers = _split_table_row(line)
            aligns = _alignments(lines[i + 1])
            i += 2
            rows: list[list[str]] = []
            while i < n and lines[i].strip().startswith("|"):
                rows.append(_split_table_row(lines[i]))
                i += 1

            tbl = ['<div class="tbl-wrap"><table><thead><tr>']
            for idx, h in enumerate(headers):
                al = aligns[idx] if idx < len(aligns) else "left"
                cls = "num-col" if al == "right" else "txt-col"
                tbl.append(f'<th class="{cls}" style="text-align:{al}">{_inline_md(h)}</th>')
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for idx, cell in enumerate(r):
                    al = aligns[idx] if idx < len(aligns) else "left"
                    cls = "num-col" if al == "right" else "txt-col"
                    tbl.append(f'<td class="{cls}" style="text-align:{al}">{_inline_md(cell)}</td>')
                tbl.append("</tr>")
            tbl.append("</tbody></table></div>")
            out.append("".join(tbl))
            continue

        # Ordered list
        if re.match(r"^\d+\.\s+", stripped):
            items: list[str] = []
            while i < n and re.match(r"^\d+\.\s+", lines[i].strip()):
                item_txt = re.sub(r"^\d+\.\s+", "", lines[i].strip())
                items.append(f"<li>{_inline_md(item_txt)}</li>")
                i += 1
            out.append(f"<ol>{''.join(items)}</ol>")
            continue

        # Unordered list
        if stripped.startswith("- "):
            items = []
            while i < n and lines[i].strip().startswith("- "):
                items.append(f"<li>{_inline_md(lines[i].strip()[2:])}</li>")
                i += 1
            out.append(f"<ul>{''.join(items)}</ul>")
            continue

        # Paragraph
        p_lines = [stripped]
        i += 1
        while (
            i < n
            and lines[i].strip()
            and not lines[i].strip().startswith(("#", "|", "- ", "<div", "---"))
            and not re.match(r"^\d+\.\s+", lines[i].strip())
        ):
            p_lines.append(lines[i].strip())
            i += 1
        out.append(f"<p>{_inline_md(' '.join(p_lines))}</p>")

    return "\n".join(out)


_CSS = """
@page {
  size: A4 portrait;
  margin: 8.5mm 10.5mm 8.5mm 10.5mm;
}
* { box-sizing: border-box; }
body {
  font-family: "Segoe UI", Arial, Helvetica, sans-serif;
  font-size: 8.6pt;
  line-height: 1.32;
  color: #1a1f29;
  margin: 0;
  padding: 0;
}
h1 {
  font-size: 13.5pt;
  margin: 0 0 3px 0;
  color: #0f172a;
  border-bottom: 1.5px solid #1e3a5f;
  padding-bottom: 3px;
}
h2 {
  font-size: 10.6pt;
  margin: 9px 0 4px 0;
  color: #1e3a5f;
  border-bottom: 0.75px solid #cbd5e1;
  padding-bottom: 2px;
  break-after: avoid;
}
h3 {
  font-size: 9.3pt;
  margin: 7px 0 3px 0;
  color: #0f172a;
  break-after: avoid;
}
p { margin: 3px 0 5px 0; }
hr { border: none; border-top: 0.5px solid #e2e8f0; margin: 6px 0; }
ol, ul { margin: 3px 0 5px 0; padding-left: 16px; }
li { margin-bottom: 2.5px; }
code {
  font-family: "Cascadia Mono", Consolas, monospace;
  font-size: 7.6pt;
  background: #f1f5f9;
  padding: 0.5px 2px;
  border-radius: 2px;
  color: #0f172a;
}
a { color: #1d4ed8; text-decoration: none; }
.tbl-wrap {
  width: 100%;
  margin: 4px 0 6px 0;
  break-inside: avoid;
}
table {
  width: 100%;
  border-collapse: collapse;
  table-layout: auto;
  font-size: 7.35pt;
  line-height: 1.24;
}
th, td {
  border: 0.6px solid #cbd5e1;
  padding: 2.5px 4px;
  vertical-align: top;
  overflow-wrap: break-word;
  word-break: normal;
}
th.num-col, td.num-col {
  white-space: nowrap;
}
th.num-col {
  white-space: normal;
}
th {
  background: #f1f5f9;
  font-weight: 600;
  color: #0f172a;
}
tr:nth-child(even) td { background: #fafafa; }
.fig-row {
  display: flex;
  gap: 8px;
  justify-content: space-between;
  align-items: stretch;
  margin: 5px 0 7px 0;
  break-inside: avoid;
}
.fig-row.single {
  justify-content: center;
}
.fig-row.single .fig-box {
  flex: 0 1 56%;
}
.fig-box {
  flex: 1 1 0;
  min-width: 0;
  border: 0.6px solid #cbd5e1;
  border-radius: 3px;
  padding: 2.5px 5px;
  background: #ffffff;
  text-align: center;
}
.fig-box img {
  max-width: 100%;
  max-height: 168px;
  width: auto;
  height: auto;
  display: block;
  margin: 0 auto 2px auto;
}
.fig-row.single .fig-box img {
  max-height: 156px;
}
.cap {
  font-size: 7.3pt;
  line-height: 1.22;
  color: #334155;
  text-align: left;
}
"""


def main() -> None:
    md_text = _MD_PATH.read_text(encoding="utf-8")
    body = md_to_html_body(md_text)
    full_html = (
        "<!DOCTYPE html><html lang='en'><head><meta charset='utf-8'/>"
        "<title>X-View Audit Report</title>"
        f"<style>{_CSS}</style></head><body>{body}</body></html>"
    )
    _HTML_PATH.write_text(full_html, encoding="utf-8")

    browser = next((b for b in _BROWSERS if b.exists()), None)
    if browser is None:
        sys.exit("ERROR: Neither chrome.exe nor msedge.exe found.")

    cmd = [
        str(browser),
        "--headless",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={_PDF_PATH}",
        _HTML_PATH.resolve().as_uri(),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        if _HTML_PATH.exists():
            _HTML_PATH.unlink()
    except OSError:
        pass
    if res.returncode != 0 or not _PDF_PATH.exists():
        print(res.stdout)
        print(res.stderr)
        sys.exit(f"ERROR: Browser PDF export failed (rc={res.returncode})")
    print(f"Exported {_PDF_PATH} ({_PDF_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
