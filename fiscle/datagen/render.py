"""Render Jinja2 document templates to PDF with headless Edge/Chromium (Playwright).

Besides the PDF it returns the CSS-pixel boxes of every labelled value span, which
`labels.py` uses to tag the words that pdfplumber reads back out of the PDF.
"""
from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

from jinja2 import Environment, FileSystemLoader
from playwright.sync_api import sync_playwright

TEMPLATE_DIR = Path(__file__).parent / "templates"
_TITLES = {"PO": "PURCHASE ORDER", "GRN": "GOODS RECEIPT NOTE", "INVOICE": "TAX INVOICE"}
_UNITS = {1: ("case", "piece"), 2: ("CASE", "PCS"), 3: ("Cs", "Pcs"), 4: ("case", "pc"), 5: ("CS", "PC")}
_MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]

_JS_SPANS = """() => [...document.querySelectorAll('[data-field]')].map(e => {
  const r = e.getBoundingClientRect();
  return {field: e.dataset.field, line: e.dataset.line === undefined ? null : +e.dataset.line,
          text: e.textContent.trim(), x0: r.left, y0: r.top + window.scrollY, x1: r.right, y1: r.bottom + window.scrollY};
})"""


def money(x: float) -> str:
    """Indian digit grouping with two decimals, e.g. 1234567.5 -> 12,34,567.50."""
    whole, frac = f"{x:.2f}".split(".")
    head, tail = whole[:-3], whole[-3:]
    if head:
        parts = []
        while len(head) > 2:
            parts.insert(0, head[-2:])
            head = head[:-2]
        if head:
            parts.insert(0, head)
        tail = ",".join(parts) + "," + tail
    return f"{tail}.{frac}"


def _unit_label(unit: str, template: int) -> str:
    case, piece = _UNITS[template]
    return case if unit == "case" else piece


def _date_text(doc: dict) -> str:
    d = date.fromisoformat(doc["date"])
    style = doc["date_style"]
    if style == 0:
        return d.strftime("%d/%m/%Y")
    if style == 1:
        return f"{d.day:02d}-{_MONTHS[d.month - 1]}-{d.year}"
    return d.strftime("%d.%m.%y")


def make_env() -> Environment:
    env = Environment(loader=FileSystemLoader(TEMPLATE_DIR), autoescape=True)
    env.filters.update(money=money, unit_label=_unit_label, doc_title=_TITLES.get, date_text=_date_text)
    return env


class Renderer:
    """Context manager holding one browser for many renders."""

    def __init__(self) -> None:
        self._env = make_env()

    def __enter__(self) -> "Renderer":
        self._pw = sync_playwright().start()
        try:
            self._browser = self._pw.chromium.launch(channel="msedge")
        except Exception:                      # Edge missing: use Playwright's bundled Chromium
            self._browser = self._pw.chromium.launch()
        self._page = self._browser.new_page(viewport={"width": 794, "height": 1123})
        return self

    def __exit__(self, *exc: Any) -> None:
        self._browser.close()
        self._pw.stop()

    def render(self, doc: dict) -> tuple[bytes, list[dict]]:
        """Return (pdf bytes, labelled spans with boxes in PDF points)."""
        html = self._env.get_template(f"t{doc['template']}.html.j2").render(d=doc)
        self._page.set_content(html)
        self._page.emulate_media(media="print")
        spans = self._page.evaluate(_JS_SPANS)
        pdf = self._page.pdf(prefer_css_page_size=True, print_background=True)
        for s in spans:                        # CSS px (96 dpi) -> PDF points (72 dpi)
            for k in ("x0", "y0", "x1", "y1"):
                s[k] *= 0.75
        return pdf, spans
