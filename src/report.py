"""
Downloadable case report: one self-contained HTML file per investigated product.

No external assets except the product photo URL (if any) and Google Fonts, so the
file opens in any browser, prints cleanly to PDF, and can be emailed or shared.
"""

from __future__ import annotations

from datetime import datetime
from html import escape

from src.models import PipelineResult

RISK_WORD = {"low": "Cleared · low risk", "medium": "Caution · medium risk",
             "high": "Busted · high risk", "unknown": "Inconclusive"}
RISK_COLOR = {"low": "#2F7A4F", "medium": "#C98A12", "high": "#E5482F", "unknown": "#7A6A5A"}
ADDITIVE_COLOR = {"high": "#E5482F", "moderate": "#EE8100", "limited": "#C98A12",
                  "none": "#2F7A4F", "unknown": "#7A6A5A"}

_NUTRIENTS = [
    ("energy_kcal_100g", "Energy", "kcal"), ("fat_100g", "Fat", "g"),
    ("saturated_fat_100g", "Saturated fat", "g"), ("carbohydrates_100g", "Carbohydrate", "g"),
    ("sugar_100g", "Sugars", "g"), ("fiber_100g", "Fibre", "g"),
    ("protein_100g", "Protein", "g"), ("salt_100g", "Salt", "g"),
]


def _e(value) -> str:
    return escape(str(value if value is not None else ""), quote=True)


def build_report_html(result: PipelineResult, swaps: list[dict] | None = None,
                      profile_name: str = "") -> str:
    prod, ans, hs = result.product, result.analysis, result.health
    if prod is None:
        return "<!DOCTYPE html><html><body><p>No product in this case.</p></body></html>"

    risk = (ans.risk_level if ans else "unknown").lower()
    risk = risk if risk in RISK_WORD else "unknown"
    score = hs.score if hs is not None else None
    score_html = (
        f'<div class="score" style="border-color:{hs.color}"><b>{score}</b><span>/100</span>'
        f'<small style="color:{hs.color}">{_e(hs.label)}</small></div>'
        if score is not None else '<div class="score"><b>?</b><small>Not rated</small></div>'
    )

    breakdown = ""
    if hs is not None and hs.items:
        rows = "".join(
            f'<tr><td>{_e(i.label)}</td><td>{_e(i.detail)}</td>'
            f'<td class="pts {"neg" if i.points < 0 else "pos" if i.points > 0 else ""}">'
            f'{i.points:+d}</td></tr>'
            for i in hs.items
        )
        breakdown = f"<h2>Why it scored {score}</h2><table>{rows}</table>"

    nutr = prod.nutriments or {}
    nut_rows = "".join(
        f"<tr><td>{label}</td><td class='num'>{nutr[key]:g} {unit}</td></tr>"
        for key, label, unit in _NUTRIENTS if key in nutr
    )
    nutrition = (f"<h2>Nutrition per 100 g / 100 ml</h2><table>{nut_rows}</table>"
                 if nut_rows else "<h2>Nutrition</h2><p>No nutrition values on file.</p>")

    additives = ""
    if hs is not None and hs.additives:
        rows = "".join(
            f'<tr><td><span class="tag" style="background:{ADDITIVE_COLOR.get(a["risk"], "#7A6A5A")}">'
            f'{_e(a["code"])}</span></td><td><b>{_e(a["name"])}</b><br><small>{_e(a["function"])}</small></td>'
            f'<td>{_e(a["note"])}</td></tr>'
            for a in hs.additives
        )
        additives = f"<h2>Additives found ({len(hs.additives)})</h2><table>{rows}</table>"

    flags = ", ".join(f.replace("_", " ").replace("contains allergen:", "allergen: ")
                      for f in (ans.flags if ans else [])) or "None"
    contradictions = "".join(f"<li>{_e(c)}</li>" for c in (ans.contradictions if ans else []))
    recs = "".join(f"<li>{_e(r)}</li>" for r in (ans.recommendations if ans else []))

    pm = result.preference_match
    profile_html = ""
    if pm:
        if pm.is_compatible:
            profile_html = f"<h2>Diet check: {_e(pm.profile_name)}</h2><p>✅ No conflicts with this profile.</p>"
        else:
            items = "".join(f"<li>{_e(v)}</li>" for v in pm.violations)
            profile_html = f"<h2>Diet check: {_e(pm.profile_name)}</h2><p>⛔ Not a match:</p><ul>{items}</ul>"

    swaps_html = ""
    if swaps:
        rows = "".join(
            f'<tr><td><b>{_e(s["name"])}</b><br><small>{_e(s.get("brand", ""))}</small></td>'
            f'<td class="num"><b style="color:{s["color"]}">{s["score"]}</b>/100</td>'
            f'<td>{_e(", ".join(s.get("why") or []))}</td></tr>'
            for s in swaps
        )
        swaps_html = f"<h2>Healthier swaps</h2><table>{rows}</table>"

    image = (f'<img class="photo" src="{_e(prod.image_url)}" alt="">'
             if prod.image_url and str(prod.image_url).startswith("http") else "")
    summary = (ans.summary if ans else "").replace("[Limited Data]", "").strip()

    return f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Case file: {_e(prod.name)} · Food Label Detective</title>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,700;9..144,900&family=DM+Sans:wght@400;600;700&display=swap" rel="stylesheet">
<style>
 body{{font-family:'DM Sans',system-ui,sans-serif;background:#FBF4E8;color:#2A1E17;margin:0;padding:24px}}
 .sheet{{max-width:820px;margin:0 auto;background:#FFFDF8;border:2.5px solid #2A1E17;border-radius:18px;
   box-shadow:6px 6px 0 #2A1E17;padding:28px 32px}}
 h1{{font-family:'Fraunces',serif;font-size:2rem;margin:.2rem 0}} h2{{font-family:'Fraunces',serif;
   font-size:1.2rem;margin:1.6rem 0 .5rem;border-bottom:2px solid #2A1E17;padding-bottom:.2rem}}
 .kicker{{font-size:.75rem;letter-spacing:.12em;text-transform:uppercase;color:#E5482F;font-weight:700}}
 .head{{display:flex;gap:20px;align-items:center;flex-wrap:wrap}} .head .meta{{flex:1;min-width:220px}}
 .photo{{width:110px;height:110px;object-fit:contain;background:#fff;border:2px solid #2A1E17;border-radius:12px}}
 .score{{width:118px;height:118px;border-radius:50%;border:8px solid #A8957F;display:flex;flex-direction:column;
   align-items:center;justify-content:center;background:#fff}} .score b{{font-size:2.1rem;line-height:1}}
 .score span{{font-size:.8rem;color:#7A6A5A}} .score small{{font-weight:700;font-size:.8rem}}
 .stamp{{display:inline-block;border:3px solid {RISK_COLOR[risk]};color:{RISK_COLOR[risk]};font-weight:800;
   text-transform:uppercase;letter-spacing:.08em;padding:.25rem .7rem;border-radius:8px;transform:rotate(-3deg);margin-top:.4rem}}
 table{{width:100%;border-collapse:collapse;font-size:.92rem}} td{{padding:.45rem .4rem;border-bottom:1px solid #EADFCB;vertical-align:top}}
 td.num,td.pts{{text-align:right;white-space:nowrap}} .neg{{color:#E5482F;font-weight:700}} .pos{{color:#2F7A4F;font-weight:700}}
 .tag{{color:#fff;font-weight:700;border-radius:6px;padding:.1rem .45rem;font-size:.8rem}}
 .note{{background:#FFF3D6;border:2px solid #2A1E17;border-radius:12px;padding:.8rem 1rem}}
 footer{{margin-top:1.8rem;font-size:.78rem;color:#7A6A5A}}
 @media print{{body{{background:#fff;padding:0}} .sheet{{box-shadow:none}}}}
</style></head><body><div class="sheet">
 <div class="kicker">🔎 Food Label Detective · case file</div>
 <div class="head">{image}<div class="meta"><h1>{_e(prod.name)}</h1>
  <div>{_e(prod.brand)}{' · ' + _e(prod.barcode) if prod.barcode else ''}</div>
  <div class="stamp">{RISK_WORD[risk]}</div></div>{score_html}</div>
 <h2>Detective's notes</h2><div class="note">{_e(summary) or 'No summary.'}</div>
 {breakdown}
 <h2>Red flags</h2><p>{_e(flags)}</p>
 {'<h2>Claims that did not hold up</h2><ul>' + contradictions + '</ul>' if contradictions else ''}
 {profile_html}
 {nutrition}
 {additives}
 {swaps_html}
 {'<h2>What to do</h2><ol>' + recs + '</ol>' if recs else ''}
 {'<h2>Ingredients</h2><p>' + _e(prod.ingredients_text) + '</p>' if prod.ingredients_text else ''}
 <footer>Generated {datetime.now().strftime('%d %b %Y, %H:%M')}{' for ' + _e(profile_name) if profile_name else ''}
 · Data: Open Food Facts (ODbL) · Not medical advice: check allergy information on the pack.</footer>
</div></body></html>"""
