"""Rapport HTML : texte annoté, entités par type et type de document prédit."""
import html

from .synthetic import ENT_TYPES

COLORS = {"DATE": "#fde68a", "ORG": "#bfdbfe", "MONTANT": "#bbf7d0", "PER": "#fbcfe8"}


def highlight_html(text, entities):
    """Texte avec les entités surlignées (le texte est échappé)."""
    out, pos = [], 0
    for s in entities:
        out.append(html.escape(text[pos:s["start"]]))
        out.append(f'<mark style="background:{COLORS[s["type"]]};padding:1px 4px;border-radius:4px">'
                   f'{html.escape(s["text"])} <b style="font-size:0.7em">{s["type"]}</b></mark>')
        pos = s["end"]
    out.append(html.escape(text[pos:]))
    return "".join(out).replace("\n", "<br>")


def rapport_html(text, result, titre="Rapport d'analyse"):
    """Fragment HTML du rapport pour un résultat de :func:`nlp_document.pipeline.analyse_document`."""
    rows = ""
    for t in ENT_TYPES:
        vals = sorted({s["text"] for s in result["entities"] if s["type"] == t})
        rows += (f'<tr><td style="background:{COLORS[t]};padding:4px 8px"><b>{t}</b></td>'
                 f'<td style="padding:4px 8px">{html.escape(" · ".join(vals)) or "-"}</td></tr>')
    bars = "".join(
        f'<div style="margin:2px 0">{html.escape(c)} <div style="display:inline-block;background:#6366f1;'
        f'height:10px;width:{int(p * 250)}px;vertical-align:middle"></div> {p:.1%}</div>'
        for c, p in result["probas"].items())
    return f'''<div style="font-family:sans-serif;max-width:850px;border:1px solid #ddd;border-radius:8px;padding:16px">
  <h3 style="margin-top:0">{html.escape(titre)}</h3>
  <p><b>Type de document prédit :</b> <span style="font-size:1.2em;color:#4338ca">{html.escape(result["type"])}</span></p>
  {bars}
  <h4>Entités extraites</h4><table style="border-collapse:collapse">{rows}</table>
  <h4>Texte annoté</h4><div style="line-height:1.9">{highlight_html(text, result["entities"])}</div></div>'''


def rapport_page(text, result, titre="Rapport d'analyse"):
    """Page HTML complète, prête à être enregistrée dans un fichier."""
    return (f"<!DOCTYPE html><html lang='fr'><head><meta charset='utf-8'><title>{html.escape(titre)}</title>"
            f"</head><body>{rapport_html(text, result, titre)}</body></html>")
