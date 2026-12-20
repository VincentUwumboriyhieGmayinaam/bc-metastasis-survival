"""
STAGE 11e - inject native monochrome Word shapes (11b) into the docx built by 11c, replacing the
@@SHAPE:key@@ placeholder paragraphs. Output: outputs/stage11/manuscript_breast_cancer_metastasis.docx
"""
import importlib.util, re, zipfile
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
S11 = ROOT / "outputs" / "stage11"
spec = importlib.util.spec_from_file_location("ws", ROOT / "scripts" / "11b_word_shapes.py")
ws = importlib.util.module_from_spec(spec); spec.loader.exec_module(ws)

df = pd.read_csv(ROOT / "data" / "clean" / "bc_model.csv")
counts = []
for g, lab in [("HR+/HER2-", "HR+/HER2\u2212"), ("HER2+", "HER2+"), ("Triple negative", "Triple negative")]:
    d = df[df.subtype == g]
    counts.append((lab, dict(n=len(d), ev=int(d.event_metastasis.sum()), dm=int((d.event_cr == 1).sum()),
                             cd=int((d.event_cr == 2).sum()),
                             m60=int(((d.event_metastasis == 1) & (d.time_months == 60)).sum()),
                             cens=int((d.event_metastasis == 0).sum()))))
xml = {"conceptual": ws.conceptual(), "analytic": ws.analytic()[0], "flow": ws.flow(counts)}


def wrap(run):
    inner = run[len("<w:r>"):-len("</w:r>")]
    return (f'<w:r><mc:AlternateContent><mc:Choice Requires="wpg">{inner}</mc:Choice>'
            f'<mc:Fallback/></mc:AlternateContent></w:r>')


src, dst = S11 / "manuscript_draft_noshapes.docx", S11 / "manuscript_breast_cancer_metastasis.docx"
zin = zipfile.ZipFile(src)
doc = zin.read("word/document.xml").decode()
for key, run in xml.items():
    pat = re.compile(r"<w:p>(?:(?!<w:p>).)*?@@SHAPE:" + key + r"@@.*?</w:p>", re.S)
    m = pat.search(doc)
    assert m, key
    doc = (doc[:m.start()] + '<w:p><w:pPr><w:keepNext/><w:spacing w:before="0" w:after="0"/><w:jc w:val="center"/></w:pPr>'
           + wrap(run) + "</w:p>" + doc[m.end():])
assert "@@SHAPE" not in doc


def fix_spacing(x):
    """Make every line-spacing value explicitly proportional (lineRule=auto) so inline
    drawings and pictures keep their full height in Word and LibreOffice."""
    def f(m):
        t = m.group(0)
        if "w:lineRule" in t:
            return t
        if "w:line=" not in t:
            t = t.replace("<w:spacing", '<w:spacing w:line="240"', 1)
        return t.replace("<w:spacing", '<w:spacing w:lineRule="auto"', 1)
    x = re.sub(r"<w:highlightCs\b[^>]*/>", "", x)  # docx-js emits this non-schema element
    return re.sub(r"<w:spacing\b[^>]*/>", f, x)


doc = fix_spacing(doc)
spec = importlib.util.spec_from_file_location("cx", ROOT / "scripts" / "11g_captions_crossrefs.py")
cx = importlib.util.module_from_spec(spec); spec.loader.exec_module(cx)
doc, n_refs, missing = cx.process(doc.encode("utf-8"))
print(f"captions converted; {n_refs} cross-references; unresolved mentions: {missing}")
styles = fix_spacing(zin.read("word/styles.xml").decode())
with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
    for it in zin.infolist():
        if it.filename.endswith("/"):
            continue
        data = {"word/document.xml": doc, "word/styles.xml": styles}.get(it.filename)
        zout.writestr(it, data if data is not None else zin.read(it.filename))
src.unlink()

# standalone STROBE checklist: caption field only (its locations point into the manuscript)
chk = S11 / "STROBE_checklist.docx"
zc = zipfile.ZipFile(chk)
cdoc = cx.process(fix_spacing(zc.read("word/document.xml").decode()).encode("utf-8"), crossrefs=False)[0]
items = [(it, zc.read(it.filename)) for it in zc.infolist() if not it.filename.endswith("/")]
zc.close()
with zipfile.ZipFile(chk, "w", zipfile.ZIP_DEFLATED) as zout:
    for it, data in items:
        zout.writestr(it, cdoc if it.filename == "word/document.xml" else data)
print("written", dst)
