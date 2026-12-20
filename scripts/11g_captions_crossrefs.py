"""
STAGE 11g - Word-native captions and cross-references (called by 11e).

1. Captions: each @@SEQ|<Seq>|<n>@@ marker (written by 11c in a paragraph of style "Caption") becomes
   what Word's References > Insert Caption produces: the label ("Figure ", "Table S") followed by a
   { SEQ <Seq> \\* ARABIC } field, wrapped in hidden bookmarks:
       _Ref<Seq><n>   label + number   (target of singular cross-references, e.g. "Figure 4")
       _Ref<Seq><n>n  number only      (target of plural cross-references, e.g. "Figures 4-7")
2. Cross-references: every in-text mention outside captions and drawings ("Figure 4", "Figure 4A",
   "Table S1", "Figures 4\u20137", "Tables 4\u20137") becomes { REF _Ref... \\h \\* MERGEFORMAT }, formatted as a
   link (blue, underlined). Ctrl+click (or click, per Word settings) jumps to the caption; F9 updates.
"""
import copy
import re

from lxml import etree

W = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
q = lambda t: f"{{{W}}}{t}"
LINK = "0563C1"
MARK = re.compile(r"@@SEQ\|(\w+)\|(\d+)@@")
LABEL = {"Figure": "Figure ", "FigureS": "Figure S", "Table": "Table ", "TableS": "Table S"}
# singular: one target; plural: list of numbers joined by an en dash, ", " or " and "
NUM = r"S?\d+[A-D]?"
MENTION = re.compile(rf"\b(Figure|Table) ({NUM})|\b(Figures|Tables) ({NUM}(?:(?:\u2013|, | and ){NUM})+)")


def _run(rpr, text=None, fld=None, instr=None):
    r = etree.Element(q("r"))
    if rpr is not None:
        r.append(copy.deepcopy(rpr))
    if fld:
        e = etree.SubElement(r, q("fldChar")); e.set(q("fldCharType"), fld)
    elif instr is not None:
        e = etree.SubElement(r, q("instrText")); e.text = instr
        e.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    else:
        e = etree.SubElement(r, q("t")); e.text = text
        e.set("{http://www.w3.org/XML/1998/namespace}space", "preserve")
    return r


def _field(rpr, instr, result):
    return [_run(rpr, fld="begin"), _run(rpr, instr=instr), _run(rpr, fld="separate"),
            _run(rpr, text=result), _run(rpr, fld="end")]


def _bm(tag, bid, name=None):
    e = etree.Element(q(tag)); e.set(q("id"), str(bid))
    if name:
        e.set(q("name"), name)
    return e


def _link_rpr(rpr):
    rpr = copy.deepcopy(rpr) if rpr is not None else etree.Element(q("rPr"))
    for t in ("color", "u"):
        for e in rpr.findall(q(t)):
            rpr.remove(e)
    c = etree.Element(q("color")); c.set(q("val"), LINK)
    u = etree.Element(q("u")); u.set(q("val"), "single")
    # schema order inside rPr: ... color, spacing, w, kern, position, sz, szCs, highlight, u ...
    kids = [k.tag for k in rpr]
    after_color = [q(x) for x in ("spacing", "w", "kern", "position", "sz", "szCs", "highlight", "u",
                                  "effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em",
                                  "lang", "eastAsianLayout", "specVanish", "oMath")]
    idx = next((i for i, k in enumerate(kids) if k in after_color), len(kids))
    rpr.insert(idx, c)
    after_u = [q(x) for x in ("effect", "bdr", "shd", "fitText", "vertAlign", "rtl", "cs", "em",
                              "lang", "eastAsianLayout", "specVanish", "oMath")]
    kids = [k.tag for k in rpr]
    idx = next((i for i, k in enumerate(kids) if k in after_u), len(kids))
    rpr.insert(idx, u)
    return rpr


def process(xml_bytes, crossrefs=True):
    root = etree.fromstring(xml_bytes)
    bid = 7000
    targets = set()
    # ---- 1. captions -------------------------------------------------------------------------
    for t in list(root.iter(q("t"))):
        m = MARK.fullmatch(t.text or "")
        if not m:
            continue
        seq, n = m.groups()
        r = t.getparent(); p = r.getparent(); rpr = r.find(q("rPr"))
        full, num = f"_Ref{seq}{n}", f"_Ref{seq}{n}n"
        targets.update({full, num})
        b1, b2 = bid, bid + 1; bid += 2
        new = [_bm("bookmarkStart", b1, full), _run(rpr, text=LABEL[seq]), _bm("bookmarkStart", b2, num),
               *_field(rpr, f" SEQ {seq} \\* ARABIC " + (f"\\r {n} " if not crossrefs else ""), n), _bm("bookmarkEnd", b2), _bm("bookmarkEnd", b1)]
        i = p.index(r); p.remove(r)
        for k, e in enumerate(new):
            p.insert(i + k, e)
    if not crossrefs:
        return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True), 0, []
    # ---- 2. cross-references -----------------------------------------------------------------
    made, missing = 0, []
    for t in list(root.iter(q("t"))):
        text = t.text or ""
        if not MENTION.search(text):
            continue
        r = t.getparent()
        if r.tag != q("r") or len(r.findall(q("t"))) != 1:
            continue
        p = r.getparent()
        if any(a.tag == q("txbxContent") for a in r.iterancestors()):
            continue  # text inside native shapes
        ppr = p.find(q("pPr"))
        sty = ppr.find(q("pStyle")) if ppr is not None else None
        if sty is not None and sty.get(q("val")) == "Caption":
            continue
        rpr = r.find(q("rPr")); lrpr = _link_rpr(rpr)
        pieces, last = [], 0
        for m in MENTION.finditer(text):
            if m.group(1):  # singular
                kind, tok = m.group(1), m.group(2)
                nm = re.match(r"(S?)(\d+)([A-D]?)", tok)
                seq = kind + ("S" if nm.group(1) else "")
                name = f"_Ref{seq}{nm.group(2)}"
                if name not in targets:
                    missing.append(m.group(0)); continue
                pieces.append(("t", text[last:m.start()]))
                pieces.append(("ref", name, f"{kind} {nm.group(1)}{nm.group(2)}"))
                if nm.group(3):
                    pieces.append(("t", nm.group(3)))
                last = m.end()
            else:  # plural: label as text, each number linked
                kind = m.group(3)[:-1]
                pieces.append(("t", text[last:m.start(3)] + m.group(3) + " "))
                for part in re.split(r"(\u2013|, | and )", m.group(4)):
                    nm = re.fullmatch(r"(S?)(\d+)([A-D]?)", part)
                    if not nm:
                        pieces.append(("t", part)); continue
                    name = f"_Ref{kind}{'S' if nm.group(1) else ''}{nm.group(2)}n"
                    if name in targets:
                        pieces.append(("ref", name, nm.group(2)))
                        pieces.append(("t", nm.group(3)))
                    else:
                        missing.append(part); pieces.append(("t", part))
                last = m.end()
        if not any(x[0] == "ref" for x in pieces):
            continue
        pieces.append(("t", text[last:]))
        new = []
        for x in pieces:
            if x[0] == "t":
                if x[1]:
                    new.append(_run(rpr, text=x[1]))
            else:
                new += _field(lrpr, f" REF {x[1]} \\h \\* MERGEFORMAT ", x[2]); made += 1
        i = p.index(r); p.remove(r)
        for k, e in enumerate(new):
            p.insert(i + k, e)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True), made, missing
