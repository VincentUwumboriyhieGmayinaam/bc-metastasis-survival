"""
STAGE 11b - NATIVE, MONOCHROME WORD SHAPES FOR THE FRAMEWORK DIAGRAMS
Builds DrawingML groups (wpg:wgp of wps:wsp shapes and connectors) that Word opens as ordinary,
editable shapes: every box, arrow and label can be moved, retyped or restyled in Word.
Palette: black, white and two greys only. Meaning is carried by SHAPE and LINE STYLE:
  ellipse = exposure        rounded terminator (thick) = outcome     octagon = competing event
  hexagon = covariates      cloud (dashed) = unmeasured              folded corner = not modelled
  can = data store          diamond = assumption check               home plate / chevron = stage
  document = report         solid arrow = estimated association      dashed = unmeasured / not estimated
Used by 11c_build_manuscript (inject_shapes); importable, no side effects.
"""
from xml.sax.saxutils import escape

EMU = 36000  # EMU per mm
BLACK, WHITE, G1, G2, G3 = "000000", "FFFFFF", "F2F2F2", "D9D9D9", "595959"
FONT = "Arial"


class Diagram:
    def __init__(self, width_mm, height_mm, name, docpr_id):
        self.w, self.h, self.name, self.id0 = width_mm, height_mm, name, docpr_id
        self.items, self.n = [], 1

    # ---------------- text ----------------
    @staticmethod
    def _runs(line, size, color):
        """line: str or list of (text, style) where style contains b/i."""
        if isinstance(line, str):
            line = [(line, "")]
        out = []
        for text, st in line:
            rpr = f'<w:rFonts w:ascii="{FONT}" w:hAnsi="{FONT}" w:cs="{FONT}"/>'
            rpr += "<w:b/>" if "b" in st else ""
            rpr += "<w:i/>" if "i" in st else ""
            rpr += f'<w:color w:val="{color}"/><w:sz w:val="{int(size * 2)}"/><w:szCs w:val="{int(size * 2)}"/>'
            out.append(f'<w:r><w:rPr>{rpr}</w:rPr><w:t xml:space="preserve">{escape(text)}</w:t></w:r>')
        return "".join(out)

    def _txbx(self, lines, size, align, color=BLACK):
        ps = []
        for ln in lines:
            ps.append(f'<w:p><w:pPr><w:spacing w:before="0" w:after="0" w:line="228" w:lineRule="auto"/>'
                      f'<w:jc w:val="{align}"/></w:pPr>{self._runs(ln, size, color)}</w:p>')
        return f"<wps:txbx><w:txbxContent>{''.join(ps)}</w:txbxContent></wps:txbx>"

    # ---------------- shapes ----------------
    def shape(self, prst, x, y, w, h, lines=(), fill=WHITE, lw=0.75, dash=None, size=7.5,
              align="center", anchor="ctr", ins=1.0, line_color=BLACK, cmpd=None, adj=None, text_color=BLACK):
        i = self.n; self.n += 1
        fill_xml = "<a:noFill/>" if fill is None else f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>'
        if lw is None:
            ln = "<a:ln><a:noFill/></a:ln>"
        else:
            ln = (f'<a:ln w="{int(lw * 12700)}"' + (f' cmpd="{cmpd}"' if cmpd else "") +
                  f'><a:solidFill><a:srgbClr val="{line_color}"/></a:solidFill>' +
                  (f'<a:prstDash val="{dash}"/>' if dash else "") + "<a:round/></a:ln>")
        av = "".join(f'<a:gd name="{k}" fmla="val {v}"/>' for k, v in (adj or {}).items())
        txt = self._txbx(lines, size, align, text_color) if lines else ""
        e = int(ins * EMU)
        self.items.append(
            f'<wps:wsp><wps:cNvPr id="{self.id0 * 100 + i}" name="{prst} {i}"/><wps:cNvSpPr/>'
            f'<wps:spPr><a:xfrm><a:off x="{int(x * EMU)}" y="{int(y * EMU)}"/>'
            f'<a:ext cx="{int(w * EMU)}" cy="{int(h * EMU)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}"><a:avLst>{av}</a:avLst></a:prstGeom>{fill_xml}{ln}</wps:spPr>'
            f'{txt}<wps:bodyPr rot="0" vert="horz" wrap="square" lIns="{e}" tIns="{e}" rIns="{e}" bIns="{e}" '
            f'anchor="{anchor}" anchorCtr="0"><a:noAutofit/></wps:bodyPr></wps:wsp>')

    def label(self, x, y, w, h, lines, size=6.5, align="center", text_color=G3, italic=True):
        if italic:
            lines = [[(t, "i")] if isinstance(t, str) else t for t in lines]
        self.shape("rect", x, y, w, h, lines, fill=None, lw=None, size=size, align=align, ins=0.3,
                   text_color=text_color)

    def line(self, x1, y1, x2, y2, head="triangle", tail=None, lw=0.9, dash=None, color=BLACK):
        i = self.n; self.n += 1
        flip = (' flipH="1"' if x2 < x1 else "") + (' flipV="1"' if y2 < y1 else "")
        he = f'<a:tailEnd type="{head}" w="med" len="med"/>' if head else ""
        te = f'<a:headEnd type="{tail}" w="med" len="med"/>' if tail else ""
        self.items.append(
            f'<wps:wsp><wps:cNvPr id="{self.id0 * 100 + i}" name="Connector {i}"/><wps:cNvCnPr/>'
            f'<wps:spPr><a:xfrm{flip}><a:off x="{int(min(x1, x2) * EMU)}" y="{int(min(y1, y2) * EMU)}"/>'
            f'<a:ext cx="{int(abs(x2 - x1) * EMU)}" cy="{int(abs(y2 - y1) * EMU)}"/></a:xfrm>'
            f'<a:prstGeom prst="straightConnector1"><a:avLst/></a:prstGeom><a:noFill/>'
            f'<a:ln w="{int(lw * 12700)}"><a:solidFill><a:srgbClr val="{color}"/></a:solidFill>'
            + (f'<a:prstDash val="{dash}"/>' if dash else "") +
            f'<a:round/>{te}{he}</a:ln></wps:spPr><wps:bodyPr/></wps:wsp>')

    def polyline(self, pts, **kw):
        for (a, b), (c, d) in zip(pts[:-2], pts[1:-1]):
            self.line(a, b, c, d, head=None, **{k: v for k, v in kw.items() if k != "head"})
        (a, b), (c, d) = pts[-2], pts[-1]
        self.line(a, b, c, d, **kw)

    # ---------------- container ----------------
    def xml(self):
        cx, cy = int(self.w * EMU), int(self.h * EMU)
        grp = (f'<wpg:wgp><wpg:cNvGrpSpPr/><wpg:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/>'
               f'<a:chOff x="0" y="0"/><a:chExt cx="{cx}" cy="{cy}"/></a:xfrm></wpg:grpSpPr>'
               f'{"".join(self.items)}</wpg:wgp>')
        return (f'<w:r><w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0">'
                f'<wp:extent cx="{cx}" cy="{cy}"/><wp:effectExtent l="0" t="0" r="0" b="0"/>'
                f'<wp:docPr id="{self.id0}" name="{escape(self.name)}" descr="{escape(self.name)}"/>'
                f'<wp:cNvGraphicFramePr/><a:graphic xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main">'
                f'<a:graphicData uri="http://schemas.microsoft.com/office/word/2010/wordprocessingGroup">'
                f'{grp}</a:graphicData></a:graphic></wp:inline></w:drawing></w:r>')


# ============================================================================
# 1. CONCEPTUAL FRAMEWORK
# ============================================================================
def conceptual():
    d = Diagram(159, 118, "Conceptual framework", 9001)
    # host characteristics (confounders) - hexagon, light grey
    d.shape("hexagon", 50, 2, 60, 22, [[("Host characteristics at diagnosis", "b")],
                                       "Age \u00b7 menopausal status \u00b7 ethnicity"], fill=G1, size=7.5)
    # unmeasured - cloud, dashed
    d.shape("cloud", 117, 0, 42, 30, [[("Unmeasured", "b")], "Treatment received", "Diagnostic delay",
                                      "Access to care"], fill=WHITE, dash="dash", size=6.8, ins=3)
    # exposure - ellipse, heavy border
    d.shape("ellipse", 0, 36, 56, 34, [[("EXPOSURE", "b")], [("Receptor-defined subtype", "b")],
                                       "ER \u00b7 PR \u00b7 HER2 status", "HR+/HER2\u2212 (reference)",
                                       "HER2+ \u00b7 Triple negative"], fill=WHITE, lw=2.25, size=7.3, ins=2)
    # outcome - terminator, double border
    d.shape("flowChartTerminator", 106, 40, 53, 26, [[("OUTCOME", "b")], [("Time to distant metastasis", "b")],
                                                     "Months 0\u201360 from diagnosis"],
            fill=G2, lw=3, cmpd="dbl", size=7.3)
    # main association
    d.line(56, 53, 106, 53, lw=2.25)
    d.label(58, 44.5, 46, 8, ["Association estimated:", "HR, RMST and cumulative incidence"], size=6.5)
    # tumour burden - hexagon grey (confounder or intermediate)
    d.shape("hexagon", 52, 72, 58, 22, [[("Tumour burden at diagnosis", "b")],
                                        "AJCC stage \u00b7 nodal category \u00b7 histology"], fill=G1, size=7.3)
    d.line(40, 68, 58, 75, lw=0.9)              # subtype -> tumour burden
    d.line(104, 75, 118, 66, lw=0.9)            # tumour burden -> outcome
    d.label(53, 95, 56, 8, ["Adjusted for in model M3; may also lie", "on the pathway from subtype to metastasis"],
            size=6.3)
    # host -> exposure and -> outcome
    d.line(58, 20, 36, 36.5, lw=0.9)
    d.line(102, 20, 122, 40, lw=0.9)
    # unmeasured -> outcome (dashed)
    d.line(140, 29, 140, 40, lw=0.9, dash="dash")
    # competing event - octagon, dashed
    d.shape("octagon", 114, 76, 45, 22, [[("COMPETING EVENT", "b")], "Death from other causes",
                                          "without metastasis"], fill=WHITE, dash="dash", size=7)
    d.line(136.5, 66, 136.5, 76, head="triangle", tail="triangle", lw=0.9, dash="sysDash")
    d.label(137.5, 68, 20, 6, ["precludes"], size=6.3, align="left")
    # not modelled - folded corner, mid grey
    d.shape("foldedCorner", 0, 78, 46, 18, [[("Determined by subtype", "b")], "Histological grade \u00b7 BRCA1",
                                            [("(described, not modelled)", "i")]], fill=G2, size=6.8)
    d.line(18, 78, 18, 70, head=None, lw=0.9, dash="sysDot")
    # time axis - home plate + chevrons
    y = 106
    d.shape("homePlate", 0, y, 42, 11, [[("Diagnosis", "b")], "t = 0"], fill=G3, lw=0.75, size=7, text_color=WHITE,
            adj={"adj": 30000})
    d.shape("chevron", 40, y, 66, 11, [[("Follow-up", "b")], "months 1\u201359 (event or censoring)"], fill=G2,
            size=7, adj={"adj": 30000})
    d.shape("chevron", 104, y, 55, 11, [[("Month 60", "b")], "scheduled final assessment"], fill=G1, size=7,
            adj={"adj": 30000})
    return d.xml()


# ============================================================================
# 2. ANALYTIC (ASSUMPTION-DRIVEN) FRAMEWORK
# ============================================================================
def analytic():
    rows = [
        ("Stage 3", "Exploration", ["Normally distributed?", "Expected counts \u2265 5?"],
         ["Shapiro\u2013Wilk p < .05 \u2192 Kruskal\u2013Wallis",
          "Sparse cells \u2192 Monte Carlo \u03c7\u00b2"]),
        ("Stage 4", "Model readiness", ["\u2265 10 events per level?", "Collinear or aliased?"],
         ["Sparse levels merged; grade, BRCA1, size", "dropped (V \u2265 .94); all VIF < 2.4"]),
        ("Stage 5", "Kaplan\u2013Meier", ["Curves cross?", "Proportional hazards?"],
         ["HER2+ non-proportional \u2192", "Fleming\u2013Harrington tests + RMST"]),
        ("Stage 6", "Competing risks", ["Competing deaths", "frequent?"],
         ["17% of events \u2192 Aalen\u2013Johansen CIF,", "cause-specific and Fine\u2013Gray models"]),
        ("Stage 7", "Regression", ["Event times tied", "or heaped?"],
         ["43% at month 60 \u2192 grouped-time", [("cloglog PH model (primary)", "b")]]),
        ("Stage 7\u20138", "Time dependence", ["Hazards", "proportional?"],
         ["Piecewise HRs (0\u201336, 37\u201359, 60 mo);", "Royston\u2013Parmar time-varying test"]),
        ("Stage 8", "Parametric fit", ["Which distribution", "fits best?"],
         ["Weibull best by AIC; interval-", "censored variants for month 60"]),
        ("Stage 9", "Validation", ["Optimistic", "performance?"],
         ["200 bootstrap resamples: Uno\u2019s C,", "AUC, Brier score, calibration"]),
        ("Stage 10", "Sensitivity", ["Robust to", "decisions?"],
         ["9 scenarios; CI excludes 1 and", "HR within \u00b125% of primary"]),
    ]
    top, rh, gap = 30, 14, 3.2
    H = top + len(rows) * (rh + gap) + 20
    d = Diagram(159, H, "Analytic framework", 9002)
    # data store and cleaning
    d.shape("can", 0, 0, 40, 20, [[("Raw dataset", "b")], "558 women \u00d7 22", "variables"], fill=G1, size=7,
            adj={"adj": 18000})
    d.line(40, 10, 50, 10)
    d.shape("flowChartPredefinedProcess", 50, 2, 109, 16,
            [[("Stages 1\u20132  Integrity checks and cleaning", "b")],
             "40 IDs assigned \u00b7 25 subtypes re-derived \u00b7 60 stage IV excluded",
             "\u2192 analytic cohort: 498 women, 223 events"], fill=WHITE, size=7)
    # column headers
    for x, w, t in [(0, 40, "Stage"), (46, 52, "Assumption check"), (106, 53, "Decision \u2192 method used")]:
        d.label(x, 21.5, w, 6, [[(t, "b")]], size=7, text_color=BLACK, italic=False)
    d.line(72, 18, 72, top)
    for k, (stg, name, q, res) in enumerate(rows):
        y = top + k * (rh + gap)
        d.shape("homePlate", 0, y + 1, 42, rh - 2, [[(stg, "b")], name], fill=G2 if k % 2 == 0 else G1,
                size=6.8, adj={"adj": 25000})
        d.shape("flowChartDecision", 46, y, 52, rh, q, fill=WHITE, size=6.5, ins=0.3)
        d.line(98, y + rh / 2, 106, y + rh / 2)
        d.shape("flowChartAlternateProcess", 106, y + 0.5, 53, rh - 1, res, fill=WHITE, size=6.5, ins=0.8)
        if k < len(rows) - 1:
            d.line(72, y + rh, 72, y + rh + gap)
    yb = top + len(rows) * (rh + gap)
    d.line(72, yb - gap, 72, yb + 1)
    d.shape("flowChartDocument", 40, yb + 1, 64, 17,
            [[("Stage 11  Reporting", "b")], "APA tables \u00b7 figures \u00b7 STROBE checklist",
             "decision and cleaning logs"], fill=G1, size=7)
    return d.xml(), H


# ============================================================================
# 3. STROBE PARTICIPANT FLOW (monochrome)
# ============================================================================
def flow(counts):
    d = Diagram(159, 128, "Participant flow", 9003)
    d.shape("can", 45, 0, 56, 20, [[("Breast cancer dataset", "b")], "558 women, 22 variables"], fill=G1, size=7.5,
            adj={"adj": 15000})
    d.line(73, 20, 73, 50)
    d.shape("foldedCorner", 103, 18, 56, 24,
            [[("Retained but flagged", "b")], "40 without original ID \u00b7 18 identical records",
             "25 subtypes re-derived \u00b7 7 implausible ages",
             "9 stage 0/in situ with metastasis", [("(examined in sensitivity analyses)", "i")]],
            fill=WHITE, dash="dash", size=6.5)
    d.line(73, 30, 103, 30, head=None, dash="dash")
    d.shape("rect", 103, 44, 56, 12, [[("Excluded: n = 60", "b")], "Stage IV (metastatic) at diagnosis"],
            fill=G2, size=7)
    d.line(73, 50, 103, 50)
    d.shape("roundRect", 34, 56, 78, 16, [[("Analytic cohort: n = 498", "b")],
                                          "Stage 0\u2013III \u00b7 223 metastasis events \u00b7 1,978 person-years"],
            fill=WHITE, lw=2.0, size=7.5, adj={"adj": 20000})
    d.line(73, 72, 73, 77, head=None)
    d.line(26, 77, 133, 77, head=None)
    xs = [0, 53, 106]
    for x, (lab, c) in zip(xs, counts):
        d.line(x + 26.5, 77, x + 26.5, 82)
        d.shape("flowChartAlternateProcess", x, 82, 53, 42,
                [[(lab, "b")], f"n = {c['n']}", "",
                 f"Metastasis events: {c['ev']}", f"  distant metastasis: {c['dm']}",
                 f"  other-cause death: {c['cd']}", f"Recorded at month 60: {c['m60']}",
                 f"Censored (event-free): {c['cens']}"], fill=WHITE if x != 53 else G1, size=6.8)
    return d.xml()
