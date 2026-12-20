// STAGE 11c - BUILD THE WORD MANUSCRIPT (docx-js), then 11d injects native monochrome shapes.
// Layout: A4, 2.54 cm margins, Times New Roman 12 pt, single (1.0) spacing, 6 pt before each paragraph,
// justified text. APA 7 tables (horizontal rules only, italic title, Note.) and figures (bold number,
// italic title above, detailed Note below). Figures inserted at 159.2 mm = full text width (100% scale).
const fs = require("fs");
const path = require("path");
const {
  Document, Packer, Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, AlignmentType,
  WidthType, BorderStyle, HeadingLevel, PageBreak, LevelFormat, Footer, PageNumber, TabStopType,
} = require("docx");
const T = require("./11c_manuscript_text.js");

const ROOT = path.resolve(__dirname, "..");
const S11 = path.join(ROOT, "outputs", "stage11");
const tables = JSON.parse(fs.readFileSync(path.join(S11, "tables.json"), "utf8"));
tables.tableS2_strobe = require("./11f_strobe_checklist.js");
const refs = JSON.parse(fs.readFileSync(path.join(S11, "references_apa.json"), "utf8"));
const FONT = "Times New Roman";
const TEXT_W = 9026; // dxa, A4 width 11906 - 2 x 1440
const SUP = { "\u1d43": "a", "\u1d47": "b", "\u1d9c": "c", "\u1d48": "d", "\u1d49": "e" };

// ---------------- inline markup -> runs ----------------
function runs(text, o = {}) {
  const out = [];
  // tokens: ***x***, **x**, *x*, ^x^, superscript note letters
  const re = /(\[?\*\*\*[^*]+\*\*\*\]?|\*\*[^*]+\*\*|\*[^*]+\*|\^[^^]+\^|[\u1d43\u1d47\u1d9c\u1d48\u1d49])/g;
  let last = 0, m;
  const base = { font: FONT, size: o.size || 24, bold: o.bold, italics: o.italics };
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ ...base, text: text.slice(last, m.index) }));
    const t = m[0];
    if (t.includes("***")) out.push(new TextRun({ ...base, text: t.replace(/\*\*\*/g, ""), bold: true, italics: true, highlight: "yellow" }));
    else if (t.startsWith("**")) out.push(new TextRun({ ...base, text: t.slice(2, -2), bold: true }));
    else if (t.startsWith("*")) out.push(new TextRun({ ...base, text: t.slice(1, -1), italics: !o.italics }));
    else if (t.startsWith("^")) out.push(new TextRun({ ...base, text: t.slice(1, -1), superScript: true }));
    else out.push(new TextRun({ ...base, text: SUP[t], superScript: true }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ ...base, text: text.slice(last) }));
  return out;
}
const P = (text, o = {}) => new Paragraph({
  alignment: o.align || AlignmentType.JUSTIFIED,
  spacing: { before: o.before ?? 120, after: o.after ?? 0, line: 240 },
  indent: o.indent, keepNext: o.keepNext, keepLines: o.keepLines,
  children: runs(text, o),
});
const BULLET = (text) => new Paragraph({
  numbering: { reference: "bullets", level: 0 }, alignment: AlignmentType.JUSTIFIED,
  spacing: { before: 40, after: 0, line: 240 }, children: runs(text),
});
const H1 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_1, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text, font: FONT, size: 24, bold: true })] });
const H2 = (text) => new Paragraph({ heading: HeadingLevel.HEADING_2,
  children: [new TextRun({ text, font: FONT, size: 24, bold: true })] });
const BREAK = () => new Paragraph({ children: [new PageBreak()] });

// ---------------- Word captions (Insert Caption equivalent) ----------------
// "Figure 4" / "Table S2" -> marker @@SEQ|Figure|4@@ ; 11e replaces it with a bookmarked SEQ field.
function caption(kind, num, title, keepNext) {
  const n = String(num);
  const supp = n.startsWith("S");
  const seq = kind + (supp ? "S" : "");
  return new Paragraph({ style: "Caption", keepNext, keepLines: true,
    spacing: { before: kind === "Table" ? 240 : 120, after: kind === "Table" ? 120 : 0 },
    children: [
      new TextRun({ text: `@@SEQ|${seq}|${supp ? n.slice(1) : n}@@`, font: FONT, size: 24, bold: true }),
      new TextRun({ text: "", break: 1 }),
      new TextRun({ text: title, font: FONT, size: 24, italics: true }),
    ] });
}

// ---------------- APA table ----------------
const WIDTHS = {
  table1_baseline: [2000, 980, 1000, 980, 1060, 1176, 700, 1130],
  table2_incidence: [3326, 1900, 1900, 1900],
  table3_hazard_ratios: [2246, 1000, 2000, 740, 2300, 740],
  table4_competing_risks: [3146, 2100, 740, 2300, 740],
  table5_time_varying: [1150, 1400, 1300, 1800, 720, 1936, 720],
  table6_performance: [3026, 2000, 2000, 2000],
  table7_sensitivity: [3026, 600, 750, 1750, 1750, 1150],
  tableS1_estimators: [2700, 1926, 2200, 2200],
  tableS2_strobe: [1900, 560, 3366, 3200],
};
const NONE = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const RULE = { style: BorderStyle.SINGLE, size: 6, color: "000000" };

function apaTable(key) {
  const t = tables[key];
  const w = WIDTHS[key];
  const fs_ = 18; // 9 pt inside tables
  const cell = (text, ci, ri, header) => {
    const isFirst = ci === 0;
    const bold = !header && t.bold_rows.includes(ri);
    const indent = !header && isFirst && t.indent_rows.includes(ri) ? 220 : 0;
    const top = header ? RULE : NONE;
    const bottom = header ? RULE : (ri === t.rows.length - 1 ? RULE : NONE);
    return new TableCell({
      width: { size: w[ci], type: WidthType.DXA },
      borders: { top, bottom, left: NONE, right: NONE },
      margins: { top: 30, bottom: 30, left: 70, right: 70 },
      children: [new Paragraph({
        alignment: isFirst || (t.left_cols || []).includes(ci) ? AlignmentType.LEFT : AlignmentType.CENTER,
        keepNext: t.rows.length <= 25 && (header || ri < t.rows.length - 1),
        spacing: { before: 0, after: 0, line: 220 }, indent: { left: indent },
        children: runs(header && ci > 0 && /^p$/.test(text) ? "*p*" : text, { size: fs_, bold }),
      })],
    });
  };
  const header = new TableRow({ tableHeader: true,
    children: t.columns.map((c, ci) => cell(c, ci, -1, true)) });
  const body = t.rows.map((r, ri) => new TableRow({ cantSplit: true,
    children: r.map((c, ci) => cell(String(c ?? ""), ci, ri, false)) }));
  return [
    caption("Table", t.number, t.title, true),
    new Table({ width: { size: TEXT_W, type: WidthType.DXA }, columnWidths: w, rows: [header, ...body] }),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 80, after: 120, line: 220 },
      children: [new TextRun({ text: "Note.", italics: true, font: FONT, size: 18 }),
        new TextRun({ text: " ", font: FONT, size: 18 }), ...runs(t.note, { size: 18 })] }),
  ];
}

// ---------------- APA figure ----------------
function pngSize(file) {
  const b = fs.readFileSync(file);
  return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
}
function figureBlock(num, title, body, note) {
  // body: array of Paragraph (image or shape placeholder)
  // figure first, caption BELOW it, then the note
  return [
    new Paragraph({ keepNext: true, spacing: { before: 240, after: 0 }, children: [] }),
    ...body,
    caption("Figure", num, title, true),
    new Paragraph({ alignment: AlignmentType.JUSTIFIED, spacing: { before: 80, after: 120, line: 220 },
      children: [new TextRun({ text: "Note.", italics: true, font: FONT, size: 18 }),
        new TextRun({ text: " ", font: FONT, size: 18 }), ...runs(note, { size: 18 })] }),
  ];
}
function img(name) {
  const f = path.join(S11, "figures", `${name}.png`);
  const { w, h } = pngSize(f);
  const widthPx = (TEXT_W / 1440) * 96; // full text width at 96 px/in (= 100% of the 159.2 mm export)
  return [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true, spacing: { before: 0, after: 0 },
    children: [new ImageRun({ type: "png", data: fs.readFileSync(f),
      transformation: { width: widthPx, height: widthPx * h / w },
      altText: { title: name, description: name, name } })] })];
}
const shape = (key) => [new Paragraph({ alignment: AlignmentType.CENTER, keepNext: true,
  children: [new TextRun({ text: `@@SHAPE:${key}@@`, font: FONT, size: 16 })] })];

// ---------------- figure captions ----------------
const FIG = {
  1: ["Conceptual Framework Linking Receptor-Defined Subtype to Time to Distant Metastasis", shape("conceptual"),
    "Native, editable monochrome diagram. Shape encodes role: ellipse, exposure (receptor-defined subtype); double-bordered terminator, outcome (time to distant metastasis); hexagons, measured covariates (host characteristics; tumour burden at diagnosis); dashed cloud, unmeasured factors; octagon, competing event; folded note, characteristics described but not modelled because they were almost completely determined by subtype. Solid arrows denote relations that were estimated or adjusted for; dashed arrows denote unmeasured relations; the double-headed dashed connector marks the competing relation between metastasis and other-cause death. Tumour burden is shown both as a potential confounder and as a possible intermediate, which motivates reporting both the age-adjusted (M2) and fully adjusted (M3) models. The chevron band shows the time axis: diagnosis (time origin), follow-up and the scheduled month-60 assessment. The framework states the assumptions used to plan the analysis; it does not represent causal effects estimated in this study."],
  3: ["Assumption-Driven Analytic Framework (Stages 1\u201311)", shape("analytic"),
    "Native, editable monochrome diagram. Can, raw data store; double-sided box, predefined integrity and cleaning procedures; home-plate arrows, analysis stages; diamonds, the assumption check made at each stage; rounded boxes, the decision taken and the method used as a result; wavy-based document, reporting outputs. Each method was adopted only after its assumption had been checked in the data, and every decision is recorded in stage-specific decision logs. CIF = cumulative incidence function; RMST = restricted mean survival time; PH = proportional hazards; AIC = Akaike\u2019s information criterion; AUC = area under the curve; VIF = variance inflation factor; V = Cram\u00e9r\u2019s V."],
  2: ["Flow of Participants Through the Study (STROBE)", shape("flow"),
    "Native, editable monochrome diagram. The can is the source dataset; the dashed folded note lists records retained but flagged for sensitivity analyses; the shaded rectangle is the exclusion; the bold rounded box is the analytic cohort. Subtype boxes give metastasis events (split by the dataset\u2019s competing-risk classification), events recorded at the scheduled month-60 assessment and censored women. HER2+ combines HR+/HER2+ (n = 115) and HR\u2212/HER2+ (n = 8). ID = identifier."],
  4: ["Cumulative Incidence of Distant Metastasis and of Other-Cause Death Without Metastasis, by Receptor-Defined Subtype", img("figure2_cumulative_incidence"),
    "Aalen\u2013Johansen estimates with exact handling of tied times. Panel A shows distant metastasis with other-cause death as a competing event; panel B shows other-cause death without metastasis. Panel B uses a smaller y-axis range. Shaded bands are 95% bootstrap percentile confidence intervals (500 resamples). The grey vertical band marks the month-60 assessment, at which 95 of 223 events (42.6%) were recorded. The inset in panel A therefore gives the cumulative incidence at 59 months, the best estimate of risk accrued before that assessment, and end labels give the value at 60 months. Numbers at risk (below panel A) count women free of both events at the start of each 12-month interval and apply to both panels. Curves differed across subtypes for metastasis (Gray\u2019s test p < .001) and for other-cause death (p = .004); HER2+ and triple-negative metastasis curves did not differ (permutation p = .234). Colour identifies subtype consistently across Figures 4\u20137: HR+/HER2\u2212 blue, HER2+ orange, triple negative green; series are also labelled directly. HR = hormone receptor; HER2 = human epidermal growth factor receptor 2."],
  5: ["Adjusted Hazard Ratios for Distant Metastasis From the Primary Grouped-Time Proportional Hazards Model (M3)", img("figure3_forest_adjusted"),
    "Point estimates (circles) and 95% confidence intervals (horizontal lines) from the grouped-time (complementary log\u2013log) proportional hazards model, mutually adjusted for every variable shown (N = 498; 223 events). The x-axis is logarithmic so that equal distances represent equal ratios. The dashed vertical line marks no association (HR = 1). Open diamonds mark reference categories. Age is scaled per 10 years. Subtype estimates are coloured as in Figure 4; covariates are shown in grey. p values are Wald tests. AJCC = American Joint Committee on Cancer; HR = hazard ratio; CI = confidence interval."],
  6: ["Period-Specific Hazard Ratios for Distant Metastasis by Subtype (Reference: HR+/HER2\u2212)", img("figure4_time_varying_hr"),
    "Hazard ratios (circles; values printed beside each point) and 95% confidence intervals (vertical lines) from grouped-time models with a subtype \u00d7 period interaction. Panel A is adjusted for age (total association); panel B is additionally adjusted for stage, nodal category, histology and ethnicity. The y-axis is logarithmic; the dashed line marks HR = 1. Periods are months 0\u201336, 37\u201359 and month 60, the scheduled final assessment, which is shown separately because events there were detected at the visit rather than incident in that month. Likelihood-ratio tests of the interaction are printed in each panel. Wide intervals in months 37\u201359 reflect the very small number of events in the reference group during that period (4 events)."],
  7: ["Robustness of the Adjusted Subtype Hazard Ratios to Data Decisions and to the Choice of Estimator", img("figure5_robustness"),
    "Panels A\u2013B show the nine pre-specified sensitivity scenarios and panels C\u2013D show alternative estimators, for HER2+ (left) and triple-negative disease (right) compared with HR+/HER2\u2212. Diamonds mark the primary analysis (grouped-time model, model M3); circles and lines are point estimates and 95% confidence intervals. The shaded band spans the primary estimate \u00b125%, the pre-specified threshold for a material change in magnitude; the dashed line marks HR = 1. The x-axis is logarithmic. Only censoring the month-60 events moved estimates outside the band, and towards stronger associations. Smooth parametric estimators (Weibull, Royston\u2013Parmar) give lower values because they cannot reproduce the step in hazard at month 60; interval-censored variants assume that month-60 events occurred within (54, 60] or (48, 60] months."],
};
const FIG_S1 = ["Calibration and Discrimination of the Grouped-Time Models", img("figureS1_performance"),
  "Panels A\u2013B: predicted risk of metastasis (model M3, apparent) against observed Kaplan\u2013Meier risk with 95% confidence intervals, by quintile of predicted risk (about 100 women each), at 36 and 59 months; the dashed line is perfect calibration. Panel C: optimism-corrected discrimination (200 bootstrap resamples) for model M1 (subtype only), M2 (+ age) and M3 (+ stage, nodal category, histology and ethnicity); darker markers indicate richer models. Inverse-probability-of-censoring weighted measures were truncated at 59.5 months. AUC = time-dependent area under the receiver operating characteristic curve."];

const figure = (n) => figureBlock(n, FIG[n][0], FIG[n][1], FIG[n][2]);

// ---------------- assemble ----------------
const kids = [];
// Title page
kids.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 0, after: 120 },
  children: [new TextRun({ text: "Manuscript", font: FONT, size: 28, bold: true })] }));
kids.push(H1("Suggested Titles"));
T.TITLES.forEach((t, i) => kids.push(P(`${i + 1}.\u2003${t}`, { indent: { left: 360, hanging: 360 } })));
kids.push(P("**Authors:** [***Names, degrees and ORCID iDs***]", { before: 240 }));
kids.push(P("**Affiliations:** [***Departments, institutions, cities, Ghana***]"));
kids.push(P("**Corresponding author:** [***Name, postal address, e-mail***]"));
kids.push(P("**Reporting guideline:** STROBE (cohort studies); completed checklist in Supplementary Table S2. **Statistical style:** APA 7th edition; **referencing:** APA 7th edition."));
kids.push(BREAK());
// Abstract
kids.push(H1("Abstract"));
T.ABSTRACT.forEach(([h, t]) => kids.push(P(`**${h}** ${t}`)));
kids.push(P(`*Keywords:* ${T.KEYWORDS}`, { before: 240 }));
kids.push(BREAK());
// Introduction
kids.push(H1("Introduction"));
T.INTRO.forEach((t) => kids.push(P(t)));
kids.push(...figure(1));
// Methods
kids.push(H1("Materials and Methods"));
T.METHODS.forEach(([k, t]) => {
  kids.push(k === "h2" ? H2(t) : k === "bullet" ? BULLET(t) : P(t));
  if (t.startsWith("Women were eligible")) kids.push(...figure(2));
  if (t.startsWith("**Interpretation and software.**")) kids.push(...figure(3));
});
// Results with tables/figures placed after first mention
kids.push(H1("Results"));
const after = {
  "Stage at diagnosis differed": [() => apaTable("table1_baseline")],
  "Accounting for competing death": [() => figure(4)],
  "Over 60 months, women": [() => apaTable("table2_incidence")],
  "Among the other characteristics": [() => apaTable("table3_hazard_ratios"), () => figure(5)],
  "Some women died of other causes": [() => apaTable("table4_competing_risks")],
  "In the age-adjusted model": [() => apaTable("table5_time_varying"), () => figure(6)],
  "Subtype alone discriminated": [() => apaTable("table6_performance")],
  "No sensitivity analysis": [() => apaTable("table7_sensitivity"), () => figure(7)],
};
T.RESULTS.forEach(([k, t]) => {
  kids.push(k === "h2" ? H2(t) : P(t));
  for (const [start, fns] of Object.entries(after)) if (t.startsWith(start)) fns.forEach((f) => kids.push(...f()));
});
// Discussion, conclusion, declarations
kids.push(H1("Discussion"));
T.DISCUSSION.forEach((t) => kids.push(P(t)));
kids.push(H1("Conclusion"));
kids.push(P(T.CONCLUSION));
kids.push(H1("Declarations"));
T.DECLARATIONS.forEach(([h, t]) => kids.push(P(`**${h}.** ${t}`)));
// References
kids.push(BREAK());
kids.push(H1("References"));
refs.forEach((r) => kids.push(P(r, { indent: { left: 720, hanging: 720 }, before: 0, after: 120, align: AlignmentType.LEFT })));
// Supplement
kids.push(BREAK());
kids.push(H1("Supplementary Material"));
kids.push(...apaTable("tableS1_estimators"));
kids.push(...figureBlock("S1", FIG_S1[0], FIG_S1[1], FIG_S1[2]));
kids.push(BREAK());
kids.push(...apaTable("tableS2_strobe"));

const doc = new Document({
  creator: "Stage 11 pipeline", title: T.TITLES[0],
  styles: {
    default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 240 } } } },
    paragraphStyles: [
      { id: "Caption", name: "caption", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, italics: false, color: "000000" },
        paragraph: { spacing: { before: 120, after: 120 }, alignment: AlignmentType.LEFT } },
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true },
        paragraph: { spacing: { before: 360, after: 120 }, keepNext: true, alignment: AlignmentType.CENTER, outlineLevel: 0 } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { font: FONT, size: 24, bold: true },
        paragraph: { spacing: { before: 240, after: 0 }, keepNext: true, outlineLevel: 1 } },
    ],
  },
  numbering: { config: [{ reference: "bullets", levels: [{ level: 0, format: LevelFormat.BULLET, text: "\u2022",
    alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 720, hanging: 360 } } } }] }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: kids,
  }],
});
Packer.toBuffer(doc).then((b) => {
  fs.writeFileSync(path.join(S11, "manuscript_draft_noshapes.docx"), b);
  console.log("written", b.length);
});

// Standalone STROBE checklist for journal submission (same table as Supplementary Table S2)
const strobeDoc = new Document({
  creator: "Stage 11 pipeline", title: "STROBE checklist",
  styles: { default: { document: { run: { font: FONT, size: 24 }, paragraph: { spacing: { line: 240, lineRule: "auto" } } } },
    paragraphStyles: [{ id: "Caption", name: "caption", basedOn: "Normal", next: "Normal", quickFormat: true,
      run: { font: FONT, size: 24, italics: false, color: "000000" },
      paragraph: { spacing: { before: 120, after: 120 }, alignment: AlignmentType.LEFT } }] },
  sections: [{
    properties: { page: { size: { width: 11906, height: 16838 },
      margin: { top: 1440, bottom: 1440, left: 1440, right: 1440 } } },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.CENTER,
      children: [new TextRun({ children: [PageNumber.CURRENT], font: FONT, size: 20 })] })] }) },
    children: [
      P(`**Manuscript:** ${T.TITLES[0]}`, { before: 0, align: AlignmentType.LEFT }),
      ...apaTable("tableS2_strobe"),
    ],
  }],
});
Packer.toBuffer(strobeDoc).then((b) => {
  fs.writeFileSync(path.join(S11, "STROBE_checklist.docx"), b);
  console.log("written STROBE checklist", b.length);
});
