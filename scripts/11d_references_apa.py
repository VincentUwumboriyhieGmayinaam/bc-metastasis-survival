"""
STAGE 11d - APA 7 REFERENCE LIST FROM VERIFIED METADATA
Every journal reference was retrieved from Europe PMC by DOI (outputs/stage11/references_verified_europepmc.json);
DOIs not indexed there (statistical/software papers) were confirmed to resolve at doi.org.
Only titles' capitalisation and journal names are edited by hand (APA sentence case / full journal titles).
"""
import json
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
S11 = ROOT / "outputs" / "stage11"
raw = json.loads((S11 / "references_verified_europepmc.json").read_text())
DROP = {"10.1038/s41598-024-52129-w", "10.1016/j.breast.2015.07.008"}   # retrieved but not cited
JOURNAL = {
    "CA: a cancer journal for clinicians": "CA: A Cancer Journal for Clinicians",
    "Breast (Edinburgh, Scotland)": "The Breast", "Lancet (London, England)": "The Lancet",
    "The Lancet. Oncology": "The Lancet Oncology", "World journal of surgical oncology": "World Journal of Surgical Oncology",
    "The Lancet. Global health": "The Lancet Global Health", "International journal of cancer": "International Journal of Cancer",
    "PLoS medicine": "PLOS Medicine",
    "Journal of clinical oncology : official journal of the American Society of Clinical Oncology": "Journal of Clinical Oncology",
    "BMC cancer": "BMC Cancer", "Cancer epidemiology": "Cancer Epidemiology", "BMC clinical pathology": "BMC Clinical Pathology",
    "Ghana medical journal": "Ghana Medical Journal", "Frontiers in public health": "Frontiers in Public Health",
    "Cancer": "Cancer", "JCO global oncology": "JCO Global Oncology", "ESMO open": "ESMO Open",
    "Clinical cancer research : an official journal of the American Association for Cancer Research": "Clinical Cancer Research",
    "The New England journal of medicine": "The New England Journal of Medicine",
    "Breast cancer research and treatment": "Breast Cancer Research and Treatment",
    "Infectious agents and cancer": "Infectious Agents and Cancer", "BMJ open": "BMJ Open", "PloS one": "PLOS ONE",
    "Biometrics": "Biometrics", "Circulation": "Circulation", "Statistics in medicine": "Statistics in Medicine",
    "BMC medical research methodology": "BMC Medical Research Methodology",
    "Journal of clinical epidemiology": "Journal of Clinical Epidemiology", "Epidemiology (Cambridge, Mass.)": "Epidemiology",
}
TITLE = {  # APA sentence case (proper nouns, acronyms kept)
    "10.1136/esmoopen-2020-000829": "Breast cancer subtypes: Implications for the treatment and survival of patients in Africa\u2014A prospective cohort study from Mozambique",
    "10.3389/fpubh.2022.880789": "Breast cancer survival in Eastern Region of Ghana",
    "10.1200/go.20.00664": "Neoadjuvant or adjuvant chemotherapy for breast cancer in sub-Saharan Africa: A retrospective analysis of recurrence and survival in women treated for breast cancer at the Korle Bu Teaching Hospital in Ghana",
    "10.1200/jco.2015.62.3504": "Annual hazard rates of recurrence for breast cancer during 24 years of follow-up: Results from the International Breast Cancer Study Group Trials I to V",
    "10.1056/nejmoa1701830": "20-year risks of breast-cancer recurrence after stopping endocrine therapy at 5 years",
    "10.1200/jco.19.02309": "Estrogen and progesterone receptor testing in breast cancer: ASCO/CAP guideline update",
    "10.1200/jco.2018.77.8738": "Human epidermal growth factor receptor 2 testing in breast cancer: American Society of Clinical Oncology/College of American Pathologists clinical practice guideline focused update",
    "10.1161/circulationaha.115.017719": "Introduction to the analysis of survival data in the presence of competing risks",
    "10.1016/s0140-6736(07)61602-x": "The Strengthening the Reporting of Observational Studies in Epidemiology (STROBE) statement: Guidelines for reporting observational studies",
    "10.1111/j.1541-0420.2010.01420.x": "Cause-specific cumulative incidence estimation and the Fine and Gray model under both left truncation and right censoring",
    "10.1016/j.breast.2022.08.010": "Current and future burden of breast cancer: Global statistics for 2020 and 2040",
}


def colon_cap(t):
    """APA: capitalise the first word after a colon in titles."""
    parts = t.split(": ")
    return ": ".join([parts[0]] + [p[:1].upper() + p[1:] for p in parts[1:]])


def author(last, ini):
    if not ini:
        return last
    ini = ini.replace(" ", "")
    return f"{last}, " + " ".join(f"{c}." for c in ini)


def authors(lst):
    a = [author(l, i) for l, i in lst]
    if len(a) == 1:
        return a[0]
    if len(a) <= 20:
        return ", ".join(a[:-1]) + ", & " + a[-1]
    return ", ".join(a[:19]) + ", . . . " + a[-1]


def pages(p):
    return (p or "").replace("-", "\u2013")


refs = []
for doi, x in raw.items():
    if doi in DROP:
        continue
    title = TITLE.get(doi, x["title"].rstrip(".").replace("  ", " "))
    title = colon_cap(title)
    jn = JOURNAL[x["journal"]]
    vol = f"*{x['volume']}*" + (f"({x['issue']})" if x["issue"] and x["issue"] not in ("None",) else "")
    pg = pages(x["pages"])
    au = authors(x["authors"])
    au = au if au.endswith(".") else au + "."
    s = f"{au} ({x['year']}). {title}. *{jn}*, {vol}" + (f", {pg}" if pg else "") + \
        f". https://doi.org/{x['doi']}"
    refs.append((x["authors"][0][0], x["year"], s))

manual = [
    ("Adjei", "2014", "Adjei, E. K., Owusu-Afriyie, O., Awuah, B., & Stalsberg, H. (2014). Hormone receptors and Her2 expression in breast cancer in sub-Saharan Africa. A comparative study of biopsies from Ghana and Norway. *The Breast Journal*, *20*(3), 308\u2013311. https://doi.org/10.1111/tbj.12261"),
    ("Davidson-Pilon", "2019", "Davidson-Pilon, C. (2019). lifelines: Survival analysis in Python. *Journal of Open Source Software*, *4*(40), 1317. https://doi.org/10.21105/joss.01317"),
    ("Fine", "1999", "Fine, J. P., & Gray, R. J. (1999). A proportional hazards model for the subdistribution of a competing risk. *Journal of the American Statistical Association*, *94*(446), 496\u2013509. https://doi.org/10.1080/01621459.1999.10474144"),
    ("Grambsch", "1994", "Grambsch, P. M., & Therneau, T. M. (1994). Proportional hazards tests and diagnostics based on weighted residuals. *Biometrika*, *81*(3), 515\u2013526. https://doi.org/10.1093/biomet/81.3.515"),
    ("Jackson", "2016", "Jackson, C. H. (2016). flexsurv: A platform for parametric survival modeling in R. *Journal of Statistical Software*, *70*(8), 1\u201333. https://doi.org/10.18637/jss.v070.i08"),
    ("P\u00f6lsterl", "2020", "P\u00f6lsterl, S. (2020). scikit-survival: A library for time-to-event analysis built on top of scikit-learn. *Journal of Machine Learning Research*, *21*(212), 1\u20136. http://jmlr.org/papers/v21/20-729.html"),
    ("Seabold", "2010", "Seabold, S., & Perktold, J. (2010). Statsmodels: Econometric and statistical modeling with Python. In S. van der Walt & J. Millman (Eds.), *Proceedings of the 9th Python in Science Conference* (pp. 92\u201396). https://doi.org/10.25080/Majora-92bf1922-011"),
]
refs += manual
import unicodedata
key = lambda r: (unicodedata.normalize("NFKD", r[0]).encode("ascii", "ignore").decode().lower().replace(" ", ""), r[1])
refs.sort(key=key)
(S11 / "references_apa.json").write_text(json.dumps([r[2] for r in refs], indent=1, ensure_ascii=False))
print(len(refs), "references")
