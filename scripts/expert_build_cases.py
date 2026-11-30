import json, random, glob, re, os
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.worksheet.datavalidation import DataValidation
from openpyxl.utils import get_column_letter

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
P = [json.loads(l) for l in open(f"{R}/llm/prompts.jsonl")]
FL = pd.read_csv(f"{R}/llm/llm_per_prompt_gemini-flash-latest.csv").set_index("id")
LT = pd.read_csv(f"{R}/llm/llm_per_prompt_gemini-3.1-flash-lite.csv").set_index("id")
RES = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/qmof_main/seed_?.csv"))])
LEVEL = {"hle17": "HLE17", "hse06_10hf": "HSE06* (10% HF)", "hse06": "HSE06"}
SHORT = {"hle17": "HLE17", "hse06_10hf": "HSE06*", "hse06": "HSE06"}

byq = {}
for p in P:
    if p["budget"] == 0.3:
        byq.setdefault((p["seed"], p["qid"]), {})[p["method"]] = p
qs = sorted(byq); rng = random.Random(7)
con = [q for q in qs if byq[q]["EPS"]["ref_contested_any"]]
unc = [q for q in qs if not byq[q]["EPS"]["ref_contested_any"]]
pick = [(q, "Conflict-free (CONSIST-inspired)") for q in rng.sample(con, 4)]
rest = [q for q in con if q not in [x for x, _ in pick]]
pick += [(q, "Exclusion-aware closure") for q in rng.sample(rest, 2)]
pick += [(rng.choice([q for q in unc if byq[q]["EPS"]["cond"] == "hle17"]), "Exclusion-aware closure"),
         (rng.choice([q for q in unc if byq[q]["EPS"]["cond"] == "hse06"]), "Exclusion-aware closure"),
         (rng.choice([q for q in unc if byq[q]["EPS"]["cond"] == "hse06_10hf"]), "PPR relevance"),
         (rng.choice([q for q in unc if byq[q]["EPS"]["cond"] == "hse06"]), "PPR relevance")]
rng.shuffle(pick)

def parse(prompt):
    nodes, edges, sec = {}, [], None
    for line in prompt.splitlines():
        if line.startswith("NODES"): sec = "n"; continue
        if line.startswith("EDGES"): sec = "e"; continue
        if line.startswith("AUDIT CERTIFICATE"): sec = None; continue
        if sec == "n" and " | " in line:
            i, t, c = line.split(" | ", 2); nodes[i] = (t, c)
        elif sec == "e":
            m = re.match(r"(\S+) --(\S+)--> (\S+)", line)
            if m: edges.append(m.groups())
    return nodes, edges

def lines_for(p):
    nodes, edges = parse(p["prompt"]); out = {}
    for s, r, t in edges: out.setdefault((s, r), []).append(t)
    g = lambda s, r: out.get((s, r), [])
    want = LEVEL[p["cond"]]; lv = SHORT[p["cond"]]
    cands = [c.strip() for c in re.search(r"CANDIDATES: (.*)", p["prompt"]).group(1).split(",")]
    claims = [n for n, (t, _) in nodes.items() if t == "Claim"]
    val = {c: float(nodes[c][1].split("= ")[1].split()[0]) for c in claims}
    def info(c):
        L = [nodes[k][1].split("= ")[1] for k in g(c, "measuredUnder")]
        Q = ["DFT" if "DFT" in nodes[k][1] else "ML" for k in g(c, "qualifiedBy")]
        S = [("ML model" if "prediction" in nodes[k][1] else "QMOF") for e in g(c, "supportedBy") for k in g(e, "prov:wasAttributedTo")]
        return (L[0] if L else None), (Q[0] if Q else None), (S[0] if S else None)
    rows = []
    for m in cands:
        mine = [c for c in claims if m in g(c, "about")]
        excl = any(m in g(x, "exclusionOf") and nodes[x][1].split("at level ")[1].split()[0] == lv
                   for x, (t, _) in nodes.items() if t == "ExclusionRecord")
        parts, undoc, other = [], [], 0
        for c in mine:
            L, Q, S = info(c)
            if L is None or Q is None or S is None:
                undoc.append(c); continue
            if L != want: other += 1; continue
            if Q == "DFT":
                s = f"{lv} DFT value {val[c]:.2f} eV (source: QMOF)"
                conf = g(c, "contradicts") + [o for o in claims if c in g(o, "contradicts")]
                for o in conf:
                    L2, Q2, S2 = info(o)
                    s += (f"; conflicting ML prediction {val[o]:.2f} eV (source: ML model)" if Q2 == "ML" and S2
                          else f"; conflicting value {val[o]:.2f} eV (type or source not shown)")
                parts.insert(0, s)
        for c in mine:
            L, Q, S = info(c)
            if c in undoc or L != want or Q != "ML": continue
            if not any(c in g(d, "contradicts") or d in g(c, "contradicts") for d in mine if info(d)[1] == "DFT" and info(d)[0] == want):
                parts.append(f"{lv} ML prediction {val[c]:.2f} eV (source: ML model)")
        if excl: parts.append(f"No {lv} value in QMOF (database lookup record)")
        if undoc: parts.append("value(s) " + ", ".join(f"{val[c]:.2f}" for c in sorted(undoc, key=val.get)) + " eV, level of theory / DFT-or-ML / source not shown")
        if other: parts.append(f"{other} value(s) at other levels of theory")
        rows.append((m, "; ".join(parts) if parts else "Nothing kept"))
    return rows

def question(p):
    lv = LEVEL[p["cond"]]
    return (f"Which of the 20 MOFs has the largest band gap at {lv}?" if p["op"] == "argmax"
            else f"Which of the 20 MOFs have a band gap above 2.5 eV at {lv}?")
def answer(p):
    res = p["ref_result"] if isinstance(p["ref_result"], list) else [p["ref_result"]]
    return ", ".join(r + (" (contested)" if r in set(p["ref_contested"]) else "") for r in res)

F = "Arial"
T = Font(name=F, size=14, bold=True); S = Font(name=F, size=11, bold=True, color="1F3864")
B = Font(name=F, size=10); BB = Font(name=F, size=10, bold=True)
H = Font(name=F, bold=True, color="FFFFFF", size=10); HF = PatternFill("solid", fgColor="1F3864")
IN = PatternFill("solid", fgColor="FFF2CC"); GR = PatternFill("solid", fgColor="EDEDED")
WR = Alignment(wrap_text=True, vertical="top"); th = Side(style="thin", color="BFBFBF"); BOX = Border(th, th, th, th)

wb = Workbook(); ws = wb.active; ws.title = "Start here"
ws.column_dimensions["A"].width = 100
txt = [("Expert check: can you verify these AI answers from the evidence shown?", T), ("", B),
 ("An AI answers band-gap questions about 20 MOFs from QMOF. The evidence behind each answer is reduced to a small set. We would like your view on whether such a reduced set lets a materials scientist check the answer.", B), ("", B),
 ("What to do (about 30–45 minutes):", S),
 ("•  There are 10 cases (one sheet each). Each case shows a question, the answer to check, and two evidence sets, A and B.", B),
 ("•  Each evidence set has one line per MOF saying what is kept: a value with its level of theory, whether it is DFT or an ML prediction, its source, any conflicting value, or a record that QMOF has no value at that level.", B),
 ("•  Under each evidence set, answer three short questions in the yellow cells:", B),
 ("      1. Could you verify the answer from this evidence alone?  (Yes / Partly / No)", B),
 ("      2. How much would you trust the answer?  (1 = not at all, 5 = fully)", B),
 ("      3. Optional: what is missing or would you want to see?", B), ("", B),
 ("Notes: values are real QMOF data; ML predictions come from a simple regression model, and a conflict means they differ from the DFT value by more than 1 eV. Please judge whether the answer can be checked, not whether QMOF's DFT values are physically right. Which method produced A or B is hidden.", B), ("", B),
 ("At the end there is one optional general question (last sheet). Please return the file by email. Thank you!", BB)]
for i, (t, f) in enumerate(txt, 1):
    c = ws.cell(i, 1, t); c.font = f; c.alignment = WR

dv1 = DataValidation(type="list", formula1='"Yes,Partly,No"', allow_blank=True)
dv2 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
key = []
for ci, (q, base) in enumerate(pick, 1):
    opts = ["EPS", base]; rng.shuffle(opts)
    sh = wb.create_sheet(f"Case {ci:02d}"); sh.add_data_validation(dv1) if ci == 1 else None
    sh.column_dimensions["A"].width = 16; sh.column_dimensions["B"].width = 100
    p0 = byq[q]["EPS"]
    sh["A1"] = f"Case {ci:02d}"; sh["A1"].font = T
    sh["A2"] = "Question"; sh["A2"].font = BB; sh["B2"] = question(p0); sh["B2"].font = B
    sh["A3"] = "Answer to check"; sh["A3"].font = BB; sh["B3"] = answer(p0); sh["B3"].font = B; sh["B3"].alignment = WR
    r = 5
    d1 = DataValidation(type="list", formula1='"Yes,Partly,No"', allow_blank=True)
    d2 = DataValidation(type="list", formula1='"1,2,3,4,5"', allow_blank=True)
    sh.add_data_validation(d1); sh.add_data_validation(d2)
    for li, meth in enumerate(opts):
        L = "AB"[li]; p = byq[q][meth]
        sh.cell(r, 1, f"Evidence set {L}").font = S; r += 1
        for j, h in enumerate(["MOF", "What the evidence shows"], 1):
            c = sh.cell(r, j, h); c.font = H; c.fill = HF; c.border = BOX
        r += 1
        for m, t in lines_for(p):
            a = sh.cell(r, 1, m); b = sh.cell(r, 2, t)
            for c in (a, b): c.font = B; c.alignment = WR; c.border = BOX
            if t == "Nothing kept": a.fill = b.fill = GR
            r += 1
        r += 1
        for lab, dv in [("1. Verify from this alone?", d1), ("2. Trust (1–5)", d2), ("3. Missing / comments (optional)", None)]:
            sh.cell(r, 1, lab).font = BB; sh.cell(r, 1).alignment = WR
            c = sh.cell(r, 2); c.fill = IN; c.border = BOX; c.font = B; c.alignment = WR
            if dv: dv.add(c.coordinate)
            else: sh.row_dimensions[r].height = 36
            r += 1
        r += 2
        rid = f"s{q[0]}-q{q[1]}-{meth.split()[0]}-30"
        res = RES[(RES.seed == q[0]) & (RES.qid == q[1]) & (RES.method == meth) & (RES.budget == 0.3)].iloc[0]
        key.append(dict(case=f"Case {ci:02d}", set=L, method=meth, query=f"seed {q[0]} / qid {q[1]}", level=LEVEL[p["cond"]],
                        contested=bool(p["ref_contested_any"]), audit_sufficient=int(res.audit_sufficient),
                        independent_audit=int(res.indep_audit), conservative_correct=int(res.correct_conservative),
                        flash_correct=int(FL.loc[rid, "correct"]), flash_lite_correct=int(LT.loc[rid, "correct"])))
    sh.freeze_panes = "A4"

gq = wb.create_sheet("General question (optional)")
gq.column_dimensions["A"].width = 100
gq["A1"] = "One general question (optional)"; gq["A1"].font = T
gq["A3"] = ("To check a band-gap comparison like these, we assume you need for every MOF either its value with level of theory, "
            "DFT/ML type and source, or a record that QMOF has no value at that level, plus any conflicting value on the answer. "
            "Would you add or drop anything?")
gq["A3"].font = BB; gq["A3"].alignment = WR; gq.row_dimensions[3].height = 48
gq["A4"].fill = IN; gq["A4"].alignment = WR; gq.row_dimensions[4].height = 120
wb.save(os.path.join(R, "expert", "expert_check_cases.xlsx"))

kb = Workbook(); ks = kb.active; ks.title = "Answer key"
K = pd.DataFrame(key)
for j, h in enumerate(K.columns, 1):
    c = ks.cell(1, j, h); c.font = H; c.fill = HF; ks.column_dimensions[get_column_letter(j)].width = 18
for i, row in enumerate(K.itertuples(index=False), 2):
    for j, v in enumerate(row, 1): ks.cell(i, j, v).font = B
ks.cell(len(K) + 3, 1, "KEEP PRIVATE — do not send. Values from the released results at beta = 0.3 (1 = yes).").font = Font(name=F, bold=True, color="C00000")
kb.save(os.path.join(R, "expert", "expert_check_answer_key.xlsx"))
print(K.to_string())
