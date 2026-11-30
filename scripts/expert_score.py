"""Score the expert check: agreement between expert verdicts and the automatic audit.

Input : results/expert/expert_ratings.csv (one row per evidence set; verify = Yes/Partly/No, trust = 1-5)
Output: results/expert/expert_summary.csv, results/expert/table_expert.tex
"""
import os
import pandas as pd

D = os.path.join(os.path.dirname(__file__), "..", "results", "expert")
R = pd.read_csv(os.path.join(D, "expert_ratings.csv"))
R["expert_yes"] = (R.verify == "Yes").astype(int)
n = len(R)
agree = int((R.expert_yes == R.audit_sufficient).sum())
po = agree / n
p1, p2 = R.expert_yes.mean(), R.audit_sufficient.mean()
pe = p1 * p2 + (1 - p1) * (1 - p2)
kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
print(f"sets={n} agreement={agree}/{n} kappa={kappa:.2f}")
order = ["EPS", "Exclusion-aware closure", "Conflict-free (CONSIST-inspired)", "PPR relevance"]
names = {"EPS": "EPS", "Exclusion-aware closure": "Exclusion-aware closure",
         "Conflict-free (CONSIST-inspired)": "Conflict-free", "PPR relevance": "PPR"}
rows = []
for m in order:
    g = R[R.method == m]
    rows.append(dict(method=names[m], sets=len(g), audit_pass=int(g.audit_sufficient.sum()),
                     yes=int((g.verify == "Yes").sum()), partly=int((g.verify == "Partly").sum()),
                     no=int((g.verify == "No").sum()), trust=g.trust.mean(),
                     trust_min=int(g.trust.min()), trust_max=int(g.trust.max())))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(D, "expert_summary.csv"), index=False)
body = "\n".join(f"{r.method} & {r.sets} & {r.audit_pass} & {r.yes} & {r.partly} & {r.no} & "
                 f"{r.trust:.1f} ({r.trust_min}--{r.trust_max}) \\\\" for r in S.itertuples())
tex = ("\\begin{table}[t]\\centering\\small\n"
       "\\caption{Expert check: verdicts of a materials scientist on 20 evidence sets (10 cases, two blinded sets each, "
       "$\\beta=0.3$) against the automatic canonical audit. Verify: could the stated answer be confirmed from the set "
       f"alone. Agreement between ``Yes'' and audit pass: {agree}/{n} sets (Cohen's $\\kappa={kappa:.2f}$).}}"
       "\\label{tab:expert}\n\\begin{tabular}{lcccccc}\\toprule\n"
       "Method & Sets & Audit pass & Yes & Partly & No & Trust, mean (range) \\\\\\midrule\n"
       + body + "\n\\bottomrule\\end{tabular}\n\\end{table}\n")
open(os.path.join(D, "table_expert.tex"), "w").write(tex)
