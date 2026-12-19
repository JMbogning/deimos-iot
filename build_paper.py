import json, re

F = json.load(open("results/fill.json"))
E = json.load(open("results/summary.json"))["est"]
F["F_FORGET_NO"] = f"{E['F_forget']['mean']:.3f}"
F["F_FORGET_EWC"] = f"{E['E_forget']['mean']:.3f}"
t = open("template_v4.tex").read()
for k in sorted(F, key=len, reverse=True):
    t = t.replace(f"@@{k}@@", str(F[k]))
left = re.findall(r"@@[A-Z_0-9a-z]+@@", t)
print("unfilled placeholders:", left)
open("deimos_v4.tex", "w").write(t)
print("written", len(t), "chars;", t.count("\\todo{"), "todo markers (incl. macro def)")
