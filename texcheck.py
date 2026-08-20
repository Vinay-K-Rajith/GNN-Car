"""Static sanity checks for paper/main.tex. No LaTeX toolchain on this box."""
import re, sys, collections

path = sys.argv[1] if len(sys.argv) > 1 else "paper/main.tex"
src = open(path, encoding="utf-8").read()
lines = src.split("\n")
problems = []

# 1. environment balance
stack = []
for n, line in enumerate(lines, 1):
    if line.lstrip().startswith("%"):
        continue
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", line):
        kind, env = m.group(1), m.group(2)
        if kind == "begin":
            stack.append((env, n))
        else:
            if not stack:
                problems.append("L%d: \\end{%s} with empty stack" % (n, env))
            elif stack[-1][0] != env:
                problems.append("L%d: \\end{%s} closes \\begin{%s} from L%d"
                                % (n, env, stack[-1][0], stack[-1][1]))
                stack.pop()
            else:
                stack.pop()
for env, n in stack:
    problems.append("L%d: \\begin{%s} never closed" % (n, env))

# 2. labels and refs
labels = set(re.findall(r"\\label\{([^}]+)\}", src))
dupes = [l for l, c in collections.Counter(
    re.findall(r"\\label\{([^}]+)\}", src)).items() if c > 1]
for d in dupes:
    problems.append("duplicate label: %s" % d)
for r in set(re.findall(r"\\ref\{([^}]+)\}", src)):
    if r not in labels:
        problems.append("undefined \\ref: %s" % r)
unused = labels - set(re.findall(r"\\ref\{([^}]+)\}", src))
for u in sorted(unused):
    problems.append("NOTE unused label: %s" % u)

# 3. citations against the bib
bib = open("citations/references.bib", encoding="utf-8").read()
keys = set(re.findall(r"@\w+\{([^,]+),", bib))
cited = set()
for m in re.finditer(r"\\cite[a-z]*\{([^}]+)\}", src):
    cited.update(k.strip() for k in m.group(1).split(","))
for c in sorted(cited - keys):
    problems.append("citation not in bib: %s" % c)

# 4. graphics present
import os
for g in re.findall(r"\\includegraphics\[[^\]]*\]\{([^}]+)\}", src):
    if not any(os.path.exists(os.path.join(d, g))
               for d in ("figures", "paper/figures", ".")):
        problems.append("missing graphic: %s" % g)

# 5. non-ASCII
for n, line in enumerate(lines, 1):
    for ch in line:
        if ord(ch) > 127:
            problems.append("L%d: non-ASCII %r" % (n, ch))
            break

# 6. tabular column counts vs & counts in body rows
for m in re.finditer(r"\\begin\{tabular\}\{([^}]*)\}(.*?)\\end\{tabular\}",
                     src, re.S):
    spec, body = m.group(1), m.group(2)
    ncol = len(re.findall(r"[lcr]", re.sub(r"[^lcrp@|{}]", "", spec)))
    line_no = src[:m.start()].count("\n") + 1
    for row in body.split("\\\\"):
        row = re.sub(r"(?<!\\)%.*", "", row)
        row = re.sub(r"\\(toprule|midrule|bottomrule|cmidrule|hline)\b\s*", "", row)
        if not row.strip():
            continue
        depth, amps = 0, 0
        for ch in row:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            elif ch == "&" and depth == 0:
                amps += 1
        if "multicolumn" in row:
            continue
        if amps and amps + 1 != ncol:
            problems.append("tabular at L%d: row has %d cells, spec has %d: %s"
                            % (line_no, amps + 1, ncol, row.strip()[:60]))

if problems:
    print("\n".join(problems))
    print("\n%d issue(s)" % len(problems))
else:
    print("clean")
