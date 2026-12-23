"""Chapter 23: check that the chapter and the programs agree.

Two checks on doc/BookML/chapter23.tex:

  1. every line of program output quoted in the chapter is a line of
     chapter23.txt (the output of run_chapter23.py);
  2. every function or class shown in a listing is, line by line, the
     function or class of that name in one of the modules in this directory.

Run:  python check_quotes.py        (after re-running run_chapter23.py)
"""
import ast
import glob
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEX = os.path.join(HERE, "..", "..", "chapter23.tex")
OUTPUT = ("chapter23.txt",)


def blocks(tex):
    """The Python environments of the chapter: (is_code, text) pairs."""
    pattern = r"\\begin\{Python\}\{\}\n(.*?)\\end\{Python\}"
    for match in re.finditer(pattern, tex, re.S):
        text = match.group(1).rstrip("\n")
        try:
            ast.parse(text)
            yield True, text
        except SyntaxError:
            yield False, text              # captured output, not source


def definitions(source):
    """name -> source text of the top-level functions and classes."""
    lines, found = source.split("\n"), {}
    for node in ast.parse(source).body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            first = min([node.lineno]
                        + [d.lineno for d in node.decorator_list]) - 1
            found[node.name] = "\n".join(lines[first:node.end_lineno])
    return found


if __name__ == "__main__":
    tex = open(TEX).read()
    output = set()
    for name in OUTPUT:
        output |= {line.rstrip() for line in open(os.path.join(HERE, name))}
    modules = {}
    for path in glob.glob(os.path.join(HERE, "*.py")):
        if not re.match(r"\d\d_", os.path.basename(path)):   # not extracted
            for name, text in definitions(open(path).read()).items():
                modules.setdefault(name, []).append(text)
    n_out = n_code = errors = 0
    for is_code, text in blocks(tex):
        if is_code:
            for name, listing in definitions(text).items():
                n_code += 1
                if listing not in modules.get(name, []):
                    errors += 1
                    print(f"listing differs from the module: {name}")
        else:
            for line in text.split("\n"):
                n_out += 1
                if line.rstrip() not in output:
                    errors += 1
                    print(f"quoted line not in the program output: {line}")
    print(f"{n_out} quoted output lines and {n_code} listed definitions"
          f" checked, {errors} differences")
    sys.exit(1 if errors else 0)
