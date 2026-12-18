"""Make a private variant for one-position token embeddings in the pinned CPU build."""
import shlex, subprocess
from pathlib import Path

build = Path(__file__).resolve().parents[1] / "build"
cmds = subprocess.check_output(
    ["ninja", "-C", str(build), "-t", "commands", "llama"], text=True
).splitlines()
ld = shlex.split(next(s for s in cmds if " -dynamiclib " in s and " -o bin/libllama." in s))[2:-2]
changes = {
    "llama-context": (
        "const bool output_all   = cparams.embeddings;",
        "const bool output_all = cparams.embeddings && !(cparams.pooling_type==LLAMA_POOLING_TYPE_NONE && cparams.n_outputs_max==1);",
    ),
    "llama-graph": (
        "if (cparams.embeddings && (pooling_type != LLAMA_POOLING_TYPE_NONE || has_dense))",
        "if (cparams.embeddings && (pooling_type != LLAMA_POOLING_TYPE_NONE || has_dense || cparams.n_outputs_max==1))",
    ),
}
compiles = []
for name, (old, new) in changes.items():
    cmd = shlex.split(next(s for s in cmds if s.endswith("/" + name + ".cpp")))
    obj = cmd[cmd.index("-o") + 1]
    t = Path(cmd[-1]).read_text()
    if t.count(old) != 1:
        raise RuntimeError("llama.cpp version differs")
    file = build / f"last-{name}.cpp"
    file.write_text(t.replace(old, new))
    cmd[-1] = str(file)
    out = f"last-{name}.o"
    ld[ld.index(obj)] = out
    compiles.append(subprocess.Popen([s.replace(obj, out) for s in cmd], cwd=build))
if any([p.wait() for p in compiles]):
    raise RuntimeError("compiler error")
ld[ld.index("-o") + 1] = "bin/last.dylib"
subprocess.run(ld, cwd=build, check=True)
