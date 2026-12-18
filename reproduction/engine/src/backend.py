"""Build an opt-in CPU library and assemble isolated dynamic-library directories."""
import shlex, shutil, subprocess, hashlib, json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
build = root / "build"
src = root / "src"
bin = build / "bin"


def build_cpu():
    cmds = subprocess.check_output(
        ["ninja", "-C", str(build), "-t", "commands", "ggml-cpu"], text=True
    ).splitlines()
    cc = shlex.split(next(s for s in cmds if s.endswith("/ggml-cpu/ggml-cpu.c")))
    ld = shlex.split(next(s for s in cmds if " -dynamiclib " in s and " -o bin/libggml-cpu." in s))[
        2:-2
    ]
    obj = cc[cc.index("-o") + 1]
    c = Path(cc[-1]).read_text()
    changes = [
        ("void ggml_compute_forward_mul_mat(\n", (src / "direct.inc").read_text()),
        (
            "    // the FWHT writes F32 only, a BF16 dst takes the general path",
            "    if (yds_mode && yds_mat(params,dst)) return;",
        ),
        (
            "    // extra_buffer op?",
            """    if (yds_mode && yds_hook.evaluate && tensor->op==GGML_OP_MUL_MAT &&
        tensor->src[0]->data==yds_hook.weight && yds_mat(params,tensor)) return;""",
        ),
        ("static int ggml_cpu_try_fuse_ops(", (src / "direct_fuse.inc").read_text()),
        (
            "    if (node->op == GGML_OP_RMS_NORM) {",
            """    if (yds_mode>=2) {
        int taken=yds_fuse(cgraph,node_n,params);
        if (taken) return taken;
    }""",
        ),
    ]
    for needle, before in changes:
        if c.count(needle) != 1:
            raise RuntimeError("Unexpected upstream source")
        c = c.replace(needle, before + "\n" + needle)
    file = build / "direct.c"
    file.write_text(c)
    cc[-1] = str(file)
    cc = [s.replace(obj, "direct.o") for s in cc]
    ld[ld.index(obj)] = "direct.o"
    ld[ld.index("-o") + 1] = "bin/direct.dylib"
    subprocess.run(cc, cwd=build, check=True)
    subprocess.run(ld, cwd=build, check=True)


def assemble():
    record = {}
    for variant in ("stock", "yds", "audit"):
        destination = build / variant
        destination.mkdir(exist_ok=True)
        files = {p.name: p for p in bin.glob("lib*.1.dylib")}
        if variant != "stock":
            files["libggml-cpu.1.dylib"] = bin / "direct.dylib"
        if variant == "audit":
            files["libllama.1.dylib"] = bin / "last.dylib"
        for f in ("bridge.dylib", "screen.dylib"):
            files[f] = root / f
        record[variant] = {}
        for name, path in files.items():
            target = destination / name
            shutil.copy2(path, target)
            record[variant][name] = hashlib.sha256(target.read_bytes()).hexdigest()
    if record["stock"]["libggml-cpu.1.dylib"] == record["yds"]["libggml-cpu.1.dylib"]:
        raise RuntimeError("CPU selection")
    (build / "libraries.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    build_cpu()
    assemble()
