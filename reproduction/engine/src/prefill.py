"""Build the separate prompt-processing follow-up without changing the original benchmark libraries."""
from backend import src, build, bin, subprocess, shlex, shutil, hashlib, json


def compile_one(target, source, code, out):
    cmds = subprocess.check_output(
        ["ninja", "-C", str(build), "-t", "commands", target], text=True
    ).splitlines()
    cc = shlex.split(next(s for s in cmds if s.endswith("/" + source)))
    ld = shlex.split(
        next(s for s in cmds if " -dynamiclib " in s and " -o bin/lib" + target + "." in s)
    )[2:-2]
    obj = cc[cc.index("-o") + 1]
    file = build / ("prefill-" + source)
    file.write_text(code(Path(cc[-1])))
    cc[-1] = str(file)
    cc = [s.replace(obj, file.name + ".o") for s in cc]
    ld[ld.index(obj)] = file.name + ".o"
    ld[ld.index("-o") + 1] = str(out / ("lib" + target + ".1.dylib"))
    subprocess.run(cc, cwd=build, check=True)
    subprocess.run(ld, cwd=build, check=True)


def insert(text, a, b):
    if text.count(a) != 1:
        raise ValueError(a)
    return text.replace(a, b + a)


def cpu_code(path):
    c = (build / "direct.c").read_text()
    c = insert(c, "static int yds_mode;", "#include <Accelerate/Accelerate.h>\n")
    c = insert(
        c,
        "    const int from=4*(blocks*p->ith/p->nth),to=4*(blocks*(p->ith+1)/p->nth);",
        (src / "prefill.inc").read_text(),
    )
    first = c.index("struct ggml_cplan ggml_graph_plan(")
    j = c.index("cur += ggml_tiled_wdata_size(n_tasks, node);", first)
    return (
        c[:j]
        + """if(node->src[0]->type==GGML_TYPE_BF16 && node->ne[1]>=32 &&
                           node->ne[0]<=3072 && node->src[0]->ne[0]<=3072){
                            size_t bytes=(size_t)node->ne[0]*node->src[0]->ne[0]*sizeof(float);
                            cur=MAX(cur,bytes);
                        }
                        """
        + c[j:]
    )


def blas_code(path):
    return insert(
        path.read_text(),
        "            const int64_t min_batch = 32;",
        """            if(src0->type==GGML_TYPE_BF16 && ne0>=32 && ne0<=3072 && ne0%4==0 &&
               ne1>=32 && ne1<=128 && src1->type==GGML_TYPE_F32 &&
               (ne10==640 || ne10==1024 || ne10==2048 || ne10==3072) &&
               ggml_is_matrix(src0) && ggml_is_matrix(src1) && ggml_is_contiguous(src0) &&
               ggml_is_contiguous(src1) && ggml_is_contiguous(op) && !op->src[2])return false;
""",
    )


from pathlib import Path


def assemble():
    out = build / "prefill"
    out.mkdir(exist_ok=True)
    for f in (build / "yds").glob("*.dylib"):
        if f.name not in ("libggml-cpu.1.dylib", "libggml-blas.1.dylib"):
            shutil.copy2(f, out / f.name)
    compile_one("ggml-cpu", "ggml-cpu.c", cpu_code, out)
    compile_one("ggml-blas", "ggml-blas.cpp", blas_code, out)
    record = json.loads((build / "libraries.json").read_text())
    record["prefill"] = {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in out.glob("*.dylib")
    }
    (build / "libraries.json").write_text(json.dumps(record, indent=2) + "\n")


if __name__ == "__main__":
    assemble()
