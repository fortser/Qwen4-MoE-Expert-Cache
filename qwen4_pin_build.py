"""Build an isolated cf15641df experiment with protection on both eviction paths."""
import argparse
from pathlib import Path
import shutil
import subprocess

import qwen4_e6_build as e6
import qwen4_expert_cache as q


CUDA_FILE = Path("ggml/src/ggml-cuda/moe-cache.cu")
CUDA_SHA = "bd0bb47fde6f6cffaf5986c0ea09176ce5e238e8f5cc5b321b74f1c850faf480"


def replace_once(text, anchor, update):
    q.require(text.count(anchor) == 1, f"Изменился участок движка {anchor[:60]}")
    return text.replace(anchor, update)


def cuda_patch(text):
    # Slot ref = -1 is permanent. The separate epoch array retains its original purpose.
    text = replace_once(text, "            ref[s] = 1;", "            if (ref[s] >= 0) ref[s] = 1;")
    return replace_once(text, "active && (uint32_t) pin[s] == epoch",
                        "active && (ref[s] < 0 || (uint32_t) pin[s] == epoch)")


def core_patch(text):
    text = e6.instrument(text)
    text = replace_once(text, "    std::vector<int32_t>   key_of;",
                        "    std::vector<int32_t> protected_key;\n    std::vector<int32_t>   key_of;")
    text = replace_once(text, "key_of.assign(n_slots, -1);",
                        "protected_key.assign(n_slots, -1);\n        key_of.assign(n_slots, -1);")
    text = replace_once(text, "if (!is_selected(il, key_of[s]))",
                        "if (protected_key[s] < 0 && !is_selected(il, key_of[s]))")
    anchor = "std::copy(g.lru.key_of.begin(), g.lru.key_of.end(), buf.begin());"
    text = replace_once(text, anchor, anchor + """
        for (int s = 0; s < g.n_slots; ++s) {
            if (g.lru.protected_key[s] >= 0) {
                GGML_ASSERT(g.lru.key_of[s] == g.lru.protected_key[s]);
                buf[g.n_slots + s] = -1;
            }
        }""")
    text = replace_once(text, "const int32_t key = dev_key_of[s];", """const int32_t key = dev_key_of[s];
            GGML_ASSERT(protected_key[s] < 0 || (key == protected_key[s] && dev_ref[s] == -1));""")
    return replace_once(text, "if (file_name && seed_check) {", """
        if (file_name && getenv("Q4LAB_PIN")) {
            size_t protected_count = 0;
            for (group & g : groups) {
                // One layer may request every expert at once, including during prefill.
                if (!g.dev_lookup || g.n_slots - g.lru.n_filled < g.lru.n_expert) {
                    throw std::runtime_error("insufficient dynamic slots for pinned cache");
                }
                g.lru.protected_key = g.lru.key_of;
                protected_count += g.lru.n_filled;
                ++g.gen;
            }
            if (protected_count != requested.size()) {
                throw std::runtime_error("incomplete pinned profile");
            }
            LLAMA_LOG_INFO("Q4LAB pinned: %zu slots\\n", protected_count);
        }
        if (file_name && seed_check) {""")


def build_cuda(out):
    src = out/"src"
    cuda = src/CUDA_FILE
    original = (q.ROOT/CUDA_FILE).read_text(encoding="utf8")
    q.require(q.sha(q.ROOT/CUDA_FILE) == CUDA_SHA, "Неизвестная версия CUDA lookup")
    patched = cuda_patch(original)
    if cuda.read_text(encoding="utf8") != patched:
        cuda.write_text(patched, encoding="utf8")
    build = out/"cuda"
    env = q.environment()
    env["NVCC_PREPEND_FLAGS"] = "-allow-unsupported-compiler -D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"
    cmds = [
        ["cmake", "-G", "Ninja", "-S", src, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_BUILD_COMMON=OFF", "-DLLAMA_BUILD_APP=OFF", "-DLLAMA_OPENSSL=OFF",
         "-DGGML_BACKEND_DL=ON", "-DGGML_NATIVE=OFF", "-DGGML_CUDA=ON",
         "-DCMAKE_CUDA_ARCHITECTURES=86-real", "-DBUILD_SHARED_LIBS=ON"],
        ["cmake", "--build", build, "--target", "ggml-cuda", "--parallel", "3"]]
    with (out/"cuda-build.log").open("ab") as log:
        for cmd in cmds:
            subprocess.run(cmd, env=env, check=True, stdout=log, stderr=subprocess.STDOUT,
                           creationflags=q.HIDDEN, timeout=5400)
    target = out/"candidate"
    dll = target/"ggml-cuda.dll"
    shutil.copyfile(build/"bin"/dll.name, dll)
    devices = q.run([target/"llama-server.exe", "--list-devices"], q.environment())
    q.require("CUDA0" in devices and "3060" in devices, devices)
    q.save(target/"pin-build.json", dict(source=CUDA_SHA, kernel=q.sha(cuda), cuda=q.sha(dll),
                                        commands=cmds, devices=devices, builder=q.sha(Path(__file__))))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    root = args.folder.resolve()
    root.mkdir(parents=True, exist_ok=True)
    q.require(not (root/"candidate/pin-build.json").exists(), "Сборка уже зафиксирована")
    if not (root/"candidate/build.json").exists():
        q.build_candidate(root, instrument=core_patch)
    build_cuda(root)
