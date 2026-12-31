"""Compile generated CUDA kernels to machine code with the real NVRTC.  Needs no GPU: `pip download nvidia-cuda-nvrtc` has it.

    UC_EMU_SAVE=/tmp/kernels UC_CUDA_EMU=1 pytest tests/week08        # save every kernel the tests run
    python tools/check_cuda.py /tmp/kernels [--nvrtc libnvrtc.so]     # compile them for each architecture

The emulator (reference/cuda_emu) checks what kernels compute; this checks that NVIDIA's compiler and assembler accept
them: inline tensor-core assembly, and the 48 KB limit on shared memory.
"""
import argparse, ctypes, multiprocessing, os, pathlib, sys
from ctypes import byref, c_char_p, c_int, c_size_t, c_void_p

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent / "compiler"))
from uc.runtime.cuda import Nvrtc

_rtc = None


def _init(path):
  global _rtc
  _rtc = Nvrtc(path)
  _rtc.lib.nvrtcGetCUBINSize.argtypes = [c_void_p, ctypes.POINTER(c_size_t)]


def check(path: pathlib.Path) -> list[str]:
  """Problems with one kernel, [] if it is fine."""
  src, lib, bad = path.read_text(), _rtc.lib, []
  for arch in (80, 90) if "mma.sync" in src else (75, 80, 90):
    if arch not in _rtc.archs:
      continue
    prog, n = c_void_p(), c_size_t()
    lib.nvrtcCreateProgram(byref(prog), src.encode(), path.name.encode(), 0, None, None)
    opts = [f"--gpu-architecture=sm_{arch}".encode(), b"-default-device"]     # sm_, not compute_: also run the assembler
    if lib.nvrtcCompileProgram(prog, len(opts), (c_char_p * len(opts))(*opts)) != 0:
      lib.nvrtcGetProgramLogSize(prog, byref(n))
      log = ctypes.create_string_buffer(n.value + 1)
      lib.nvrtcGetProgramLog(prog, log)
      bad.append(f"sm_{arch}: {log.value.decode(errors='replace')[:2000]}")
    elif lib.nvrtcGetCUBINSize(prog, byref(n)) != 0 or n.value == 0:
      bad.append(f"sm_{arch}: no machine code")
    lib.nvrtcDestroyProgram(byref(prog))
  return bad


if __name__ == "__main__":
  ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  ap.add_argument("dir", type=pathlib.Path)
  ap.add_argument("--nvrtc", default=os.environ.get("UC_LIBNVRTC"))
  args = ap.parse_args()
  files = sorted(args.dir.glob("*.cu"))
  if not files:
    sys.exit(f"no .cu files in {args.dir}")
  _init(args.nvrtc)
  with multiprocessing.get_context("spawn").Pool(min(4, os.cpu_count()), _init, (args.nvrtc,)) as pool:
    results = pool.map(check, files, chunksize=4)
  for f, bad in zip(files, results):
    for b in bad:
      print(f"{f}\n  {b}")
  tc = sum("mma.sync" in f.read_text() for f in files)
  failed = sum(map(bool, results))
  print(f"NVRTC {'.'.join(map(str, _rtc.version))}: {len(files) - failed} of {len(files)} kernels compile ({tc} use tensor cores)")
  sys.exit(1 if failed else 0)
