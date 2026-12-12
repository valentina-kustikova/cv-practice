"""Подготовить данные, CPU-среду и опционально OpenCV DNN с CUDA."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

from detection.download_dataset import main as prepare_dataset

ROOT = Path(__file__).resolve().parent


def install_environment(name, requirements):
    env = ROOT / name
    venv.EnvBuilder(with_pip=True).create(env)
    python = env / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
    subprocess.run([str(python), "-m", "pip", "install", "--timeout", "120",
                    "-r", str(ROOT / requirements)], check=True)
    return python


def install_cuda():
    python = install_environment(".venv-cuda", "requirements-cuda.txt")
    site = python.parents[1] / "Lib" / "site-packages"
    # Windows ищет DLL расширений Python только в зарегистрированных каталогах.
    (site / "opencv_cuda_paths.py").write_text(
        """import os
from pathlib import Path

folders = list((Path(__file__).parent / "nvidia").glob("*/bin"))
handles = [os.add_dll_directory(str(folder)) for folder in folders]
os.environ["PATH"] = os.pathsep.join([*(str(p) for p in folders), os.environ["PATH"]])
""", encoding="utf-8")
    (site / "opencv_cuda_paths.pth").write_text("import opencv_cuda_paths\n", encoding="ascii")
    subprocess.run([str(python), "-c", """
import cv2
targets = cv2.dnn.getAvailableTargets(cv2.dnn.DNN_BACKEND_CUDA)
if cv2.dnn.DNN_TARGET_CUDA not in targets:
    raise SystemExit("OpenCV DNN CUDA unavailable. Check your NVIDIA GPU and driver.")
print("OpenCV", cv2.__version__, "DNN CUDA ready")
"""], check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cuda", action="store_true", help="Также создать .venv-cuda для Windows x64")
    args = parser.parse_args()
    if args.cuda and (sys.platform != "win32" or sys.maxsize <= 2**32):
        parser.error("--cuda requires Windows x64 and 64-bit Python")
    install_environment(".venv", "requirements.txt")
    prepare_dataset()
    if args.cuda:
        install_cuda()


if __name__ == "__main__":
    main()
