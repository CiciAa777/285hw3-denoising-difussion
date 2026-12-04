"""Compile the editable report with pdfLaTeX; no training or evaluation is performed."""
import argparse
import subprocess
from pathlib import Path


def main():
    here = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-directory", type=Path, default=here/"build")
    args = parser.parse_args()
    output = args.output_directory.resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error",
               "-output-directory="+str(output), "-jobname=hw3_ddpm_histopathology", "main.tex"]
    for index in range(2):
        result = subprocess.run(command, cwd=here, capture_output=True, text=True,
                                encoding="utf-8", errors="replace")
        (output/f"compile_{index+1}.log").write_text(result.stdout+result.stderr, encoding="utf-8")
        result.check_returncode()
    print(output/"hw3_ddpm_histopathology.pdf")


if __name__ == "__main__":
    main()
