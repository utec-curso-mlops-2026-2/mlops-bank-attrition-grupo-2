"""Genera docs/informe/informe_tecnico.pdf sin LaTeX: pandoc -> Typst -> PDF.

Alternativa a build_pdf.sh (pandoc + xelatex) para equipos sin TeX, p.ej. Windows.
Requiere solo paquetes de pip:  pip install pypandoc_binary typst
Uso:  python docs/informe/build_pdf_typst.py
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import pypandoc
import typst

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
SRC = HERE / "informe_tecnico.md"
TYP = HERE / "informe_tecnico.typ"
PDF = HERE / "informe_tecnico.pdf"


def main() -> None:
    # como build_pdf.sh: el filtro pendientes.lua resuelve las imagenes relativas a este dir
    os.chdir(HERE)
    pypandoc.convert_file(
        str(SRC),
        "typst",
        outputfile=str(TYP),
        extra_args=[
            "--standalone",
            f"--lua-filter={HERE / 'pendientes.lua'}",
            f"--resource-path={HERE}",
            f"--metadata-file={HERE / 'typst_meta.yaml'}",
            "-V",
            "papersize=a4",
            "-V",
            "fontsize=10pt",
            "-V",
            "mainfont=Arial",
            "-V",
            "lang=es",
        ],
    )
    # Las tablas pipe largas salen con anchos fijos iguales: la primera columna (etiquetas) recibe
    # el doble de ancho y el resto se reparte; sin justificar y con letra algo menor.
    text = TYP.read_text(encoding="utf-8")
    text = re.sub(
        r"columns: \(([^()]*%[^()]*)\)",
        lambda m: "columns: (2fr, " + "1fr, " * (m.group(1).count("%") - 1) + ")",
        text,
    )
    rules = "#show table: set par(justify: false)\n#show table: set text(size: 8.5pt)\n\n"
    text = re.sub(r"^= ", lambda m: rules + m.group(0), text, count=1, flags=re.M)
    TYP.write_text(text, encoding="utf-8")
    # root = docs/ para que las imagenes ../architecture y ../evidencias se resuelvan
    PDF.write_bytes(typst.compile(str(TYP), root=str(DOCS)))
    TYP.unlink()
    print(f"PDF: {PDF}")


if __name__ == "__main__":
    main()
