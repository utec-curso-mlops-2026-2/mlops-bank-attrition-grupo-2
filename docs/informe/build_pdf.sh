#!/usr/bin/env bash
# Genera docs/informe/informe_tecnico.pdf (requiere pandoc >= 3 y xelatex).
# Las capturas faltantes se muestran como "Captura pendiente" (pendientes.lua).
set -euo pipefail
cd "$(dirname "$0")"
pandoc informe_tecnico.md -o informe_tecnico.pdf \
  --pdf-engine=xelatex --lua-filter=pendientes.lua \
  -V geometry:margin=1.8cm -V fontsize=10pt -V mainfont="Helvetica" \
  -V colorlinks=true -V linkcolor=black -V urlcolor=blue \
  -V table-use-row-colors=false
echo "PDF: $(pwd)/informe_tecnico.pdf"
command -v pdfinfo >/dev/null && pdfinfo informe_tecnico.pdf | grep Pages || true
