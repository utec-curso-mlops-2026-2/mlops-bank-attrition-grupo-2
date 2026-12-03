-- Reemplaza imagenes que aun no existen por un recuadro "Captura pendiente".
-- Permite generar el PDF antes de tener todas las capturas del anexo.
local function exists(path)
  local f = io.open(path, "r")
  if f then f:close() return true end
  return false
end

function Image(img)
  if exists(img.src) then return nil end
  local text = "Captura pendiente: guardar en " .. img.src:gsub("^%.%./", "docs/")
  if FORMAT:match("latex") then
    return pandoc.RawInline("latex",
      "\\fbox{\\parbox{0.9\\linewidth}{\\centering\\small\\textit{" ..
      text:gsub("([_#%%&$])", "\\%1") .. "}}}")
  end
  return pandoc.Emph(pandoc.Str("[" .. text .. "]"))
end
