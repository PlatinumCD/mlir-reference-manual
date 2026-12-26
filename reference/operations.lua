-- Keep operation names and source links available without a client-side fetch.
local function snapshot(file)
  local path = pandoc.path.join({quarto.project.directory, "reference", file})
  local f = assert(io.open(path, "r"))
  local data = f:read("*a")
  f:close()
  return pandoc.json.decode(data)
end

local function escape(text)
  return (text:gsub("&", "&amp;"):gsub("<", "&lt;"):gsub(">", "&gt;"):gsub('"', "&quot;"))
end

local labels = {
  {"operands", "Operands"}, {"settings", "Attributes and properties"},
  {"results", "Results"}, {"regions", "Regions"}, {"successors", "Successors"}
}

local behavior = {
  {"traits", "Named traits"}, {"interfaces", "Interfaces"},
  {"effects", "Declared effects"}, {"hooks", "Custom hooks"}
}

local function fields(op, keys)
  local spans = {}
  for _, field in ipairs(keys) do
    local value = op[field[1]]
    if value then
      table.insert(spans, '<span>' .. field[2] .. ': <code>' .. escape(value) .. '</code></span>')
    end
  end
  return table.concat(spans, " ")
end

function Div(el)
  if not el.classes:includes("op-index") then return end
  local key = el.attributes["dialect"]
  local def = assert(snapshot("operations.json")[key], "No operations for " .. key)
  local dialect = key:match("[^.]+$")
  local repo = snapshot("sources.json")[def.project]
  local url = "https://github.com/" .. repo.repository .. "/blob/" .. repo.revision .. "/"
  local html = {
    '<details class="operation-index" id="operation-index">',
    '<summary>Operation lookup: <code>' .. escape(dialect) .. '</code> (' .. #def.operations .. ')</summary>',
    '<p>Names link to source definitions. Fields describe the definition, not the printed syntax. ',
    '<code>*</code> marks a variadic group and <code>?</code> an explicit optional constraint. ',
    'Settings with defaults can also be omitted. Records show selected TableGen declarations. ',
    'A missing effect or hook does not rule out behavior supplied by other code.</p>',
    '<div class="op-filter" hidden><label>Filter operations and definitions ',
    '<input type="search" autocomplete="off" spellcheck="false"></label>',
    '<output aria-live="polite"></output></div>',
    '<dl class="op-entries">'
  }
  for _, op in ipairs(def.operations) do
    table.insert(html, '<div><dt><a href="' .. escape(url .. op.source) .. '"><code>' ..
        escape(op.name) .. '</code></a></dt> <dd>')
    local args = fields(op, labels)
    table.insert(html, args ~= '' and args or '<span>No declared fields</span>')
    local record = 'Record: <code>' .. escape(op.record) .. '</code>'
    local metadata = fields(op, behavior)
    if metadata == '' then
      table.insert(html, '<span>' .. record .. '</span>')
    else
      table.insert(html, '<details><summary>' .. record .. '</summary> ' .. metadata .. '</details>')
    end
    table.insert(html, '</dd></div>')
  end
  table.insert(html, '</dl></details>')
  -- Keep words apart when Quarto extracts plain text for the search index.
  return pandoc.RawBlock("html", table.concat(html, " "))
end
