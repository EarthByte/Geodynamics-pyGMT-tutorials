-- What the chapters use beyond plain Markdown, for pandoc's Typst writer:
--
--   ::: key ... :::                      a box: key, hand, care, try; answers in small print
--   ::: whole ... :::                    what may not be cut by the end of a page, such as a short table
--   ::: words ... :::                    the list of words at the end, with
--   [word]{.entry def="..." in="T01"}    an entry of it
--   [word]{.term def="What it means."}   a term, explained in the margin
--   $$ ... $$ {#eq:heat}                 a numbered equation that [@eq:heat] refers to
--   ![Caption](file){#fig:x .wide}       a picture over the whole width of the page
--   ../Notebooks/T01...                  a link into the repository, made absolute

local REPOSITORY = "https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/blob/main/"
local BOXES = { key = "key-box", hand = "hand-box", care = "care-box", try = "try-box", answers = "answers", words = "words", whole = "whole" }

local function typst(text) return pandoc.RawInline("typst", text) end

local function written(inlines)
  local text = pandoc.write(pandoc.Pandoc({ pandoc.Plain(inlines) }), "typst")
  return (text:gsub("%s+$", ""))
end

function Div(div)
  for name, box in pairs(BOXES) do
    if div.classes:includes(name) then
      local blocks = pandoc.Blocks({ pandoc.RawBlock("typst", "#" .. box .. "[") })
      for i, block in ipairs(div.content) do
        -- The words above a table stay on the page on which it begins.
        local next = div.content[i + 1]
        if block.t == "Para" and next and next.t == "Table" then
          blocks:extend({ pandoc.RawBlock("typst", "#block(sticky: true)["), block, pandoc.RawBlock("typst", "]") })
        else
          blocks:insert(block)
        end
      end
      blocks:insert(pandoc.RawBlock("typst", "]"))
      return blocks
    end
  end
end

function Span(span)
  if span.classes:includes("term") then
    local meaning = pandoc.read(span.attributes.def, "markdown").blocks[1].content
    return typst("#term([" .. written(span.content) .. "], [" .. written(meaning) .. "]);")
  elseif span.classes:includes("entry") then
    local meaning = pandoc.read(span.attributes.def, "markdown").blocks[1].content
    return typst("#entry([" .. written(span.content) .. "], [" .. written(meaning) .. "], \"" .. span.attributes["in"] .. "\");")
  end
end

-- [@fig:x] and [@eq:x]. The semicolon keeps a letter that follows, as in "Figure 1.2b", apart.
function Cite(cite)
  local places = {}
  for _, citation in ipairs(cite.citations) do
    if citation.id:match("^fig:") or citation.id:match("^eq:") then table.insert(places, "#ref(<" .. citation.id .. ">);") end
  end
  if #places > 0 then return typst(table.concat(places, " and ")) end
end

function Para(para)
  local first, last = para.content[1], para.content[#para.content]
  if first and first.t == "Math" and first.mathtype == "DisplayMath" and last.t == "Str" then
    local label = last.text:match("^{#(eq:[%w%-]+)}$")
    if label then
      return pandoc.RawBlock("typst", "#numbered[" .. written({ first }) .. " <" .. label .. ">]")
    end
  end
end

-- A picture floats to the head or the foot of a page, so that the text runs on. Its classes stand on the image.
function Figure(figure)
  local wide = false
  figure = figure:walk({ Image = function(image)
    wide = wide or image.classes:includes("wide")
    image.classes = {}
    return image
  end })
  return { pandoc.RawBlock("typst", wide and "#wide[" or "#floating["), figure, pandoc.RawBlock("typst", "]") }
end

function Link(link)
  if link.target:match("^%.%./") then link.target = REPOSITORY .. link.target:gsub("^%.%./", "") end
  return link
end
