// The look of the book. tools/build_book.py puts the chapters behind this file, after pandoc has
// turned them from Markdown into Typst, and compiles the whole to a PDF.

// ---------------------------------------------------------------- measures and colours
#let left-margin = 2.1cm
#let text-width = 12.4cm
#let gutter = 0.6cm
#let note-width = 4.1cm
#let full-width = text-width + gutter + note-width

#let ink = rgb("#1f2328")
#let grey = rgb("#5b6570")
#let pale = rgb("#eef1f4")
// One colour for each part, and the first for what stands before and behind them.
#let part-colours = (rgb("#4a5560"), rgb("#1b4e8c"), rgb("#0b7a63"), rgb("#a8481f"), rgb("#a3243b"), rgb("#8a6410"), rgb("#64449b"))
#let part-now = state("part", 0)
#let accent() = part-colours.at(part-now.get())

#let sans = "Source Sans 3"
#let serif = "Source Serif 4"
#let mono = "Source Code Pro"

// The short name of the chapter (T01), and the number that its figures and equations carry (1).
#let chapter-tag = state("chapter-tag", "")
#let chapter-title = state("chapter-title", "")
#let chapter-number = state("chapter-number", "")

// ---------------------------------------------------------------- notes in the margin
// A word that is explained in the margin where it first occurs. The word leaves its explanation behind
// it as metadata, and every page sets the notes it finds on itself.
#let term(word, meaning) = {
  [#metadata((word: word, meaning: meaning))<margin-note>]
  sym.wj
  context text(fill: accent(), weight: 600, style: "italic", word)
}
#let note-gap = 7pt
#let page-foot = 29.7cm - 2.0cm
#let notes-of-the-page() = context {
  let found = query(<margin-note>).filter(note => note.location().page() == here().page())
  let notes = found.map(note => block(width: note-width, {
    set text(font: sans, size: 8.3pt, fill: grey, hyphenate: true)
    set par(leading: 0.5em, justify: false, first-line-indent: 0pt)
    [#text(fill: part-colours.at(part-now.at(note.location())), weight: 600, note.value.word). #note.value.meaning]
  }))
  let heights = notes.map(note => measure(note).height)
  // A note stands beside its line. Where notes would run into each other or out of the page, they
  // move, down at first and then up from the foot of the page.
  let tops = ()
  for (i, note) in found.enumerate() {
    let beside = note.location().position().y - 8pt
    tops.push(if i == 0 { beside } else { calc.max(beside, tops.at(i - 1) + heights.at(i - 1) + note-gap) })
  }
  let foot = page-foot
  for i in range(notes.len()).rev() {
    tops.at(i) = calc.min(tops.at(i), foot - heights.at(i))
    foot = tops.at(i) - note-gap
  }
  for (i, note) in notes.enumerate() { place(top + left, dx: left-margin + text-width + gutter, dy: tops.at(i), note) }
  if notes.len() > 0 [#metadata((page: here().page(), top: tops.first() / 1pt))<notes-top>]
}

// ---------------------------------------------------------------- boxes
#let box-of(colour, label, body, breakable: false) = block(width: 100%, breakable: breakable, inset: (left: 11pt, right: 10pt, top: 9pt, bottom: 10pt),
  fill: colour.lighten(91%), stroke: (left: 2.2pt + colour), above: 1.35em, below: 1.35em, {
    set text(size: 0.95em)
    set par(first-line-indent: 0pt, spacing: 0.75em)
    block(below: 0.6em, sticky: true, text(font: sans, weight: 700, size: 9pt, fill: colour, label))
    body
  })
#let key-box(body) = context box-of(accent(), "The idea to keep", body)
#let hand-box(body) = box-of(rgb("#8a6410"), "By hand", body)
#let care-box(body) = box-of(rgb("#b3261e"), "Careful", body)
#let try-box(body) = box-of(rgb("#0b7a63"), "Try it", body, breakable: true)
#let whole(body) = block(width: 100%, breakable: false, body)
#let answers(body) = { set text(size: 0.9em, fill: ink.lighten(15%)); body }

// ---------------------------------------------------------------- the list of words at the end
#let to-chapter(tag) = context {
  let there = query(label("chapter-" + tag))
  let shown = text(fill: grey, tag)
  if there.len() > 0 { link(there.first().location(), shown) } else { shown }
}
#let entry(word, meaning, tag) = block(width: 100%, breakable: false, above: 0pt, below: 7.5pt, {
  set text(font: sans, size: 8.9pt)
  set par(justify: false, leading: 0.52em, first-line-indent: 0pt, hanging-indent: 8pt)
  [#text(weight: 700, word)#h(0.5em)#meaning#h(0.4em)#to-chapter(tag)]
})
#let words(body) = block(width: full-width, above: 1.6em, columns(2, gutter: 0.8cm, body))

// ---------------------------------------------------------------- pictures and tables
#let caption-text(it) = context {
  set text(font: sans, size: 8.8pt)
  set par(leading: 0.55em, justify: false, first-line-indent: 0pt)
  set align(left)
  text(weight: 700, fill: accent())[#it.supplement #chapter-number.get().#it.counter.display("1")]
  h(0.55em)
  it.body
}
// A picture goes to the head or the foot of the page. On the first page of a chapter nothing may stand above the
// title, so a picture goes to the foot of it or, if there is no room for it, to the head of the next page.
// A wide one covers the margin, too.
#let text-foot = 29.7cm - 2.3cm
#let floating(body) = context {
  let picture = block(width: text-width, align(left, {
    context [#metadata((chapter: chapter-number.get(), number: counter(figure.where(kind: image)).get().first() + 1,
      page: here().page(), top: here().position().y / 1pt,
      above: query(heading.where(level: 2)).any(h => h.location().page() == here().page() and h.location().position().y > here().position().y)))<picture-place>]
    body
  }))
  let clearance = 1.9em
  let where = auto
  if query(heading.where(level: 2)).any(h => h.location().page() == here().page()) {
    let number = counter(figure.where(kind: image)).get().first() + 1
    let there = query(<picture-place>).filter(p => p.value.page == here().page() and p.value.number < number).map(p => p.value.top * 1pt - clearance.to-absolute())
    let room = calc.min(text-foot, ..there) - here().position().y
    where = if measure(picture).height + clearance.to-absolute() < room { bottom } else { top }
  }
  place(where, float: true, clearance: clearance, picture)
}
#let wide(body) = floating(block(width: full-width, body))

// ---------------------------------------------------------------- the first page of a chapter
#let glance(rows) = block(width: full-width, inset: 0pt, above: 1.2em, below: 1.6em, context grid(
  columns: (2.6cm, 1fr), row-gutter: 7pt, column-gutter: 10pt,
  ..rows.map(((name, value)) => (
    text(font: sans, size: 8.8pt, weight: 700, fill: accent(), name),
    { set text(font: sans, size: 9.2pt); set par(first-line-indent: 0pt, leading: 0.55em, spacing: 0.6em, justify: false); value })).flatten()))

#let chapter(tag, number, title, part) = {
  pagebreak(weak: true)
  part-now.update(part)
  chapter-tag.update(tag)
  chapter-title.update(title)
  chapter-number.update(number)
  counter(figure.where(kind: image)).update(0)
  counter(figure.where(kind: table)).update(0)
  counter(math.equation).update(0)
  let colour = part-colours.at(part)
  block(width: full-width, below: 1.1em, {
    place(dx: -left-margin, dy: -2.4cm, rect(width: 21cm, height: 0.55cm, fill: colour))
    v(0.35cm)
    if tag != "" { block(above: 0pt, below: 0.55cm, text(font: sans, weight: 700, size: 34pt, fill: colour, tag)) }
    let head = heading(level: 2)[#if tag != "" [#tag ]#title]
    if tag != "" [#head#label("chapter-" + tag)] else { head }
    line(length: 100%, stroke: 0.8pt + colour)
  })
}

// ---------------------------------------------------------------- the first page of a part
#let part-page(number, name, about, chapters) = {
  pagebreak(weak: true)
  part-now.update(number)
  chapter-tag.update("")
  chapter-title.update("")
  let colour = part-colours.at(number)
  place(top + left, dx: -left-margin, dy: -2.4cm, rect(width: 21cm, height: 29.7cm, fill: colour))
  place(top + left, dy: 3.6cm, block(width: full-width, {
    set text(font: sans, fill: white, hyphenate: false)
    set par(justify: false, first-line-indent: 0pt)
    [#heading(level: 1, name)]
    text(size: 15pt, weight: 600)[Part #number]
    v(0.2cm)
    text(size: 38pt, weight: 700, name)
    v(0.7cm)
    block(width: 14cm, { set text(size: 11.5pt); set par(leading: 0.72em, spacing: 1.1em); about })
    v(1.0cm)
    set text(size: 11pt)
    grid(columns: (1.5cm, 13cm), row-gutter: 11pt, ..chapters.map(((tag, question)) => (
      context link(query(label("chapter-" + tag)).first().location(), text(weight: 700, tag)), question)).flatten())
  }))
}

// ---------------------------------------------------------------- the rules for everything
#let book(body) = {
  set document(title: "Modelling the Solid Earth", author: "EarthByte, The University of Sydney")
  set page(paper: "a4", margin: (left: left-margin, right: 21cm - left-margin - text-width, top: 2.4cm, bottom: 2.3cm),
    foreground: notes-of-the-page(),
    header: context {
      // Nothing above the first page of a chapter.
      let first = query(heading.where(level: 2)).filter(h => h.location().page() == here().page()).len() > 0
      if not first and chapter-title.get() != "" {
        block(width: full-width, { set text(font: sans, size: 8.5pt, fill: grey)
          grid(columns: (1fr, auto), [#if chapter-tag.get() != "" [#text(weight: 700, fill: accent(), chapter-tag.get())#h(0.6em)]#chapter-title.get()], []) })
      }
    },
    footer: context if here().page() > 1 and query(heading.where(level: 1)).all(h => h.location().page() != here().page()) {
      block(width: full-width, align(right, text(font: sans, size: 9pt, fill: grey, counter(page).display())))
    })
  set text(font: serif, size: 10.4pt, fill: ink, lang: "en", region: "GB", hyphenate: true)
  set par(justify: true, leading: 0.68em, spacing: 1.05em)
  show math.equation: set text(size: 1.02em)
  show math.equation.where(block: true): set block(above: 1.15em, below: 1.15em)
  set math.equation(numbering: none)

  show heading: set text(font: sans, hyphenate: false)
  show heading: set par(justify: false)
  show heading.where(level: 1): it => none                       // parts have pages of their own
  show heading.where(level: 2): it => context text(font: sans, weight: 700, size: 21pt, chapter-title.get())      // its tag stands above
  show heading.where(level: 3): it => context block(above: 1.7em, below: 0.8em, sticky: true, text(size: 14pt, weight: 700, fill: accent(), it.body))
  show heading.where(level: 4): it => block(above: 1.4em, below: 0.7em, sticky: true, text(size: 11pt, weight: 700, it.body))

  set figure(gap: 0.8em, placement: none)
  show figure: set block(above: 1.6em, below: 1.6em)
  show figure.where(kind: image): set align(left)
  show figure.caption: caption-text
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.where(kind: table): set block(breakable: true)
  show table: it => { show raw.where(block: false): r => text(size: 1.08em, r.text.replace("=\"", "=" + sym.zws + "\"")); it }
  show table: set text(font: sans, size: 8.8pt)
  show table: it => { show math.equation: set text(size: 1.15em); it }
  set table.cell(breakable: false)
  show table: set par(justify: false, leading: 0.5em, first-line-indent: 0pt)
  set table(stroke: none, inset: (x: 5pt, y: 4pt))

  show raw: set text(font: mono, size: 1.02em)
  // Code within a line may break after a dot or an underscore.
  show raw.where(block: false): it => highlight(fill: pale, extent: 1.8pt, radius: 2pt, top-edge: 0.86em, bottom-edge: -0.28em,
    text(size: 0.92em, it.text.replace(regex("[._][A-Za-z]"), m => m.text.first() + sym.zws + m.text.last())))
  show raw.where(block: true): it => block(width: 100%, breakable: false, fill: pale, inset: 9pt, radius: 2pt, above: 1.2em, below: 1.2em, text(size: 8.2pt, it))
  show link: it => if type(it.dest) == str { text(fill: rgb("#0b5cad"), it) } else { it }
  set list(indent: 0.4em, body-indent: 0.55em, spacing: 0.75em)
  set enum(indent: 0.4em, body-indent: 0.55em, spacing: 0.75em)

  // "Figure 1.3": the number of the chapter in which the figure stands, not of the one that mentions it.
  show ref: it => {
    let target = it.element
    if target != none and target.func() == figure {
      let place = target.location()
      link(place, [#target.supplement~#chapter-number.at(place).#counter(figure.where(kind: target.kind)).at(place).first()])
    } else if target != none and target.func() == math.equation {
      let place = target.location()
      link(place, [equation~(#chapter-number.at(place).#counter(math.equation).at(place).first())])
    } else { it }
  }
  body
}
#let numbered(equation) = {
  set math.equation(numbering: n => context text(font: sans, size: 9pt)[(#chapter-number.get().#n)])
  equation
}
