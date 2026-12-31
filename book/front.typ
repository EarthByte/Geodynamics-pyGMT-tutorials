// ---------------------------------------------------------------- title page
#page(margin: 0cm, header: none, footer: none, {
  place(top, rect(width: 100%, height: 1.2cm, fill: part-colours.at(1)))
  place(top + left, dx: left-margin, dy: 3.4cm, block(width: full-width, {
    set par(leading: 0.45em, justify: false)
    text(font: sans, size: 43pt, weight: 700, "Modelling the Solid Earth")
    v(0.1cm)
    text(font: sans, size: 17pt, fill: grey, "A companion to the Geodynamics-pyGMT tutorials")
  }))
  place(top + left, dx: left-margin, dy: 8.6cm, box(width: full-width, height: 12.6cm, clip: true, image("figures/T22_2.png", width: 100%)))
  place(bottom + left, dx: left-margin, dy: -2.2cm, block(width: full-width, {
    text(font: sans, size: 13pt, weight: 600, "EarthByte")
    linebreak()
    text(font: sans, size: 11pt, fill: grey, "The University of Sydney")
  }))
  place(bottom, rect(width: 100%, height: 0.5cm, fill: part-colours.at(1)))
})

// ---------------------------------------------------------------- what is to be said about the book
#page(header: none, footer: none, {
  set par(justify: false, leading: 0.6em, spacing: 0.9em)
  set text(font: sans, size: 9pt)
  v(1fr)
  [
    This book goes with version #version of the Geodynamics-pyGMT tutorials,
    #link("https://github.com/EarthByte/Geodynamics-pyGMT-tutorials"). Its text and pictures may be used, changed and passed on under the
    #link("https://creativecommons.org/licenses/by/4.0/")[Creative Commons Attribution 4.0] licence, and the code of the tutorials under the
    #link("https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/blob/main/LICENSE")[BSD 3-Clause licence].

    The figures of the notebooks are taken from the notebooks themselves when the book is built, and so are the titles and the runtimes. If you
    find a mistake, or a sentence that does not help, please
    #link("https://github.com/EarthByte/Geodynamics-pyGMT-tutorials/issues")[tell us].

    On the cover: convection in a box, with hot columns that rise and cold sheets that sink. The model is computed on a laptop in tutorial T22.

    Set in Source Serif, Source Sans and Source Code with Typst.
  ]
})

// ---------------------------------------------------------------- contents
#chapter("", "", [Contents], 0)
#context {
  set par(justify: false)
  set text(font: sans, size: 10pt)
  let last = 0
  for entry in query(heading.where(level: 1).or(heading.where(level: 2)).after(here())) {
    let place = entry.location()
    let page-number = counter(page).at(place).first()
    if entry.level == 1 {
      let part = part-now.at(place)
      block(above: 1.35em, below: 0.7em, sticky: true, link(place, text(weight: 700, fill: part-colours.at(part))[Part #part. #entry.body]))
    } else {
      let part = part-now.at(place)
      block(above: if part == 0 and last != 0 { 1.35em } else { 0.6em }, below: 0.6em, link(place, grid(columns: (1.15cm, 1fr, 1cm), text(weight: 700, fill: part-colours.at(part), chapter-tag.at(place)),
        chapter-title.at(place), align(right, str(page-number)))))
      last = part
    }
  }
}
