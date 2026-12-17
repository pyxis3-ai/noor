#let (title, arabic, english) = sys.inputs
#let gold = rgb("#a07d2c")
#let margin = 60pt

#set page(
  width: 1200pt,
  height: 630pt,
  margin: margin,
  fill: rgb("#f6f1e7"),
  background: rect(width: 100% - 40pt, height: 100% - 40pt, stroke: 2pt + gold.transparentize(60%)),
)
#set align(center)
#set text(font: ("Inter", "Amiri"), fill: rgb("#6f6657"))

#let shorten(body, share) = {
  let words = body.split()
  let kept = calc.ceil(words.len() * share)
  if kept < words.len() { words.slice(0, kept).join(" ").trim(regex("[.,;:]"), at: end) + "…" } else { body }
}

#let verse(scale, share) = {
  if arabic != "" {
    set text(
      font: "Amiri",
      weight: 700,
      size: 60pt * scale,
      fill: rgb("#2a251d"),
      lang: "ar",
      top-edge: "ascender",
      bottom-edge: "descender",
    )
    set par(leading: 0.2em)
    block(above: 0.2em, shorten(arabic.replace(regex("\s+([\u{06D6}-\u{06DC}])"), m => m.captures.first()), share))
  }
  if english != "" {
    set text(size: 38pt * scale)
    set par(leading: 0.6em)
    block(above: 20pt * scale, shorten(english, share))
  }
}

#let fitted = layout(area => {
  let candidates = (1, 0.9, 0.8, 0.7).map(scale => (scale, 1)) + range(1, 40).map(step => (0.7, calc.pow(0.9, step)))
  let (scale, share) = candidates.find(c => measure(verse(..c), width: area.width).height <= area.height)
  block(height: area.height, align(horizon, verse(scale, share)))
})

#grid(
  rows: (auto, 1fr, auto),
  row-gutter: 12pt,
  text(size: 32pt, weight: 600, fill: gold, title),
  fitted,
  text(font: "Amiri", size: 36pt, weight: 700, fill: gold)[نور],
)
