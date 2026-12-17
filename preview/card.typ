#let (title, arabic, english, shape, theme) = sys.inputs
#let palette = (
  light: (paper: "#f6f1e7", ink: "#2a251d", soft: "#6f6657", gold: "#a07d2c"),
  dark: (paper: "#14120c", ink: "#ece4d3", soft: "#b3a892", gold: "#d9b56b"),
).at(theme)
#let gold = rgb(palette.gold)
#let wide = shape == "wide"
#let margin = if wide { 60pt } else { 90pt }

#set page(
  width: if wide { 1200pt } else { 1080pt },
  height: if wide { 630pt } else { auto },
  margin: margin,
  fill: rgb(palette.paper),
  background: rect(width: 100% - 40pt, height: 100% - 40pt, stroke: 2pt + gold.transparentize(60%)),
)
#set align(center)
#set text(font: ("Inter", "Amiri"), fill: rgb(palette.soft))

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
      fill: rgb(palette.ink),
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

#let complete = layout(area => {
  let height = measure(verse(1, 1), width: area.width).height
  block(height: calc.max(height, 793pt), align(horizon, verse(1, 1)))
})

#grid(
  rows: (auto, if wide { 1fr } else { auto }, auto),
  row-gutter: if wide { 12pt } else { 30pt },
  text(size: 32pt, weight: 600, fill: gold, title),
  if wide { fitted } else { complete },
  text(font: "Amiri", size: 36pt, weight: 700, fill: gold)[نور],
)
