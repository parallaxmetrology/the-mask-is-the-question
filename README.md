# The mask is the question

**One picture, many masks, side by side. See how the answer changes with the question.**

A mask is a rule for which pixels count. Whatever is measured afterwards, such as where a picture's center is, depends on what the rule let through. This tool asks one picture many questions at once and shows every answer.

![Vermeer's The Milkmaid with 13 red dots on it, beside 16 panels showing what each mask kept](docs/milkmaid-sheet.jpg)

<sub>Dark marks are what each mask kept. The red dot is the center of those marks. Picture: Johannes Vermeer, *The Milkmaid*, c. 1660, Rijksmuseum, public domain.</sub>

Thirteen of the masks on this sheet have a center of their own. On *The Milkmaid* those centers run from 34% to 77% of the way across the picture. Edges gather near the jug. The lightest quarter sits on the bare wall. Each dot is a correct answer to its own question, and none of them is *the* center of the painting.

This is a dramatic example. Across 112 museum pictures, *The Milkmaid* has the widest sideways spread: 43% of its width. The median span is 11% across and 20% down. This collection was selected by hand. Run `python tools/check_centers.py` for the summaries from [112 recorded rows](docs/centers.csv). P112 is *The Milkmaid*. The file preserves the original run. The example JPEG is a separate export, so the last decimals can vary.

## Try the two readings of blue

Choose **Blue areas** and **Blue cone model** in [the interactive essay](https://parallaxmetrology.com/the-mask-is-the-question.html#mm).

The model approximates the response of short-wavelength cones, so you might expect it to find her blue apron. It picks the pale wall, because white light contains plenty of blue. The name of a mask is not always what it finds, so look at the panel before you trust the number.

The essay also includes custom blue-area and dark masks. These are separate from the package. Its strong-edge panel uses the Visual Thinking Lens percentile band. The Python `edges` mask weights the entire L* gradient. In the default suite 13 masks give distinct center rules. Asking for `combined` adds a fourteenth. All 14 appear in the CSV.

**Why 83 here and 36 in the [gallery study](https://parallaxmetrology.com/same-center-different-pictures.html)?** The same 112 pictures were measured two ways. Here the whole frame is scaled to 1,024 pixels on the long side. The gallery trims the borders after resizing to 512 pixels and weights only the strongest 15% of smoothed luma edges. Both use a radius of 0.05 in normalized coordinates. Image scale, crop, brightness calculation and selection all change together.

## Try it

In Python 3.10 or newer, from a copy of this folder:

```bash
pip install .
parallax-masks examples/milkmaid.jpg
```

That takes about five seconds. It prints each center and saves the sheet as `milkmaid_masks.png`. Use any picture of your own in its place.

```bash
parallax-masks --list                                   # what each mask asks, and what to watch for
parallax-masks picture.jpg -m edges -m light            # only these masks
parallax-masks picture.jpg --json numbers.json          # save every number
```

Prefer a notebook? Open [notebooks/masks.ipynb](notebooks/masks.ipynb) in Jupyter or Google Colab.

In Python:

```python
import parallax_masks as pm

picture = pm.load("examples/milkmaid.jpg")
answers = pm.ask(picture)

answers["edges"].center      # (0.41, 0.53): 41% across, 53% down
answers["edges"].field       # the mask itself, one weight per pixel
pm.sheet(picture, answers).savefig("sheet.png")
```

## The masks

| Mask | What it asks | Watch for |
|---|---|---|
| `edges` | Where does lightness change? | Cracks, grain and texture count as much as outlines. |
| `soft_edges` | Where does lightness change without a crisp edge? | Its center shifts with picture size. |
| `edge_direction` | Which way do the edges run? | Weak edges are dropped first. |
| `red_green` | Where is it redder? | The amount of red light, so bright warm areas win. |
| `yellow_blue` | Where is it yellower? | Bright yellow far more than dark yellow. |
| `blue_cone` | Where would the eye's blue cones respond? | White, which it rates above blue. |
| `any_cone` | Where would any one cone type respond? | Mostly brightness. |
| `confirmed_edges` | Where do an edge and redness coincide? | Neutral edges disappear. |
| `hidden_color` | Where is it redder but without an edge? | Large plain warm areas. |
| `warm_cool` | Where do warm and cool darks sit? | Built for stained tissue. Black counts most, as both. |
| `zones` | How much of the picture is dark, middle or light? | Exposure and photograph quality. |
| `local_contrast` | Where does tone differ from its surroundings? | Dark areas count for more. |
| `light` | Where is the lightest quarter? | Glare, or a white border. |
| `blobs` | Where are the light patches? | Dark patches are ignored, and so are plain areas. |
| `saliency` | What stands out from the overall pattern? | No claim about where people look. |
| `edge_grid` | How are the edges shared across a 3 x 3 grid? | The same field as edges. |
| `combined` | Where do four edge-based fields add up? | Its center is nearly always the middle. |
| `fingerprint` | Four summary numbers | Uncalibrated scales; compare like with like. |
| `noise` | What does gentle smoothing remove? | Real fine detail as well as noise. |

## Read this before trusting a number

- **`combined` runs only by name** (`-m combined`), because its center says so little.
- **Compare pictures at the same size.** Several masks work at a fixed scale in pixels. The tool sets every picture to 1024 pixels on its long side for this reason. On *The Milkmaid*, changing that to 512 moves the soft-edges center by 4% of the picture's width.
- **A photograph is not the painting.** Lighting, grain, cracks, glare and white borders all count.
- **A center near the middle says little.** Averages drift there. The edges center fell within 5% of the exact middle in 83 of those 112 pictures. The mask itself usually shows more than its center does.
- **These are descriptions, not verdicts.** Nothing here has been tested against where people look, whether a composition is good, or whether a picture was made by AI.

## Where it comes from

The masks began as a Google Colab notebook, the *VTL Parallax Mask Suite*. The tests check that this package gives the notebook's answers on three pictures. Reading the code closely also turned up three problems in the notebook, which are fixed or removed here. See [docs/CHANGES.md](docs/CHANGES.md).

Related work by Parallax Metrology: [Visual Thinking Lens](https://github.com/parallaxmetrology/visual-thinking-lens) measures composition with one fixed mask. [How measures lie](https://github.com/parallaxmetrology/how-measures-lie) collects ways an image measurement can go wrong.

## Licence

Code: MIT, see [LICENSE](LICENSE). Text and figures: CC BY 4.0, see [LICENSE-CONTENT](LICENSE-CONTENT). *The Milkmaid* is in the public domain. To cite this, see [CITATION.cff](CITATION.cff).
