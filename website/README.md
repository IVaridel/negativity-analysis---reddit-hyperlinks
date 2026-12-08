# Dorada the Explorer: an ADA data story (Twine + SugarCube)

An interactive visual-novel data story about how negativity spreads on Reddit.
Dorada guides the reader, Swadaders tries to fool them, and a map links the stops.
The reader answers a few multiple-choice questions, then sees the chart with the real result.

The story is written in **Twine 2** with the **SugarCube 2** story format (prepared for SugarCube 2.37.3).

## Contents

- [Open it in Twine](#open-it-in-twine)
- [How the story is organised](#how-the-story-is-organised)
- [Images and charts](#images-and-charts)
- [How to edit the story](#how-to-edit-the-story)
- [The map and the locks](#the-map-and-the-locks)
- [Publish with GitHub Pages](#publish-with-github-pages)
- [Working as a team](#working-as-a-team)
- [Troubleshooting](#troubleshooting)

## Open it in Twine

1. Open <https://twinery.org/> and launch Twine.
2. In the library, click **Import** and select `dorada-the-explorer.twee`.
3. Open the imported story and check that its story format is **SugarCube 2** (Story → Details).
4. Edit the story in Twine.

> **Do not test with Twine's Play / Test buttons.** They cannot find relative image paths.
> Use **Build → Publish to File**, put the HTML file next to the `assets` folder, and open it in your browser.

## How the story is organised

| Part | Passages |
| --- | --- |
| Opening | `Start`, `BaseCamp`, `BaseCampR1`, `BaseCampEnd` |
| Map (home page) | `Map` |
| Shouting Mountains | `Mountains`, `MountainsR1`, `MountainsQ2`, `MountainsR2`, `MountainsEnd` |
| Stormy Waters | `Storms`, `StormsR1`, `StormsQ2`, `StormsR2`, `StormsQ3`, `StormsR3`, `StormsEnd` |
| Echo Caves | `Caves`, `CavesR1`, `CavesQ2`, `CavesR2`, `CavesEnd` |
| Moderators' Tower | `Tower`, `TowerR1`, `TowerQ2`, `TowerR2`, `TowerEnd` |
| Convergence Waterfall | `Waterfall`, `WaterfallR1`, `WaterfallQ2`, `WaterfallR2`, `WaterfallQ3`, `WaterfallR3`, `WaterfallEnd` |
| Closing | `Celebration`, `Methods` |
| Technical passages | `StoryInit`, `StoryInterface`, `Widgets`, `StoryScript`, `StoryStylesheet` |

Naming pattern: `Q` is a question, `R` is its reveal (feedback + chart), `End` is the Swadaders check and the key finding.
Each stop follows the same template: Dorada's intro, questions with reveals, Swadaders' check, key finding, back to the map.

**Technical passages (edit with care):**

- `StoryInterface`: the HTML layout (background, chart panel, characters, dialogue box).
- `StoryInit`: story variables (progress, default images).
- `Widgets`: the `<<answer>>`, `<<reveal>>` and `<<unlockall>>` shortcuts.
- `StoryScript`: the dialogue paging, the characters, the map pins.
- `StoryStylesheet`: all the colours, sizes and positions.

## Images and charts

All images live in `assets/images/`. Keep the exact file names (capital letters included), or change the path in the passage.

| File | Used for |
| --- | --- |
| `dorADA_jumping.png`, `dorADA_explaining.png`, `dorADA_running.png` | Dorada (right side). Set in `StoryInit` as `$dor`. |
| `swadaders.png` | Swadaders (left side, appears when he speaks). Set in `StoryInit` as `$swa`. |
| `madap.png` | The map picture with the clickable pins. |
| `clearing.jpg` | Background behind the map. |
| `house.jpg` | Background behind the methods. |
| `clearing.jpg`, `mountains.jpg`, `storm.jpg`, `caves.jpg`, `tower.jpg`, `waterfall.jpg` | Background of each stop. A missing file simply shows the gradient. |

Tips: use transparent PNGs for the characters, and file names without spaces.

**Charts.** Every reveal shows a `[Chart placeholder]` until you add a chart.

1. Export the Plotly chart from Python:
   ```python
   fig.write_html("assets/charts/lorenz.html", include_plotlyjs="cdn")
   ```
2. In the reveal passage, put the file path in the first `""`:
   ```
   <<reveal "assets/charts/lorenz.html" "Lorenz curve of angry links" "The top 1% produce [Y]% of all angry links." "MountainsQ2" "Next question">>
   ```

The arguments of `<<reveal>>` are, in order: chart file, caption, explanation, next passage, button label, and an optional text for the `?` details button.

## How to edit the story

### Dialogue

```
<<vnscene $bg $dor "right">>
<<vndialogue "Dorada" "First line." "Second line." "Swadaders::A line spoken by Swadaders.">>
```

- `<<vnscene background character side>>` sets the scene. Keep Dorada on `"right"`.
- `<<vndialogue "Speaker" "line 1" "line 2" ...>>` shows one line at a time with a **Next ▶** button. The choices only appear after the last line.
- A line written `"Swadaders::text"` is spoken by Swadaders. His picture slides in on the left and Dorada is slightly darkened.
- Use single quotes inside a line (`'hello'`), because a double quote breaks the macro.

### Questions

```
<<answer "Answer text" "RevealPassageName" "yes">>
```

The last value sets the feedback shown in the reveal:

| Value | Feedback |
| --- | --- |
| `"yes"` | You got it! |
| `"no"` | Good guess! But look… |
| `"tbd"` | Let's see what the data says… (use until the result is confirmed) |

Placeholders in `[square brackets]` are numbers or answers to fill in once the analysis is done.

### Key findings and progress

The last passage of each stop (`MountainsEnd`, `StormsEnd`, `CavesEnd`, `TowerEnd`, `WaterfallEnd`) starts with `<<set $done.xxx to true>>`.
This marks the stop as finished on the map. Keep the names in **lowercase** (`$done.waterfall`).

## The map and the locks

- The four stops can be visited in any order. A ✔ appears on a finished stop.
- **Convergence Waterfall** is locked (🔒) until the four stops are done. Clicking it earlier shows which stops are missing.
- **Celebration** is locked until the Waterfall is done.
- **Base Camp** is always open and sends the reader back to the start.
- The **Methods** page has an *Unlock everything* button. Adding `?unlock=all` to the website address does the same.

### Move or add a pin

Pins are defined in `StoryScript`, in `setup.mapStops`. `x` and `y` are percentages of the map image (0 = left/top, 100 = right/bottom):

```js
{ id: "caves", label: "Echo Caves", go: "Caves", x: 70, y: 70 }
```

If the pins look shifted, set `setup.mapRatio` to the width divided by the height of `madap.png`.

## Publish with GitHub Pages

1. In Twine: **Build → Publish to File**. Rename the file to `index.html`.
2. Build this folder structure in the repository:
   ```
   website/
     story/
     assets/
       images/
       charts/
   ```
3. In the repository: **Settings → Pages → Build and deployment → Deploy from a branch**, then choose the main branch and the `/docs` folder.
4. After a few minutes the site is online. Add an empty file named `.nojekyll` inside `docs/`.
5. Also keep the editable source in the repository: in Twine, **Build → Export As Twee**, saved as `story/dorada-the-explorer.twee`.

GitHub Pages is case-sensitive: `dorADA_jumping.png` and `doradA_jumping.png` are two different files.

## Working as a team

- The `.twee` file is the source of truth. The HTML in `docs/` is generated from it.
- To make changes: import the `.twee` in Twine, edit, then export **both** the HTML and the `.twee` again, and replace both files in the repository.
- **Only one person edits the story at a time.** Two separate versions cannot be merged automatically, and one would overwrite the other. Say in the group chat who is editing.
- Do not rename passages or variables without checking where they are used (`$done.waterfall` and the passage names are used in the script).

## Troubleshooting

| Problem | Likely cause |
| --- | --- |
| Images do not appear | You are using Twine's Play button, or the file name or capital letters do not match. |
| Red error box with `no macro named ...` | The Story JavaScript was not saved, or contains a typo. |
| The map is empty or only a background | The `Map` passage must contain a single `<<vnscene>>` line **before** `<<vnmap>>`. |
| Celebration stays locked | The Waterfall passage must set `$done.waterfall` in lowercase. |
| Text overlaps a character | Increase `--space` in `StoryStylesheet`. |
| Old progress is remembered | SugarCube keeps progress on refresh. Close the tab and reopen the file. |
| A chart does not load | Check the file path in the `<<reveal>>` and that the file is in `assets/charts/`. |

## Limits of this story

- Moods come from a classifier and can be wrong.
- Chains of anger are inferred from timing, not proven.
- Most banned communities are missing from the data, which covers 2014–2017 only.
- The 2016 election is one case study: it shows the patterns at work, it does not prove what caused them.
