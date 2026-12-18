# How negativity spreads between Reddit communities

## Website

Our data story, *Dorada the Explorer*: https://epfl-ada.github.io/ada2026-ada-2026-project-group-80/

## Abstract

On Reddit, a post in one community (a subreddit) often links to a post in another, and some of these links are hostile. We use 858,488 links between 67,180 subreddits (January 2014 to April 2017), each labelled negative or not, to ask whether negativity spreads from one community to the next. We look at who sends and receives it, when many communities attack the same target at once (pile-ons), and whether one attack leads to another. We then ask whether banning a community, or the 2016 US presidential election, changed anything. We find that negativity comes from a few communities and does not spread.

## Research questions

1. Who sends negativity and who receives it?
2. When does it come in bursts (pile-ons), and who takes part?
3. Does it spread? If B attacks C, do others then attack B (chaining)? Does a target attack back (retaliation)? Does a community stay negative (carry-over)?
4. Does moderation work? After a ban, do the communities around it become less negative?
5. Did the 2016 US election make political communities more negative?

## Change of approach since P2

In P2 we saw negativity as an infection: a targeted community would become negative itself, and moderation would be the cure. But the label only describes the post that contains the link. It says nothing about how the target reacts. We therefore dropped the epidemic model and test whether negative links trigger other negative links, compared with what chance alone would give.

## Dataset

We use the [Reddit Hyperlink Network](https://snap.stanford.edu/data/soc-RedditHyperlinks.html) from SNAP. Each row is a link from a source subreddit to a target subreddit, with a date, a label (-1 negative, +1 not negative) and text features. One file covers links in post titles, the other links in post bodies.

We keep the 3,000 most active subreddits, because a share of negative links computed from two or three links means little. After removing those without an embedding (see below), 2,987 subreddits remain, with 62 % of all links and 79 % of the negative ones.

## Dataset enrichment: embeddings

We add the [Reddit embeddings](https://snap.stanford.edu/data/web-RedditEmbeddings.html) from SNAP: one vector of 300 numbers per subreddit. Two subreddits have similar vectors when the same users post in both.

We group these vectors with k-means (k = 25), checked by reading the most active members of each cluster. Clusters on the same theme are merged, which gives **17 communities** (gaming, sports, politics, ...).

## Methods

### Analysis

The full analysis is in [results.ipynb](src/scripts/results.ipynb).

| Question | Method |
|---|---|
| Who | Share of negative links sent and received by each subreddit, and how concentrated they are |
| When | Detect weeks when a target gets far more negative links than usual from several communities |
| Spread | Compare the real data with shuffled data that keeps each community's activity and usual negativity |
| Moderation | Compare communities around a ban with similar communities not linked to it, before and after |
| Election | Compare political communities during the campaign with the year before and with non-political ones |

### Network

**Why a graph?** A graph is a set of points (nodes) joined by lines (edges). It suits a social network because it shows who interacts with whom. Here, nodes are subreddits or whole communities, and an edge from A to B groups all the links from A to B. Edges have a direction (who talks about whom) and a weight (how many links).

**What our graph shows.** The V4 graph is an interactive 3-D map of negativity between communities over time. It has three views:

- **Between clusters**: the 17 communities.
- **Inside a cluster**: the 20 most active subreddits of one community, with the other communities around them.
- **Top subreddits**: the 100 most active subreddits.

Live link: **TODO**. File: [network_JNT_3d_V4.html](src/models/network_JNT_3d_V4.html).


**The maths**

- **Grouping**: for each time window, we count the links *n* and the negative links *k* from A to B.
- **Smoothing**: the raw share *k / n* is unreliable for small counts (1 negative link out of 1 gives 100 %). We use

  $$\frac{k + \alpha}{n + \alpha + \beta}$$

  which pulls small counts towards the average and barely changes large ones. α and β are estimated from the data.
- **Filtering**: by default, we hide edges with fewer than 3 links and draw only the 120 with the most links, to keep the map readable.
- **Positions**: nodes are close when they share a similar audience (embeddings). In the top subreddits view, they can instead be close when they link to each other (ForceAtlas2 layout, the default). Positions do not move over time, so windows can be compared.

**What you can change**

| Control | Effect |
|---|---|
| View, cluster | Choose one of the three views and the community to explore |
| Display | 3-D network or heatmap |
| Window size | Week, month, quarter or year |
| From / To, time slider, Play | Choose the period and move through it |
| Whole range as one map | Add up the whole period in a single map |
| Colour by | Negative share (smoothed or raw) or number of negative links |
| Min links, max edges | Show more or fewer edges |
| Layout (top subreddits only) | Place nodes by links or by audience |
| Mouse | Drag to rotate, scroll to zoom, hover for numbers, click a node to isolate it, double-click a community to enter it |

**How to read it**

| You see | It means |
|---|---|
| Diamond (looks like a square from some angles) | A whole community (cluster) |
| Circle (sphere) | One subreddit |
| Node size | Number of links sent and received |
| Node colour | Negativity of the links it sends (between clusters: of the links inside the community). Darker red = more negative* |
| Node rim | Its community |
| Edge colour | Negativity of the links from A to B. Darker red = more negative* |
| Edge width and opacity | Number of links: thick and solid = many, thin and faint = few |
| Moving dots | Direction, from sender to receiver. More dots = more negative links |

\* In dark mode the scale is reversed: lighter = more negative.

## Main takeaway

**Negativity between communities is produced by a few, not caught by the others.**

- **Who**: the top 1 % of senders (30 subreddits, mostly drama, meta and political) write 47 % of the negative links.
- **When**: we find 223 pile-ons, about twice as many as by chance. They are small (6 links) and last about a week.
- **Spread**: there is no chaining, and almost no retaliation or carry-over.
- **Moderation**: the bans we studied did not make the communities around them less negative.
- **Election**: the campaign did not make political communities more negative (-0.1 points). The only hint of spread is a small carry-over inside them.

## How to run

1. Install the packages (we used Python 3.13):

   ```bash
   python -m venv .venv
   .venv/Scripts/activate          # Windows; on macOS/Linux: source .venv/bin/activate
   pip install -r pip_requirements.txt
   ```

2. Download these three files into `data/`:
   - [soc-redditHyperlinks-body.tsv](https://snap.stanford.edu/data/soc-redditHyperlinks-body.tsv)
   - [soc-redditHyperlinks-title.tsv](https://snap.stanford.edu/data/soc-redditHyperlinks-title.tsv)
   - [web-redditEmbeddings-subreddits.csv](https://snap.stanford.edu/data/web-redditEmbeddings-subreddits.csv)

3. Run the notebooks in this order:

   ```bash
   jupyter nbconvert --to notebook --execute --inplace src/scripts/results.ipynb         # analysis, about 12 min
   jupyter nbconvert --to notebook --execute --inplace src/scripts/story_figures.ipynb   # website charts, about 1 min
   jupyter nbconvert --to notebook --execute --inplace src/models/network_JNT.ipynb      # V4 network graph
   ```

For a quick test (about 2 min), set `N_ITER = 8` in the first code cell of `results.ipynb`.

## Contributions

| Member | Contributions |
|---|---|
| Isac Varidel | Base data analysis, ReadMe, cleaning for P3 |
| Joaquin Tombet | Clustering, creation of Network visualisation, cleaning for P3 |
| Sarah Couelle | ReadMe, art for the website, data story structure, Plotting graphs data story, cleaning for P3 |
| Tim Reuteler | Network method research, creation of Network visualisation, cleaning for P3 |
| Nico Suter | Clustering, creation of Network visualisation, cleaning for P3 |

## Use of AI

We used AI tools in this project, mainly for finding and fixing errors in the code, helpping with difficult code parts, website implementation (in java and css) and github workflow (merges, conflicts and repository organisation).

Use of AI was supervised and controlled by us.

## Tools

| Tool | Use |
|---|---|
| pandas, NumPy | Data processing |
| SciPy, statsmodels | Statistics |
| scikit-learn, umap-learn | Clustering and node positions |
| networkx | Graph and ForceAtlas2 layout |
| Matplotlib, Plotly | Charts |
| 3d-force-graph, three.js | 3-D network graph |
| Twine (SugarCube) | Data story website |
