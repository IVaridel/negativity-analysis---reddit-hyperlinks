# How negativity spreads between Reddit communities

Data story: *Dorada the Explorer* ([website/](website/))

## Abstract

On Reddit, a post in one community (a subreddit) often links to a post in another, and some of these links are hostile. Using the SNAP Reddit hyperlink network (858,488 links between 67,180 subreddits, January 2014 to April 2017, each labelled negative or not), we look at who writes the negative links, who receives them, and whether negativity moves from one community to the next. We first describe the senders and targets and the short bursts in which many communities attack the same target (pile-ons). We then test whether negativity chains, comes back or stays in a community, by comparing the data with shuffled versions of it. Finally, we ask whether banning a community lowered the negativity around it, and whether the 2016 US presidential election changed any of this.

In short, negativity is written by a few communities and does not spread. The top 1 % of senders write 47 % of the negative links. Pile-ons are real but small and short. Once each community's usual level is taken into account, there is no chaining and almost no retaliation or carry-over. Bans and the 2016 election did not change the negativity of the communities around them.

## Research questions

1. Who sends negativity and who receives it? Is it spread across many communities or concentrated in a few?
2. When does negativity come in bursts (pile-ons), what do they look like, and do the same communities take part in them?
3. Does negativity spread? If B attacks C, do others then attack B? If A attacks B, does B attack back? Does a community stay negative after a negative post?
4. Does moderation work? When Reddit bans a community, do the communities around it become less negative?
5. Did the 2016 US presidential election make political communities more negative, or make negativity spread more easily?

## Change of approach since P2

In P2 we planned to treat negativity like an infection: a community targeted by negative links would become negative itself, an epidemic model would describe the spread, and moderation would be the cure. Looking more closely at the data, this reading does not hold. SNAP labels a link negative when the source post is negative towards the target post, so the label describes the source and says nothing about how the target reacts. We therefore dropped the epidemic model and ask instead whether negativity is a reaction that chains (a community reacts to another, which was itself reacting to a third), and we test this against null models instead of assuming it.

## Data

- `soc-redditHyperlinks-body.tsv` and `soc-redditHyperlinks-title.tsv` (SNAP): one row per hyperlink between two subreddits, with a timestamp, the sentiment label (-1 negative, +1 not negative) and text features (LIWC, VADER).
- `web-redditEmbeddings-subreddits.csv` (SNAP): a 300-dimensional vector per subreddit. Two subreddits are close when the same users post in both.

Most subreddits appear in only a few links, and a share of negative links computed from two or three links means little. We keep the 3,000 most active subreddits that have an embedding (2,987 subreddits, at least 75 links each) and the links whose two ends are both in this set. This leaves 531,262 links (62 %) and 79 % of the negative links. The embeddings of these subreddits are grouped with k-means (k = 25, checked by hand on the 30 most active members of each cluster) and the clusters are merged into 17 topical communities (gaming, sports, politics, …).

## What the notebook does

The analysis is in [src/scripts/results.ipynb](src/scripts/results.ipynb).

- Part 0 (data) loads the links, applies the filter above, builds the topical communities and explains what a negative link means.
- Section 1 (who sends and who receives) measures each subreddit's share of negative links sent and received (smoothed for small subreddits), how concentrated negativity is, and which subreddits send or receive clearly more than average.
- Section 2 (pile-ons) detects the weeks in which a target receives far more negative links than usual from several communities, checks that there are more of them than in shuffled data, and describes their size, length, participants and timing.
- Section 3 (propagation) tests chaining, retaliation and carry-over against two null models that keep each community's activity and negativity but shuffle when or which of its links are negative. A mechanism counts as a reaction only if the excess appears after the trigger and not before it.
- Section 4 (moderation) compares, before and after the ban of r/publichealthwatch and the end of r/european, three groups of communities (its reactors, which sent it links; its triggers, which it sent links to; and the 50 most similar ones) with matched communities that had no contact with it (difference-in-differences).
- Section 5 (2016 US election) applies the same tools to the political communities during the campaign year (February 2016 to January 2017) and compares them with the same months one year earlier and with non-political communities.

Main results:

- About one link in eight is negative (12.3 %). The top 1 % of senders (30 subreddits, mostly drama, meta and political ones) write 47 % of the negative links but only 27 % of all links. Links between topical communities are negative almost twice as often as links within one (14.2 % against 7.7 %).
- There are 223 pile-ons, about twice as many as in shuffled data. They are small (6 negative links from 6 sources), last about a week and draw a different crowd each time. Few of them follow a news event.
- Chaining does not happen: the small excess of attacks on B after B attacks is already there before. Retaliation is rare (0.7 % of attacks are answered within a week) and passes our test only narrowly, in one window. Carry-over leaves about 1 % once each community's usual level is accounted for. Non-negative links show the same small excesses.
- No group of communities around the bans of r/publichealthwatch, r/european or r/altright became less negative than comparable communities (all estimates within a few points of 0). The attackers aimed their negativity elsewhere.
- The 2016 campaign did not make political communities more negative (−0.1 points against matched non-political communities, 95 % range −1.3 to +1.1). The biggest political pile-on, on r/the_donald on 23 November 2016, came from a conflict on Reddit itself. The only sign of propagation in the notebook is a small carry-over (about 6 %) inside political communities during the campaign.

## Repository layout

| Path | Content |
|---|---|
| [src/scripts/results.ipynb](src/scripts/results.ipynb) | the full analysis (P3) |
| [src/scripts/story_figures.ipynb](src/scripts/story_figures.ipynb) | builds the charts of the data story from the results of `results.ipynb` |
| [src/scripts/functions.py](src/scripts/functions.py) | helper functions for the analysis, tables and plots |
| [src/scripts/network_JNT.py](src/scripts/network_JNT.py), [network_JNT.ipynb](src/scripts/network_JNT.ipynb) | 3-D network dashboards (`results/network_JNT_3d_V*.html`) and the community loader |
| [src/scripts/network_viz.py](src/scripts/network_viz.py), [network_viz.ipynb](src/scripts/network_viz.ipynb) | 2-D network figures (`results/figures/network/`) |
| [src/scripts/main.ipynb](src/scripts/main.ipynb) | the P2 exploration |
| [Nico part/](Nico%20part/) | clustering of the subreddit embeddings (`subreddit_clusters_k25.csv`) |
| [website/](website/) | the data story *Dorada the Explorer* (Twine) |
| [results/](results/) | charts and numbers used by the website |

## How to run

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r pip_requirements.txt
# put soc-redditHyperlinks-body.tsv, soc-redditHyperlinks-title.tsv and
# web-redditEmbeddings-subreddits.csv (from SNAP) in data/
jupyter nbconvert --to notebook --execute --inplace src/scripts/results.ipynb          # about 12 min with N_ITER = 200
jupyter nbconvert --to notebook --execute --inplace src/scripts/story_figures.ipynb    # about 1 min
```

`results.ipynb` saves the objects the charts need to `data/cache/results_objects.pkl` (not tracked by git), and `story_figures.ipynb` reads them, so a chart can be changed without rerunning the analysis. Lowering `N_ITER` in the first code cell of `results.ipynb` gives a quick test run (about 2 minutes with `N_ITER = 8`).

## Website charts (results/)

| Folder | Story stop | Charts |
|---|---|---|
| `results/1_shouting_mountains/` | Shouting Mountains | share of negative links from the loudest 1 %, r/the_donald as Reactor or Target, number vs share of negative links |
| `results/2_storm_valley/` | Storm Valley | who joins the storms, how long a storm lasts, storms on the same targets |
| `results/3_echo_caves/` | Echo Caves | passing it on (chaining), shouting back (retaliation), staying angry (carry-over) |
| `results/4_moderators_tower/` | Moderators' Tower | before and after r/publichealthwatch and r/european, where the attackers' anger went |
| `results/5_convergence_crater/` | Convergence Crater | the 5 loudest political communities, the biggest election storm, spreading in 2015 vs the campaign, political vs non-political over time |

Each chart is saved as an interactive Plotly `.html` (for the site), a `.png` and the `.csv` behind it. The subtitle of each chart gives its main number and settings. `results/key_numbers.json` holds the numbers the story quotes, and `results/story_index.csv` links each chart to its question and to the notebook section it comes from.

## Contributions

| Member | Contributions |
|---|---|
| Isac Varidel | |
| Joaquin Tombet | |
| Sarah Couelle | |
| Tim Reuteler | |
| Nico | |

---

# P2 proposal (kept for reference)

The sections below are the P2 proposal as submitted. They describe the plan at the time, before the change of approach described above.

## P2 abstract

The goal is to visualize the network of negativity (communities as nodes, spreading as arrows) and use it to look at its behaviour throughout the time. Each node is a subreddit, and all nodes will be regrouped by thematics to also visualize the spread of negativity within and between topics.
We specifically want to observe the evolution of negativity when new moderation is implemented on Reddit. 
Finally, an optional adding to our analysis woud be to try to fit an epidemiologic model to see if the negativity can be compared to a virus, and if the moderation can be compared to a treatment.

## P2 research questions

How is the negativity evolving among subreddits ?

Does moderation work, and what is its effect ?

(Optionnal) Can we model the spread of negativity through subreddits with epidemiology models ?

## Additional datasets

We are adding the dataset web-redditEmbeddings-subreddits.csv to our project . This file generates one numerical vector in low dimensional space (a.k.a. embeddings) for each subreddit. The embeddings are 300 dimensions each. Two subreddit embeddings are similar if the users who post in them are similar.
This dataset is necessary to cluster our communities by thematics. 

Similar to our 2 other datasets, we have filtered it to the most active ones. We still need to decide which threshold we will use to filter it. For now, we kept the 3000 most active subreddits. There is a double advantage for us to filter the dataset : first, better manage the size, and secondly, remove most of the subreddits that are not in our other datasets (we still need to do a finer filtering).

We then used the K-means method to define our clusters using the following method : 
1. choose k and place k centroids at random 
2. Assign each subreddit to its nearest centroid.
3. Update each centroid to the mean of its assigned points.
4. Repeat 2-3 until assignments stop changing.

To check that our method was working, we took the 30 most active and a random sample of 10 subreddits per cluster and checked that logical communities have been formed.
We got the best results with k = 25.

## Network visualisation Methods
 
 The following procedure is gonna be used for the visualisation of the network

### 1. Visual encoding

| Data | Visual channel | Suggestion |
|---|---|---|
| Subreddit | Node | Filtered to active subreddits |
| Hyperlink(s) A→B | Directed and curved edge | Aggregate all links A→B into one weighted edge |
| Negativity of a subreddit | Node colour | Sequential red colormap (`Reds`) based on normalised negativity |
| Activity (number of links) | Node size | Use √ or log scaling, or a few huge subreddits dominate |
| Number of links A→B | **Option 1:** Edge opacity<br>**Option 2:** Edge width | Log-scaled |
| Negativity of A→B | **Option 1:** Edge colour (binary)<br>**Option 2:** Edge colour (gradient) | **Option 1:** Red for mostly negative (threshold tbd), grey otherwise<br>**Option 2:** Sequential red colormap |
| Theme / community | Node position (clusters) and outline colour | |
| Clusters | Node | |
| *(optional)* Epidemic state (S/I/R) | Node colour (categorical) | Used for the epidemiology part |

### 2. Measuring negativity

The normalised negativity of subreddit $i$, with $N_i$ outgoing links of which $k_i$ are negative, is:

$$\hat p_i = \frac{k_i}{N_i}$$

For small $N_i$ this gets very noisy: the smaller $N_i$, the larger the impact of one more or one less negative link (a subreddit with 1 link that happens to be negative gets 100%).

A standard fix is *Bayesian smoothing* with a Beta prior centred on the global negative rate $\bar p$:

$$\tilde p_i = \frac{k_i + \alpha}{N_i + \alpha + \beta}, \qquad \frac{\alpha}{\alpha+\beta} = \bar p$$

With few links, $\tilde p_i$ is pulled toward $\bar p$. With many links, it approaches $\hat p_i$.

### 3. Graph type: directed, curved, weighted

- Weighted graph: [example](https://hyperskill.org/learn/step/5645)
- Directed graph with curved edges: [example](https://www.cs.emory.edu/~cheung/Courses/253/Syllabus/Graph/di-graph.html)

### 4. Reducing clutter

#### 4.1 Activity threshold (fewer nodes)
Remove subreddits below a certain number of edges (links sent + links received).

#### 4.2 Node layout (overcrowding)
There are multiple methods, but the best one seems to be *ForceAtlas2*. It is a force-directed layout: edges are modelled as springs, nodes as repelling charges, and the energy is minimised. It is usually the best choice for social networks since it spreads hubs apart and gives clearer community clusters.

- Repulsion: $F_r = k_r \frac{(\deg_i+1)(\deg_j+1)}{d}$
- Attraction: $F_a = d$

**Alternative:** an embedding-based layout. The clusters are projected to 2D with t-SNE or UMAP and used as node positions. Position then means "topically similar" rather than "linked".

#### 4.3 Edge filtering (hairball)
Remove edges, either by keeping a maximum number per node (the $k$ heaviest edges) or, probably better, by keeping a fixed percentage of each node's edges (proportional $k$).

#### 4.4 Edge bundling (hairball)
Bundle similar edges together into "cables": `hammer_bundle` from datashader ([kernel density edge bundling](https://webspace.science.uu.nl/~telea001/InfoVis/KDEEB)).

### 5. Showing the spread of negativity over time

#### 5.1 Time series
Global time series of negativity with markers at moderation events, then time series per theme or cluster.

#### 5.2 Network snapshots
Two options, both with the **same layout in every frame**, and each frame averaged over a week, month or quarter:
- **Grid:** one panel per period
- **Animation:** one frame at a time (matplotlib `FuncAnimation` or plotly frames with a time slider)

### 6. Tools

| Tool | Use |
|---|---|
| **Gephi** | Desktop app for exploration (uses *ForceAtlas2* layout) |
| **pandas + networkx** | Library for building the graph |
| **matplotlib / plotly / pyvis** | Library for static figures and animation |
| **datashader** | Library for edge bundling (`hammer_bundle`) |


## Proposed timeline & organization

| **Timeline** |               **Organization**               |      **Milestones**      |
|--------------|----------------------------------------------|--------------------------|
| 13/11        | visualization of network                     |                          |
| 20/11        | visualization of network                     |                          |
| 27/11        | visualisation of network/moderation analysis | visualization of network |
| 04/12        | moderation analysis/data story               | moderation analysis      |
| 11/12        | data story/readme                            | data story and readme    |
| 14-18/12     | last details                                 |                          |

Remark : if we are faster than this proposed organization, we can add the optionnal part.
