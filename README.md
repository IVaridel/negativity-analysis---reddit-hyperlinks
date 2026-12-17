# The spread of negativity and the moderation cure ?

The goal is to visualize the network of negativity (communities as nodes, spreading as arrows) and use it to look at its behaviour throughout the time. Each node is a subreddit, and all nodes will be regrouped by thematics to also visualize the spread of negativity within and between topics.
We specifically want to observe the evolution of negativity when new moderation is implemented on Reddit. 
Finally, an optional adding to our analysis woud be to try to fit an epidemiologic model to see if the negativity can be compared to a virus, and if the moderation can be compared to a treatment.

## How to run

The full analysis is in [src/scripts/analysis_results.ipynb](src/scripts/analysis_results.ipynb) (the earlier exploratory analysis of P2 is in [results.ipynb](results.ipynb)). The helper functions are in [src/scripts/functions.py](src/scripts/functions.py), the network dashboard code in [src/scripts/network_JNT.py](src/scripts/network_JNT.py) and the r/european before/after design in [src/scripts/cluster_event_analysis.py](src/scripts/cluster_event_analysis.py).

Running `src/scripts/analysis_results.ipynb` also writes the assets of the data story (*Dorada the Explorer*, `website/`) to [results/](results/):

| Folder | Story stop | Content |
|---|---|---|
| `results/0_base_camp/` | Base Camp | dataset numbers, word features of angry vs other posts |
| `results/1_shouting_mountains/` | Shouting Mountains | Lorenz curve, Shouters vs Targets scatter, topical neighbourhoods heatmap |
| `results/2_storm_valley/` | Storm Valley | pile-on storms: example, average storm, who joins, real vs shuffled |
| `results/3_echo_caves/` | Echo Caves | passing it on, shouting back, staying angry, chain lengths (real vs shuffled) |
| `results/4_moderators_tower/` | Moderators' Tower | before/after the r/publichealthwatch ban and r/european, where the anger went |
| `results/5_convergence_crater/` | Convergence Crater | the 2016 US election (and Brexit) |
| `results/6_celebration/` | Celebration | explorer charts ("Find your community", …) |
| `results/network/` | all | 3-D network extracts per stop and small 2-D network snippets |

Each chart is saved as an interactive Plotly `.html` (for the site), a `.png` and the `.csv`/`.json` behind it. `results/key_numbers.json` holds every number the story needs, and `results/story_index.csv` maps each asset to the story question and the notebook section it comes from.

```bash
python -m venv .venv
.venv/Scripts/activate          # Windows; use `source .venv/bin/activate` on macOS/Linux
pip install -r pip_requirements.txt
# put soc-redditHyperlinks-body.tsv, soc-redditHyperlinks-title.tsv and
# web-redditEmbeddings-subreddits.csv (from SNAP) in data/
jupyter nbconvert --to notebook --execute --inplace src/scripts/analysis_results.ipynb   # or open it in Jupyter / VS Code (about 1 h with N_ITER = 200)
```

## Research questions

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

# Network visualisation Methods
 
 The following procedure is gonna be used for the visualisation of the network

## 1. Visual encoding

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

## 2. Measuring negativity

The normalised negativity of subreddit $i$, with $N_i$ outgoing links of which $k_i$ are negative, is:

$$\hat p_i = \frac{k_i}{N_i}$$

For small $N_i$ this gets very noisy: the smaller $N_i$, the larger the impact of one more or one less negative link (a subreddit with 1 link that happens to be negative gets 100%).

A standard fix is *Bayesian smoothing* with a Beta prior centred on the global negative rate $\bar p$:

$$\tilde p_i = \frac{k_i + \alpha}{N_i + \alpha + \beta}, \qquad \frac{\alpha}{\alpha+\beta} = \bar p$$

With few links, $\tilde p_i$ is pulled toward $\bar p$. With many links, it approaches $\hat p_i$.

## 3. Graph type: directed, curved, weighted

- Weighted graph: [example](https://hyperskill.org/learn/step/5645)
- Directed graph with curved edges: [example](https://www.cs.emory.edu/~cheung/Courses/253/Syllabus/Graph/di-graph.html)

## 4. Reducing clutter

### 4.1 Activity threshold (fewer nodes)
Remove subreddits below a certain number of edges (links sent + links received).

### 4.2 Node layout (overcrowding)
There are multiple methods, but the best one seems to be *ForceAtlas2*. It is a force-directed layout: edges are modelled as springs, nodes as repelling charges, and the energy is minimised. It is usually the best choice for social networks since it spreads hubs apart and gives clearer community clusters.

- Repulsion: $F_r = k_r \frac{(\deg_i+1)(\deg_j+1)}{d}$
- Attraction: $F_a = d$

**Alternative:** an embedding-based layout. The clusters are projected to 2D with t-SNE or UMAP and used as node positions. Position then means "topically similar" rather than "linked".

### 4.3 Edge filtering (hairball)
Remove edges, either by keeping a maximum number per node (the $k$ heaviest edges) or, probably better, by keeping a fixed percentage of each node's edges (proportional $k$).

### 4.4 Edge bundling (hairball)
Bundle similar edges together into "cables": `hammer_bundle` from datashader ([kernel density edge bundling](https://webspace.science.uu.nl/~telea001/InfoVis/KDEEB)).

## 5. Showing the spread of negativity over time

### 5.1 Time series
Global time series of negativity with markers at moderation events, then time series per theme or cluster.

### 5.2 Network snapshots
Two options, both with the **same layout in every frame**, and each frame averaged over a week, month or quarter:
- **Grid:** one panel per period
- **Animation:** one frame at a time (matplotlib `FuncAnimation` or plotly frames with a time slider)

## 6. Tools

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

