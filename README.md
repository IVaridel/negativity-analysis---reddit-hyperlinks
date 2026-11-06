# The spread of negativity and the moderation cure ?

The goal is to visualize the network of negativity (communities as nodes, spreading as arrows) and use it to look at its behaviour throughout the time. Each node is a subreddit, and all nodes will be regrouped by thematics to also visualize the spread of negativity within and between topics.
We specifically want to observe the evolution of negativity when new moderation is implemented on Reddit. 
Finally, an optional adding to our analysis woud be to try to fit an epidemiologic model to see if the negativity can be compared to a virus, and if the moderation can be compared to a treatment.

### Research questions

How is the negativity evolving among subreddits ?

Does moderation work, and what is its effect ?

(Optionnal) Can we model the spread of negativity through subreddits with epidemiology models ?

### Additional datasets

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

### Methods

### Proposed timeline & organization

| **Timeline** |               **Organization**               |      **Milestones**      |
|--------------|----------------------------------------------|--------------------------|
| 13/11        | visualization of network                     |                          |
| 20/11        | visualization of network                     |                          |
| 27/11        | visualisation of network/moderation analysis | visualization of network |
| 04/12        | moderation analysis/data story               | moderation analysis      |
| 11/12        | data story/readme                            | data story and readme    |
| 14-18/12     | last details                                 |                          |

Remark : if we are faster than this proposed organization, we can add the optionnal part.

