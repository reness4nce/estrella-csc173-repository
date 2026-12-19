# CineNexus retrieval results

The group reported **200 known-movie queries** against **941,597 movies** in [slide 4 of the COIL presentation](presentation/slides.pdf#page=4). Each query had a target film. Accuracy@1 measures how often that film ranked first. Hit@5 measures how often it appeared anywhere in the first five results.

| Method | Accuracy@1 | Hit@5 | Mean query time |
|---|---:|---:|---:|
| Sentence-BERT with hybrid reranking | 89.5% | 93.0% | 425.0 ms |
| TF-IDF baseline | 92.0% | 93.0% | 179.4 ms |

TF-IDF ranked the target first in 184 cases, compared with 179 for hybrid SBERT. Both methods placed the target in the first five for 186 cases. The aggregate tie leaves open whether the two methods missed the same films. The [notebook](notebooks/CineNexus_retrieval_checks.ipynb) derives these counts from the percentages and the reported sample size.

## Why the wording matters

The group reported that 162 of 200 queries matched target overviews and four contained placeholders for missing overviews. Reusing the wording of an overview gives keyword matching a direct advantage. A person recalling a film from memory may describe the same story with different words. This benchmark alone cannot establish how the methods compare on that task.

The group measured each query once and excluded model loading and index construction. TF-IDF took less time on average in this run. Repeated measurements on the same machine would help establish how stable that difference is.

## Evidence and reproducibility

The source for the table is the original slide. The repository contains [benchmark code](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/services/evaluation_service.py), including separate title and plot cases. Neither the repository nor the presentation supplied a row-by-row export of the 200 queries for this review. Running the current presets would answer a different question.

For a follow-up, collect independent paraphrases before reading the target overviews. Keep the title and paraphrase results separate. Save ranks, missing targets and repeated query times for each method. Review the misses to distinguish identical titles, missing metadata and genuine ranking errors.

## Software checks

A separate check of the [search evaluation tests](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/tests/test_search_evaluation.py) at group revision `e6d06ba5` passed five of eight tests. Three raised errors because the simplified movie records omit attributes that the [hybrid ranking code](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/services/recommendation_service.py) reads. Two lacked `director` and one lacked `actors`. These errors interrupted the tests before the affected ranking assertions. They do not measure retrieval quality.

To repeat the check from the group clone, run `python -m unittest -v tests.test_search_evaluation`. The reported presentation results remain unchanged.
