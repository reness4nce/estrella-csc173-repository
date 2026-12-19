# Responsible use and limitations

## Who is represented in the results?

A movie with a short description or incomplete credits gives the system less evidence to match. The [hybrid scoring code](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/services/recommendation_service.py) also favors some films based on their position in the catalog. This can push less prominent films down the list even when their stories fit a query. Compare ranking errors across catalog positions, languages and levels of metadata completeness before drawing broader conclusions.

## What do the scores mean?

A top-five hit tells us that the system found the chosen film. It says little about whether a viewer would enjoy the other four. A different film can also be a reasonable answer to a vague description. Human judgments from several readers would help evaluate recommendations beyond exact target retrieval.

The [COIL benchmark](results.md) includes substantial overlap between queries and stored overviews. Independent descriptions would better represent someone trying to recall a movie from memory. English stop-word removal in TF-IDF and the choice of encoder also warrant separate checks on multilingual queries.

## What should stay private?

Use short descriptions of films for demonstrations. A search box can receive personal details even when a project only needs a plot. Avoid collecting identifiable query histories, and remove personal information before sharing any evaluation export. Review the dataset terms before distributing catalog data. The [data guide](data/README.md) links to the original provider.

## Model and attribution

The group used [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) for inference. The team implemented the retrieval application, the TF-IDF comparison and the evaluation workflow. The [contribution record](roles-and-contributions.md) links those changes to the group repository.
