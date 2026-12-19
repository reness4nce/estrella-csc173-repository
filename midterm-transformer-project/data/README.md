# CineNexus dataset

The group used G. Simon's [Letterboxd Movie Dataset on Kaggle](https://www.kaggle.com/datasets/gsimonx37/letterboxd/data). Obtain the files from their source under the applicable terms. This submission contains no catalog records, database or embeddings.

Place the following files in the **group application's** `cinenexus/data/` directory after cloning the [pinned revision](https://github.com/KnightmareLeon/cinenexus/tree/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552). Keep their original headers.

| File | Columns the importer expects |
|---|---|
| `movies.csv` | `id`, `name`, `date`, `tagline`, `description`, `minute`, `rating` |
| `actors.csv` | `id`, `name`, `role` |
| `crew.csv` | `id`, `role`, `name` |
| `genres.csv` | `id`, `genre` |
| `studios.csv` | `id`, `studio` |
| `themes.csv` | `id`, `theme` |

The importer joins related records by movie ID. The application keeps a mapping between embedding rows and movie IDs so it can retrieve the correct title and year after ranking. Follow the [setup commands](../README.md#run-the-application) to build SQLite and generate the cache.

For a new run, record the dataset version, imported movie count, model identifier and query set. A later catalog may have changed movie descriptions or missing IDs. The six source files alone do not identify the original 200 evaluation queries. See the [group data setup](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/README.md#dataset-setup) and [evaluation code](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/services/evaluation_service.py).
