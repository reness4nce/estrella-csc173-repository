# CineNexus: Find Films by Meaning

**CSC173 Intelligent Systems, Midterm Transformer Project**  
Mindanao State University – Iligan Institute of Technology  
10th Collaborative Online International Learning (COIL)

What if you remember a movie's plot but forget the title? CineNexus lets you describe the story, compare two ranked lists of films and explore connections between movies.

[Group application](https://github.com/KnightmareLeon/cinenexus/tree/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552) · [Team contributions](roles-and-contributions.md) · [Results](results.md) · [Slides and demo](presentation/presentation-link.md) · [Individual reflection](../midterm/Estrella_Rene_Midterm_Reflection.md)

## How the search works

The application joins Letterboxd movie metadata in SQLite and builds a searchable text for each film. The two methods use the same catalog.

- **TF-IDF** gives more weight to words that help distinguish one film from others. It returns matches with a positive cosine score. A query with no indexed words can return an empty list.
- **Sentence-BERT** uses the pretrained `sentence-transformers/all-MiniLM-L6-v2` encoder to turn a query and each movie's text into 384-dimensional vectors. The current application also uses catalog order and metadata such as cast and title to adjust the ranking. The group used pretrained inference without fine-tuning the Transformer.

The [ranking code](https://github.com/KnightmareLeon/cinenexus/blob/e6d06ba5a39184c7d1275f604aa99ecc3b6b9552/services/recommendation_service.py) explains why the hybrid result can differ from a ranking by cosine similarity alone. A score measures how the system ranks a candidate. The [evaluation](results.md) separately checks whether the intended movie appeared.

## Run the application

This folder is the individual repository's companion to the group project. The pinned group revision contains the Streamlit app and its tests. From a directory outside this submission, run the following in a Python 3.12 environment.

```sh
git clone https://github.com/KnightmareLeon/cinenexus.git
cd cinenexus
git checkout --detach e6d06ba5a39184c7d1275f604aa99ecc3b6b9552
python -m pip install -r requirements.txt
```

Follow the [data instructions](data/README.md) to place the six CSV files in the cloned application's `data/` directory. From that clone, run each command in order.

```sh
python -m scripts.create_database
python -m scripts.import_dataset
python -m streamlit run app.py
```

Allow time for the initial model download and catalog encoding. The app reuses its saved embeddings when the catalog and model match. Try the same plot description in both methods and inspect the titles and years before comparing ranks.

## Check the evidence without the full catalog

Open the [verification notebook](notebooks/CineNexus_retrieval_checks.ipynb) in a Python 3 Jupyter kernel. Its default cells reproduce the arithmetic behind slide 4 and demonstrate ranking with a small example. The [requirements](requirements.txt) match the group app. The notebook's optional Transformer example also needs the model weights. See [ethics and limitations](ethics-and-limitations.md) for the limits of the comparison.

## Sources and assistance

The [CineNexus team](https://github.com/KnightmareLeon/cinenexus#members) developed the group application. The [presentation](presentation/slides.pdf) provides the reported evaluation. This companion references the group's source history so that each contribution remains attributable. I used ChatGPT and Codex to organize this submission, draft documentation and the individual reflection, prepare a verification notebook, and check the supplied materials against the repository.
