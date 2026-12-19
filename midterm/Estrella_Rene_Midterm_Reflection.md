# Midterm Reflection on CineNexus

**Rene, Jr. C. Estrella**  
CSC173 Intelligent Systems,
[Group project](https://github.com/KnightmareLeon/cinenexus) · [Presentation](../midterm-transformer-project/presentation/presentation-link.md)

For our midterm project, we worked on a problem that I can relate to. Sometimes I remember a scene from a movie but forget its title. In CineNexus, a user can type what they remember and check which movies match the description.

My part was to help compare our semantic search with a keyword-based method. I [added the TF-IDF baseline comparison](https://github.com/KnightmareLeon/cinenexus/commit/0ffd65119ea2c75ec109e8613e8fa91ab21ee0ea) and later [updated the evaluation script](https://github.com/KnightmareLeon/cinenexus/commit/94fa69c71b60918c2f4c14cb9b532ef399b58933) to use our group's shared `TfidfIndex`. I also [removed the old service](https://github.com/KnightmareLeon/cinenexus/commit/581e7fa3ac1a693bacd64b0b9b81941293bcaa6a). Keeping two implementations would have made it harder to explain a difference between what I measured and what a user saw in the app.

I also worked on [exporting the current page or the full movie catalog as CSV](https://github.com/KnightmareLeon/cinenexus/commit/fc21a88d940b690f396c5837065a70aa42122fe8) and [checking whether cached embeddings still matched the dataset](https://github.com/KnightmareLeon/cinenexus/commit/b7de690b693e4ec8ffd6f237257d365fa356d97f). For the second task, I changed how the program reads the movie texts. It can process them in order without keeping another complete list in memory. Order matters because each embedding row has to point to the right movie.

TF-IDF gives more weight to words that distinguish one movie from the others. With Sentence-BERT, we used a pretrained model to represent the query and movie text as vectors. We used the model for inference. We did not train or fine-tune it. Our hybrid search also considers movie metadata when it ranks the results.

What stood out to me was that TF-IDF put the correct movie first more often. In our [200-query evaluation](../midterm-transformer-project/results.md), TF-IDF reached 92.0% Accuracy@1 and hybrid SBERT reached 89.5%. Both reached 93.0% Hit@5. If I only looked at the first result, I would miss the fact that both methods found the target equally often within the first five.

I also had to consider how we asked the questions. In 162 cases, the query matched the target overview. If I use the same words that are already in the database, TF-IDF has a good chance of finding them. Someone who watched the movie years ago might use completely different words.

I would ask people to describe a movie from memory before letting them see its overview. I would keep the same target movie for both versions of the query and compare where it ranks. I would also check cases where the intended movie is missing from the first five. That would help me explain whether the system missed an important detail or whether another film also fit the description.

