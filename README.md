*This project has been created as part of the 42 curriculum by asaqi.*

# RAG against the machine

## Description

A **Retrieval-Augmented Generation (RAG)** system that answers questions
about the [vLLM](https://github.com/vllm-project/vllm) 0.10.1 codebase and
its documentation.

A language model only knows what it saw during training, and it has never
seen this exact version of vLLM. Instead of retraining it, a RAG system
looks up the relevant parts of the codebase at question time and gives them
to the model as context, so the answer is grounded in real sources

## Instructions

### Requirements

- Python ≥ 3.12 and [uv](https://docs.astral.sh/uv/)

### Installation

```bash
make install        # same as: uv sync
```

The vLLM corpus is expected in `data/raw/vllm-0.10.1/` and the question
datasets in `data/datasets/`. Every command must be run from the
repository root.

### Makefile rules

| Rule | What it does |
|---|---|
| `make install` | Install the dependencies with `uv sync` |
| `make run ARGS="..."` | Run `python -m src` with the given arguments |
| `make debug ARGS="..."` | Same, under the `pdb` debugger |
| `make lint` | Run `flake8` and `mypy` with the required flags |
| `make clean` | Remove `__pycache__`, `.mypy_cache` and `.ruff_cache` |

### Commands

Every command is run as `uv run python -m src <command> [options]`.

| Command | Options | Output |
|---|---|---|
| `index` | `--max_chunk_size` (200 to 2000, default 2000) | `data/processed/index.json` |
| `search <query>` | `--k` (default 10) | Ranked sources, printed |
| `search_dataset` | `--dataset_path`, `--k`, `--save_directory` | `StudentSearchResults` JSON |
| `answer <query>` | `--k` (default 10) | Generated answer, printed |
| `answer_dataset` | `--student_search_results_path`, `--save_directory` | `StudentSearchResultsAndAnswer` JSON |
| `evaluate` | `--student_search_results_path`, `--dataset_path` | recall@1, 3, 5, 10, printed |

The output file of `search_dataset` and `answer_dataset` has the same name
as its input file, inside `--save_directory`.

## Example usage

```bash
# 1. Build the index (about 35 s)
uv run python -m src index --max_chunk_size 2000

# 2. Search a single question
uv run python -m src search "What is the default timeout value for vLLM RPC operations?" --k 5

# 3. Search a whole dataset
uv run python -m src search_dataset \
    --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
    --k 10 \
    --save_directory data/output/search_results/UnansweredQuestions

# 4. Measure recall against the ground truth
uv run python -m src evaluate \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json

# 5. Answer a single question
uv run python -m src answer "How do I load a LoRA adapter at runtime?" --k 10

# 6. Answer every question of a search results file
uv run python -m src answer_dataset \
    --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
    --save_directory data/output/search_results_and_answer/UnansweredQuestions
```

Degenerate inputs print a message instead of a traceback: an empty or
meaningless query prints `No results found`, `--k 0` prints
`k must be a positive integer`, and a missing file prints the system error.

## System architecture

```
data/raw/  ──►  collect_files  ──►  PyChunking / MdChunking  ──►  InvertedIndex.build
                (cli.py)            (chunking.py)                 (indexing.py)
                                                                        │
                                                                        ▼
                                                        data/processed/index.json
                                                                        │
question  ──►  Tokenizer  ──►  Bm25.get_bm25_scores  ──►  get_top_k  ◄──┘
               (tokenizing.py)  (bm25.py)                    │
                                                             ▼
                                                    top-k MinimalSource
                                                             │
                                                             ▼
                                   TextGenerator: prompt + Qwen3-0.6B  ──►  answer
                                   (generation.py)
```

| File | Role |
|---|---|
| `src/__main__.py` | Entry point: exposes the commands with Python Fire and turns every error into a printed message |
| `src/cli.py` | One method per command; connects the components below |
| `src/models.py` | Pydantic models exchanged between the stages |
| `src/chunking.py` | The two chunking strategies |
| `src/tokenizing.py` | Normalization shared by indexing and querying |
| `src/indexing.py` | Builds, saves and loads the inverted index |
| `src/bm25.py` | BM25 scoring and top-k selection |
| `src/generation.py` | Prompt building and answer generation |
| `src/evaluation.py` | Recall@k, computed like the moulinette |

Indexing runs once; every later command only loads `index.json`, so a
query never re-reads or re-tokenizes the corpus.

## Chunking strategy

The corpus is every `.py`, `.md` and `.txt` file under `data/raw/`, hidden
files and directories excluded. A chunk is stored as a `MinimalSource`:
file path plus character range, with `file[first:last]` always equal to the
chunk text. Blank chunks are dropped. `--max_chunk_size` must be between
200 and 2000 characters; the moulinette rejects any source over 2000.

**Python files (`PyChunking`)**: whole lines are packed into a chunk until
the next line would go over the limit. A line of code is never cut in two,
so identifiers and expressions stay intact. A single line longer than the
limit (rare, e.g. long string constants) is cut at whitespace.

**Markdown and text files (`MdChunking`)**: fixed windows of
`max_chunk_size` characters, each one starting 20% of the size before the
end of the previous one. Prose has no natural "line" unit, and the overlap
means a sentence cut at a border still appears whole in the next chunk.


## Retrieval method

### Tokenization

The same `Tokenizer` is applied to chunks and to questions:

1. lowercase, then split on whitespace;
2. keep only `[a-z0-9]+` sequences, so `max_model_len` becomes
   `max`, `model`, `len` and a question in plain words can match an
   identifier;
3. drop stopwords (`stopwords.txt`);
4. reduce each word to its root with the Porter stemmer
   (`serving`, `served` → `serv`).

### Inverted index

`data/processed/index.json` stores, for the whole corpus:

| Key | Content |
|---|---|
| `chunks` | `[file_path, first, last]` of each chunk; the position is the chunk id |
| `lengths` | Number of terms of each chunk |
| `avgdl` | Average chunk length in terms |
| `terms` | For each term: `[[chunk_id, tf], ...]`, every chunk containing it and how many times |
| `idf` | For each term: its inverse document frequency |

With the inverted index, a query only visits the chunks that contain at
least one of its terms instead of every chunk of the corpus.

### BM25 scoring

For a query `Q` and a chunk `D`:

```
score(D, Q) = Σ  IDF(q) · tf(q, D) · (k1 + 1) / (tf(q, D) + k1 · (1 − b + b · |D| / avgdl))
             q∈Q

IDF(q) = ln( (N − n(q) + 0.5) / (n(q) + 0.5) + 1 )
```

- `tf(q, D)`: occurrences of the term in the chunk; `N`: number of chunks;
  `n(q)`: number of chunks containing the term.
- **IDF**: rare terms (a function name) weigh a lot, common terms almost
  nothing. The `+1` keeps it positive even for very common terms.
- **Saturation (`k1 = 1.2`)**: the tf part tends to `k1 + 1` instead of
  growing forever, so repeating a word 20 times does not beat a chunk that
  contains all the question's words.
- **Length normalization (`b = 0.75`)**: a long chunk needs more
  occurrences to get the same score, so it does not win only because it
  contains more words.

The score of a chunk is the sum over the query terms; chunks are sorted by
score and the first `k` are returned.

### Why BM25 and not TF-IDF

TF-IDF grows linearly with the term frequency and does not account for the
chunk length, so long or repetitive chunks are favored. BM25 fixes both
with saturation and length normalization, and its two parameters can be
tuned. On this corpus the change of IDF formula itself made no measurable
difference; the gain comes from the tf part.

## Performance analysis

### Recall (moulinette, `k = 10`, `max_chunk_size = 2000`)

| Dataset | Recall@1 | Recall@3 | Recall@5 | Recall@10 | Required @5 |
|---|---|---|---|---|---|
| Docs, public | 0.590 | 0.810 | **0.860** | 0.880 | 0.80 |
| Code, public | 0.313 | 0.545 | **0.626** | 0.727 | 0.50 |

Docs questions reach higher recall than code questions: they are written
in the same vocabulary as the documentation, while a code question
paraphrases what a function does and the code itself uses identifiers and
few natural words. The gap between recall@5 and recall@10 is small: when
the right chunk is not in the top 5, it is usually not found at all.

### Speed

| Step | Limit | Measured |
|---|---|---|
| Indexing the whole corpus (1,952 files) | 300 s | about 35 s |
| Searching 200 questions | 90 s | about 13 s |
| One answer on a laptop CPU, `k = 10` | none | about 5 to 6 min |

Each `search_dataset` run loads the index once (under a second), then
each query only touches the chunks that contain its terms.

### Parameter tuning

A grid search over `k1` (0.5 to 3) and `b` (0.3 to 1) on the public
datasets gave flat results: docs recall@5 stayed between 0.80 and 0.87,
code between 0.58 and 0.65. A smaller `b` helped code by 1 or 2
questions, and a large `k1` (3.0) clearly hurt code. The standard
`k1 = 1.2, b = 0.75` was kept, since the differences were within the noise
of a 100-question set.

## Design decisions

- **Lexical retrieval only**: BM25 needs no model, indexes the corpus in
  seconds and matches identifiers exactly, which matters for code
  questions.
- **Splitting identifiers into words**: a question says "maximum model
  length", the code says `max_model_len`; splitting on `_` and other
  symbols lets both match (after stemming).
- **Stemming and stopwords**: more matches between differently written
  forms of the same word, and fewer meaningless matches on "the" or "how".
- **Line-based chunking for Python**: cutting inside a line breaks
  identifiers and makes chunks harder to match and to read.
- **Overlapping windows for Markdown**: no information is lost at chunk
  borders, at the cost of about 25% more chunks.
- **JSON index**: readable and easy to debug; it is loaded once per
  command. A binary format would load faster but the limits are already
  met with a wide margin.
- **Errors**: every command can raise a clear exception (missing index,
  invalid `k` or chunk size, missing file); `__main__.py` catches it and
  prints its message, so the program never ends with a traceback.

## Challenges faced

- **Exact character offsets**: the moulinette compares character ranges,
  so every chunk must point exactly to its text. Each strategy was checked
  by comparing `file[first:last]` with the chunk text for every chunk of
  the corpus, at several chunk sizes.
- **Lines longer than the chunk size**: packing whole lines produced a few
  chunks over the limit when one line alone was longer than
  `max_chunk_size`. Such lines are now cut at whitespace, and no chunk
  goes over the limit at any size.
- **Edge cases**: `k ≤ 0` used to return every chunk and a chunk size of
  0 made indexing loop forever; both are now validated with a clear
  message.
- **A small model**: Qwen3-0.6B often ignores instructions such as citing
  sources or refusing questions outside the context, so the prompt puts
  each rule on its own numbered line and the decoding is greedy.

## Possible improvements

- Add the file path to the indexed text of each chunk, so a question
  naming a module or feature also matches through the path.
- Hybrid retrieval: combine BM25 with semantic embeddings to match
  paraphrased questions.
- Python chunks that follow function and class boundaries (with `ast`).
- All the bonus part.

## Resources

- Okapi BM25 <https://en.wikipedia.org/wiki/Okapi_BM25>
- BM25 in depth <https://www.geeksforgeeks.org/nlp/what-is-bm25-best-matching-25-algorithm/>
- RAG Explanation <https://www.youtube.com/watch?v=_HQ2H_0Ayy0>
- Qwen3-0.6B model card. <https://huggingface.co/Qwen/Qwen3-0.6B>
- Hugging Face Transformers, pipelines documentation.
  <https://huggingface.co/docs/transformers/main_classes/pipelines>
- NLTK Porter stemmer. <https://www.nltk.org/api/nltk.stem.porter.html>
- Python Fire <https://github.com/google/python-fire>,
  pydantic <https://docs.pydantic.dev/>, uv <https://docs.astral.sh/uv/>.

### Use of AI

AI was used as a tutor:

- **Explanations**: BM25 term by term (saturation, length normalization,
  IDF), IoU and recall@k.
- **Reviews and testing**: reviewing the code for bugs and edge cases and
  measuring recall for different BM25 parameters.
- **Writing**: helping with the system prompt, this README,
  which were then reviewed and adjusted.
