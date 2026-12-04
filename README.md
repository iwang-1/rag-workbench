# RAG Workbench

[![CI](https://github.com/iwang-1/rag-workbench/actions/workflows/ci.yml/badge.svg)](https://github.com/iwang-1/rag-workbench/actions/workflows/ci.yml)

A small retrieval-augmented-generation toolkit plus the notebooks it grew out of. The package (`rag_workbench/`) has the retrieval half of RAG written out in plain NumPy: a recursive text splitter with overlap, a cosine-similarity index with max-marginal-relevance (MMR) search, and an evaluation harness for comparing retrieval strategies. It needs no API key and no network, so the tests run in a fraction of a second. The notebooks (`notebooks/`) walk the same pipeline stage by stage with LangChain, OpenAI, Chroma and FAISS, and add Streamlit/Gradio apps and GAN/VAE experiments.

## What the harness shows

`python -m rag_workbench` scores plain top-k similarity search against MMR on a hand-written set of 20 passages and 14 questions. Some questions need one fact and some need several (for example, chunking advice plus redundancy handling), and some facts appear in two near-duplicate passages, as overlapping chunks do in practice. Each question is scored on how many of its needed facts the top 3 results cover, on the reciprocal rank of the first relevant passage, and on how many results merely repeat an already-covered fact.

| Strategy (k = 3) | Fact coverage | MRR | Redundant results |
|---|---:|---:|---:|
| Top-k similarity | 0.833 | 0.952 | 7.1% |
| MMR, lambda = 0.5 | 0.750 | 0.929 | 0.0% |

MMR removes the duplicate results, but at k = 3 it did not improve coverage here. Of the five questions where the strategies differ, MMR gained coverage on one (it swapped a repeated passage for the missing vector-store fact) and lost it on two: once the first pick is made, the diversity penalty favors weakly related passages over a relevant one that is only slightly lower in the lexical baseline's weak scores. It also dropped the duplicate on two more questions without changing coverage. At k = 2 it covers more overall (0.750 vs 0.726). The embedder is a lexical hashing baseline, not a neural model, and the set is small enough to act as a regression test, not a benchmark. Pass any object with `embed(texts) -> unit vectors` to `VectorIndex` to evaluate a real embedding model on the same set.

## Use it

```python
from rag_workbench import VectorIndex, recursive_split

index = VectorIndex()
chunks = recursive_split(open("paper.txt").read(), chunk_size=500, overlap=50)
index.add([(f"paper-{i}", c) for i, c in enumerate(chunks)])
index.search("how is the loss defined", k=4)                   # [(id, cosine score), ...]
index.mmr("how is the loss defined", k=4, lambda_mult=0.5)     # diverse top-k
```

```bash
pip install -r requirements.txt pytest
python -m pytest -q tests        # 41 tests, offline
python -m rag_workbench --k 3    # the table above
```

## Tests

- **Splitter:** chunks never exceed the size limit or come out empty, no text is lost without overlap, overlap repeats text across boundaries, paragraph breaks are preferred, an overlong word is hard-cut, bad parameters raise.
- **Index:** embeddings are unit-norm and deterministic, related text outscores unrelated text, search ranks the relevant document first, MMR with lambda = 1 equals plain search, and MMR drops a near-duplicate when diversity is requested.
- **Evaluation:** the metrics are checked on hand-computed rankings, and the bundled set must keep MMR's redundancy at or below plain search.
- **Notebooks:** every notebook must be valid JSON whose code cells parse, which catches broken edits without needing API keys or GPUs.

## Layout

| Path | Description |
|---|---|
| `rag_workbench/` | Splitter, hashing embedder, vector index with MMR, evaluation harness |
| `data/eval.json` | The labeled passages and questions |
| `tests/` | Offline tests |
| `notebooks/rag-pipeline/` | The pipeline stage by stage with LangChain, plus a Streamlit RAG chatbot |
| `notebooks/streamlit-gradio-apps/` | Minimal Streamlit and Gradio apps |
| `notebooks/generative-models/` | StyleGAN2-ADA intro and a Variational Autoencoder in PyTorch |
| `notebooks/nlp-tasks/` | BART summarization, OpenAI translation, ResNet50 captioning, GPT-2 sweep on Weights & Biases |

## Running the notebooks

Install `requirements-notebooks.txt`, copy `.env.example` to `.env` and add your own `OPENAI_API_KEY` (and `WANDB_API_KEY` for `llm_wandb`). Most notebooks call the paid OpenAI API. Run each from its own folder, since paths such as `spm.model` are relative. The Streamlit apps run with `streamlit run notebooks/streamlit-gradio-apps/streamlit_llm_web_app.py` and `streamlit run notebooks/rag-pipeline/chatbot.py` (the second expects a local `papers/` folder of PDFs next to it). `gan_intro.ipynb` is designed for Google Colab with a GPU. Notebook outputs are cleared, and the PDFs used by the RAG notebooks are not included.

## Notebook index

**notebooks/rag-pipeline/**
- `tokenizers.ipynb` — compares BERT, GPT-2, NLTK, and SentencePiece tokenizers; loads the bundled `spm.model`
- `splitting.ipynb` — text splitters (CharacterTextSplitter, RecursiveCharacterTextSplitter)
- `embeddings.ipynb` — OpenAI embeddings and cosine similarity between texts
- `simple_operations_after_splitting.ipynb` — chunk statistics and visualization after splitting
- `vector_store.ipynb` — building a Chroma vector store
- `faiss_retrieval.ipynb` — FAISS-based retrieval
- `semantic_search.ipynb` — semantic search over documents
- `max_marginal_relevance.ipynb` — max-marginal-relevance (MMR) retrieval for diverse results
- `question_answer.ipynb` — RetrievalQA chains over retrieved chunks
- `retrieval_using_llm.ipynb` — self-query and contextual-compression retrieval
- `chat_with_your_data.ipynb` — ConversationalRetrievalChain with chat memory
- `chatbot.py` — Streamlit RAG chatbot over a local `papers/` folder of PDFs (FAISS + ConversationalRetrievalChain + gpt-3.5-turbo)

**notebooks/streamlit-gradio-apps/**
- `streamlit_llm_web_app.ipynb` / `.py` — minimal Streamlit app that sends a prompt to an OpenAI completion model
- `streamlit_functionalities.ipynb` / `.py` — tour of Streamlit widgets, plotly charts, and a small scikit-learn demo
- `gradio_intro.ipynb` — Gradio hello-world interface

**notebooks/generative-models/**
- `gan_intro.ipynb` — intro to GANs / NVIDIA StyleGAN2-ADA and StyleGAN3, generating faces from pretrained checkpoints (adapted from Jeff Heaton's public T81-558 notebook; designed for Google Colab with GPU)
- `vae.ipynb` — Variational Autoencoder in PyTorch (MNIST-style)

**notebooks/nlp-tasks/**
- `summary_generator.ipynb` — BART summarization of PDF text (PyMuPDF/PyPDF2) with a Gradio UI
- `translation.ipynb` — OpenAI-powered translation with a Gradio UI
- `image_captioning_and_classification.ipynb` — ResNet50 image classification + OpenAI captioning with a Gradio UI
- `llm_wandb.ipynb` — GPT-2 hyperparameter sweep logged to Weights & Biases

## Attribution and disclaimer

Maintained by Ivan Wang. `generative-models/gan_intro.ipynb` is adapted from Jeff Heaton's public T81-558 deep-learning notebook, as credited inside the notebook. Several of the remaining notebooks follow widely taught LangChain, Streamlit/Gradio, and PyTorch tutorial patterns; the implementations here are mine. Shared for portfolio purposes — all rights reserved.
