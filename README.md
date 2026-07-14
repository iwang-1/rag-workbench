# Generative AI & LLM Experiments

A collection of hands-on generative-AI notebooks: building a retrieval-augmented generation (RAG) pipeline piece by piece with LangChain, deploying LLM apps with Streamlit/Gradio, and exploring generative model architectures (GANs, VAEs) in PyTorch.

## About

These are small, focused experiments I built while working through an applied generative-AI curriculum — each notebook isolates one idea (a tokenizer comparison, a vector store, a retrieval strategy, a model architecture, a deployment pattern) so the pieces are easy to revisit and reuse. They are learning projects, not polished products, kept here as a faithful record of the work, lightly reorganized and documented.

## Tech stack

- **Python**, Jupyter notebooks
- **LangChain** + **OpenAI API** (embeddings, chat/completion models)
- **Vector stores:** Chroma, FAISS
- **Tokenization:** Hugging Face tokenizers (BERT, GPT-2), NLTK, SentencePiece
- **Models:** Hugging Face Transformers (BART, GPT-2, ResNet50 via torchvision), PyTorch (StyleGAN2-ADA, VAE)
- **App frameworks:** Streamlit, Gradio
- **Misc:** scikit-learn, plotly, Weights & Biases, PyMuPDF / PyPDF2, python-dotenv

## Repo map

| Folder | What's inside |
|---|---|
| [`rag-pipeline/`](rag-pipeline/) | End-to-end RAG, one stage at a time: tokenization/splitting → embeddings → vector stores (Chroma/FAISS) → retrieval strategies → QA and conversational chains, plus a Streamlit RAG chatbot |
| [`streamlit-gradio-apps/`](streamlit-gradio-apps/) | Web-app framework experiments: a minimal Streamlit + OpenAI completion app, a Streamlit widgets/plotly/sklearn demo, and a Gradio hello-world |
| [`generative-models/`](generative-models/) | Generative architecture experiments in PyTorch: StyleGAN2-ADA intro and a Variational Autoencoder |
| [`nlp-tasks/`](nlp-tasks/) | Applied NLP/multimodal experiments: BART summarization over PDFs, OpenAI translation, ResNet50 classification + OpenAI captioning, and a GPT-2 hyperparameter sweep on Weights & Biases |

## Notebook index

**rag-pipeline/**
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

**streamlit-gradio-apps/**
- `streamlit_llm_web_app.ipynb` / `.py` — minimal Streamlit app that sends a prompt to an OpenAI completion model
- `streamlit_functionalities.ipynb` / `.py` — tour of Streamlit widgets, plotly charts, and a small scikit-learn demo
- `gradio_intro.ipynb` — Gradio hello-world interface

**generative-models/**
- `gan_intro.ipynb` — intro to GANs / NVIDIA StyleGAN2-ADA and StyleGAN3, generating faces from pretrained checkpoints (adapted from Jeff Heaton's public T81-558 notebook; designed for Google Colab with GPU)
- `vae.ipynb` — Variational Autoencoder in PyTorch (MNIST-style)

**nlp-tasks/**
- `summary_generator.ipynb` — BART summarization of PDF text (PyMuPDF/PyPDF2) with a Gradio UI
- `translation.ipynb` — OpenAI-powered translation with a Gradio UI
- `image_captioning_and_classification.ipynb` — ResNet50 image classification + OpenAI captioning with a Gradio UI
- `llm_wandb.ipynb` — GPT-2 hyperparameter sweep logged to Weights & Biases

## How to run

1. Python 3.10+ recommended. Install the libraries used by the notebook you want to run, e.g.:
   ```bash
   pip install langchain langchain-community langchain-openai openai chromadb faiss-cpu \
       sentencepiece transformers nltk torch torchvision streamlit streamlit-chat gradio \
       scikit-learn plotly wandb pymupdf PyPDF2 python-dotenv jupyter
   ```
2. Set up your keys (most notebooks call the OpenAI API and incur small costs):
   ```bash
   cp .env.example .env   # then add your own OPENAI_API_KEY (and WANDB_API_KEY for llm_wandb)
   ```
3. Notebooks: `jupyter notebook`, then run from within the notebook's folder (relative paths, e.g. `tokenizers.ipynb` loading `spm.model`, assume this).
4. Streamlit apps:
   ```bash
   streamlit run streamlit-gradio-apps/streamlit_llm_web_app.py
   streamlit run rag-pipeline/chatbot.py   # expects a local papers/ folder of PDFs next to it
   ```
5. `generative-models/gan_intro.ipynb` is designed for Google Colab (GPU required).

## Notes and caveats

- Notebook outputs are cleared repo-wide (standard practice; keeps the repo small).
- Most notebooks require an `OPENAI_API_KEY` and make paid API calls; never commit your `.env`.
- Documents used by the RAG notebooks (e.g. the `papers/` PDFs) are not included — point them at your own files.

## Attribution and disclaimer

Maintained by Ivan Wang. `generative-models/gan_intro.ipynb` is adapted from Jeff Heaton's public T81-558 deep-learning notebook, as credited inside the notebook. Several of the remaining notebooks follow widely taught LangChain, Streamlit/Gradio, and PyTorch tutorial patterns; the implementations here are mine. Shared for portfolio purposes — all rights reserved.
