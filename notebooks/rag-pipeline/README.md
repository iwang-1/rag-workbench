# RAG Pipeline

End-to-end retrieval-augmented generation (RAG) built up one stage at a time with LangChain and the OpenAI API.

Suggested reading order (mirrors the pipeline):

1. `tokenizers.ipynb` - BERT / GPT-2 / NLTK / SentencePiece tokenizers compared; loads the bundled `spm.model` (run from this folder so the relative path resolves)
2. `splitting.ipynb` - Character vs. Recursive text splitters
3. `simple_operations_after_splitting.ipynb` - chunk statistics and visualization
4. `embeddings.ipynb` - OpenAI embeddings + cosine similarity
5. `vector_store.ipynb` - Chroma vector store
6. `faiss_retrieval.ipynb` - FAISS retrieval
7. `semantic_search.ipynb` - semantic search over documents
8. `max_marginal_relevance.ipynb` - MMR retrieval for diverse results
9. `retrieval_using_llm.ipynb` - self-query and contextual-compression retrieval
10. `question_answer.ipynb` - RetrievalQA chains
11. `chat_with_your_data.ipynb` - ConversationalRetrievalChain with memory
12. `chatbot.py` - Streamlit RAG chatbot: loads PDFs from a local `papers/` folder, chunks them, embeds into FAISS, and answers questions with gpt-3.5-turbo and conversation memory. Run with `streamlit run chatbot.py` (create `papers/` with your own PDFs first).

Requires `OPENAI_API_KEY` in a `.env` file (see the repo root `.env.example`). Source documents are not included.
