# NLP Tasks

Applied NLP and multimodal experiments, most with small Gradio UIs.

- `summary_generator.ipynb` — extracts text from PDFs (PyMuPDF/PyPDF2) and summarizes it with BART, wrapped in a Gradio interface.
- `translation.ipynb` — translation via the OpenAI API with a Gradio interface.
- `image_captioning_and_classification.ipynb` — classifies images with ResNet50 (torchvision) and generates captions via the OpenAI API, with a Gradio interface.
- `llm_wandb.ipynb` — GPT-2 hyperparameter sweep logged to Weights & Biases. Requires your own `WANDB_API_KEY` (see the repo root `.env.example`); log in with `wandb login` before running.

Most notebooks need `OPENAI_API_KEY` in a `.env` file. Sample PDFs/images are not included — point the notebooks at your own files.
