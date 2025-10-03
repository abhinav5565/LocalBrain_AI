# LocalBrain_AI
LocalBrain AI | Python, LangChain, LLaMA, Streamlit, FAISS

LocalBrain AI is a fully local, retrieval-augmented generative chatbot built with Python, LangChain, LLaMA, Streamlit, and FAISS. It enables privacy-preserving, context-rich Q&A on your own documents (PDFs, TXT) using open-source models.

## Features
- Powerful RAG architecture for contextual Q&A over your uploaded documents.
- Runs on modest hardware—no paid cloud APIs or data upload.
- Fast, interactive Streamlit user interface.
- Leverages FAISS vector search and TinyLlama for efficient, accurate answers.

## Quick Start

1. **Clone the repository**
    ```
    git clone https://github.com/yourusername/localbrain-ai.git
    cd localbrain-ai
    ```

2. **Install requirements**
    ```
    pip install -r requirements.txt
    ```

3. **Download TinyLlama model weights (.gguf) from HuggingFace**
    - [TinyLlama-1.1B-Chat-v1.0-GGUF](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF)
    - Place the `.gguf` file in your `models/` folder.

4. **Add your PDF/txt files to `docs/`**

5. **Run the Streamlit app**
    ```
    streamlit run chatbot.py
    ```
    Open [http://localhost:8501](http://localhost:8501) in your browser.

## Usage
Ask questions and get context-aware answers based on your own documents.

## Folder Structure
- `chatbot.py` - Streamlit application
- `models/` - Place TinyLlama .gguf files here (do not upload to GitHub)
- `docs/` - PDF or TXT files for context

## License
MIT

