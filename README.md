# RAG-Based Knowledge Assistant

## Project Description

This project provides a foundation for building a Retrieval-Augmented Generation (RAG) based knowledge assistant. It leverages JavaScript and Python, utilizing frameworks and tools like Node.js to create a system capable of answering questions based on a given knowledge base. The core functionality involves ingesting data, creating embeddings, and utilizing a Large Language Model (LLM) for generating responses.

## Key Features & Benefits

*   **RAG Implementation:** Uses Retrieval-Augmented Generation to answer queries based on provided data.
*   **Local LLM Support:** Designed to work with a locally hosted LLM model (e.g., Mistral 7B) for enhanced privacy and control.
*   **Embeddings Generation:** Creates embeddings from the knowledge base using Hugging Face Embeddings.
*   **FastAPI Backend:** Provides an API for querying the knowledge assistant.
*   **Modular Design:** Separates core functionalities like embeddings, LLM interaction, and database operations into distinct modules.

## Prerequisites & Dependencies

Before you begin, ensure you have met the following requirements:

*   **Python 3.7+:**  The backend is built with Python and requires a compatible version.
*   **Node.js & npm:** Required for the frontend development (if used).
*   **Poetry:**  Strongly recommended for managing Python dependencies. Install via `pip install poetry`.
*   **LLM Model:** A compatible LLM model in `.gguf` format (e.g., `mistral-7b-instruct-v0.2.Q4_K_M.gguf`) placed in the `models/` directory.
*   **Hugging Face Transformers:**  Required for embedding creation.
*   **ctransformers:** Required for running local LLMs.

**Python Packages (Backend):**

```
langchain
langchain_community
fastapi
uvicorn
python-dotenv
pydantic
chromadb
fastapi-middleware-cors
```

**JavaScript Packages (Frontend - if applicable):**

(Refer to `frontend/package.json` for a complete list after running `npm install` in the `frontend` directory.)

## Installation & Setup Instructions

1.  **Clone the repository:**

    ```bash
    git clone <repository_url>
    cd RAG-Based-Knowledge-Assistant
    ```

2.  **Backend Setup (Python):**

    *   Navigate to the `app` directory: `cd app`
    *   Create a virtual environment (recommended): `python -m venv venv`
    *   Activate the virtual environment:
        *   On Windows: `venv\Scripts\activate`
        *   On macOS and Linux: `source venv/bin/activate`
    *   Install dependencies using Poetry: `poetry install` (if poetry.lock exists) or `poetry add <package names>` otherwise. Alternatively, install using pip if you prefer.
    *   Create a `.env` file in the `app` directory and configure any environment variables (see Configuration Options).
    *   Download a `.gguf` LLM model (e.g., `mistral-7b-instruct-v0.2.Q4_K_M.gguf`) and place it in the `app/models/` directory. Create the `models` directory if it does not exist.

3.  **Frontend Setup (JavaScript - if applicable):**

    *   Navigate to the `frontend` directory: `cd ../frontend`
    *   Install dependencies: `npm install`

4.  **Running the Backend:**

    *   Navigate to the `app` directory: `cd ../app` (if you're in the frontend)
    *   Start the FastAPI server: `uvicorn main:app --reload`

5.  **Running the Frontend (if applicable):**

    *   Navigate to the `frontend` directory: `cd ../frontend`
    *   Start the development server: `npm start`

## Usage Examples & API Documentation

**Backend API:**

The backend provides a single endpoint for querying the knowledge assistant:

*   **Endpoint:** `/query`
*   **Method:** POST
*   **Request Body (JSON):**

    ```json
    {
      "query": "What are the key policies?"
    }
    ```

*   **Response Body (JSON):**

    ```json
    {
      "answer": "The key policies are...",
      "sources": ["data/policies.txt"]
    }
    ```

**Example (using `curl`):**

```bash
curl -X POST \
  http://localhost:8000/query \
  -H 'Content-Type: application/json' \
  -d '{
    "query": "What are the key policies?"
  }'
```

**Code Snippets (Python):**

```python
# Example usage of embeddings.py
from app.core.embeddings import get_embedding_model

embeddings = get_embedding_model()
vector = embeddings.embed_query("This is a sample query.")
print(len(vector)) # Output:  384 (assuming all-MiniLM-L6-v2)
```

```python
#Example usage of LLM.py
from app.core.llm import get_llm

llm = get_llm()
print(llm("Tell me a joke"))
```

## Configuration Options

*   **`.env` file (Backend):**

    The backend utilizes environment variables for configuration. Create a `.env` file in the `app` directory with the following (example) variables:

    ```
    LOCAL_LLM_PATH="models/mistral-7b-instruct-v0.2.Q4_K_M.gguf"
    CHROMA_DB_PATH="chroma_db"
    POLICIES_FILEPATH="data/policies.txt"
    ```

    *   `LOCAL_LLM_PATH`: Path to the local LLM model file.
    *   `CHROMA_DB_PATH`: Path to the Chroma database directory.
    *   `POLICIES_FILEPATH`: Path to the data source file (e.g., `policies.txt`).

*   **Frontend Configuration (if applicable):**

    The frontend may have its own configuration options, typically managed through environment variables or a configuration file.  Refer to the frontend's documentation or codebase for details.

## Contributing Guidelines

Contributions are welcome! Please follow these guidelines:

1.  Fork the repository.
2.  Create a new branch for your feature or bug fix.
3.  Make your changes and commit them with clear, concise messages.
4.  Submit a pull request.

Please ensure your code adheres to the project's coding style and includes appropriate tests.

## License Information

The project does not specify a license.

## Acknowledgments

*   Hugging Face for providing the `sentence-transformers/all-MiniLM-L6-v2` embeddings model.
*   The Langchain community for the powerful RAG framework.
*   The developers of the `ctransformers` library.
