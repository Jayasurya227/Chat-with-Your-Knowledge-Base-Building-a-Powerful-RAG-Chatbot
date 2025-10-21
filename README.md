# Chat with Your Knowledge Base: Building a Powerful RAG Chatbot 📚🤖

This project demonstrates how to build a Retrieval-Augmented Generation (RAG) chatbot that can answer questions based on the content of custom PDF documents. It leverages LangChain, Google Gemini Pro LLM, Google Generative AI Embeddings, and the Chroma vector database.

The notebook showcases the complete RAG pipeline: loading and splitting documents, generating embeddings, storing them in a vector database, retrieving relevant context based on user queries, and using an LLM to generate answers grounded in the provided documents. It also includes the basic structure for a Streamlit web application interface.

**Knowledge Base:** Custom PDF documents (e.g., `leave_no_context.pdf` from the notebook).
**LLM:** Google Gemini Pro (accessed via Google Generative AI API)
**Embeddings:** Google Generative AI Embeddings
**Vector Store:** ChromaDB
**Framework:** LangChain (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `Chroma`, `RetrievalQA`)
**Focus:** Demonstrating RAG architecture, document loading and chunking, vector embeddings, vector store usage, retrieval, LLM integration for question answering, and Streamlit app structure.
**Repository:** [https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot](https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot)

***

## Key Techniques & Concepts Demonstrated

Based on the analysis within the notebook (`18_Chat_with_Your_Knowledge_Base_Building_a_Powerful_RAG_Chatbot.ipynb`), the following key concepts and techniques are applied:

* **Retrieval-Augmented Generation (RAG):** Enhancing LLM responses by first retrieving relevant information from a custom knowledge base and providing it as context to the LLM along with the user's question.
* **Document Loading:** Using `PyPDFLoader` from LangChain to load text content from PDF files.
* **Text Splitting/Chunking:** Employing `RecursiveCharacterTextSplitter` to break down large documents into smaller, manageable chunks suitable for embedding and retrieval.
* **Vector Embeddings:** Generating dense vector representations of text chunks using `GoogleGenerativeAIEmbeddings`.
* **Vector Stores (ChromaDB):** Creating and persisting a vector database using Chroma to efficiently store and search text embeddings.
* **Information Retrieval:** Setting up a `retriever` from the Chroma vector store to find the most relevant document chunks based on the user's query embedding.
* **Large Language Models (LLMs):** Utilizing Google Gemini Pro (`ChatGoogleGenerativeAI`) for understanding the question and context, and generating a coherent answer.
* **Prompt Engineering:** Creating a `PromptTemplate` to structure the input for the LLM, including placeholders for the retrieved context and the user's question.
* **LangChain Chains (`RetrievalQA`):** Using the `RetrievalQA` chain to seamlessly connect the retriever, LLM, and prompt template into an end-to-end question-answering system.
* **API Integration:** Interfacing with the Google Generative AI API.
* **Streamlit Application Framework:** Basic structure for creating an interactive web interface for the RAG chatbot.

***

## Analysis Workflow

The notebook follows a standard RAG pipeline implementation:

1.  **Setup & Dependencies:** Installing necessary libraries and importing modules from LangChain, Google Generative AI, ChromaDB, etc.
2.  **API Key Configuration:** Loading the Google API key from environment variables.
3.  **Document Loading:** Loading the specified PDF file (`leave_no_context.pdf`) using `PyPDFLoader`.
4.  **Text Chunking:** Splitting the loaded documents into smaller chunks using `RecursiveCharacterTextSplitter`.
5.  **Embedding Model Initialization:** Setting up the `GoogleGenerativeAIEmbeddings` model.
6.  **Vector Store Creation & Persistence:**
    * Creating a Chroma vector database from the document chunks and embedding model.
    * Setting up a directory (`db`) for persistence.
7.  **LLM Initialization:** Initializing the `ChatGoogleGenerativeAI` model (Gemini Pro).
8.  **Prompt Template Definition:** Creating a custom prompt template instructing the LLM how to use the provided context to answer the question.
9.  **RAG Chain Creation (`RetrievalQA`):**
    * Setting up the Chroma vector store as a retriever.
    * Creating the `RetrievalQA` chain, linking the LLM, retriever, and prompt template. Specifying `return_source_documents=True` to see which chunks were retrieved.
10. **Querying the Chatbot:**
    * Asking questions related to the document content by invoking the `chain` object.
    * Printing the generated answer and optionally the source documents used.
11. **Streamlit Application Structure (Conceptual):** Providing the basic code structure for a Streamlit app that allows users to input questions and receive answers from the RAG chain.

***

## Technologies Used

* **Python**
* **LangChain:** Core framework for orchestrating the RAG pipeline (`PyPDFLoader`, `RecursiveCharacterTextSplitter`, `Chroma`, `RetrievalQA`, `PromptTemplate`).
* **Google Generative AI SDK (`google-generativeai`):** For accessing Gemini Pro LLM and embeddings (`ChatGoogleGenerativeAI`, `GoogleGenerativeAIEmbeddings`).
* **ChromaDB (`chromadb`):** Vector database for storing and retrieving embeddings.
* **PyPDF (`pypdf`):** For loading content from PDF documents.
* **Streamlit:** Framework for building the interactive web UI.
* **python-dotenv:** For managing API keys.
* **Jupyter Notebook / Google Colab:** For development and testing.

***

## Prerequisites

1.  **Google API Key:** An API key for Google Generative AI is required. Obtain one from [Google AI Studio](https://aistudio.google.com/).
2.  **Knowledge Base PDF:** At least one PDF file (e.g., `leave_no_context.pdf` used in the notebook) to serve as the knowledge base. Place it in the repository directory.
3.  **Environment Variable:** Store your Google API key in a `.env` file in the project directory with the key `GOOGLE_API_KEY`.
    ```
    GOOGLE_API_KEY="YOUR_API_KEY_HERE"
    ```

***

## How to Run the Project (Core Logic & Streamlit App)

**1. Run Core Logic in Notebook:**

* **Clone the repository:**
    ```bash
    git clone [https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot.git](https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot.git)
    cd Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot
    ```
* **Install dependencies:**
    (It is recommended to use a virtual environment)
    ```bash
    pip install langchain langchain_google_genai google-generativeai chromadb pypdf python-dotenv streamlit jupyter
    ```
* **Set up Prerequisites:**
    * Create a `.env` file and add your `GOOGLE_API_KEY`.
    * Place your knowledge base PDF file(s) (e.g., `leave_no_context.pdf`) in the directory.
* **Launch Jupyter Notebook:**
    ```bash
    jupyter notebook "18_Chat_with_Your_Knowledge_Base_Building_a_Powerful_RAG_Chatbot.ipynb"
    ```
* **Run Cells:** Execute the cells sequentially. This will load the PDF, create the vector store (in the `db` directory), and allow you to test questions in the notebook.

**2. Run as a Streamlit App:**

* **Create App File:** Save the Streamlit code block from the notebook into a Python file (e.g., `app.py`). Ensure it includes imports, API key loading, LLM/embedding initialization, loading the *persisted* Chroma DB (using `Chroma(persist_directory="./db", embedding_function=...)`), setting up the `RetrievalQA` chain, and the Streamlit UI elements.
* **Run Streamlit:** Open your terminal in the repository directory and run:
    ```bash
    streamlit run app.py
    ```
* **Interact:** Open the provided local URL in your web browser. Type questions related to your PDF content and get answers from the RAG chatbot.

***

## Author & Portfolio Use

* **Author:** Jayasurya227
* **Portfolio:** This project ([https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot](https://github.com/Jayasurya227/Chat-with-Your-Knowledge-Base-Building-a-Powerful-RAG-Chatbot)) is a powerful demonstration of building sophisticated AI chatbots using the RAG pattern, which is central to many modern LLM applications requiring custom knowledge. It showcases skills in NLP, LLM application development, vector databases, and information retrieval. Highly suitable for GitHub, resumes/CVs, LinkedIn, and interviews for AI/ML Engineer, NLP Engineer, or related roles.
* **Notes:** Recruiters can assess the ability to implement a state-of-the-art RAG system, integrate various components (document loaders, splitters, embeddings, vector stores, LLMs) using LangChain, and create a functional chatbot capable of answering questions based on specific documents. The Streamlit component adds value by demonstrating UI development for AI apps.
