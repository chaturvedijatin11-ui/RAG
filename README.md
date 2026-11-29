
RAG Assistant

A Retrieval-Augmented Generation (RAG) command-line study assistant built with LangChain, Qdrant, FastEmbed, and NVIDIA NIM. It parses structured Question & Answer PDF books (such as B.Tech CSE Data Science & AI notes), preserves Subject and Topic metadata for each Q&A pair, and generates accurate, citation-backed answers.

Features

• Q&A-Aware Document Parsing: Automatically detects and splits individual Q. ... Answer: ... blocks so questions are never separated from their answers during chunking.
• Subject & Topic Metadata Injection: Extracts Subject (e.g., C Programming, OOPS with Java, DBMS, Data Structures & Algorithms) and Topic headers from each page and attaches them to every chunk for higher retrieval precision.
• Fast Local Embeddings: Uses FastEmbed (BAAI/bge-small-en-v1.5, 384 dimensions) to generate embeddings locally with zero embedding API costs.
• In-Memory Vector Search: Indexes Q&A chunks into an in-memory Qdrant vector database for fast cosine similarity search.
• Source Citations: Every generated response cites the exact Subject, Topic, and Page Number from the source PDF.
• Flexible CLI Modes: Supports both single-question command execution and an interactive study loop, as well as single PDFs or recursive directory scanning.

Tech Stack

• Orchestration: LangChain (langchain-core, langchain-community, langchain-qdrant)
• Vector Database: Qdrant (qdrant-client)
• Embeddings: FastEmbed (fastembed)
• LLM Provider: NVIDIA AI Endpoints (langchain-nvidia-ai-endpoints — nvidia/nemotron-3.5-lightning-30b-a3b)
• PDF Loader: PyPDF (pypdf)

Project Structure

Show Code
Download diagram SVG

Getting Started


1. Clone the Repository

bash
git clone https://github.com
cd your-repo-name
Use code with caution.

2. Create and Activate a Virtual Environment

Windows (PowerShell):
powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
Use code with caution.
macOS / Linux:
bash
python3 -m venv .venv
source .venv/bin/activate
Use code with caution.

3. Install Dependencies

bash
pip install -r requirements.txt
pip install langchain-nvidia-ai-endpoints
Use code with caution.

4. Configure Your API Key

Create a .env file in the root directory of your project and add your NVIDIA API key:
env
NVIDIA_API_KEY=nvapi-your-api-key-here
Use code with caution.
Note: Never commit your .env file to GitHub. Make sure .env and .venv/ are listed in your .gitignore.

Usage


Interactive Study Mode

Run the script pointing to your PDF file (or a folder containing multiple PDFs) to ask questions continuously:
bash
python project.py path/to/your_book.pdf
Use code with caution.
(If no path is passed, the script automatically searches the current script directory for PDFs.)

Single-Question Mode

Pass a question directly as a second argument:
bash
python project.py path/to/your_book.pdf "Explain ACID properties"
Use code with caution.

Example Output

text
============================================================
Query: Explain ACID properties
============================================================

Retrieved 4 relevant Q&A chunk(s):
 [1] DBMS - Transactions and ACID (Page 28): Subject: DBMS | Topic: Transactions and ACID Q. Explain ACID properties. Answer: Atomicity means all-or-nothing execution...
 [2] DBMS - Transactions and ACID (Page 28): Subject: DBMS | Topic: Transactions and ACID Q. What is a database transaction?...

Generating exam-friendly answer...

Answer:
**ACID Properties:**
- **Atomicity:** Ensures all-or-nothing execution of a transaction.
- **Consistency:** Preserves database rules and constraints before and after a transaction.
- **Isolation:** Controls interference between concurrent transactions.
- **Durability:** Ensures that once a transaction is committed, its changes persist permanently.

**Citation:** Subject: DBMS | Topic: Transactions and ACID | Page: 28
============================================================
Use code with caution.

Troubleshooting

• NVIDIA_API_KEY is not set: Ensure your .env file is saved in the project root folder and contains NVIDIA_API_KEY=... with no extra spaces around =.
• PowerShell Script Execution Error on Windows: Run Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser before activating .venv.
• API Timeout: The script automatically retries failed NVIDIA API calls up to 3 times with a 5-second delay. Verify your internet connection if timeouts persist.

License

This project is open-source and available under the MIT License.
If you'd like to customize this README.md before pushing to GitHub, let me know:
• Your GitHub username and repository name (to replace the placeholder clone URL)
• Any additional features or screenshots you plan to include (such as a Streamlit/FastAPI UI or .gitignore file)
