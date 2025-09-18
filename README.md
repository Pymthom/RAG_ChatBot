
# Document Genie

**Document Genie** is a smart chatbot that can answer your questions based on uploaded PDFs or general knowledge. Users can chat with the bot and upload documents to get document-specific answers. Previous questions and answers are saved for a smooth chat experience.

----------

## **Features**

-   Upload one or more PDF documents to ask questions based on their content.
    
-   Ask general questions even if no documents are uploaded.
    
-   Chat-like interface with previous questions and answers saved.
    
-   Automatic fallback if PDF embeddings exceed quota.
    

----------

## **Installation**

1.  Clone the repository:
    

`git clone <your-repo-url> cd <your-repo-folder>` 

2.  Create a virtual environment and activate it:
    

`python -m venv chatbot_env # Windows chatbot_env\Scripts\activate # Mac/Linux  source chatbot_env/bin/activate` 

3.  Install dependencies:
    

`pip install -r requirements.txt` 

4.  Add your **Google API Key** to a `.env` file:
    

`GOOGLE_API_KEY=your_google_api_key_here` 

----------

## **Usage**

Run the Streamlit app:

`streamlit run ChatBot_app.py` 

-   Upload PDFs from the sidebar (optional).
    
-   Ask your questions in the chat input.
    
-   Scroll through previous Q&A in the chat history section.
    

----------

## **Notes**

-   PDF processing may fail if **Google embedding quota** is exceeded. In that case, the bot will answer general questions without using PDFs.
    
-   Embeddings are cached locally in `faiss_index` folder to prevent repeated API calls.
    

----------

## **Dependencies**

-   `streamlit`
    
-   `PyPDF2`
    
-   `langchain`
    
-   `langchain_google_genai`
    
-   `faiss`
    

----------

## **License**

This project is open-source and free to use.
