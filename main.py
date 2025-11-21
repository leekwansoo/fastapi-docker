from fastapi import FastAPI
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores.faiss import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_openai import OpenAI, OpenAIEmbeddings
from dotenv import load_dotenv
import os
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")
# Initialize LLM
llm = OpenAI()
# Load and process the PDF
loader = PyPDFLoader("data/건강생활_25_1월호.pdf")
docs = loader.load()
# Split into smaller chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000, 
    chunk_overlap=100
)
texts = splitter.split_documents(docs)
# Create searchable database
embeddings = OpenAIEmbeddings()
vectorstore = FAISS.from_documents(texts, embeddings)
retriever = vectorstore.as_retriever()

# Create Q&A chain using LCEL
system_prompt = (
    "You are an assistant for question-answering tasks. "
    "Use the following pieces of retrieved context to answer "
    "the question. If you don't know the answer, say that you "
    "don't know. Use three sentences maximum and keep the "
    "answer concise.\n\n{context}"
)
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", "{question}"),
    ]
)

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

qa = (
    {"context": retriever | format_docs, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)
app = FastAPI()
@app.get("/")
def read_root():
    return {"Hello": "World"}

@app.post("/upload-pdf")
def upload_pdf(file_path: str):
    # Handle both absolute Windows paths and relative paths
    # Convert to relative path if it's an absolute path
    if file_path.startswith("C://") or file_path.startswith("C:\\"):
        # Extract just the filename from Windows path
        filename = file_path.split("/")[-1].split("\\")[-1]
        file_path = f"data/{filename}"
    elif not file_path.startswith("data/"):
        # If relative path without data/, add it
        file_path = f"data/{file_path}"
    
    # Check if file exists
    if not os.path.exists(file_path):
        return {"error": f"File not found: {file_path}. Please ensure the file is in the data directory."}
    
    loader = PyPDFLoader(file_path)
    docs = loader.load()
    texts = splitter.split_documents(docs)
    global vectorstore, qa, retriever
    vectorstore = FAISS.from_documents(texts, embeddings)
    retriever = vectorstore.as_retriever()
    qa = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return {"message": f"PDF '{file_path}' uploaded and processed successfully."}
@app.post("/ask-doc")
def ask_document(question: str):
    answer = qa.invoke(question)
    return {"answer": answer}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)