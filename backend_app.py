# backend_app.py
from flask import Flask, request, jsonify
import os
import pg8000.dbapi as dbapi
from google.cloud import secretmanager
from vertexai.preview.language_models import TextGenerationModel, EmbeddingModel
from vertexai.generative_models import GenerativeModel
import numpy as np

app = Flask(__name__)

# --- Configuration ---
PROJECT_ID = os.environ.get('GOOGLE_CLOUD_PROJECT')
LOCATION = os.environ.get('GOOGLE_CLOUD_LOCATION', 'us-central1')
DB_SECRET_NAME = os.environ.get("DB_SECRET_NAME") # e.g., chatbot-backend-db-credentials

# Initialize Vertex AI
# For generative model (e.g., Gemini)
try:
    gemini_model = GenerativeModel("gemini-pro")
except Exception as e:
    print(f"Warning: Could not initialize Gemini model. Ensure Vertex AI is configured. Error: {e}")
    gemini_model = None

# For embedding model
try:
    embedding_model = EmbeddingModel.from_pretrained("textembedding-gecko@001")
except Exception as e:
    print(f"Warning: Could not initialize Embedding model. Ensure Vertex AI is configured. Error: {e}")
    embedding_model = None

# --- Database Connection (using Secret Manager for credentials) ---
def get_db_credentials():
    client = secretmanager.SecretManagerServiceClient()
    response = client.access_secret_version(name=f"projects/{PROJECT_ID}/secrets/{DB_SECRET_NAME}/versions/latest")
    return response.payload.data.decode("UTF-8")

def get_db_connection():
    # Credentials should be in a format like "user:password@unix_socket/database_name" or "user:password@host:port/database_name"
    # For Cloud SQL Unix socket, it's typically user:password@/database_name?unix_socket=/cloudsql/PROJECT_ID:REGION:INSTANCE_NAME
    # Adjust this parsing based on your exact secret format
    db_credentials_str = get_db_credentials()
    # Example parsing for a simple "user:password@host:port/database_name" or Unix socket path
    # This is a simplification; a robust parser would be better
    parts = db_credentials_str.split('@')
    user_pass = parts[0].split(':')
    db_info = parts[1]

    user = user_pass[0]
    password = user_pass[1] if len(user_pass) > 1 else None

    if 'unix_socket=' in db_info:
        # Example for Unix socket connection
        db_path, unix_socket_path = db_info.split('?unix_socket=')
        db_name = db_path.split('/')[-1]
        return dbapi.connect(user=user, password=password, database=db_name, unix_socket=unix_socket_path)
    else:
        # Example for TCP connection (e.g., development or external access)
        host_port_db = db_info.split('/')
        host_port = host_port_db[0].split(':')
        host = host_port[0]
        port = int(host_port[1]) if len(host_port) > 1 else 5432 # Default PostgreSQL port
        db_name = host_port_db[1] if len(host_port_db) > 1 else 'postgres' # Default DB name
        return dbapi.connect(user=user, password=password, host=host, port=port, database=db_name)

# --- RAG Functions ---
def get_embedding(text: str) -> list[float]:
    if not embedding_model:
        raise ValueError("Embedding model not initialized.")
    embeddings = embedding_model.get_embeddings([text])
    return embeddings[0].values

def search_knowledge_base(query_embedding: list[float], top_k: int = 3):
    conn = None
    try:
        conn = get_db_connection()
        cursor = conn.cursor()
        # Ensure pgvector extension is enabled and table 'documents' with 'embedding' column exists
        # Example: CREATE EXTENSION IF NOT EXISTS vector;
        # CREATE TABLE documents (id UUID PRIMARY KEY, content TEXT, embedding VECTOR(768));
        
        # Using cosine distance for similarity search
        query_vector_str = '[' + ','.join(map(str, query_embedding)) + ']'
        cursor.execute(
            f"SELECT content FROM documents ORDER BY embedding <-> '{query_vector_str}' LIMIT %s",
            (top_k,)
        )
        results = cursor.fetchall()
        return [row[0] for row in results]
    except Exception as e:
        print(f"Error searching knowledge base: {e}")
        return []
    finally:
        if conn:
            conn.close()

def generate_response_with_rag(user_message: str, retrieved_context: list[str]) -> str:
    if not gemini_model:
        return "AI model not initialized. Cannot generate response."

    context_str = "\n".join(retrieved_context)
    prompt = f"""You are an AI chatbot. Use the following context to answer the user's question.
    If the context does not contain the answer, state that you don't have enough information.

    Context:
    {context_str}

    User: {user_message}
    AI:"""

    try:
        response = gemini_model.generate_content(prompt)
        return response.text
    except Exception as e:
        print(f"Error generating content from LLM: {e}")
        return "An error occurred while generating the AI response."

@app.route('/process_message', methods=['POST'])
def process_message():
    user_message = request.json.get('message')
    if not user_message:
        return jsonify({"error": "No message provided"}), 400

    try:
        # 1. Get embedding for the user message
        query_embedding = get_embedding(user_message)

        # 2. Search knowledge base for relevant documents
        retrieved_context = search_knowledge_base(query_embedding)

        # 3. Generate AI response using RAG
        ai_response = generate_response_with_rag(user_message, retrieved_context)

        return jsonify({"response": ai_response})
    except ValueError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": f"An internal error occurred: {e}"}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=int(os.environ.get('PORT', 8080)))

