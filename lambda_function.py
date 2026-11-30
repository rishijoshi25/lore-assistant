import os, json
import random
import time

import boto3
import faiss
import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.genai.errors import ServerError

load_dotenv()  # does nothing in Lambda (no .env file), loads your keys locally

MODEL = os.environ["GENERATION_MODEL_NAME"]
EMBED_MODEL = "gemini-embedding-001"

client = client = genai.Client(
    api_key=os.environ["API_KEY"],
    http_options=types.HttpOptions(timeout=20000),  # milliseconds
)

# ---- Setup (runs once per container) ----
USE_S3 = "AWS_LAMBDA_FUNCTION_NAME" in os.environ or os.environ.get("USE_S3") == "1"

if USE_S3:
    BUCKET = os.environ["S3_BUCKET_NAME"]
    DATA_DIR = "/tmp" if "AWS_LAMBDA_FUNCTION_NAME" in os.environ else "s3_cache"
    os.makedirs(DATA_DIR, exist_ok=True)
    s3 = boto3.client("s3", region_name=os.getenv("AWS_REGION"))

    files = {
        "index.faiss": os.environ["S3_INDEX_KEY"],
        "metadata.json": os.environ["S3_METADATA_KEY"],
    }
    for filename, key in files.items():
        local_path = os.path.join(DATA_DIR, filename)
        if not os.path.exists(local_path):
            print(f"downloading {filename} from S3...")
            s3.download_file(BUCKET, key, local_path)
else:
    DATA_DIR = "faiss_index"

faiss_index = faiss.read_index(os.path.join(DATA_DIR, "index.faiss"))
print("index loaded:", faiss_index.ntotal)
with open(os.path.join(DATA_DIR, "metadata.json")) as f:
    metadata = json.load(f)


def retrieve(query, k=5):
    """Embed the query and return the k nearest chunks. Raises on failure."""
    result = client.models.embed_content(
        model=EMBED_MODEL,
        contents=query,
        config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
    )

    query_vector = np.array([result.embeddings[0].values], dtype="float32")
    assert query_vector.shape[1] == faiss_index.d, "Dimension mismatch"

    distances, ids = faiss_index.search(query_vector, k)

    results = []
    for idx, distance in zip(ids[0], distances[0]):
        if idx == -1:
            continue
        results.append({"distance": float(distance), **metadata[idx]})
    return results


def generate_answer(question, chunks):
    """Ask Gemini to answer from the chunks. Retries on 5xx, raises if all fail."""
    context_parts = []
    for i, chunk in enumerate(chunks, start=1):
        context_parts.append(f"[{i}] {chunk['title']}\n{chunk['text']}")
    context = "\n\n".join(context_parts)

    system_rules = (
        "You are a Witcher lore assistant. "
        "Answer using only the provided context. "
        "If the context doesn't contain the answer, say you don't have that "
        "in the lore documents. Do not guess or use outside knowledge, "
        "even if you know the answer. "
        "Keep answers short and in plain language. "
        "Mention the source numbers you used, like [1] or [2]."
    )

    prompt = f"Context:\n{context}\n\nQuestion: {question}"

    max_attempts = 3
    for attempt in range(max_attempts):
        try:
            result = client.models.generate_content(
                model=MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_rules,
                    temperature=0.2,
                ),
            )
            return result.text
        except ServerError as e:
            if attempt == max_attempts - 1:
                raise  # let the handler turn this into a 503
            sleep_time = (2 ** attempt) + random.uniform(0, 1)
            print(f"Server error ({e.code}). Retrying in {sleep_time:.2f}s...")
            time.sleep(sleep_time)


def build_response(status, body):
    """Build the API Gateway response dict (status, headers incl. CORS, JSON body)."""
    return {
        "statusCode": status,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": "*",
        },
        "body": json.dumps(body),
    }


def lambda_handler(event, context):
    """
    Parse the question from event["body"], retrieve chunks, generate an answer.
    400 for bad input, 503 if retrieval or generation fails, 200 otherwise.
    """
    try:
        event_body = json.loads(event["body"])
    except (json.JSONDecodeError, TypeError, KeyError):
        return build_response(400, {"error": "Request body must be valid JSON."})

    if not isinstance(event_body, dict):
        return build_response(400, {"error": "Request body must be a JSON object."})

    question = event_body.get("question", "")
    if not isinstance(question, str) or not question.strip():
        return build_response(400, {"error": "No question found."})
    question = question.strip()

    try:
        print("retrieving...")
        chunks = retrieve(question)
        print(f"got {len(chunks)} chunks, generating...")
        answer = generate_answer(question, chunks)
    except Exception as e:
        print(f"Error: {e!r}")  # shows up in CloudWatch
        return build_response(503, {"error": "Could not generate an answer right now. Please try again."})

    return build_response(200, {"answer": answer})


if __name__ == "__main__":
    tests = {
        "valid": {"body": json.dumps({"question": "Who is Geralt of Rivia?"})},
        "empty body": {"body": ""},
        "no question": {"body": json.dumps({})},
        "null body": {"body": None},
        "not an object": {"body": json.dumps([1, 2])},
    }
    for name, event in tests.items():
        result = lambda_handler(event, None)
        print(f"\n--- {name}: {result['statusCode']} ---")
        print(result["body"])