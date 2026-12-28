# LangChain Complete Notes (Bangla)
## Beginner to Advanced | Python

# 1. Introduction to LangChain

LangChain is a framework for developing applications powered by Large Language Models (LLMs).

### What can we build?
- AI Chatbot
- PDF Chatbot
- RAG Application
- AI Agent
- Document Assistant
- Customer Support Bot
- Database Assistant

### What is LLM?
LLM = Large Language Model.
Examples: GPT, Claude, Gemini, Llama.

# 2. Prerequisites

- Python Basics
- Functions and Classes
- Lists and Dictionaries
- Exception Handling
- REST API
- JSON
- Virtual Environment
- Basic SQL
- Async/Await

# 3. Environment Setup

```bash
mkdir langchain-project
cd langchain-project
python -m venv venv

# Windows
venv\Scripts\activate

# Linux/macOS
source venv/bin/activate

pip install -U langchain langchain-openai langchain-community langchain-text-splitters python-dotenv pypdf faiss-cpu
```

Create .env:

```env
OPENAI_API_KEY=your_api_key
```

```python
from dotenv import load_dotenv
load_dotenv()
```

Never commit API keys to GitHub.

# 4. Chat Models

A Chat Model accepts messages and generates responses.

```python
from langchain_openai import ChatOpenAI

model = ChatOpenAI(
    model="gpt-4.1-mini",
    temperature=0
)

response = model.invoke("Explain Python in Bangla")
print(response.content)
```

Temperature controls output randomness:
- 0: More consistent
- 0.3: Controlled variation
- 0.7: More creative

# 5. Messages

Types:
- SystemMessage
- HumanMessage
- AIMessage
- ToolMessage

```python
from langchain_core.messages import SystemMessage, HumanMessage

messages = [
    SystemMessage(content="You are a Python teacher."),
    HumanMessage(content="Explain Django in Bangla.")
]

response = model.invoke(messages)
print(response.content)
```

# 6. Prompt Templates

Prompt Templates create reusable dynamic prompts.

```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template(
    "Explain {topic} in Bangla"
)

result = prompt.invoke({"topic": "LangChain"})
print(result)
```

Prompt + Model:

```python
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are an expert Python developer."),
    ("human", "Explain {topic}")
])

chain = prompt | model
result = chain.invoke({"topic": "FastAPI"})
print(result.content)
```

Few-shot prompting means giving examples to guide the model.

# 7. Output Parsers

Output parsers convert model output into useful formats.

```python
from langchain_core.output_parsers import StrOutputParser

parser = StrOutputParser()
chain = prompt | model | parser

result = chain.invoke({"topic": "Python"})
print(result)
```

Structured output:

```python
from pydantic import BaseModel
from langchain_openai import ChatOpenAI

class User(BaseModel):
    name: str
    age: int
    profession: str

model = ChatOpenAI(model="gpt-4.1-mini")
structured_model = model.with_structured_output(User)

result = structured_model.invoke(
    "My name is Faruk, age 25, profession programmer."
)
print(result)
```

# 8. LCEL

LCEL = LangChain Expression Language.

It connects components using the pipe operator.

```python
chain = prompt | model | parser
```

Workflow:
Input → Prompt → Model → Parser → Output

RunnablePassthrough:

```python
from langchain_core.runnables import RunnablePassthrough

chain = RunnablePassthrough()
print(chain.invoke({"name": "Faruk"}))
```

RunnableLambda:

```python
from langchain_core.runnables import RunnableLambda

def uppercase(text):
    return text.upper()

chain = RunnableLambda(uppercase)
print(chain.invoke("hello"))
```

RunnableParallel:

```python
from langchain_core.runnables import RunnableParallel, RunnableLambda

chain = RunnableParallel({
    "upper": RunnableLambda(lambda x: x.upper()),
    "lower": RunnableLambda(lambda x: x.lower())
})

print(chain.invoke("LangChain"))
```

# 9. Streaming, Batch and Async

Streaming:

```python
for chunk in model.stream("Explain RAG"):
    print(chunk.content, end="", flush=True)
```

Batch:

```python
results = model.batch([
    "Explain Python",
    "Explain Django",
    "Explain FastAPI"
])

for result in results:
    print(result.content)
```

Async:

```python
import asyncio

async def main():
    result = await model.ainvoke("Explain LangChain")
    print(result.content)

asyncio.run(main())
```

# 10. Conversation History

```python
from langchain_core.chat_history import InMemoryChatMessageHistory

history = InMemoryChatMessageHistory()

history.add_user_message("My name is Faruk")
history.add_ai_message("Hello Faruk!")
history.add_user_message("What is my name?")

print(history.messages)
```

Production applications should use persistent storage and isolate history by user/session.

# 11. Document Loaders

PDF:

```python
from langchain_community.document_loaders import PyPDFLoader

loader = PyPDFLoader("sample.pdf")
documents = loader.load()

for doc in documents:
    print(doc.page_content)
```

Text:

```python
from langchain_community.document_loaders import TextLoader

loader = TextLoader("notes.txt", encoding="utf-8")
documents = loader.load()
```

A Document contains:
- page_content
- metadata

# 12. Text Splitters

Text splitters divide large documents into smaller chunks.

```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=150
)

chunks = splitter.split_documents(documents)
print(len(chunks))
```

chunk_size = target chunk size.
chunk_overlap = overlapping text between chunks.

# 13. Embeddings

Embedding converts text into numerical vectors.

```python
from langchain_openai import OpenAIEmbeddings

embeddings = OpenAIEmbeddings(
    model="text-embedding-3-small"
)

vector = embeddings.embed_query("What is Python?")
print(vector)
```

# 14. Vector Database

Popular vector stores:
- FAISS
- Chroma
- Pinecone
- Qdrant
- Weaviate

FAISS:

```python
from langchain_community.vectorstores import FAISS

vector_store = FAISS.from_documents(
    chunks,
    embeddings
)
```

Similarity search:

```python
results = vector_store.similarity_search(
    "Explain Python",
    k=3
)

for doc in results:
    print(doc.page_content)
```

Save:

```python
vector_store.save_local("faiss_index")
```

Load only a trusted index:

```python
vector_store = FAISS.load_local(
    "faiss_index",
    embeddings,
    allow_dangerous_deserialization=True
)
```

# 15. Retrievers

A Retriever finds relevant documents based on a query.

```python
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

documents = retriever.invoke("What is Django?")
```

MMR (Maximal Marginal Relevance):

```python
retriever = vector_store.as_retriever(
    search_type="mmr",
    search_kwargs={"k": 4, "fetch_k": 20}
)
```

# 16. RAG

RAG = Retrieval Augmented Generation.

Workflow:
1. Load documents
2. Split documents
3. Generate embeddings
4. Store vectors
5. Retrieve relevant chunks
6. Create prompt
7. Generate answer

Architecture:

Documents → Loader → Splitter → Embeddings → Vector DB

Question → Retriever → Context → Prompt → LLM → Answer

Basic RAG:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

prompt = ChatPromptTemplate.from_template("""
Answer using only the context below.
If the answer is not available, say you do not know.

Context:
{context}

Question:
{question}
""")

rag_chain = (
    {
        "context": retriever | format_docs,
        "question": RunnablePassthrough()
    }
    | prompt
    | model
    | StrOutputParser()
)

answer = rag_chain.invoke("What is Python?")
print(answer)
```

RAG benefits:
- Private knowledge access
- Updated information
- Document question answering
- No model retraining required

RAG does not completely eliminate hallucinations.

# 17. Advanced RAG

Important concepts:
1. Query Rewriting
2. Multi-Query Retrieval
3. Hybrid Search
4. Reranking
5. Metadata Filtering
6. Parent Document Retrieval
7. Contextual Compression
8. Multi-Vector Retrieval

Hybrid Search = Keyword Search + Semantic Search.

Reranking = Reordering retrieved documents by relevance.

RAG evaluation:
- Retrieval precision
- Retrieval recall
- Answer correctness
- Faithfulness
- Citation correctness
- Latency
- Cost

# 18. Tools

Tools are external functions an LLM can use.

Examples:
- Calculator
- Weather API
- Database query
- Search API
- Order status API

Create a tool:

```python
from langchain_core.tools import tool

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

result = multiply.invoke({"a": 5, "b": 4})
print(result)
```

Bind tools:

```python
model_with_tools = model.bind_tools([multiply])

response = model_with_tools.invoke(
    "Calculate 12 multiplied by 8"
)

print(response.tool_calls)
```

The application or agent runtime must execute requested tool calls and handle their results.

# 19. Agents

An Agent is an LLM-powered system that can select tools and actions based on context.

Workflow:
User → Agent → Select Tool → Execute Tool → Observe Result → Answer

Chain vs Agent:
- Chain: fixed workflow
- Agent: dynamic decisions

Modern agent example:

```python
from langchain.agents import create_agent
from langchain.tools import tool

@tool
def get_order_status(order_id: str) -> str:
    """Return a demo order status."""
    return f"Order {order_id} is processing."

agent = create_agent(
    model="openai:gpt-4.1-mini",
    tools=[get_order_status],
    system_prompt="You are a helpful assistant."
)

result = agent.invoke({
    "messages": [
        {"role": "user", "content": "Check order A123"}
    ]
})

print(result)
```

Agent safety:
- Restrict tool permissions
- Validate inputs
- Require approval for sensitive actions
- Add timeout and retry limits
- Keep audit logs

# 20. LangGraph

LangGraph is used to build stateful, controllable workflows and agents.

Core concepts:
- State
- Node
- Edge
- Conditional Edge
- Checkpoint
- Human-in-the-loop

Install:

```bash
pip install -U langgraph
```

Basic graph:

```python
from typing_extensions import TypedDict
from langgraph.graph import StateGraph, START, END

class State(TypedDict):
    message: str

def greeting(state: State):
    return {
        "message": state["message"] + " Welcome!"
    }

builder = StateGraph(State)
builder.add_node("greeting", greeting)
builder.add_edge(START, "greeting")
builder.add_edge("greeting", END)

graph = builder.compile()
result = graph.invoke({"message": "Hello"})

print(result)
```

LangChain:
- Model integration
- Prompts
- Retrieval
- Tools

LangGraph:
- Stateful workflows
- Conditional routing
- Agent orchestration
- Checkpointing
- Human approval

# 21. Memory and Persistence

Important concepts:
- Chat History
- Session ID
- Persistent Storage
- State Management
- Summarization
- Checkpointing

Production applications should isolate history by authenticated user/session.

# 22. LangSmith

LangSmith provides:
- Tracing
- Debugging
- Evaluation
- Dataset management
- Monitoring

https://docs.smith.langchain.com/

# 23. FastAPI Integration

Install:

```bash
pip install fastapi uvicorn
```

main.py:

```python
from fastapi import FastAPI
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

app = FastAPI()

model = ChatOpenAI(model="gpt-4.1-mini")

prompt = ChatPromptTemplate.from_template(
    "Answer this question: {question}"
)

chain = prompt | model | StrOutputParser()

class ChatRequest(BaseModel):
    question: str = Field(min_length=1, max_length=5000)

@app.get("/")
def home():
    return {"message": "AI API Running"}

@app.post("/chat")
async def chat(request: ChatRequest):
    answer = await chain.ainvoke({
        "question": request.question
    })
    return {"answer": answer}
```

Run:

```bash
uvicorn main:app --reload
```

API docs:
http://127.0.0.1:8000/docs

Production requirements:
- Authentication
- Authorization
- Rate limiting
- Logging
- Error handling
- Timeout
- Secret management

# 24. Security Best Practices

1. Never expose API keys.
2. Validate user input.
3. Protect against prompt injection.
4. Restrict tool permissions.
5. Add authentication.
6. Add authorization.
7. Use rate limiting.
8. Monitor API usage.
9. Avoid logging secrets.
10. Validate model output.
11. Require approval for sensitive actions.
12. Isolate user documents and vector indexes.

# 25. Production Optimization

- Token optimization
- Response caching
- Embedding caching
- Async execution
- Batch processing
- Retry handling
- Rate-limit handling
- Monitoring
- Evaluation
- Logging

# 26. Real-World Projects

Beginner:
1. AI Chatbot
2. Python Code Explainer
3. AI Translator
4. Text Summarizer
5. Structured Data Extractor

Intermediate:
1. PDF Chatbot
2. Document Q&A
3. Multi-document RAG
4. AI FAQ Assistant
5. SQL Assistant

Advanced:
1. Enterprise Knowledge Assistant
2. Multi-Agent Research System
3. AI Customer Support Agent
4. RAG-based SaaS Application
5. Human-in-the-loop AI Workflow
6. AI Coding Assistant

# 27. Interview Questions

Beginner:
1. What is LangChain?
2. What is an LLM?
3. What is a Prompt Template?
4. What is an Embedding?
5. What is a Vector Database?
6. What is RAG?

Intermediate:
7. What is LCEL?
8. What is a Retriever?
9. Why do we use Text Splitters?
10. What is MMR?
11. What is Tool Calling?
12. What is an Agent?

Advanced:
13. Difference between LangChain and LangGraph?
14. What is Hybrid Search?
15. What is Reranking?
16. What is Query Rewriting?
17. How do you evaluate RAG?
18. How do you secure an AI Agent?
19. How do you reduce LLM cost?
20. How do you deploy LangChain with FastAPI?

# 28. Learning Roadmap

Phase 1: Fundamentals
- LLM
- Prompt
- Chat Models
- Messages

Phase 2: LangChain Core
- Prompt Templates
- Output Parsers
- LCEL
- Runnable
- Streaming
- Async

Phase 3: Document Processing
- Document Loaders
- Text Splitters
- Embeddings
- Vector Stores

Phase 4: RAG
- Retrieval
- Similarity Search
- MMR
- Metadata Filtering
- Hybrid Search
- Reranking

Phase 5: Agents
- Tools
- Tool Calling
- Agents
- LangGraph
- Human-in-the-loop

Phase 6: Production
- FastAPI
- Authentication
- Security
- Evaluation
- Monitoring
- Deployment

# 29. Official Resources

LangChain:
https://docs.langchain.com/

LangGraph:
https://docs.langchain.com/oss/python/langgraph/overview

LangSmith:
https://docs.smith.langchain.com/

Python:
https://docs.python.org/3/

FastAPI:
https://fastapi.tiangolo.com/

Pydantic:
https://docs.pydantic.dev/

OpenAI API:
https://platform.openai.com/docs/

# 30. Final Advice

Recommended learning order:

Python
→ LLM Fundamentals
→ LangChain Basics
→ Prompt Engineering
→ LCEL
→ Document Loaders
→ Embeddings
→ Vector Database
→ RAG
→ Advanced RAG
→ Tool Calling
→ Agents
→ LangGraph
→ FastAPI Integration
→ Production AI Applications

Practice every topic by building real projects.

Remember:
Learning LangChain is not about memorizing methods.
It is about understanding how to build reliable AI applications.
