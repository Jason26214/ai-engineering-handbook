# AI Engineering for Backend Developers

> A practical guide for backend developers transitioning into AI — from LLM basics to building production Agents.

---

# Chapter 1: The Core Mechanism of Large Language Models

## 1.1 The Essence: Next-Token Prediction & Probability Distribution

For backend developers, a Large Language Model (LLM) should not be seen as a "conscious brain," but rather as a **probability prediction function**.

* **Core Function**: Given a sequence of text (Context), predict the most likely next word (Token).
* **Input**: A sequence of historical text (Prompt).
* **Output**: A probability distribution list for the next Token.

**Analogy**: Think of it as a "super autocomplete" that has read every book on the internet. If you type "To be or not to be," it will most likely complete with "that is the question" — but with a small probability, it might suggest something entirely different.

## 1.2 The Interaction Protocol: System, User & Assistant

To enable this "prediction machine" to hold multi-turn conversations, OpenAI defined a standard JSON communication format. This is the data foundation for all AI application development.

The message body is typically an array of objects, each containing a `role` and `content`.

| Role | Responsibility | Backend Equivalent |
| :--- | :--- | :--- |
| **System** | **God-mode / Persona Setup.** Defines AI behavior boundaries, tone, and output format. Usually invisible to end users. | Config File / Global Constants |
| **User** | **User Input.** Contains the specific question and dynamic context data (e.g., a UserID fetched from the database). | HTTP Request Body |
| **Assistant** | **AI's Response.** Passed back to the AI as history so it "remembers" what it said. | HTTP Response / Session History |

**Key Insight**: So-called "memory" is essentially you packaging the User and Assistant conversation history and sending it all at once in the next API request.

## 1.3 Control Knobs: Shaping the AI's Personality

Beyond the Prompt, the API provides several key parameters to control the "determinism" of generation.

### A. Temperature
Controls the smoothness of the probability distribution.
* **Range**: 0.0 ~ 2.0 (typically 0 ~ 1)
* **Value = 0 (Strict Mode)**: Greedy sampling. Always picks the highest-probability token. **Best for: code generation, data extraction, compliance checks.** (Same input → nearly identical output)
* **Value > 0.7 (Creative Mode)**: Increases randomness. Allows selection of lower-probability tokens. **Best for: poetry, brainstorming, chatbots.**

### B. Top_p (Nucleus Sampling)
Controls the size of the candidate token pool.
* **Top_p = 0.1**: Only considers tokens whose cumulative probability is in the top 10%.
* **Best Practice**: Don't adjust both Temperature and Top_p simultaneously — change one at a time.

### C. Max Tokens
Limits the length of AI-generated content. Used for cost control and preventing infinite loops.

## 1.4 Output Constraints: JSON Mode

By default, LLM output is an unstructured string. To make AI results processable by backend code, you must force it to output JSON.

* **Old Way**: Write in the System Prompt: "Don't add any commentary, just return JSON." (Unstable, prone to hallucination)
* **New Way (JSON Mode)**: Set `response_format={"type": "json_object"}` in the API call.
    * **Prerequisite**: The Prompt must explicitly contain the word "JSON."
    * **Effect**: Guarantees the returned string can be parsed by `json.loads()`.

## 1.5 Hands-On: Building a Universal LLM Service Class

The following code demonstrates how to build a basic AI service class using Python's native libraries. This strips away all framework sugar to show the raw API interaction.

### Scenario
We need an "intent recognition" service that determines whether a user's input is a "weather query" or a "complaint," and extracts key information.

### Implementation

```python
import json
import os
from openai import OpenAI

class LLMService:
    def __init__(self, api_key):
        self.client = OpenAI(api_key=api_key)
        
    def analyze_intent(self, user_text):
        """
        Takes user text, returns structured intent analysis.
        """
        
        # 1. Define System Prompt (Persona & Contract)
        system_prompt = """
        You are an intent recognition assistant.
        Analyze the user's input and extract the Intent and Keywords.
        Allowed intents: ["CheckWeather", "Complaint", "Unknown"]
        
        Respond strictly in JSON format:
        {
            "intent": "string",
            "keywords": ["string", ...],
            "sentiment": "Positive/Neutral/Negative"
        }
        """

        # 2. Build the message chain (Context)
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text}
        ]

        print(f"--- Sending Request (Temp=0) ---")
        
        # 3. Call the API (Core Interaction)
        try:
            response = self.client.chat.completions.create(
                model="gpt-4-turbo",
                messages=messages,
                temperature=0,        # Key: business logic needs stability
                response_format={"type": "json_object"}  # Key: force JSON
            )
            
            # 4. Get raw text
            content_str = response.choices[0].message.content
            
            # 5. Parse into Python dict (backend-ready object)
            result_json = json.loads(content_str)
            return result_json

        except Exception as e:
            print(f"Error calling LLM: {e}")
            return None

# --- Test ---
if __name__ == "__main__":
    service = LLMService(api_key="sk-xxxx")  # Replace with real key
    
    user_input = "Your service is terrible! I called for 30 minutes and nobody answered!"
    
    analysis = service.analyze_intent(user_input)
    
    print("\n--- Analysis Result ---")
    if analysis:
        print(f"Intent: {analysis['intent']}")       # Complaint
        print(f"Sentiment: {analysis['sentiment']}")  # Negative
        print(f"Keywords: {analysis['keywords']}")    # ['poor service', 'phone', 'no answer']
```

### Key Takeaways

1.  **Everything is text**: No matter how complex the AI application, the underlying mechanism is constructing a `messages` array.
2.  **Determinism control**: When building business logic (intent recognition, data extraction), always set `temperature` to 0.
3.  **Structured thinking**: Don't let AI "chat" with you — make it "exchange data" with you via JSON. This is the key to backend integration.

## 1.6 Advanced: The Full Scope of AI Control

Before closing Chapter 1, we need to establish a macro-level understanding: as developers, what levers do we have to shape AI behavior through parameters?

Strip away all the jargon — everything we do to an AI is fundamentally about **narrowing the search space for the next token prediction, forcing it onto the trajectory we expect.**

Our arsenal breaks down into four levels:

### Level 1: API Parameters (Runtime Knobs)
These are parameters passed at API call time — **runtime** controls.

* **`temperature` & `top_p`**: Control randomness and candidate range. Business systems typically set to 0.
* **`frequency_penalty`**: Controls repetition. If AI enters a loop, increase it (0.1 ~ 1.0) to force novel tokens.
* **`seed`**: **Backend use case: Unit Testing.** Set a fixed seed so AI output stays consistent in test environments, making it easy to write assertions.

### Level 2: Prompting Strategies
Advanced Prompt Engineering. We don't change model parameters — we change "how we speak."

* **Few-Shot Prompting**: Show AI examples. "Case A was judged this way, Case B this way — now judge Case C." **Second only to RAG in effectiveness.**
* **Chain of Thought (CoT)**: Force AI to say "Let's think step by step." This significantly improves logical reasoning accuracy.

### Level 3: Model Training
The heaviest layer.

* **Fine-tuning**: Send AI to "professional training" — permanently modifying model parameters. Good for learning specific **speaking styles** or **fixed formats**. **Warning**: For knowledge tasks (legal docs, company policies), **prefer RAG over Fine-tuning** — retraining is expensive and hard to maintain.

### Level 4: Interaction Capabilities (The Hands)
**This is the backend developer's core domain.**

* **Function Calling (Tools)**: AI no longer returns just "text" — it returns a **JSON instruction like "call `GetSalary(id=123)`"**. This is what turns AI from a chatbot into an **Agent** that can operate databases, send emails, and modify schedules.

### Summary: Your Arsenal
When solving an AI problem, think through solutions in this order:
1.  **System Prompt** (modify persona)
2.  **RAG** (provide reference materials — solves "doesn't know" problems)
3.  **Few-Shot** (show examples — solves "doesn't follow rules" problems)
4.  **Temperature** (adjust strictness — solves "hallucination" problems)
5.  **Function Calling** (grant action capabilities — solves "can't do things" problems)
6.  **Fine-tuning** (last resort)

---

# Chapter 2: The Mathematical Form of Data — Embedding (The Memory)

In Chapter 1, we learned how to call an LLM like a function. But LLMs have a fatal weakness: their **context window is limited** and they have **no long-term memory**.

To give AI access to a "massive knowledge base" (e.g., thousands of pages of internal company documents), we need an extremely efficient way to store and retrieve text. Traditional SQL `LIKE '%keyword%'` completely fails here — a user might search "salary" while the database uses "wages."

The core technology that solves this is **Embedding (Vectorization)**.

## 2.1 Concept: From "Keywords" to "Semantic Coordinates"

To a computer, text is originally meaningless ASCII codes. The essence of Embedding is **mapping discrete text into a continuous vector space**.

### Intuitive Analogy: Library Classification Numbers
* **Traditional Search (Keyword Search)**: Like searching a library catalog by title. Search "Harry Potter" and you only get books with those exact words. Search "the wizard with glasses" and you get 0 results.
* **Vector Search (Semantic Search)**: Embedding assigns each book a **multi-dimensional classification coordinate**.
    * Dimension 1 (Fantasy level): 0.9
    * Dimension 2 (School setting): 0.8
    * Dimension 3 (Protagonist-glasses): 0.99
    * ...
    
    When you search "wizard with glasses," that query also gets a coordinate. The system finds this coordinate is **extremely close** to Harry Potter's coordinate — so it returns the book, even though not a single word matches the title.

### Technical Definition
**Embedding** is a floating-point array (Vector).
* **Input**: "Apple"
* **Output**: `[0.01, -0.23, 0.88, ...]` (e.g., 1536 dimensions)

In this high-dimensional space, **geometric proximity = semantic similarity**.
* `Vector("King") - Vector("Man") + Vector("Woman") ≈ Vector("Queen")`

This is the famous word vector arithmetic, proving that machines truly "understand" concepts like gender and royalty.

## 2.2 Dimensions & Distance: Cosine Similarity

Since everything is a coordinate, how do we measure "similarity"? In AI, we typically don't look at straight-line distance (Euclidean distance) — we look at the **cosine of the angle between vectors**.

### Why the Angle?
In NLP, a vector's **direction** represents semantics, while its **magnitude** typically represents frequency or irrelevant information. We only care whether they point in the same "conceptual direction."

### Core Formula
$$Similarity = \cos(\theta) = \frac{A \cdot B}{||A|| \times ||B||}$$

* **Result range**: -1 to 1.
* **1.0**: Perfect overlap (semantically identical).
* **0.0**: Perpendicular (90° angle, semantically unrelated — e.g., "cat" and "calculus").
* **-1.0**: Opposite (180° angle, semantically opposite).

**Backend Application**: You don't need to implement this formula yourself. Python's `numpy` or C#'s `MathNet` have ready-made libraries. But in interviews or when understanding principles, know that we're computing an "angle."

## 2.3 How Vector Databases Work

Traditional SQL databases (SQL Server, PostgreSQL) excel at exact matching.
Vector databases (Chroma, Pinecone, Milvus) excel at **Approximate Nearest Neighbor (ANN) search**.

### Storage & Retrieval Flow
1.  **Indexing**:
    * Text → Embedding API → Vector `[0.1, ...]`
    * Store **ID + Text + Vector** in the database.
    * The database internally builds special indexes (e.g., HNSW graph algorithm) for millisecond-level neighbor lookup across billions of records.
2.  **Retrieval**:
    * User question → Embedding API → Query vector `[0.2, ...]`
    * Use the query vector to find Top-K nearest neighbors.

### Why Not Just SQL?
While PostgreSQL with `pgvector` can store vectors, dedicated vector databases generally offer better index building speed and memory management for large-scale (millions+) high-dimensional data. For early-stage projects, a file-based vector store (like Chroma local) is the lightest option.

## 2.4 Hands-On: Complete Embedding Pipeline

```python
import numpy as np
from openai import OpenAI

client = OpenAI(api_key="sk-xxxx")

# --- Step 1: Generate Embeddings ---
def get_embedding(text: str, model="text-embedding-3-small") -> list:
    """Converts a text string into a vector."""
    response = client.embeddings.create(input=text, model=model)
    return response.data[0].embedding

# --- Step 2: Calculate Cosine Similarity ---
def cosine_similarity(vec_a, vec_b):
    a = np.array(vec_a)
    b = np.array(vec_b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

# --- Step 3: Practical Test ---
if __name__ == "__main__":
    texts = [
        "How to request a pay raise",    # Text 0
        "Salary negotiation tips",        # Text 1
        "Today's weather forecast",       # Text 2
    ]
    
    vectors = [get_embedding(t) for t in texts]
    
    query = "How much money should I ask for"
    query_vec = get_embedding(query)
    
    print("=== Similarity Results ===")
    for i, vec in enumerate(vectors):
        sim = cosine_similarity(query_vec, vec)
        print(f"Query vs Text {i} ('{texts[i]}'): {sim:.4f}")
    
    # Expected:
    # Text 0 (pay raise) ≈ 0.85+   ← High similarity
    # Text 1 (salary)    ≈ 0.80+   ← High similarity
    # Text 2 (weather)   ≈ 0.30-   ← Low similarity
```

### Key Takeaways

1.  **Embedding is the bridge**: It converts human language into mathematical objects that computers can compare.
2.  **Cosine > Euclidean**: In NLP, we measure the angle between directions, not the distance between points.
3.  **This is the foundation of RAG**: Without Embedding, there is no semantic retrieval, and without semantic retrieval, there is no RAG.

---

# Chapter 3: RAG — Retrieval Augmented Generation (The Knowledge Base)

In Chapter 2, we learned how to convert text into vectors and find "semantically similar" content. Now we'll use this capability to solve LLMs' biggest practical problem: **hallucination and knowledge gaps**.

## 3.1 The Problem: Why LLMs Aren't Enough

LLMs have two fatal flaws for production use:
1.  **Knowledge Cutoff**: The model only knows information from its training data. It doesn't know about your company's 2024 policy updates.
2.  **Hallucination**: When the model doesn't know the answer, it doesn't say "I don't know" — it confidently fabricates one.

### The Solution: RAG
Instead of retraining the model (expensive, slow), **retrieve relevant documents first, then inject them into the prompt as context**.

Think of it this way: the LLM is a brilliant consultant who knows everything about general knowledge but nothing about your company. RAG is like handing them the relevant internal documents before they answer your question.

## 3.2 The RAG Pipeline

```
User Question
    ↓
[1] Embed the question → Query Vector
    ↓
[2] Search Vector DB → Top-K relevant document chunks
    ↓
[3] Inject chunks into Prompt as context
    ↓
[4] LLM generates answer grounded in the provided context
    ↓
Answer (with source attribution)
```

### The Three Stages

**Stage 1: Ingestion (Offline)**
* Load documents (PDF, Word, CSV, etc.)
* Split into chunks (typically 500-1000 tokens each)
* Generate embeddings for each chunk
* Store in vector database

**Stage 2: Retrieval (Runtime)**
* Convert user question to embedding
* Query vector DB for Top-K most similar chunks
* (Optional) Re-rank results for relevance

**Stage 3: Generation (Runtime)**
* Construct prompt: System instructions + Retrieved chunks + User question
* LLM generates answer grounded in the context
* Return answer with source references

## 3.3 Chunking Strategy: The Most Underrated Step

How you split documents has a massive impact on retrieval quality.

| Strategy | Chunk Size | Overlap | Best For |
| :--- | :--- | :--- | :--- |
| Fixed-size | 500 tokens | 50 tokens | General purpose |
| Paragraph-based | Varies | None | Well-structured docs |
| Semantic | Varies | None | Technical documents |

**Golden Rule**: A chunk should contain exactly one coherent idea. Too large = diluted relevance. Too small = missing context.

## 3.4 Hands-On: Building a RAG System with LangChain

```python
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# --- Stage 1: Ingestion ---
# Load PDF
loader = PyPDFLoader("company_policy.pdf")
documents = loader.load()

# Split into chunks
splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50,
    separators=["\n\n", "\n", ". ", " "]
)
chunks = splitter.split_documents(documents)

# Create vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vector_store = FAISS.from_documents(chunks, embeddings)

# Create retriever
retriever = vector_store.as_retriever(search_kwargs={"k": 3})

# --- Stage 2 & 3: Retrieval + Generation ---
prompt = ChatPromptTemplate.from_template("""
    Answer the question based ONLY on the following context.
    If the context doesn't contain the answer, say "I don't have enough information."
    
    Context:
    {context}
    
    Question: {question}
""")

llm = ChatOpenAI(model="gpt-4", temperature=0)

# Build the chain
chain = (
    {"context": retriever, "question": RunnablePassthrough()}
    | prompt
    | llm
    | StrOutputParser()
)

# --- Query ---
answer = chain.invoke("What is the company's refund policy?")
print(answer)
```

### Key Takeaways

1.  **RAG > Fine-tuning** for knowledge tasks: It's cheaper, updatable, and auditable.
2.  **Chunking is critical**: Bad chunks = bad retrieval = bad answers, no matter how good your LLM is.
3.  **"I don't know" is a feature**: A well-built RAG system admits uncertainty rather than hallucinating.

---

# Chapter 4: LangChain — The Orchestration Framework (The Assembly Line)

In the first three chapters, we built everything from raw API calls. It works, but it's like writing HTTP requests by hand instead of using a web framework. **LangChain is to AI what Express/ASP.NET is to web development** — it provides structure, reusable components, and standardized patterns.

## 4.1 What is LangChain?

LangChain is a Python/JS framework that standardizes the way you build AI applications. Its core value:

* **Abstraction**: Swap between OpenAI, Anthropic, local models with one line change
* **Composability**: Chain together prompts, models, parsers, retrievers like LEGO blocks
* **Ecosystem**: Pre-built integrations with 100+ vector DBs, document loaders, and tools

## 4.2 Core Concept: LCEL (LangChain Expression Language)

LCEL is the modern way to build chains. It uses the pipe operator `|` to connect components:

```python
chain = prompt | model | parser
result = chain.invoke({"input": "Hello"})
```

This is **declarative programming** — you describe the data flow, not the control flow.

## 4.3 The Three Pillars

### Pillar 1: Prompt Templates
```python
from langchain_core.prompts import ChatPromptTemplate

prompt = ChatPromptTemplate.from_template("""
    You are a {role}. Answer the following question:
    {question}
""")

# Variables are injected at runtime
formatted = prompt.invoke({"role": "lawyer", "question": "Is this legal?"})
```

### Pillar 2: Models (Interchangeable)
```python
from langchain_openai import ChatOpenAI
from langchain_anthropic import ChatAnthropic

# Swap models with zero code changes
model = ChatOpenAI(model="gpt-4", temperature=0)
# model = ChatAnthropic(model="claude-3-opus")  # One-line swap
```

### Pillar 3: Output Parsers (Type Safety)
```python
from langchain_core.output_parsers import PydanticOutputParser
from pydantic import BaseModel, Field

class Analysis(BaseModel):
    sentiment: str = Field(description="Positive, Negative, or Neutral")
    confidence: float = Field(description="Confidence score 0-1")

parser = PydanticOutputParser(pydantic_object=Analysis)
```

## 4.4 Hands-On: Complete LCEL Chain with Type-Safe Output

```python
from typing import List
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

# --- 1. Define the Data Contract (Schema) ---
class FeedbackAnalysis(BaseModel):
    sentiment: str = Field(description="Customer sentiment: Positive, Negative, or Neutral")
    urgency: int = Field(description="Urgency level, integer 1-5, where 5 is most urgent")
    requires_human_support: bool = Field(description="Whether human agent intervention is needed")
    tags: List[str] = Field(description="Extracted keyword tags, e.g.: ['Bug', 'UI', 'Billing']")

# --- 2. Initialize Components ---

# [Component A] Parser
parser = PydanticOutputParser(pydantic_object=FeedbackAnalysis)

# [Component B] Prompt Template
# Note: {format_instructions} auto-injects the JSON schema requirements
prompt_template = ChatPromptTemplate.from_template("""
    You are a professional customer success manager.
    Analyze the following customer feedback and extract key information.
    
    {format_instructions}
    
    Customer feedback:
    "{user_feedback}"
""")

# [Component C] Model
model = ChatOpenAI(model="gpt-4", temperature=0)

# --- 3. Assemble the Chain ---
chain = prompt_template | model | parser

# --- 4. Run ---
if __name__ == "__main__":
    raw_comment = "I deposited $500 but it's not showing in my account! This is the second time. Fix this NOW!"
    
    result = chain.invoke({"user_feedback": raw_comment})
    
    print(f"Sentiment: {result.sentiment}")              # Negative
    print(f"Urgency: {result.urgency}")                  # 4 or 5
    print(f"Human needed: {result.requires_human_support}")  # True
    print(f"Tags: {result.tags}")                        # ['Billing', 'Payment Issue']
    
    # Can convert back to JSON for frontend
    print(f"\nAPI Response JSON: {result.json()}")
```

### Deep Dive

1.  **Declarative Programming**: Notice `chain = prompt | model | parser` — it clearly describes data flow without nested function calls.
2.  **Auto-injected Prompt**: The `{format_instructions}` placeholder is automatically replaced with the JSON schema requirements derived from your Pydantic model.
3.  **Type Safety**: The `result` is a `FeedbackAnalysis` instance — your IDE gives you autocomplete on `.sentiment`, instead of guessing dictionary keys.

## 4.5 Advanced Concept: Runnable

In LangChain documentation, you'll frequently see **Runnable**.

* **Definition**: Prompt, Model, Parser, Chain — they all implement the `Runnable` interface.
* **Implication**: Because they share the same protocol, they can be seamlessly composed.
* **Unified Methods**: All Runnable components support:
    * `.invoke(input)`: Synchronous call
    * `.stream(input)`: Streaming output (typewriter effect)
    * `.batch(inputs)`: Batch processing

### Key Takeaways

1.  **LangChain is glue**: It binds Prompts, Models, and Parsers together.
2.  **LCEL is the future**: Use the `|` syntax to build chains — it's the official recommended modern approach.
3.  **Schema = Prompt**: Defining data structures via Pydantic both standardizes your backend code AND auto-generates prompt instructions. This is the most comfortable development pattern for backend developers.

---

# Chapter 5: Agents & Tool Calling (The Brain with Hands)

In the first four chapters, our pattern was always: **Human (Backend) → Ask → AI → Answer**.
In this mode, AI is just a passive "consultant" — it can only talk, not act.

In this chapter, we reverse the power dynamic: **AI → Decide → Call Function → Backend Executes → AI Responds**.
An AI with this capability is called an **Agent**.

## 5.1 Paradigm Shift: From "Human Calls AI" to "AI Calls System"

Many people think letting AI access the internet means plugging the web into AI's brain. Not quite. LLMs can fundamentally only do one thing: **generate text**.

So how does AI "execute code"? The answer is **Function Calling**.

### Core Mechanism
AI is not a hacker — it doesn't directly run your Python code. It simply **outputs a special JSON** requesting you to run code on its behalf.

1.  **You tell AI**: "I have two tools: `get_weather(city)` and `send_email(to, body)`."
2.  **User asks**: "Email my boss that it's raining in Melbourne, I'll be late."
3.  **AI thinks**: "I need to check weather first, then send email."
4.  **AI outputs (Request)**: `{"tool": "get_weather", "args": {"city": "Melbourne"}}`
5.  **You (Runtime)**: Intercept this JSON, run `get_weather("Melbourne")`, get result "Rainy."
6.  **You (Feedback)**: Feed "Rainy" back to the AI.
7.  **AI outputs (Request)**: `{"tool": "send_email", "args": {"to": "Boss", "body": "Melbourne is rainy..."}}`

This is the essence of an **Agent**: **AI handles decisions (orchestration), backend code handles execution (the actual work).**

## 5.2 Core Protocol: Defining Tools

For backend developers, **API documentation (Docstrings)** used to be written for humans — now they're written for AI.

In LangChain, any Python function can become an AI tool, as long as it has clear **type hints** and **docstrings**.

### Hands-On: Defining an "Order Query" Tool

```python
from langchain_core.tools import tool

@tool
def get_order_details(order_id: str) -> str:
    """
    Look up order status and amount by Order ID.
    Use this tool when the user asks "where's my package" or "how much was my order."
    """
    print(f"\n[System Log] Querying DB: SELECT * FROM Orders WHERE ID={order_id}...")
    
    mock_db = {
        "ORD-123": {"status": "Shipped", "amount": 100, "items": ["Keyboard"]},
        "ORD-456": {"status": "Processing", "amount": 500, "items": ["Monitor"]}
    }
    
    result = mock_db.get(order_id)
    if result:
        return str(result)
    else:
        return "Order not found."

@tool
def calculate_refund(amount: float) -> float:
    """
    Calculate refund amount. Input must be a number.
    """
    print(f"\n[System Log] Calculating refund: {amount} * 0.8...")
    return amount * 0.8  # Assume 20% processing fee
```

## 5.3 The Thinking Loop: ReAct Pattern (Reason + Act)

A single tool call is simple, but complex tasks (check order → calculate refund → write email) require a loop to maintain state. This is the **ReAct Loop**.

**LangChain's `AgentExecutor` automatically maintains this loop:**
1.  **Observe**: What did the user say?
2.  **Think**: Do I need a tool? Which one?
3.  **Act**: Generate JSON request.
4.  **Execute**: Run the Python function, get results.
5.  **Loop**: Take results back to step 2 until the task is complete.

### Hands-On: Building an Intelligent Customer Service Agent

```python
from langchain_openai import ChatOpenAI
from langchain.agents import create_tool_calling_agent, AgentExecutor
from langchain_core.prompts import ChatPromptTemplate

# 1. Prepare the toolbox
tools = [get_order_details, calculate_refund]

# 2. Initialize the brain (LLM)
llm = ChatOpenAI(model="gpt-4", temperature=0)

# 3. Define Prompt
prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a customer service assistant. You can look up orders and calculate refunds."),
    ("user", "{input}"),
    ("placeholder", "{agent_scratchpad}"),  # Stores AI's thinking history
])

# 4. Assemble Agent (brain + tools + prompt)
agent = create_tool_calling_agent(llm, tools, prompt)

# 5. Create Executor (Runtime Loop)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True)

# --- Run ---
if __name__ == "__main__":
    user_query = "I want to return order ORD-456. If it's not a full refund, how much do I get back?"
    
    print(f"User: {user_query}")
    
    response = agent_executor.invoke({"input": user_query})
    
    print("\n[Final Response]:")
    print(response["output"])
```

### Execution Flow (Under the Hood)

Running the code above produces logs like this (the **ReAct** process):

1.  **Thought**: User wants to return ORD-456. I don't know the amount — need to check the order first.
2.  **Action**: `get_order_details("ORD-456")`
3.  **Observation**: (System returns) `{"status": "Processing", "amount": 500}`
4.  **Thought**: Got the amount: 500. User asked how much they'd get back — need to calculate refund.
5.  **Action**: `calculate_refund(500)`
6.  **Observation**: (System returns) `400.0`
7.  **Thought**: Calculated. Now I can answer the user.
8.  **Final Answer**: "You would receive $400 back (after processing fees)."

## 5.4 Golden Rules for Backend Developers

Three critical rules when building Agents:

1.  **Atomic Tools**:
    * *Wrong*: Build a super-function `handle_user_request(text)` and let AI guess.
    * *Right*: Split into `check_inventory()`, `get_price()`, `place_order()`. AI excels at composing small tools, not handling complex black boxes.
2.  **Descriptions are UI**:
    * Your function docstrings are the UI that AI sees.
    * If you write `def func(x): pass`, AI won't dare use it.
    * You must specify: **When to use it? What's the parameter format? What does it return?**
3.  **Error Handling**:
    * AI may pass wrong parameters (e.g., integer instead of string for an ID).
    * Your tool function must catch exceptions and return **string-format error messages** (e.g., `return "Error: Order ID not found"`), rather than throwing raw Exceptions. When AI sees the error message, it typically attempts self-correction.

---

# Epilogue

Congratulations on completing **AI Engineering for Backend Developers**.

Let's review the journey:
1.  **Core**: Understood LLMs as probability prediction machines. Mastered Prompt and Temperature.
2.  **Embedding**: Understood how data becomes vectors. Mastered the math behind semantic search.
3.  **RAG**: Learned how to attach external knowledge bases. Solved AI hallucination and knowledge gaps.
4.  **LangChain**: Mastered pipeline orchestration. Achieved modular, standardized code.
5.  **Agent**: Gave AI the ability to call systems. Completed the evolution from "conversation" to "action."

You are no longer a simple API caller — you are an engineer who understands how to design, orchestrate, and deploy AI systems. Go build.
