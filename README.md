# AI Engineering for Backend Developers

A practical guide for backend developers transitioning into AI engineering — from raw LLM API calls to building production-ready Agents.

## Why This Guide?

Most AI tutorials are written for data scientists or ML researchers. This guide is different — it's written **by a backend developer, for backend developers**. Every concept is explained through the lens of backend architecture patterns you already know: API contracts, dependency injection, type safety, and service orchestration.

## What You'll Learn

| Chapter | Topic | You'll Understand |
|---------|-------|-------------------|
| 1 | **The Core** — LLM Mechanics | How LLMs are probability functions, not "brains." How to control output with Temperature, Top_p, and JSON Mode. |
| 2 | **Embedding** — The Memory | How text becomes vectors, cosine similarity, and how vector databases enable semantic search. |
| 3 | **RAG** — Retrieval Augmented Generation | How to build a knowledge base that eliminates hallucination. Chunking strategies and retrieval pipelines. |
| 4 | **LangChain** — Orchestration | LCEL chains, Pydantic output parsing, and type-safe AI pipelines (the "ASP.NET/Express of AI"). |
| 5 | **Agents** — The Brain with Hands | Function Calling, ReAct loops, and how to turn AI from a chatbot into a system operator. |

## Key Principles

- **Structured thinking**: Don't let AI "chat" — make it exchange data via JSON contracts
- **Determinism first**: Business logic demands `temperature=0`
- **Schema = Prompt**: Pydantic models both define your backend types AND auto-generate prompt instructions
- **Atomic tools**: Small, well-documented functions beat monolithic black boxes
- **RAG > Fine-tuning**: For knowledge tasks, external retrieval is cheaper, updatable, and auditable

## Who Is This For?

- Backend developers (.NET, Java, Python, Node.js) exploring AI integration
- Full-stack engineers building AI-powered features
- CS students looking for a practical bridge from web dev to AI engineering

## About the Author

Written by a backend developer who designed and built the AI-integrated architecture for an Australian payroll compliance audit platform — spanning .NET 8 backend, React frontend, and FastAPI agent service with RAG, LangChain, and multi-agent orchestration.

## License

MIT
