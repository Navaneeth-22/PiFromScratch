# Lesson 12: Part 1 recap, and what comes next

You've built the core of a self-improving agent: a tool loop (3-5), tools and a registry (4),
persistent memory (6), self-written skills (7), searchable history (8), a learning loop (9),
compression (10) and subagents (11). That's the foundation of Hermes Agent, and of most agents.

It's also roughly where most tutorials stop, and where AI engineering jobs start. Parts 2-6 take
the same codebase to production depth, the level interviews probe:

| Part | Lessons | Why it matters in interviews |
|---|---|---|
| **2. How LLMs work** | 13 internals: tokenizer, attention, KV cache, sampling, cost math | fundamentals round; explains latency and cost |
| **3. Production engineering** | 14 structured outputs · 15 resilience · 16 observability | "how would you run this for real users?" |
| **4. Retrieval** | 17 RAG foundations · 18 hybrid search, HNSW, reranking · 19 RAG evaluation | the most common system-design question |
| **5. Quality and safety** | 20 agent evals · 21 LLM-as-judge · 22 security | what separates senior candidates |
| **6. Platform** | 23 MCP · 24 serving · 25 fine-tuning · 26 cost, routing, caching | breadth across the stack |
| **Capstone** | 27 projects to extend it yourself | your own work to talk about |
| **7. Open source** | 28-35: how OSS works, reading codebases, git, debugging, quality bars, PRs, Hermes Agent, practice lab | contribute to real projects with confidence |
| **8. Scaling** | 36-45: capacity and queueing, async, rate limits and fairness, durable jobs, retrieval at scale, GPU serving, agent scaling, load testing, scaling laws, a 1M-user case study | "now make it work for a million users" |

Then [interview prep](interview/README.md): question bank, system design, coding drills, and how to
pitch this project.

Before moving on, check you can explain, without notes:
1. why a tool result must reference its `tool_call_id`, and what breaks if it doesn't;
2. why the system prompt is frozen per session;
3. why memory has a hard size limit;
4. how the learning loop's fork stays cheap;
5. which rule compression must never break.

Next: [Lesson 13: LLM internals](13-llm-internals.md)
