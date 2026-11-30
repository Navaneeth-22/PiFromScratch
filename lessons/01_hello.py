"""Lesson 1: talk to a model once.

Everything an agent does is built on this one call: send a list of messages,
get one message back. There is no magic underneath.

Run:  uv run lessons/01_hello.py "What is an AI agent harness?"
"""

import sys

from hermes_lite.config import load_config, make_client

cfg = load_config()  # reads HERMES_PROVIDER, the API key, the model name
client = make_client(cfg)  # an OpenAI client pointed at a free provider

prompt = " ".join(sys.argv[1:]) or "Say hello in five words."

response = client.chat.completions.create(
    model=cfg.model,
    messages=[
        # "system" sets the rules, "user" is what you typed.
        {"role": "system", "content": "You are a helpful assistant. Be concise."},
        {"role": "user", "content": prompt},
    ],
)

choice = response.choices[0]
print(choice.message.content)

# Why did the model stop? "stop" means it finished on its own.
# In lesson 3, "tool_calls" will mean "please run a tool for me".
print(f"\n[provider={cfg.provider} model={cfg.model} finish_reason={choice.finish_reason}]")
if response.usage:
    print(f"[tokens in={response.usage.prompt_tokens} out={response.usage.completion_tokens}]")
