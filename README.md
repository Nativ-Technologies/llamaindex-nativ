# llamaindex-nativ

[![PyPI](https://img.shields.io/pypi/v/llamaindex-nativ)](https://pypi.org/project/llamaindex-nativ/)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

AI localization and translation tools for [LlamaIndex](https://www.llamaindex.ai/) agents. They use [Nativ](https://www.usenativ.com), so every translation follows your team's own brand voice, glossary, style guides and translation memory.

## Install

```bash
pip install llamaindex-nativ
```

Create an API key in the [Nativ dashboard](https://dashboard.usenativ.com/settings?tab=api-keys), under Settings, API Keys. Put it in `NATIV_API_KEY`.

## Use with an agent

```python
import asyncio

from llama_index.core.agent.workflow import FunctionAgent
from llama_index.llms.openai import OpenAI  # pip install llama-index-llms-openai
from llamaindex_nativ import NativToolSpec

agent = FunctionAgent(
    tools=NativToolSpec().to_tool_list(),  # reads NATIV_API_KEY
    llm=OpenAI(model="your-model"),  # any model that can call tools
    system_prompt="You localize copy with Nativ.",
)


async def main():
    print(await agent.run("Translate 'Welcome back!' into French, German and Japanese"))


asyncio.run(main())
```

## Use without an agent

```python
from llamaindex_nativ import NativToolSpec

nativ = NativToolSpec()

print(nativ.translate("Hello world", target_language="French"))
# Bonjour le monde
# Rationale: Standard greeting translated with neutral register.

print(nativ.search_translation_memory("Welcome"))
# Found 2 match(es):
# - [98% exact] "Welcome" -> "Bienvenue"
# - [85% fuzzy] "Welcome back" -> "Content de vous revoir"
```

## Tools

| Tool | What it does | Changes your workspace |
|------|-------------|---|
| `translate` | Translate one text, with the reason for the wording and any translation memory match | No |
| `translate_batch` | Translate related texts together, such as an app's strings | No |
| `search_translation_memory` | Find wording your team already approved | No |
| `add_translation_memory_entry` | Save an approved translation | Yes |
| `get_languages` | List your languages and their formality | No |
| `get_style_guides` | Read your style guides | No |
| `get_brand_voice` | Read your brand voice | No |
| `get_translation_memory_stats` | Count translation memory entries | No |

Translating uses Nativ credits. `translate_batch` sends up to 500 texts in one paid request. Together they cost as much as one text: 10 credits a word for the first 100 words, then 1 a word, and at least 100.

`NativToolSpec` takes `api_key` and `base_url` if you don't want to use environment variables. When a call fails, the message says what went wrong and what to do next, for example that the workspace is out of credits.

## Images, dubbing and subtitles

This package covers text. For the rest, connect your agent to the [Nativ MCP server](https://www.usenativ.com/integrations/mcp/), or call the [Python SDK](https://pypi.org/project/nativ/) from your own tools.

## Upgrading from 0.1

- The description of `translate` was longer than the 1,024 characters many models allow, and arguments had no descriptions of their own. Both are fixed.
- Batches go to Nativ in one request for every 500 texts. Version 0.1 paid for each text separately.

Tool names and arguments are the same.

## License

MIT
