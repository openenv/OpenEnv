---
title: Web Search Environment Server
emoji: 📡
colorFrom: red
colorTo: pink
sdk: docker
pinned: false
app_port: 8000
base_path: /web
tags:
  - openenv
---

# Web Search Environment

Search the web using Serper.dev (default), Keenable or SerpApi.

## Prerequisites

### API Key Setup

For the default provider, configure a Serper.dev API key as follows.

1. **Get your API Key:**
   - Visit [Serper.dev](https://serper.dev/) and sign up for an account
   - Navigate to your dashboard to get your API key
   - Free tier includes 2,500 free searches

2. **Configure the API Key:**

   **For Local Development:**
   ```bash
   export SERPER_API_KEY="your-api-key-here"
   ```

   **For Docker:**
   ```bash
   docker run -e SERPER_API_KEY="your-api-key-here" web_search-env:latest
   ```

   **For Hugging Face Spaces:** pass it as a secret when you push (see [Deploying to Hugging Face Spaces](#deploying-to-hugging-face-spaces)), or add a `SERPER_API_KEY` secret in the Space settings.

   > **Important:** Never commit your API key to code. Always use environment variables or secrets management.

### Optional: search with Keenable instead of Serper

Serper stays the default. To use [Keenable](https://docs.keenable.ai) instead, set the provider and a Keenable API key (from [keenable.ai](https://keenable.ai)):

```bash
export WEBSEARCH_PROVIDER=keenable
export KEENABLE_API_KEY="your-keenable-api-key"
```

For Docker, pass both with `-e`; for Hugging Face Spaces, add `KEENABLE_API_KEY` as a secret and `WEBSEARCH_PROVIDER` as a variable. Results come back in the same `WebContent` shape, and `snippet_only`/full-page expansion work the same way. Without `WEBSEARCH_PROVIDER` (or with `WEBSEARCH_PROVIDER=serper`), nothing changes.

### Optional: search with SerpApi instead of Serper

To use [SerpApi](https://serpapi.com/search-api) (a different service from Serper), set the provider and a SerpApi API key:

```bash
export WEBSEARCH_PROVIDER=serpapi
export SERPAPI_API_KEY="your-serpapi-api-key"
export WEBSEARCH_SERPAPI_ENGINE=search_index  # optional, defaults to google
```

`WEBSEARCH_SERPAPI_ENGINE` accepts:

| Engine | Results |
|--------|---------|
| `google` (default) | Google Search |
| `google_light` | Core Google results, with faster responses |
| `search_index` | SerpApi's own web index |

Each query makes one search request and uses up to `top_k` organic results from the first page. The `proxy` option is not supported with SerpApi. Results come back in the same `WebContent` shape, and `snippet_only`/full-page expansion work the same way. For Hugging Face Spaces, add `SERPAPI_API_KEY` as a secret and the other two as variables.

## Quick Start

The simplest way to use the Web Search environment is through the `WebSearchEnv` client:

```python
from envs.websearch_env import WebSearchAction, WebSearchEnv

try:
    # Create environment from Docker image
    web_search_env = WebSearchEnv.from_docker_image("web_search-env:latest").sync()

    # Reset
    result = web_search_env.reset()
    print(f"Reset: {result.observation.content}")

    # Send a search query
    query = "What is the capital of China?"

    result = web_search_env.step(WebSearchAction(query=query))
    print(f"Formatted search result:", result.observation.content)
    print(f"Individual web contents:", result.observation.web_contents)

finally:
    # Always clean up
    web_search_env.close()
```

That's it! The `WebSearchEnv.from_docker_image()` method handles:
- Starting the Docker container
- Waiting for the server to be ready
- Connecting to the environment
- Container cleanup when you call `close()`

## Building the Docker Image

Before using the environment, you need to build the Docker image:

```bash
# From the websearch_env directory
cd envs/websearch_env
docker build -t web_search-env:latest -f server/Dockerfile .
```

## Deploying to Hugging Face Spaces

From `envs/websearch_env/`:

```bash
openenv push --repo-id my-org/websearch-env --secret SERPER_API_KEY=your-api-key-here
```

This example uses the default provider. `--secret` stores it as a Space secret and never logs it. See the [`openenv push` reference](https://openenv.github.io/OpenEnv/main/reference/cli#openenv.cli.commands.push) for all options. The Space serves the web UI at `/web`, the API docs at `/docs` and a health check at `/health`.

## Environment Details

### Action
**WebSearchAction**: Contains a single field
- `query` (str) - The query to search for
- `temp_api_key` (str) - Temporary API key overriding the configured provider's environment key.

### Observation
**WebSearchObservation**: Contains the echo response and metadata
- `content` (str) - The formatted prompt that aggregates both query and web contents
- `web_contents` (list) - List of web contents for top ranked web pages
- `reward` (float) - Not computed (see [Reward](#reward))
- `done` (bool) - Always False for search environment
- `metadata` (dict) - Additional info like step count

### Reward
The environment doesn't compute a reward. `reward` is `0.0` after `reset()` and `None` after each step.

## Advanced Usage

### Connecting to an Existing Server

If you already have a Web Search environment server running, you can connect directly:

```python
from envs.websearch_env import WebSearchAction, WebSearchEnv

# Connect to existing server
web_search_env = WebSearchEnv(base_url="<ENV_HTTP_URL_HERE>")

# Use as normal
result = web_search_env.reset()
result = web_search_env.step(WebSearchAction(query="What is the capital of China?"))
```

Note: When connecting to an existing server, `web_search_env.close()` will NOT stop the server.

## Running Locally

```bash
# Make sure to set your API key first
export SERPER_API_KEY="your-api-key-here"

# Then run the server
uvicorn server.app:app --reload
```
