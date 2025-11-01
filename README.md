# Swarm YouTube Agent

A minimal example that uses langgraph-swarm to build a two-agent swarm for YouTube videos.

Files:
- `youtube_swarm_agent.py` - main script (reads a transcript and produces title, tags, chapters, description, script)
- `requirements.txt` - Python dependencies
- `sample_transcript.txt` - example transcript

Quickstart

1. Create a virtual environment and install dependencies:

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1; pip install -r requirements.txt
```

2. Set your OpenAI key (or another model provider that `langchain_openai` supports):

```powershell
$env:OPENAI_API_KEY = "your_key_here"
```

3. Run the agent on the sample transcript:

```powershell
python youtube_swarm_agent.py --transcript sample_transcript.txt --out out.json
```

Notes

- This example assumes `langgraph-swarm` and `langchain-openai` APIs as shown in the upstream README. If APIs changed, small adjustments may be necessary.
- The script prints the raw swarm response and saves JSON to `out.json`.
