"""
AI assistant: a chatbot and a code autocomplete, both powered by an API.

The API endpoint, model and key are read from assistant_config.yaml. Git ignores that file, so the key
is never pushed. It works with any OpenAI-compatible "chat completions" endpoint.

Use it from the notebook:
    assistant = CodeAssistant("assistant_config.yaml")
    assistant.chat(history, "your question")        # chatbot (history = list that remembers the chat)
    assistant.complete("code written so far")       # autocomplete
"""

import requests
import yaml

CHAT_PROMPT = (
    "You are a helpful coding assistant for a university machine learning project about predictive "
    "maintenance (Python, pandas, scikit-learn, PyTorch, Docker). Give short, correct answers. "
    "If you are not sure, say so instead of guessing."
)
COMPLETE_PROMPT = (
    "You are a code autocomplete engine. You get the code before the cursor and the code after it. "
    "Reply with ONLY the code that belongs at the cursor: no explanation, no markdown fences, "
    "and do not repeat the code that is already there."
)


class CodeAssistant:
    def __init__(self, config_path="assistant_config.yaml"):
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)
        if self.cfg["api_key"] == "PUT-YOUR-API-KEY-HERE":
            raise ValueError(f"Put your real API key in {config_path}")

    def _ask(self, messages, max_tokens, temperature):
        """Send the messages to the API and return the text of the reply."""
        body = {"model": self.cfg["model"], "messages": messages,
                "max_tokens": max_tokens, "temperature": temperature}
        if self.cfg.get("reasoning_effort"):  # only for reasoning models such as openai/gpt-oss-20b
            body["reasoning_effort"] = self.cfg["reasoning_effort"]
        headers = {"Authorization": f"Bearer {self.cfg['api_key']}"}

        response = requests.post(self.cfg["endpoint"], headers=headers, json=body, timeout=60)
        if response.status_code != 200:
            raise RuntimeError(f"API error {response.status_code}: {response.text[:300]}")
        text = (response.json()["choices"][0]["message"]["content"] or "").strip()
        if not text:  # reasoning models can use up all their tokens while thinking
            raise RuntimeError("Empty reply: raise chat_max_tokens / complete_max_tokens in assistant_config.yaml")
        return text

    def chat(self, history, question):
        """Chatbot. `history` is a list that remembers the conversation, so follow-up questions work."""
        history.append({"role": "user", "content": question})
        del history[:-12]  # keep only the last 12 messages so the request stays small
        messages = [{"role": "system", "content": CHAT_PROMPT}] + history
        reply = self._ask(messages, self.cfg.get("chat_max_tokens", 1500), temperature=0.2)
        history.append({"role": "assistant", "content": reply})
        return reply

    def complete(self, code_before, code_after=""):
        """Autocomplete: suggest the code that goes at the cursor, between code_before and code_after."""
        prompt = (f"<code_before_cursor>\n{code_before}\n</code_before_cursor>\n"
                  f"<code_after_cursor>\n{code_after}\n</code_after_cursor>\n"
                  "Write the code that goes at the cursor.")
        messages = [{"role": "system", "content": COMPLETE_PROMPT}, {"role": "user", "content": prompt}]
        text = self._ask(messages, self.cfg.get("complete_max_tokens", 600), temperature=0)
        return text.removeprefix("```python").removeprefix("```").removesuffix("```").strip("\n")