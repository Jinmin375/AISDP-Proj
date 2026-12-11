"""
AI assistant: a chatbot and a code autocomplete, both powered by an API.

The API endpoint, model and key are read from assistant_config.yaml. Git ignores that file, so the key
is never pushed. It works with any OpenAI-compatible "chat completions" endpoint.

How it works: both features do the same thing. They build a list of messages (a "system" message that
tells the model its job, then the user's message), send it to the API with an HTTP POST request, and
read the text of the reply. Only the system message and the settings differ.

Use it from the notebook:
    assistant = CodeAssistant("assistant_config.yaml")
    assistant.chat(history, "your question")        # chatbot (history = list that remembers the chat)
    assistant.complete("code written so far")       # autocomplete
"""

import requests
import yaml

# The "system" messages: instructions the model follows for every request of that kind.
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
    """Talks to a chat-completions API. Offers chat() for questions and complete() for autocomplete."""

    def __init__(self, config_path="assistant_config.yaml"):
        """
        Read the settings (endpoint, model, api_key, token limits) from the YAML config file.

        Args:
            config_path (str): Path to assistant_config.yaml.

        Raises:
            ValueError: If the api_key is still the placeholder text.
        """
        with open(config_path, encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)  # the YAML file becomes a plain dictionary
        if self.cfg["api_key"] == "PUT-YOUR-API-KEY-HERE":
            raise ValueError(f"Put your real API key in {config_path}")

    def _ask(self, messages, max_tokens, temperature):
        """
        Send the messages to the API and return the text of the reply. Both chat() and complete() use this.

        Args:
            messages (list[dict]): The conversation so far, each item like {"role": "user", "content": "..."}.
            max_tokens (int): The longest reply allowed (a token is roughly three quarters of a word).
            temperature (float): 0 gives the same answer every time, higher gives more varied answers.

        Returns:
            str: The reply text, with spaces at the start and end removed.

        Raises:
            RuntimeError: If the API returns an error, or if the reply is empty.
        """
        body = {"model": self.cfg["model"], "messages": messages,
                "max_tokens": max_tokens, "temperature": temperature}
        if self.cfg.get("reasoning_effort"):  # only for reasoning models such as openai/gpt-oss-20b
            body["reasoning_effort"] = self.cfg["reasoning_effort"]
        headers = {"Authorization": f"Bearer {self.cfg['api_key']}"}  # the key proves who is asking

        response = requests.post(self.cfg["endpoint"], headers=headers, json=body, timeout=60)
        if response.status_code != 200:  # 200 means OK; anything else is an error from the API
            raise RuntimeError(f"API error {response.status_code}: {response.text[:300]}")
        # The API answers with JSON: choices[0] is the first (and only) reply, and its message holds the text.
        # "or ''" turns a missing reply (None) into an empty string so .strip() cannot crash.
        text = (response.json()["choices"][0]["message"]["content"] or "").strip()
        if not text:  # reasoning models can use up all their tokens while thinking
            raise RuntimeError("Empty reply: raise chat_max_tokens / complete_max_tokens in assistant_config.yaml")
        return text

    def chat(self, history, question):
        """
        Chatbot: answer a question, remembering the earlier messages so follow-up questions work.

        Args:
            history (list[dict]): The conversation so far. This function adds to it, so keep passing
                the same list for every question of one chat; start with an empty list [].
            question (str): The new question.

        Returns:
            str: The assistant's answer (it is also added to `history`).
        """
        history.append({"role": "user", "content": question})
        del history[:-12]  # keep only the last 12 messages so the request stays small
        messages = [{"role": "system", "content": CHAT_PROMPT}] + history  # system message always goes first
        reply = self._ask(messages, self.cfg.get("chat_max_tokens", 1500), temperature=0.2)  # low = steady answers
        history.append({"role": "assistant", "content": reply})
        return reply

    def complete(self, code_before, code_after=""):
        """
        Autocomplete: suggest the code that goes at the cursor.

        Args:
            code_before (str): The code before the cursor.
            code_after (str): The code after the cursor (optional). It helps the model fit the suggestion in.

        Returns:
            str: Only the code to insert at the cursor, with no explanation and no markdown fences.
        """
        # The <tags> mark clearly where each piece of code starts and ends, so the model cannot mix them up.
        prompt = (f"<code_before_cursor>\n{code_before}\n</code_before_cursor>\n"
                  f"<code_after_cursor>\n{code_after}\n</code_after_cursor>\n"
                  "Write the code that goes at the cursor.")
        messages = [{"role": "system", "content": COMPLETE_PROMPT}, {"role": "user", "content": prompt}]
        text = self._ask(messages, self.cfg.get("complete_max_tokens", 600), temperature=0)  # 0 = same every time
        # The model sometimes wraps its answer in ```python ... ``` despite the instructions, so remove the fences.
        return text.removeprefix("```python").removeprefix("```").removesuffix("```").strip("\n")
