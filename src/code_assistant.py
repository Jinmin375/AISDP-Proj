"""
Code assistant: a chatbot AND code autocomplete, powered by an API endpoint.

The endpoint, model and API key live in `assistant_config.yaml` in the project root. That file is listed
in .gitignore so the key is never pushed to GitHub. Copy `assistant_config.example.yaml` to create it.

Works with any OpenAI-compatible "chat completions" endpoint.

Run from the project root:
    python src/code_assistant.py                       # interactive: chat + /complete
    python src/code_assistant.py chat "How do I read a csv with pandas?"
    python src/code_assistant.py complete --file src/preprocessing.py --line 20
"""

import argparse
import os
import sys
from pathlib import Path

import requests
import yaml

CONFIG_NAME = "assistant_config.yaml"


def find_config() -> Path:
    """Look for assistant_config.yaml next to this script, then in each folder above it, then where you run from."""
    here = Path(__file__).resolve().parent
    for folder in [here, *here.parents, Path.cwd()]:
        if (folder / CONFIG_NAME).exists():
            return folder / CONFIG_NAME
    return Path.cwd() / CONFIG_NAME


CONFIG_PATH = find_config()
PLACEHOLDER_KEY = "PUT-YOUR-API-KEY-HERE"

CHAT_SYSTEM_PROMPT = (
    "You are a helpful coding assistant for a university machine learning project about predictive "
    "maintenance (Python, pandas, scikit-learn, PyTorch, Docker). Give short, correct answers. "
    "If you are not sure about something, say so instead of guessing."
)
COMPLETE_SYSTEM_PROMPT = (
    "You are a code autocomplete engine. You are given code before the cursor and code after the cursor. "
    "Reply with ONLY the code that belongs at the cursor: no explanation, no markdown fences, and do not "
    "repeat the code that is already there. Keep it short and consistent with the surrounding style."
)
MAX_HISTORY_MESSAGES = 12  # keep only the most recent messages so requests stay small


def load_config(path: Path = CONFIG_PATH) -> dict:
    """Read the config file and check the key is filled in. The key is only taken from the file or an env var."""
    if not path.exists():
        sys.exit(f"Config file not found (looked for {CONFIG_NAME}): {path}\n"
                 "Copy assistant_config.example.yaml to assistant_config.yaml and fill in your API key.")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg["api_key"] = os.environ.get("ASSISTANT_API_KEY") or cfg.get("api_key")
    for field in ("endpoint", "model", "api_key"):
        if not cfg.get(field):
            sys.exit(f"'{field}' is missing in {path.name}.")
    if cfg["api_key"] == PLACEHOLDER_KEY:
        sys.exit(f"Replace the placeholder API key in {path.name} with your real key.")
    return cfg


class CodeAssistant:
    """Sends chat and autocomplete requests to the configured API endpoint."""

    def __init__(self, cfg: dict):
        self.endpoint = cfg["endpoint"]
        self.model = cfg["model"]
        self.timeout = cfg.get("timeout_seconds", 60)
        self.chat_max_tokens = cfg.get("chat_max_tokens", 1500)
        self.complete_max_tokens = cfg.get("complete_max_tokens", 600)
        self.temperature = cfg.get("temperature", 0.2)
        self.reasoning_effort = cfg.get("reasoning_effort")  # optional: low / medium / high (reasoning models only)
        self._headers = {"Authorization": f"Bearer {cfg['api_key']}", "Content-Type": "application/json"}

    def _ask(self, messages: list, max_tokens: int, temperature: float) -> str:
        body = {"model": self.model, "messages": messages, "max_tokens": max_tokens, "temperature": temperature}
        if self.reasoning_effort:
            body["reasoning_effort"] = self.reasoning_effort
        try:
            response = requests.post(self.endpoint, headers=self._headers, json=body, timeout=self.timeout)
        except requests.RequestException as err:
            raise RuntimeError(f"Could not reach the API: {type(err).__name__}") from None
        if response.status_code != 200:
            # Only the status and the server's message are shown, never the request headers (they hold the key).
            raise RuntimeError(f"API error {response.status_code}: {response.text[:300]}")
        try:
            text = (response.json()["choices"][0]["message"].get("content") or "").strip()
        except (KeyError, IndexError, ValueError, AttributeError):
            raise RuntimeError("The API answered in an unexpected format (is the endpoint OpenAI-compatible?)") from None
        if not text:
            raise RuntimeError(
                "The model sent back an empty reply. Reasoning models can use up all their tokens while thinking. "
                "In assistant_config.yaml, raise chat_max_tokens / complete_max_tokens (e.g. 2000 / 1000) "
                "or set reasoning_effort: low, then restart."
            )
        return text

    # ---------- chat ----------
    def chat(self, history: list, user_message: str) -> str:
        """Answer `user_message`. `history` (list of role/content dicts) is updated in place."""
        history.append({"role": "user", "content": user_message})
        del history[:-MAX_HISTORY_MESSAGES]
        reply = self._ask([{"role": "system", "content": CHAT_SYSTEM_PROMPT}] + history,
                          self.chat_max_tokens, self.temperature)
        history.append({"role": "assistant", "content": reply})
        return reply

    # ---------- autocomplete ----------
    @staticmethod
    def build_complete_prompt(prefix: str, suffix: str = "") -> str:
        return (f"<code_before_cursor>\n{prefix}\n</code_before_cursor>\n"
                f"<code_after_cursor>\n{suffix}\n</code_after_cursor>\n"
                "Write the code that goes at the cursor.")

    @staticmethod
    def clean_completion(text: str) -> str:
        """Remove markdown fences if the model added them anyway."""
        lines = text.strip("\n").splitlines()
        if lines and lines[0].lstrip().startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines)

    @staticmethod
    def split_at_line(text: str, line: int | None) -> tuple:
        """Cursor goes at the END of 1-based line `line`. No line = end of the file."""
        if line is None:
            return text, ""
        lines = text.splitlines(keepends=True)
        line = max(0, min(line, len(lines)))
        return "".join(lines[:line]), "".join(lines[line:])

    def complete(self, prefix: str, suffix: str = "") -> str:
        """Suggest the code that goes between `prefix` and `suffix`."""
        messages = [{"role": "system", "content": COMPLETE_SYSTEM_PROMPT},
                    {"role": "user", "content": self.build_complete_prompt(prefix, suffix)}]
        return self.clean_completion(self._ask(messages, self.complete_max_tokens, 0.0))


def complete_file(assistant: CodeAssistant, path: str, line: int | None) -> str:
    text = Path(path.strip('"')).read_text(encoding="utf-8")
    prefix, suffix = assistant.split_at_line(text, line)
    return assistant.complete(prefix, suffix)


HELP = """Type a question to chat. Commands:
  /complete <file> [line]   autocomplete at the end of that line (no line = end of file)
  /complete                 type some code yourself, finish with an empty line
  /reset                    forget the chat so far
  /help   /quit"""


def interactive(assistant: CodeAssistant) -> None:
    print("Code assistant ready.\n" + HELP)
    history = []
    while True:
        try:
            user = input("\nyou> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user:
            continue
        if user in ("/quit", "/exit"):
            break
        try:
            if user == "/help":
                print(HELP)
            elif user == "/reset":
                history.clear()
                print("Chat history cleared.")
            elif user.startswith("/complete"):
                arg = user[len("/complete"):].strip()
                if not arg:
                    print("Type your code (empty line to finish):")
                    lines = []
                    while (row := input()) != "":
                        lines.append(row)
                    suggestion = assistant.complete("\n".join(lines))
                else:
                    head, _, tail = arg.rpartition(" ")
                    line = int(tail) if head and tail.isdigit() else None
                    suggestion = complete_file(assistant, head if line is not None else arg, line)
                print("--- suggestion ---\n" + suggestion)
            else:
                print("\nassistant> " + assistant.chat(history, user))
        except (OSError, UnicodeDecodeError) as err:
            print(f"Could not read that file: {err}")
        except RuntimeError as err:
            print(f"Error: {err}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Code chatbot + autocomplete using an API endpoint.")
    sub = parser.add_subparsers(dest="mode")
    chat_p = sub.add_parser("chat", help="ask one question and print the answer")
    chat_p.add_argument("question")
    comp_p = sub.add_parser("complete", help="autocomplete code from a file")
    comp_p.add_argument("--file", required=True)
    comp_p.add_argument("--line", type=int, default=None, help="cursor at the end of this line (default: end of file)")
    args = parser.parse_args()

    assistant = CodeAssistant(load_config())
    try:
        if args.mode == "chat":
            print(assistant.chat([], args.question))
        elif args.mode == "complete":
            print(complete_file(assistant, args.file, args.line))
        else:
            interactive(assistant)
    except RuntimeError as err:
        sys.exit(f"Error: {err}")


if __name__ == "__main__":
    main()