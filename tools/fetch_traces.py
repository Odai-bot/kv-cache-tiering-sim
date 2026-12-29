"""Download the public Mooncake traces and convert them to the simulator's text format."""
import json
import pathlib
import urllib.request

URL = ("https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/"
       "FAST25-release/traces/{}_trace.jsonl")
DATA = pathlib.Path(__file__).resolve().parent.parent / "data"


def convert(lines):
    """Mooncake JSON lines -> 'arrival_seconds input_tokens block_id ...'"""
    for line in lines:
        r = json.loads(line)
        yield f"{r['timestamp'] / 1000} {r['input_length']} {' '.join(map(str, r['hash_ids']))}\n"


def main():
    DATA.mkdir(exist_ok=True)
    for name in ("conversation", "toolagent"):
        with urllib.request.urlopen(URL.format(name)) as resp:
            text = resp.read().decode()
        out = DATA / f"{name}.txt"
        out.write_text("".join(convert(text.splitlines())))
        print(f"{out}: {len(text.splitlines())} requests")


if __name__ == "__main__":
    main()
