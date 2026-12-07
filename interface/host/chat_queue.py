"""Questions for a chat loop: visitors' questions from public_server.py's queue first, the loop's own list when
nobody is waiting.

  for q in chat_queue.questions(own_questions, server=None, once=False): ...

With server=None this is exactly the loop's old behaviour (its own list, cycled forever, or once). With server set
(public_server.py's private port, e.g. http://127.0.0.1:8096), the queue is checked before every question: each
waiting visitor question is asked in turn, and one of the loop's own questions fills in whenever the queue is
empty, so the card never sits idle. The generator is resumed after each answer, so a question that arrives
mid-answer waits at most one answer.

public_server.py learns which question is being answered from the "q" event the loop posts next (the loop's
--server must be the same private port), so no change to the event format is needed.
"""
import itertools
import json
import sys
import urllib.request


def next_visitor_question(server, timeout=3.0):
    """the next queued visitor question's text, or None (empty queue, or the server is not there)"""
    try:
        with urllib.request.urlopen(server.rstrip("/") + "/queue/next", timeout=timeout) as r:
            if r.status != 200:
                return None
            item = json.loads(r.read())
    except (OSError, ValueError) as e:
        print(f"(question queue: {e})", file=sys.stderr)
        return None
    text = str(item.get("text") or "").strip()
    return text or None


def questions(own, server=None, once=False):
    own_iter = iter(own) if once else itertools.cycle(own)
    if not server:
        yield from own_iter
        return
    for q in own_iter:
        while True:
            v = next_visitor_question(server)
            if v is None:
                break
            yield v
        yield q
