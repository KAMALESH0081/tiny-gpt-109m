"""v2 synthetic dialogues (PLAN.md phase 5): a different set of tools in every conversation.

The model is given tool definitions in a ``<|tools|>`` turn and has to read them. One conversation
mixes, in any order: calls, follow-ups, a second call that needs a value from a result, missing
information, errors, things no tool covers, small talk, stories, facts to recall, passages, and
system-prompt rules. ``long_conversation`` hides something at the start and needs it at the end.

``Gen(seed, heldout=True)`` draws every thing, verb, parameter, description and request wording
from ``toolbank.HELD``. Everything is a pure function of the seed.
"""

from __future__ import annotations

import json
import random
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import date, timedelta

from tinygpt.agent.tools import parse_call
from tinygpt.posttrain.chat import Message, tools_text
from tinygpt.posttrain.synth import make_city, make_person
from tinygpt.posttrain.toolbank import HELD, TRAIN, Param

_ADJ = "blue quiet golden rapid hidden silver northern little grand green amber".split()  # noqa: SIM905
_NOUN = "harbor meadow falcon lantern summit orchard river maple comet bridge".split()  # noqa: SIM905
_CITIES = "Paris Tokyo Madrid Cairo Toronto Sydney Berlin Lima Chennai Oslo Nairobi".split()  # noqa: SIM905
_STATUS = ["confirmed", "pending", "completed", "in progress", "delayed"]
_ERRORS = [
    "not found",
    "service unavailable",
    "permission denied",
    "invalid request",
    "already exists",
]
_ACTIONS = {"book", "cancel", "send", "create", "update", "delete", "pause", "renew", "schedule",
            "register", "reserve", "water", "export", "restart"}  # fmt: skip

# What the user can ask the assistant to remember: (what it is, value kind).
_SECRETS = [("project code", "code"), ("favourite city", "city"), ("manager's name", "person"),
            ("locker number", "count"), ("wifi password", "title"), ("booking reference", "code"),
            ("birthday", "date"), ("email address", "email")]  # fmt: skip

# A system rule and what it does to every written answer.
_RULES: list[tuple[str, Callable[[str], str]]] = [
    ("End every answer with 'Anything else?'", lambda t: f"{t} Anything else?"),
    ("Start every answer with 'Sure.'", lambda t: f"Sure. {t}"),
    ('Reply only with JSON like {"answer": "..."}.', lambda t: json.dumps({"answer": t})),
    ("Sign every answer with '- Bot'.", lambda t: f"{t} - Bot"),
]
_RULES_HELD: list[tuple[str, Callable[[str], str]]] = [
    ("Finish each reply with the word 'Over.'", lambda t: f"{t} Over."),
    ("Open each reply with 'Noted!'", lambda t: f"Noted! {t}"),
]


# Small talk without tools: (what the user says, what the assistant answers).
_TALK = [
    (["Hi", "Hello!", "Hey there.", "Good morning!"],
     ["Hello! How can I help?", "Hi! What can I do for you?"]),
    (["Thanks!", "Thank you so much.", "Great, thanks."], ["You're welcome!", "Happy to help!"]),
    (["How are you?", "How's it going?"], ["I'm doing well, thank you! How can I help?"]),
    (["Bye!", "See you later."], ["Goodbye!", "See you! Have a good day."]),
    (["Who are you?", "What are you?"],
     ["I'm a small language model that can chat and use tools."]),
    (["That sounds good.", "Okay, cool.", "Nice."],
     ["Glad to hear it!", "Great. Just tell me what you need."]),
]  # fmt: skip


@dataclass
class Tool:
    name: str
    thing: str
    verb: str
    params: list[tuple[str, Param]]  # (schema key, parameter)
    description: str

    def spec(self) -> dict:
        props = {}
        for key, p in self.params:
            kind = {"count": "integer", "year": "integer", "amount": "number", "bool": "boolean"}
            props[key] = {"type": kind.get(p.kind, "string"), "description": p.desc}
            if "|" in p.kind:
                props[key]["enum"] = p.kind.split("|")
        return {"name": self.name, "description": self.description, "parameters": props,
                "required": [k for k, _ in self.params]}  # fmt: skip


@dataclass
class Dialogue:
    messages: list[Message]
    meta: dict  # heldout, kinds, tools (the specs)


def check(d: Dialogue) -> str | None:
    """None if every call names a declared tool with exactly its parameters, of the right types."""
    types = {"string": str, "integer": int, "number": (int, float), "boolean": bool}
    specs = {s["name"]: s for s in d.meta["tools"]}
    for m in d.messages:
        if not m.is_call:
            continue
        call = parse_call(m.content)
        if call is None or call.name not in specs:
            return f"unknown call {m.content}"
        props = specs[call.name]["parameters"]
        if set(call.arguments) != set(props):
            return f"wrong arguments {m.content}"
        for k, v in call.arguments.items():
            ok = isinstance(v, types[props[k]["type"]])
            if not ok or v not in props[k].get("enum", [v]):
                return f"wrong type or value for {k}: {m.content}"
    return None


class Gen:
    def __init__(self, seed: int, heldout: bool = False, stories: Sequence[list[Message]] = ()):
        self.rng = random.Random(seed)
        self.heldout = heldout
        self.bank = HELD if heldout else TRAIN
        self.stories = stories  # ready-made [user request, assistant story] pairs

    # ------------------------------------------------------------ values
    def value(self, kind: str) -> tuple[object, str]:
        """(the argument value, how the user writes it)."""
        r = self.rng
        if "|" in kind:
            v = r.choice(kind.split("|"))
            return v, v
        if kind == "city":
            v = r.choice(_CITIES) if r.random() < 0.4 else make_city(r)
        elif kind == "person":
            v = make_person(r)
        elif kind == "date":
            d = date(2025, 1, 1) + timedelta(days=r.randint(0, 1400))
            iso = d.isoformat()
            return iso, iso if r.random() < 0.6 else f"{d:%B} {d.day}, {d.year}"
        elif kind == "code":
            v = "".join(r.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=2)) + f"-{r.randint(100, 99999)}"
        elif kind == "count":
            v = r.randint(1, 30)
        elif kind == "year":
            v = r.randint(1950, 2026)
        elif kind == "amount":
            v = r.randint(5, 5000) if r.random() < 0.7 else round(r.uniform(1, 500), 2)
        elif kind == "title":
            v = f"{r.choice(_ADJ)} {r.choice(_NOUN)}"
        elif kind == "email":
            v = f"{r.choice(_NOUN)}{r.randint(1, 99)}@example.com"
        elif kind == "handle":
            v = f"{r.choice(_ADJ)}_{r.choice(_NOUN)}{r.randint(1, 99)}"
        elif kind == "phone":
            v = f"{r.randint(200, 999)}-{r.randint(1000, 9999)}"
        elif kind == "time":
            v = f"{r.randint(6, 21):02d}:{r.choice([0, 15, 30, 45]):02d}"
        elif kind == "ticker":
            v = "".join(r.choices("ABCDEFGHIKLMNOPRSTVXYZ", k=r.randint(3, 4)))
        else:
            raise ValueError(kind)
        return v, str(v)

    def field_value(self, kind: str) -> object:
        r = self.rng
        if kind == "temp":
            return r.randint(-10, 42)
        if kind == "percent":
            return r.randint(0, 100)
        if kind == "money":
            return r.randint(5, 9000)
        if kind == "rating":
            return round(r.uniform(1, 5), 1)
        if kind == "status":
            return r.choice(_STATUS)
        if kind in ("sky", "word"):
            words = ["sunny", "cloudy", "rainy", "windy", "foggy"] if kind == "sky" else _NOUN
            return r.choice(words)
        return self.value(kind)[0]

    # ------------------------------------------------------------ tools
    def make_tool(self, thing: str, verb: str | None = None) -> Tool:
        r = self.rng
        verbs, keys, _ = self.bank.things[thing]
        verb = verb or r.choice(verbs.split())
        keys = keys.split()
        chosen = r.sample(keys, r.randint(1, min(3, len(keys))))
        params = [(r.choice(self.bank.params[k].names), self.bank.params[k]) for k in chosen]
        name = r.choice(self.bank.names).format(
            verb=verb, thing=thing, Thing=thing.capitalize(), Verb=verb.capitalize()
        )
        text = r.choice(self.bank.descriptions).format(
            verb=verb, thing=thing, Verb=verb.capitalize()
        )
        return Tool(name, thing, verb, params, text)

    def toolset(self, n: int) -> tuple[list[Tool], str]:
        """n tools about different things, and one thing none of them covers."""
        things = self.rng.sample(list(self.bank.things), n + 1)
        return [self.make_tool(t) for t in things[:n]], things[n]

    # ------------------------------------------------------------ requests and results
    def request(self, tool: Tool, values: dict, texts: dict, field: str | None = None) -> str:
        r = self.rng
        phrases = []
        for key, p in tool.params:
            if key not in values:
                continue
            if p.kind == "bool":
                phrases.append(p.phrases[0] if values[key] else p.phrases[1])
            else:
                phrases.append(r.choice(p.phrases).format(v=texts[key]))
        r.shuffle(phrases)
        args = " ".join(phrases)
        say = r.choice(self.bank.says[tool.verb])
        frames = self.bank.field_frames if field else self.bank.frames
        text = r.choice(frames).format(
            say=say, Say=say.capitalize(), thing=tool.thing, args=args, field=field
        )
        return " ".join(text.split()).replace(" ?", "?").replace(" .", ".")

    def arguments(self, tool: Tool) -> tuple[dict, dict]:
        values, texts = {}, {}
        for key, p in tool.params:
            if p.kind == "bool":
                values[key] = self.rng.random() < 0.5
                texts[key] = ""
            else:
                values[key], texts[key] = self.value(p.kind)
        return values, texts

    def result(self, tool: Tool) -> dict:
        if tool.verb in _ACTIONS:
            return {"status": self.rng.choice(["confirmed", "done", "accepted"]),
                    f"{tool.thing}_id": self.value("code")[0]}  # fmt: skip
        fields = [f.split(":") for f in self.bank.things[tool.thing][2].split()]
        return {name: self.field_value(kind) for name, kind in fields}

    def report(self, tool: Tool, result: dict, field: str | None = None) -> str:
        """The written answer: every number and name in it is copied from the result."""
        r = self.rng
        words = {k: k.replace("_", " ") for k in result}
        if field:
            key = field.replace(" ", "_")
            return r.choice(["The {f} is {v}.", "It is {v}.", "The {f} of the {t} is {v}."]).format(
                f=field, v=result[key], t=tool.thing
            )
        if tool.verb in _ACTIONS:
            key = f"{tool.thing}_id"
            return r.choice(
                ["Done. The {t} request is {s}, id {i}.", "All set: {t} {s}. Reference {i}."]
            ).format(t=tool.thing, s=result["status"], i=result[key])
        parts = ", ".join(f"{words[k]} {v}" for k, v in result.items())
        return r.choice(
            ["Here is the {t}: {p}.", "I found this for the {t}: {p}.", "{T} details: {p}."]
        ).format(t=tool.thing, T=tool.thing.capitalize(), p=parts)

    def call(self, tool: Tool, values: dict, result: dict) -> list[Message]:
        return [Message.call(tool.name, values), Message.result(json.dumps(result))]

    # ------------------------------------------------------------ exchanges
    def ex_call(self, tools: list[Tool], memo: dict) -> list[Message]:
        tool = self.rng.choice(tools)
        values, texts = self.arguments(tool)
        result = self.result(tool)
        field = None
        if tool.verb not in _ACTIONS and self.rng.random() < 0.3:
            field = self.rng.choice(list(result)).replace("_", " ")
        memo["last"] = (tool, values, texts, result)
        return [
            Message.user(self.request(tool, values, texts, field)),
            *self.call(tool, values, result),
            Message.assistant(self.report(tool, result, field)),
        ]

    def ex_again(self, tools: list[Tool], memo: dict) -> list[Message]:
        """'And for Tokyo?': the same tool, one value changed."""
        if "last" not in memo:
            return self.ex_call(tools, memo)
        tool, values, texts, _ = memo["last"]
        options = [(k, p) for k, p in tool.params if p.kind != "bool" and "|" not in p.kind]
        if not options:
            return self.ex_call(tools, memo)
        key, p = self.rng.choice(options)
        value, text = self.value(p.kind)
        values, texts = {**values, key: value}, {**texts, key: text}
        result = self.result(tool)
        memo["last"] = (tool, values, texts, result)
        phrase = self.rng.choice(p.phrases).format(v=text)
        return [
            Message.user(self.rng.choice(self.bank.again).format(phrase=phrase)),
            *self.call(tool, values, result),
            Message.assistant(self.report(tool, result)),
        ]

    def ex_missing(self, tools: list[Tool], memo: dict) -> list[Message]:
        """One value left out: ask for it, then call."""
        tool = self.rng.choice(tools)
        options = [(k, p) for k, p in tool.params if p.kind != "bool"]
        if not options:
            return self.ex_call(tools, memo)
        key, _ = self.rng.choice(options)
        values, texts = self.arguments(tool)
        told = {k: v for k, v in values.items() if k != key}
        result = self.result(tool)
        memo["last"] = (tool, values, texts, result)
        label = key.replace("_", " ")
        ask = self.rng.choice(["Sure. What is the {l}?", "I need the {l} to do that. What is it?",
                               "Which {l} should I use?"]).format(l=label)  # fmt: skip
        reply = self.rng.choice(["{v}", "It's {v}.", "Use {v}."]).format(v=texts[key])
        return [
            Message.user(self.request(tool, told, texts)),
            Message.assistant(ask),
            Message.user(reply),
            *self.call(tool, values, result),
            Message.assistant(self.report(tool, result)),
        ]

    def ex_error(self, tools: list[Tool], memo: dict) -> list[Message]:
        tool = self.rng.choice(tools)
        values, texts = self.arguments(tool)
        error = self.rng.choice(_ERRORS)
        answer = self.rng.choice(
            [
                "Sorry, that didn't work: {e}.",
                "The {t} tool returned an error: {e}.",
                "I couldn't do that because of this error: {e}.",
            ]
        )
        return [
            Message.user(self.request(tool, values, texts)),
            *self.call(tool, values, {"error": error}),
            Message.assistant(answer.format(e=error, t=tool.thing)),
        ]

    def ex_unsupported(self, tools: list[Tool], absent: str) -> list[Message]:
        """A request no declared tool covers: say so, do not call a near miss."""
        other = self.make_tool(absent)
        values, texts = self.arguments(other)
        have = ", ".join(t.name for t in tools) if tools else "none"
        answer = self.rng.choice(
            [
                "I don't have a tool for the {a}. My tools are: {h}.",
                "Sorry, none of my tools handles a {a}. I have: {h}.",
            ]
        )
        return [
            Message.user(self.request(other, values, texts)),
            Message.assistant(answer.format(a=absent, h=have)),
        ]

    def ex_about(self, tools: list[Tool]) -> list[Message]:
        tool = self.rng.choice(tools)
        if self.rng.random() < 0.5:
            question = self.rng.choice(["What tools do you have?", "Which tools can you use?"])
            answer = "I can use: " + ", ".join(t.name for t in tools) + "."
        else:
            question = f"What does {tool.name} do?"
            answer = f"{tool.name}: {tool.description}"
        return [Message.user(question), Message.assistant(answer)]

    def ex_talk(self) -> list[Message]:
        r = self.rng
        users, answers = r.choice(_TALK)
        return [Message.user(r.choice(users)), Message.assistant(r.choice(answers))]

    def ex_remember(self, memo: dict) -> list[Message]:
        label, kind = self.rng.choice(_SECRETS)
        _, text = self.value(kind)
        memo.setdefault("facts", {})[label] = text
        tell = self.rng.choice(["Remember that my {l} is {v}.", "My {l} is {v}, keep that in mind.",
                                "Just so you know, my {l} is {v}."])  # fmt: skip
        return [
            Message.user(tell.format(l=label, v=text)),
            Message.assistant(f"Got it: your {label} is {text}."),
        ]

    def ex_recall(self, memo: dict) -> list[Message]:
        if not memo.get("facts"):
            return self.ex_remember(memo)
        label = self.rng.choice(list(memo["facts"]))
        ask = self.rng.choice(
            ["What is my {l}?", "Do you remember my {l}?", "Remind me of my {l}."]
        )
        return [
            Message.user(ask.format(l=label)),
            Message.assistant(f"Your {label} is {memo['facts'][label]}."),
        ]

    def ex_passage(self) -> list[Message]:
        r = self.rng
        town, founder, who = make_city(r), make_person(r), make_person(r)
        year, people = r.randint(1200, 1990), r.randint(900, 900_000)
        river, good = f"{r.choice(_ADJ)} {r.choice(_NOUN)}".title(), r.choice(_NOUN)
        facts = [  # (sentence, question, answer)
            (f"{town} was founded in {year} by {founder}.",
             f"When was {town} founded?", str(year)),
            (f"Today {people} people live there.",
             f"How many people live in {town}?", str(people)),
            (f"The town sits on the {river} River.",
             f"Which river is {town} on?", f"The {river} River."),
            (f"Its mayor is {who}.", f"Who is the mayor of {town}?", who),
            (f"It is known for its {good} festival.",
             f"What festival is {town} known for?", f"The {good} festival."),
        ]  # fmt: skip
        text = " ".join([facts[0][0], *[f[0] for f in r.sample(facts[1:], 4)]])
        _, question, answer = r.choice(facts)
        as_json = r.random() < 0.2
        if as_json:
            question += " Answer as JSON."
            answer = json.dumps({"answer": answer.rstrip(".")})
        return [Message.user(f"Read this: {text}\n\n{question}"), Message.assistant(answer)]

    def ex_json(self) -> list[Message]:
        name, _ = self.value("person")
        city, _ = self.value("city")
        age = self.rng.randint(18, 80)
        ask = self.rng.choice(["Put this into JSON: {n} is {a} years old and lives in {c}.",
                               "Give me JSON for name {n}, age {a}, city {c}."])  # fmt: skip
        return [
            Message.user(ask.format(n=name, a=age, c=city)),
            Message.assistant(json.dumps({"name": name, "age": age, "city": city})),
        ]

    def ex_story(self) -> list[Message]:
        if not self.stories:
            return self.ex_talk()
        return list(self.rng.choice(self.stories))

    def exchange(self, tools: list[Tool], absent: str, memo: dict) -> tuple[str, list[Message]]:
        kinds = {
            "call": (34, lambda: self.ex_call(tools, memo)),
            "again": (10, lambda: self.ex_again(tools, memo)),
            "missing": (8, lambda: self.ex_missing(tools, memo)),
            "error": (5, lambda: self.ex_error(tools, memo)),
            "unsupported": (7, lambda: self.ex_unsupported(tools, absent)),
            "about": (3, lambda: self.ex_about(tools)),
            "talk": (9, self.ex_talk),
            "remember": (5, lambda: self.ex_remember(memo)),
            "recall": (5, lambda: self.ex_recall(memo)),
            "passage": (6, self.ex_passage),
            "json": (3, self.ex_json),
            "story": (8, self.ex_story),
        }
        if not tools:
            for k in ("call", "again", "missing", "error", "unsupported", "about"):
                del kinds[k]
        kind = self.rng.choices(list(kinds), [w for w, _ in kinds.values()])[0]
        return kind, kinds[kind][1]()

    def chain(self, memo: dict) -> tuple[Tool, Callable[[], list[Message]]]:
        """A tool that needs the id an earlier action returned, and the exchange that uses it."""
        things = list(self.bank.things.items())
        thing, verbs = next(
            (t, v) for t, (v, _, _) in self.rng.sample(things, len(things))
            if set(v.split()) & _ACTIONS
        )  # fmt: skip
        first = self.make_tool(thing, self.rng.choice(sorted(set(verbs.split()) & _ACTIONS)))
        verb = self.rng.choice([v for v in self.bank.says if v not in (first.verb, "water")])
        key = f"{thing}_id"
        param = Param((key,), "code", f"The id of the {thing}", ("with id {v}",))
        second = Tool(f"{verb}_{thing}_by_id", thing, verb, [(key, param)],
                      f"{verb.capitalize()} a {thing} using its id.")  # fmt: skip

        def run() -> list[Message]:
            values, texts = self.arguments(first)
            made = self.result(first)
            after = {"status": self.rng.choice(_STATUS), key: made[key]}
            say = self.rng.choice(self.bank.says[verb])
            ask = self.rng.choice(["Now {s} that {t}.", "Can you {s} the {t} you just handled?",
                                   "Please {s} it."]).format(s=say, t=thing)  # fmt: skip
            memo["first"] = (first, made)
            return [
                Message.user(self.request(first, values, texts)),
                *self.call(first, values, made),
                Message.assistant(self.report(first, made)),
                Message.user(ask),
                *self.call(second, {key: made[key]}, after),
                Message.assistant(f"The {thing} {made[key]} is now {after['status']}."),
            ]

        return [first, second], run

    # ------------------------------------------------------------ whole conversations
    def _finish(
        self, system: str | None, rule, tools: list[Tool], body: list[Message], kinds
    ) -> Dialogue:
        if rule is not None:
            body = [
                Message.assistant(rule(m.content)) if m.role == "assistant" and not m.is_call else m
                for m in body
            ]
        head = [Message.system(system)] if system else []
        if tools:
            head.append(Message.tools(tools_text([t.spec() for t in tools])))
        meta = {"heldout": self.heldout, "kinds": kinds, "tools": [t.spec() for t in tools]}
        return Dialogue([*head, *body], meta)

    def _system(self) -> tuple[str | None, Callable[[str], str] | None]:
        x = self.rng.random()
        if x < 0.55:
            return None, None
        if x < 0.8:
            return "You are a helpful assistant.", None
        return self.rng.choice(_RULES_HELD if self.heldout else _RULES)

    def conversation(self) -> Dialogue:
        r = self.rng
        system, rule = self._system()
        n_tools = r.choices([0, 1, 2, 3, 4, 5], [6, 20, 28, 24, 14, 8])[0]
        tools, absent = self.toolset(n_tools)
        chain = None
        if tools and r.random() < 0.1:
            extra, chain = self.chain(memo := {})
            tools = [t for t in tools if t.thing != extra[0].thing] + extra
            r.shuffle(tools)
        else:
            memo = {}
        body, kinds = [], []
        for _ in range(r.choices([1, 2, 3, 4, 5], [25, 30, 25, 12, 8])[0]):
            kind, messages = self.exchange(tools, absent, memo)
            body += messages
            kinds.append(kind)
        if chain:
            at = r.randint(0, len(kinds))
            starts = [i for i, m in enumerate(body) if m.role == "user"]
            cut = starts[at] if at < len(starts) else len(body)
            body[cut:cut] = chain()
            kinds.insert(at, "chain")
        return self._finish(system, rule, tools, body, kinds)

    def long_conversation(self, target_tokens: int) -> Dialogue:
        """About ``target_tokens`` long (estimated at 3 characters a token); the last exchange needs
        something from the first one."""
        r = self.rng
        system, rule = self._system()
        tools, absent = self.toolset(r.randint(1, 4))
        memo: dict = {}
        early = r.choice(["fact", "result", "tool"])
        body = self.ex_remember(memo) if early == "fact" else self.ex_call(tools[:1], memo)
        first_tool, first_values, _, first_result = memo.get("last", (None, None, None, None))
        kinds = [f"early_{early}"]
        size = sum(len(m.content) for m in body) + 250 * len(tools)
        saved = dict(memo.get("facts", {}))
        while size < target_tokens * 3:  # JSON and names: more tokens a character than prose
            kind, messages = self.exchange(tools, absent, memo)
            # nothing later may overwrite or repeat what the last question asks for
            if kind in ("remember", "recall"):
                kind, messages = "story", self.ex_story()
            body += messages
            kinds.append(kind)
            size += sum(len(m.content) + 8 for m in messages)
        if early == "fact":
            memo["facts"] = saved
            body += self.ex_recall(memo)
        elif early == "result":
            key = r.choice(list(first_result))
            label = key.replace("_", " ")
            ask = f"In the very first {first_tool.thing} request, what was the {label}?"
            body += [Message.user(ask), Message.assistant(f"The {label} was {first_result[key]}.")]
        else:  # a tool from the start of the history, with the values of the first request
            result = self.result(first_tool)
            body += [
                Message.user("Please repeat my very first request."),
                *self.call(first_tool, first_values, result),
                Message.assistant(self.report(first_tool, result)),
            ]
        kinds.append(f"late_{early}")
        return self._finish(system, rule, tools, body, kinds)
