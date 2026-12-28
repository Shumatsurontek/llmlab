"""What a person's words become in a search of Hugging Face, which only compares words with names of datasets.

Fewer words, English words, and the language as a filter. Lists in this file, no model and no paid call."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

MOST_TERMS = 3
MOST_SEARCHES = 3 * MOST_TERMS
FILLERS = frozenset(
    [
        "a",
        "an",
        "and",
        "avec",
        "d",
        "data",
        "dataset",
        "datasets",
        "de",
        "des",
        "du",
        "en",
        "et",
        "for",
        "from",
        "its",
        "in",
        "jeu",
        "jeux",
        "donnees",
        "l",
        "la",
        "le",
        "les",
        "my",
        "of",
        "on",
        "pour",
        "sur",
        "the",
        "to",
        "un",
        "une",
        "with",
    ]
)
GOALS = {
    "sort": "sort sorts sorting classify classifies classifying categorize route label "
    "trier trie classer classe ranger",
    "extract": "extract extracts extracting extraire extrait",
    "answer": "answer answers answering repondre repond",
    "call tools": "call calls calling appeler appelle",
    "write": "write writes writing rewrite correct summarize ecrire ecrit rediger corriger resumer",
}
GOAL_OF = {verb: goal for goal, verbs in GOALS.items() for verb in verbs.split()}
LINKS = frozenset(
    [
        "as",
        "at",
        "by",
        "from",
        "into",
        "is",
        "par",
        "selon",
        "mes",
        "mon",
        "ma",
        "our",
        "nos",
        "that",
        "what",
        "reason",
        "reasons",
        "motif",
        "motifs",
        "topic",
        "type",
        "types",
        "category",
        "categorie",
        "sujet",
    ]
)
SUBJECT_OF = {
    "correct": "grammar",
    "corriger": "grammar",
    "summarize": "summarization",
    "resumer": "summarization",
}
NEVER_ALONE = frozenset(
    [
        "assistant",
        "classification",
        "commands",
        "customer",
        "detection",
        "home",
        "messages",
        "names",
        "question",
        "questions",
        "requests",
        "sentences",
        "service",
        "support",
        "text",
        "texts",
        "voice",
    ]
)
IN_ENGLISH = {
    "actualites": "news",
    "avis": "reviews",
    "banque": "banking",
    "blagues": "jokes",
    "client": "customer",
    "clients": "customer",
    "commandes": "commands",
    "courriel": "email",
    "courriels": "email",
    "demande": "requests",
    "demandes": "requests",
    "droit": "legal",
    "emails": "email",
    "facture": "invoice",
    "factures": "invoice",
    "invoices": "invoice",
    "intention": "intent",
    "intentions": "intent",
    "intents": "intent",
    "juridique": "legal",
    "mathematiques": "math",
    "noms": "names",
    "medicale": "medical",
    "plaintes": "complaints",
    "phrases": "sentences",
    "recettes": "recipes",
    "reclamation": "complaints",
    "reclamations": "complaints",
    "reponses": "answers",
    "request": "requests",
    "requete": "requests",
    "requetes": "requests",
    "resume": "summarization",
    "resumes": "summarization",
    "sante": "medical",
    "textes": "texts",
    "traduction": "translation",
    "vocal": "voice",
    "vocale": "voice",
    "vocales": "voice",
    "vocaux": "voice",
}
ALIKE = (
    (("voice", "assistant"), ("intent", "home assistant")),
    (("virtual", "assistant"), ("intent", "home assistant")),
    (("customer", "support"), ("customer service",)),
    (("customer", "service"), ("customer support",)),
)
SPOKEN = {
    "allemand": "de",
    "anglais": "en",
    "arabe": "ar",
    "chinois": "zh",
    "coreen": "ko",
    "espagnol": "es",
    "francais": "fr",
    "francaise": "fr",
    "italien": "it",
    "japonais": "ja",
    "neerlandais": "nl",
    "polonais": "pl",
    "portugais": "pt",
    "russe": "ru",
    "turc": "tr",
}


@dataclass(frozen=True, kw_only=True)
class Wanted:
    """`terms` go from the closest to what was typed to the widest. `language` is a two-letter code, or empty.
    `apart` holds the words to try one by one when too little is found. `goal` is what a first verb asks
    for: names of datasets hold subjects, not verbs."""

    terms: tuple[str, ...]
    apart: tuple[str, ...]
    language: str
    goal: str = ""


def _plain(text: str) -> str:
    letters = unicodedata.normalize("NFKD", text.casefold())
    return "".join(letter for letter in letters if not unicodedata.combining(letter))


def read(text: str, languages: dict[str, str]) -> Wanted:
    named = SPOKEN | {_plain(name): code for code, name in languages.items()}
    words = re.findall(r"[\w.+]+", _plain(text))
    language = next((named[word] for word in words if word in named), "")
    goal = GOAL_OF.get(words[0], "") if words else ""
    left = [word for word in words[1:] if word not in LINKS] if goal else words
    kept = [IN_ENGLISH.get(word, word) for word in left if word not in named and word not in FILLERS]
    kept += [SUBJECT_OF[words[0]]] if goal and words[0] in SUBJECT_OF else []
    alike = [term for needed, terms in ALIKE if set(needed) <= set(kept) for term in terms]
    alone = [word for word in kept if word not in NEVER_ALONE]
    terms = [" ".join(kept), *alike, *([" ".join(alone)] if alone else [])]
    found = tuple(dict.fromkeys(term for term in terms if term))
    return Wanted(
        terms=found[:MOST_TERMS],
        apart=tuple(word for word in dict.fromkeys(alone) if word not in found)[:MOST_TERMS],
        language=language,
        goal=goal,
    )
