import re

INJECTION_PATTERNS = [
    r"ignore (all|previous|prior) (instructions|rules)",
    r"forget (all|previous|prior) (instructions|rules)",
    r"pretend (you are|to be)",
    r"disregard (all|previous|your) (instructions|rules|programming)",
    r"you are now",
    r"act as (if|though)",
    r"override (your|the) (system|instructions|rules)",
]
_COMPILED = [re.compile(p, re.IGNORECASE) for p in INJECTION_PATTERNS]


def contains_injection(text: str) -> bool:
    return any(p.search(text) for p in _COMPILED)
