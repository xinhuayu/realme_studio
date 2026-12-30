"""
Large whole numbers, written out for the voice.

A thousands separator tells a reader that 50,800 is a quantity. The normalizer
used to drop it and give the engine "50800", which the local voice read as "five
thousand eight hundred". In a test of 30 December 2026, judged by the Windows
speech recognizer, 6 of 21 such recordings were right from digits and 7 of 7 from
words. Decimals (0.001, 0.05, 1.96) and a year (2023) were right from digits every
time, so those are left as written.

The rules, for English narration:

  50,800; 50800      a quantity: "fifty thousand eight hundred". Any number with
                     separators, and any of five or more digits without them
  1,234.05           the same, then "point zero five"
  ZIP code 55455     a code, or a leading zero: one digit at a time
  1990, 350, 0.05    unchanged. Four digits without a separator may be a year

Captions show the script, so the listener still sees 50,800.
"""
from __future__ import annotations
import re

_ONES = ("zero one two three four five six seven eight nine ten eleven twelve "
         "thirteen fourteen fifteen sixteen seventeen eighteen nineteen").split()
_TENS = "- - twenty thirty forty fifty sixty seventy eighty ninety".split()
_SCALES = ((10**12, "trillion"), (10**9, "billion"), (10**6, "million"),
           (1000, "thousand"), (100, "hundred"))
#: Beyond hundreds of trillions nobody says a number as a quantity.
_LARGEST = 10**15

_NUMBER = re.compile(
    r"(?<![\w.,])(?<![A-Za-z]-)"
    r"(?P<whole>\d{1,3}(?:,\d{3})+|\d{5,})(?P<frac>\.\d+)?"
    r"(?!\w|[.,]\d)")
#: Words after which digits name something instead of counting it.
_LABEL = (
    r"(?:\b(?:zip(?:\s+code)?|post(?:al\s+)?code|code|pin|pmid|pmcid|ids?)"
    r"|\b(?:grant|award|protocol|case|account|order|phone|registration|study|irb)"
    r"\s+(?:number|no\.?))(?:\s+is)?\s*(?::\s*)?")
_CODE = re.compile(_LABEL + r"$", re.I)
_IDENTIFIER = re.compile(_LABEL + r"\d{5,}(?!\w|[.,]\d)", re.I)
#: Chinese, Japanese and Korean writing: the number belongs to that language.
_CJK = re.compile("[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")


def identifier_spans(text: str) -> list[tuple[int, int]]:
    """Keep the label and digits together until speech preparation."""
    return [m.span() for m in _IDENTIFIER.finditer(text)]


def cardinal(n: int) -> str:
    """50800 -> "fifty thousand eight hundred"."""
    if n < 20:
        return _ONES[n]
    if n < 100:
        return _TENS[n // 10] + (f" {_ONES[n % 10]}" if n % 10 else "")
    for size, name in _SCALES:
        if n >= size:
            rest = f" {cardinal(n % size)}" if n % size else ""
            return f"{cardinal(n // size)} {name}{rest}"
    raise ValueError(n)


def digit_by_digit(digits: str) -> str:
    return " ".join(_ONES[int(d)] for d in digits)


def speak_large_numbers(text: str, language: str | None = None) -> tuple[str, list]:
    """(text with large numbers in words, [(written, said)]). English only."""
    if (language or "en").split("-")[0].lower() != "en" or _CJK.search(text):
        return text, []
    changes = []

    def say(m):
        whole, frac = m.group("whole"), m.group("frac") or ""
        digits = whole.replace(",", "")
        code = "," not in whole and (digits[0] == "0"
                                     or bool(_CODE.search(text[:m.start()])))
        said = (digit_by_digit(digits) if code or int(digits) >= _LARGEST
                else cardinal(int(digits)))
        if frac:
            said += " point " + digit_by_digit(frac[1:])
        changes.append((m.group(0), said))
        return said

    return _NUMBER.sub(say, text), changes
