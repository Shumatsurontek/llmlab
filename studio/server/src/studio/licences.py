"""What the usual licences of datasets allow, in one plain sentence each. A help to choose, not legal advice.

Any licence that is not in this list is only named, with a link to where it can be read.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace

COMMERCIAL, NOT_COMMERCIAL, NONE, OWN = (
    "Commercial use allowed",
    "Not commercial",
    "No licence",
    "Its own terms",
)
FREE = "Any use is allowed, commercial included."
KEEP_NOTICE = "Keep its notice if you share the data."
NOT_SOLD = "Commercial use isn't allowed. You can try it, but not sell what you make with it."
SAME = "Name the source, and keep the same licence if you share the data."
CREATIVE = "https://creativecommons.org"


@dataclass(frozen=True, kw_only=True)
class Licence:
    """`care` marks what a person should think about before the import. `original` names the licence of the
    dataset that this one copies, only when it is known and isn't the same."""

    name: str
    short: str
    line: str
    link: str
    care: bool = False
    original: str = ""
    original_link: str = ""

    def as_dict(self) -> dict:
        return asdict(self)


def _creative(name: str, path: str, short: str, line: str) -> Licence:
    link = f"{CREATIVE}/licenses/{path}/"
    return Licence(name=name, short=short, line=line, link=link, care=short == NOT_COMMERCIAL)


KNOWN = {
    "mit": Licence(
        name="MIT", short=COMMERCIAL, line=f"{FREE} {KEEP_NOTICE}", link="https://opensource.org/license/mit"
    ),
    "apache-2.0": Licence(
        name="Apache 2.0",
        short=COMMERCIAL,
        line=f"{FREE} {KEEP_NOTICE}",
        link="https://www.apache.org/licenses/LICENSE-2.0",
    ),
    "cc0-1.0": Licence(
        name="CC0 1.0", short=COMMERCIAL, line=FREE, link=f"{CREATIVE}/publicdomain/zero/1.0/"
    ),
    "cdla-sharing-1.0": Licence(
        name="CDLA Sharing 1.0",
        short=COMMERCIAL,
        line="Commercial use is allowed. If you share the data, keep the same licence.",
        link="https://cdla.dev/sharing-1-0/",
    ),
    "cdla-permissive-2.0": Licence(
        name="CDLA Permissive 2.0",
        short=COMMERCIAL,
        line=f"{FREE} Keep its text if you share the data.",
        link="https://cdla.dev/permissive-2-0/",
    ),
    **{
        f"cc-by-{version}": _creative(
            f"CC BY {version}",
            f"by/{version}",
            COMMERCIAL,
            "Any use is allowed, commercial included, if you name the source.",
        )
        for version in ("3.0", "4.0")
    },
    **{
        f"cc-by-sa-{version}": _creative(
            f"CC BY-SA {version}", f"by-sa/{version}", COMMERCIAL, f"Commercial use is allowed. {SAME}"
        )
        for version in ("3.0", "4.0")
    },
    **{
        f"cc-by-nc-{version}": _creative(
            f"CC BY-NC {version}", f"by-nc/{version}", NOT_COMMERCIAL, f"{NOT_SOLD} Name the source."
        )
        for version in ("3.0", "4.0")
    },
    **{
        f"cc-by-nc-sa-{version}": _creative(
            f"CC BY-NC-SA {version}", f"by-nc-sa/{version}", NOT_COMMERCIAL, f"{NOT_SOLD} {SAME}"
        )
        for version in ("3.0", "4.0")
    },
    "cc-by-nc-nd-4.0": _creative(
        "CC BY-NC-ND 4.0",
        "by-nc-nd/4.0",
        NOT_COMMERCIAL,
        f"{NOT_SOLD} Name the source, and don't share a changed copy of the data.",
    ),
}


def read(tag: str, page: str) -> Licence:
    """`tag` as Hugging Face writes it, and `page` where the dataset says more."""
    if tag in KNOWN:
        return KNOWN[tag]
    if tag in ("", "unknown"):
        line = "Its author gives no licence, so nothing says you may use it. Ask them first."
        return Licence(name="", short=NONE, line=line, link=page, care=True)
    name = "Another licence" if tag == "other" else tag
    return Licence(name=name, short=OWN, line="Read its licence before you use it.", link=page, care=True)


ORIGINALS = (
    (
        re.compile(r"(^|[/_-])amazon[-_]massive|/massive$", re.I),
        "cc-by-4.0",
        "https://github.com/alexa/massive/blob/main/NOTICE.md",
    ),
)


def of(dataset: str, tag: str, page: str) -> Licence:
    """The licence on the card of this dataset, and that of its original when the two are known to differ.
    `ORIGINALS` only holds licences read at their source."""
    found = read(tag, page)
    for named, original, link in ORIGINALS:
        if named.search(dataset) and tag != original:
            return replace(found, original=KNOWN[original].name, original_link=link)
    return found
