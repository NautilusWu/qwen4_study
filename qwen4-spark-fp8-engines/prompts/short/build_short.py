"""Build the 40 public short prompts for P1 (Qwen4 series, Part 1).

Writes prompts.jsonl next to this file. Every reference answer is computed here by
program; code prompts carry tests plus one reference and one wrong solution, which
check_short.py runs in the offline sandbox (the reference must pass, the wrong one fail).

The checks are sanity checks for E1 (an engine that writes garbage is caught); they are
not an accuracy benchmark. Five categories x 8 prompts; ids 01-02 are the tuning split,
03-08 the test split. Written 2026-12-04, before any model has seen them.
2026-12-04 (after the P1-E0 harness check, user's decision): C06 now says that `out` is left
unchanged on failure, and its tests check that. The E0 version is archived in
../e0_harness/prompts_e0/.
"""
import json
import math
from datetime import date, timedelta
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = "You are a helpful assistant."
CODE_PY = "Return only the code in one Python code block."
CODE_CPP = "Include the headers you need; do not write `main`. Return only the code in one C++ code block."
ANS = "Give the final answer on the last line in the form `Answer: <value>`."
ANS_ZH = "最后一行请写成“答案：<结果>”。"

prompts = []


def add(pid, category, user, check, lang="en", system=SYSTEM, tools=None, history=None):
    messages = [{"role": "system", "content": system}]
    messages += history or []
    if user is not None:
        messages.append({"role": "user", "content": user})
    row = {"id": pid, "category": category, "split": "tune" if int(pid[1:]) <= 2 else "test",
           "lang": lang, "messages": messages, "check": check}
    if tools:
        row["tools"] = tools
    prompts.append(row)


# ---------------------------------------------------------------- C: code (8)

add("C01", "code", """Write a Python function `parse_cache_control(header: str) -> dict` that parses an HTTP `Cache-Control` header value.

- Directives are separated by commas. Empty entries (for example from `,,`) are ignored.
- A directive is a name, optionally followed by `=` and a value. Whitespace around names, `=` and values is ignored.
- Names are case-insensitive; return them in lowercase. A directive without a value maps to `True`.
- A value is either a token (no spaces, commas or quotes) or a double-quoted string. Inside a quoted string, commas are literal, `\\"` is a quote and `\\\\` is a backslash. Return string values as they are (case kept).
- For `max-age`, `s-maxage`, `stale-while-revalidate` and `stale-if-error`, the value must be a non-negative decimal integer and is returned as an `int`; otherwise the directive is ignored.
- If a directive appears more than once, keep the first occurrence. An ignored directive does not count as an occurrence.

""" + CODE_PY, {
    "type": "python_tests",
    "tests": r'''
assert parse_cache_control("max-age=3600, public") == {"max-age": 3600, "public": True}
assert parse_cache_control('No-Cache="Set-Cookie, X-Id", MAX-AGE = 60') == {"no-cache": "Set-Cookie, X-Id", "max-age": 60}
assert parse_cache_control("max-age=abc, max-age=10") == {"max-age": 10}
assert parse_cache_control(" , private,,s-maxage=0 ") == {"private": True, "s-maxage": 0}
assert parse_cache_control('x="a\\"b\\\\c"') == {"x": 'a"b\\c'}
assert parse_cache_control("") == {}
assert parse_cache_control("max-age=-1, stale-if-error=5") == {"stale-if-error": 5}
assert parse_cache_control("public, Public=1") == {"public": True}
''',
    "reference": r'''
_INT = {"max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"}
def parse_cache_control(header):
    out, i, n = {}, 0, len(header)
    while i < n:
        j = i
        while j < n and header[j] not in ",=":
            j += 1
        name = header[i:j].strip().lower()
        value, i = True, j
        if i < n and header[i] == "=":
            i += 1
            while i < n and header[i] == " ":
                i += 1
            if i < n and header[i] == '"':
                i += 1
                buf = []
                while i < n and header[i] != '"':
                    if header[i] == "\\" and i + 1 < n:
                        i += 1
                    buf.append(header[i]); i += 1
                i += 1
                value = "".join(buf)
                while i < n and header[i] != ",":
                    i += 1
            else:
                j = i
                while j < n and header[j] != ",":
                    j += 1
                value, i = header[i:j].strip(), j
        i += 1                          # skip the comma
        if not name:
            continue
        if name in _INT:
            if not isinstance(value, str) or not value.isdigit():
                continue
            value = int(value)
        out.setdefault(name, value)
    return out
''',
    "wrong": r'''
def parse_cache_control(header):
    out = {}
    for part in header.split(","):                 # breaks quoted commas
        part = part.strip()
        if not part:
            continue
        name, eq, value = part.partition("=")
        name = name.strip().lower()
        value = value.strip().strip('"') if eq else True
        if name in ("max-age", "s-maxage", "stale-while-revalidate", "stale-if-error"):
            if not isinstance(value, str) or not value.isdigit():
                continue
            value = int(value)
        out.setdefault(name, value)
    return out
''',
})

add("C02", "code", """Write a C++17 function `std::string to_snake_case(const std::string& id)` that converts an identifier to snake_case.

- The input contains only ASCII letters, digits, `_` and `-`. Treat `_` and `-` as word separators.
- A new word also starts at an uppercase letter that follows a lowercase letter or a digit, and at an uppercase letter that follows another uppercase letter and is itself followed by a lowercase letter (so `HTTPServer` becomes `http_server`).
- Digits stay in the word they follow (`version2Beta` becomes `version2_beta`).
- The output is the lowercase words joined by single underscores, with no leading or trailing underscore. An input without letters or digits gives an empty string.

""" + CODE_CPP, {
    "type": "cpp_tests",
    "tests": r'''
#include <cassert>
#include <iostream>
int main() {
    assert(to_snake_case("camelCase") == "camel_case");
    assert(to_snake_case("PascalCase") == "pascal_case");
    assert(to_snake_case("HTTPServerError") == "http_server_error");
    assert(to_snake_case("getHTTPResponseCode") == "get_http_response_code");
    assert(to_snake_case("version2Beta") == "version2_beta");
    assert(to_snake_case("already_snake") == "already_snake");
    assert(to_snake_case("--Kebab-case__Mixed") == "kebab_case_mixed");
    assert(to_snake_case("ABC") == "abc");
    assert(to_snake_case("") == "");
    assert(to_snake_case("___") == "");
    assert(to_snake_case("IOError") == "io_error");
    assert(to_snake_case("utf8Decoder") == "utf8_decoder");
    std::cout << "ok\n";
}
''',
    "reference": r'''
#include <cctype>
#include <string>
#include <vector>
std::string to_snake_case(const std::string& id) {
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&]() { if (!cur.empty()) { words.push_back(cur); cur.clear(); } };
    for (size_t i = 0; i < id.size(); ++i) {
        char c = id[i];
        if (c == '_' || c == '-') { flush(); continue; }
        if (std::isupper((unsigned char)c) && i > 0) {
            char p = id[i - 1];
            bool next_lower = i + 1 < id.size() && std::islower((unsigned char)id[i + 1]);
            if (std::islower((unsigned char)p) || std::isdigit((unsigned char)p) ||
                (std::isupper((unsigned char)p) && next_lower)) flush();
        }
        cur += (char)std::tolower((unsigned char)c);
    }
    flush();
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) out += (i ? "_" : "") + words[i];
    return out;
}
''',
    "wrong": r'''
#include <cctype>
#include <string>
#include <vector>
std::string to_snake_case(const std::string& id) {
    std::vector<std::string> words;
    std::string cur;
    auto flush = [&]() { if (!cur.empty()) { words.push_back(cur); cur.clear(); } };
    for (size_t i = 0; i < id.size(); ++i) {
        char c = id[i];
        if (c == '_' || c == '-') { flush(); continue; }
        if (std::isupper((unsigned char)c) && i > 0 &&
            (std::islower((unsigned char)id[i - 1]) || std::isdigit((unsigned char)id[i - 1]))) flush();   // no acronym rule
        cur += (char)std::tolower((unsigned char)c);
    }
    flush();
    std::string out;
    for (size_t i = 0; i < words.size(); ++i) out += (i ? "_" : "") + words[i];
    return out;
}
''',
})

add("C03", "code", """Write a Python function `apply_chmod(mode: int, spec: str) -> int` that applies a symbolic permission change to a Unix permission value.

- `mode` is between 0 and 0o777 (read, write and execute bits for user, group and other).
- `spec` is a comma-separated list of clauses, applied left to right. A clause is zero or more of the letters `u`, `g`, `o`, `a` (who), then exactly one operator `+`, `-` or `=`, then zero or more of `r`, `w`, `x`.
- An empty who means `a` (user, group and other); there is no umask.
- `+` adds the listed permissions, `-` removes them, and `=` sets exactly the listed permissions for the chosen classes (clearing the others in those classes).
- Raise `ValueError` for a malformed clause: an empty clause, unknown letters, a missing operator, or more than one operator.

""" + CODE_PY, {
    "type": "python_tests",
    "tests": r'''
assert apply_chmod(0o644, "u+x") == 0o744
assert apply_chmod(0o777, "go-w") == 0o755
assert apply_chmod(0o000, "a=r,u+w") == 0o644
assert apply_chmod(0o750, "=rx") == 0o555
assert apply_chmod(0o640, "o=") == 0o640
assert apply_chmod(0o777, "u=,g=w") == 0o027
assert apply_chmod(0o600, "ug+rw,o-rwx") == 0o660
assert apply_chmod(0o755, "+w") == 0o777
for bad in ["u", "u+z", "q+r", "", "u+r,,g+w", "u+-r", "+r w", "u=r=w"]:
    try:
        apply_chmod(0o644, bad)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted " + repr(bad))
''',
    "reference": r'''
import re
_CL = re.compile(r"([ugoa]*)([+\-=])([rwx]*)")
def apply_chmod(mode, spec):
    for clause in spec.split(","):
        m = _CL.fullmatch(clause)
        if not m:
            raise ValueError(clause)
        who, op, perms = m.groups()
        who = who or "a"
        classes = set("ugo") if "a" in who else set(who)
        bits = (4 if "r" in perms else 0) | (2 if "w" in perms else 0) | (1 if "x" in perms else 0)
        for c in classes:
            shift = {"u": 6, "g": 3, "o": 0}[c]
            if op == "+":
                mode |= bits << shift
            elif op == "-":
                mode &= ~(bits << shift)
            else:
                mode = (mode & ~(7 << shift)) | (bits << shift)
    return mode & 0o777
''',
    "wrong": r'''
import re
_CL = re.compile(r"([ugoa]*)([+\-=])([rwx]*)")
def apply_chmod(mode, spec):
    for clause in spec.split(","):
        m = _CL.fullmatch(clause)
        if not m:
            raise ValueError(clause)
        who, op, perms = m.groups()
        classes = set("ugo") if (not who or "a" in who) else set(who)
        bits = (4 if "r" in perms else 0) | (2 if "w" in perms else 0) | (1 if "x" in perms else 0)
        for c in classes:
            shift = {"u": 6, "g": 3, "o": 0}[c]
            if op == "-":
                mode &= ~(bits << shift)
            else:
                mode |= bits << shift          # '=' treated like '+'
    return mode & 0o777
''',
})

add("C04", "code", """Write a Python function `paginate(total_pages: int, current: int, window: int = 2) -> list[str]` that returns the labels of a page navigation bar.

- Pages are numbered from 1. Always show page 1 and the last page, and every page within `window` of the current page.
- The current page is shown as `[n]`, the other shown pages as `n`.
- A gap of two or more hidden pages between shown pages becomes a single `…` (the Unicode ellipsis character). If exactly one page would be hidden between two shown pages, show that page instead.
- `total_pages >= 1` and `1 <= current <= total_pages`.

Examples: `paginate(20, 6)` is `["1", "…", "4", "5", "[6]", "7", "8", "…", "20"]`; `paginate(5, 3)` is `["1", "2", "[3]", "4", "5"]`.

""" + CODE_PY, {
    "type": "python_tests",
    "tests": r'''
E = "…"
assert paginate(20, 6) == ["1", E, "4", "5", "[6]", "7", "8", E, "20"]
assert paginate(5, 3) == ["1", "2", "[3]", "4", "5"]
assert paginate(1, 1) == ["[1]"]
assert paginate(10, 1) == ["[1]", "2", "3", E, "10"]
assert paginate(10, 10) == ["1", E, "8", "9", "[10]"]
assert paginate(9, 5, window=1) == ["1", E, "4", "[5]", "6", E, "9"]
assert paginate(7, 4, window=1) == ["1", "2", "3", "[4]", "5", "6", "7"]
assert paginate(20, 5) == ["1", "2", "3", "4", "[5]", "6", "7", E, "20"]
assert paginate(2, 2, window=0) == ["1", "[2]"]
''',
    "reference": r'''
def paginate(total_pages, current, window=2):
    shown = {1, total_pages} | set(range(max(1, current - window), min(total_pages, current + window) + 1))
    pages = sorted(shown)
    full = []
    for a, b in zip(pages, pages[1:] + [None]):
        full.append(a)
        if b is not None and b - a == 2:
            full.append(a + 1)
        elif b is not None and b - a > 2:
            full.append(None)
    return ["…" if p is None else (f"[{p}]" if p == current else str(p)) for p in full]
''',
    "wrong": r'''
def paginate(total_pages, current, window=2):
    shown = {1, total_pages} | set(range(max(1, current - window), min(total_pages, current + window) + 1))
    pages = sorted(shown)
    out = []
    for a, b in zip(pages, pages[1:] + [None]):
        out.append(f"[{a}]" if a == current else str(a))
        if b is not None and b - a > 1:
            out.append("…")               # ellipsis even for a single hidden page
    return out
''',
})

add("C05", "code", """Write a Python function `roll_up_logs(lines: list[str]) -> list[tuple[str, dict[str, int]]]` that counts log levels per minute.

- A valid line, after stripping leading and trailing whitespace, is a timestamp of exactly the form `YYYY-MM-DDTHH:MM:SSZ` (digits in the digit positions), one space, a level that is one of `DEBUG`, `INFO`, `WARN`, `ERROR`, and then either the end of the line or one space followed by any text.
- Skip lines that are not valid.
- Group valid lines by minute (the timestamp's first 16 characters, `YYYY-MM-DDTHH:MM`) and count the levels.
- Return `(minute, counts)` pairs sorted by minute, where `counts` has all four levels as keys (0 when absent). Minutes without valid lines are not listed.

""" + CODE_PY, {
    "type": "python_tests",
    "tests": r'''
lines = [
    "2026-12-04T10:15:42Z INFO server started",
    "2026-12-04T10:15:59Z ERROR db timeout",
    "  2026-12-04T10:16:00Z WARN slow query  ",
    "2026-12-04T10:16:01Z TRACE ignored level",
    "2026-12-04 10:16:02Z INFO bad timestamp",
    "2026-12-04T10:16:03Z DEBUG",
    "2026-12-04T10:16:04Z INFOX not a level",
    "2026-12-04T10:14:00Z ERROR earlier minute",
    "2026-12-04T10:16:0aZ INFO letter in seconds",
    "",
]
Z = {"DEBUG": 0, "INFO": 0, "WARN": 0, "ERROR": 0}
assert roll_up_logs(lines) == [
    ("2026-12-04T10:14", {**Z, "ERROR": 1}),
    ("2026-12-04T10:15", {**Z, "INFO": 1, "ERROR": 1}),
    ("2026-12-04T10:16", {**Z, "WARN": 1, "DEBUG": 1}),
]
assert roll_up_logs([]) == []
''',
    "reference": r'''
import re
_RE = re.compile(r"(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z) (DEBUG|INFO|WARN|ERROR)(?: .*)?")
def roll_up_logs(lines):
    acc = {}
    for line in lines:
        m = _RE.fullmatch(line.strip())
        if not m:
            continue
        minute = m.group(1)[:16]
        c = acc.setdefault(minute, {"DEBUG": 0, "INFO": 0, "WARN": 0, "ERROR": 0})
        c[m.group(2)] += 1
    return sorted(acc.items())
''',
    "wrong": r'''
def roll_up_logs(lines):
    acc = {}
    for line in lines:
        parts = line.strip().split(" ", 2)
        if len(parts) < 2 or len(parts[0]) != 20:
            continue
        minute, level = parts[0][:16], parts[1]
        c = acc.setdefault(minute, {"DEBUG": 0, "INFO": 0, "WARN": 0, "ERROR": 0})
        c[level] = c.get(level, 0) + 1          # unknown levels and bad timestamps slip through
    return sorted(acc.items())
''',
})

add("C06", "code", """Write two C++17 functions for standard Base64 (RFC 4648: alphabet `A-Z a-z 0-9 + /`, `=` padding), without external libraries:

- `std::string b64encode(const std::string& data)`: encode any bytes (including zero bytes); always pad.
- `bool b64decode(const std::string& text, std::string& out)`: accept only canonical input — length a multiple of 4, only alphabet characters except for at most two `=` at the very end, no whitespace, and the unused low bits of the last character before padding equal to zero. On success store the decoded bytes in `out` and return `true`; otherwise return `false` and leave `out` unchanged.

""" + CODE_CPP, {
    "type": "cpp_tests",
    "tests": r'''
#include <cassert>
#include <iostream>
int main() {
    const char* plain[] = {"", "f", "fo", "foo", "foob", "fooba", "foobar"};
    const char* enc[] = {"", "Zg==", "Zm8=", "Zm9v", "Zm9vYg==", "Zm9vYmE=", "Zm9vYmFy"};
    for (int i = 0; i < 7; ++i) {
        assert(b64encode(plain[i]) == enc[i]);
        std::string out = "junk";
        assert(b64decode(enc[i], out) && out == plain[i]);
    }
    std::string bin("\x00\xff\x10\x80", 4);
    std::string e = b64encode(bin), back;
    assert(e == "AP8QgA==");
    assert(b64decode(e, back) && back == bin);
    const char* bad[] = {"Zg", "Zg=", "Zh==", "Zg==Zg==", "Z===", "Zm9v!", "Zm9 v", "=Zm9", "Zm8A=", "Zm9=="};
    for (auto b : bad) {
        std::string keep = "keep";
        assert(!b64decode(b, keep) && keep == "keep");
    }
    std::cout << "ok\n";
}
''',
    "reference": r'''
#include <string>
static const char* B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
std::string b64encode(const std::string& data) {
    std::string out;
    size_t i = 0;
    for (; i + 2 < data.size(); i += 3) {
        unsigned v = ((unsigned char)data[i] << 16) | ((unsigned char)data[i + 1] << 8) | (unsigned char)data[i + 2];
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += B64[v & 63];
    }
    size_t r = data.size() - i;
    if (r == 1) {
        unsigned v = (unsigned char)data[i] << 16;
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += "==";
    } else if (r == 2) {
        unsigned v = ((unsigned char)data[i] << 16) | ((unsigned char)data[i + 1] << 8);
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += '=';
    }
    return out;
}
static int val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
bool b64decode(const std::string& text, std::string& out) {
    if (text.size() % 4) return false;
    size_t pad = 0;
    while (pad < text.size() && pad < 3 && text[text.size() - 1 - pad] == '=') ++pad;
    if (pad > 2) return false;
    std::string res;
    for (size_t i = 0; i < text.size(); i += 4) {
        bool last = i + 4 == text.size();
        int v[4];
        for (int k = 0; k < 4; ++k) {
            size_t pos = i + k;
            if (last && pos >= text.size() - pad) { v[k] = 0; continue; }
            v[k] = val(text[pos]);
            if (v[k] < 0) return false;
        }
        unsigned n = (v[0] << 18) | (v[1] << 12) | (v[2] << 6) | v[3];
        if (last && pad == 2) { if (v[1] & 15) return false; res += (char)(n >> 16); }
        else if (last && pad == 1) { if (v[2] & 3) return false; res += (char)(n >> 16); res += (char)((n >> 8) & 255); }
        else { res += (char)(n >> 16); res += (char)((n >> 8) & 255); res += (char)(n & 255); }
    }
    out = res;
    return true;
}
''',
    "wrong": r'''
#include <string>
static const char* B64 = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
std::string b64encode(const std::string& data) {
    std::string out;
    size_t i = 0;
    for (; i + 2 < data.size(); i += 3) {
        unsigned v = ((unsigned char)data[i] << 16) | ((unsigned char)data[i + 1] << 8) | (unsigned char)data[i + 2];
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += B64[v & 63];
    }
    size_t r = data.size() - i;
    if (r == 1) {
        unsigned v = (unsigned char)data[i] << 16;
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += "==";
    } else if (r == 2) {
        unsigned v = ((unsigned char)data[i] << 16) | ((unsigned char)data[i + 1] << 8);
        out += B64[v >> 18]; out += B64[(v >> 12) & 63]; out += B64[(v >> 6) & 63]; out += '=';
    }
    return out;
}
static int val(char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}
bool b64decode(const std::string& text, std::string& out) {     // no check of the unused bits
    if (text.size() % 4) return false;
    size_t pad = 0;
    while (pad < text.size() && pad < 3 && text[text.size() - 1 - pad] == '=') ++pad;
    if (pad > 2) return false;
    std::string res;
    for (size_t i = 0; i < text.size(); i += 4) {
        bool last = i + 4 == text.size();
        int v[4];
        for (int k = 0; k < 4; ++k) {
            size_t pos = i + k;
            if (last && pos >= text.size() - pad) { v[k] = 0; continue; }
            v[k] = val(text[pos]);
            if (v[k] < 0) return false;
        }
        unsigned n = (v[0] << 18) | (v[1] << 12) | (v[2] << 6) | v[3];
        if (last && pad == 2) res += (char)(n >> 16);
        else if (last && pad == 1) { res += (char)(n >> 16); res += (char)((n >> 8) & 255); }
        else { res += (char)(n >> 16); res += (char)((n >> 8) & 255); res += (char)(n & 255); }
    }
    out = res;
    return true;
}
''',
})

add("C07", "code", """Write two Python functions for UUID strings:

- `normalize_uuid(s: str) -> str` accepts a UUID written as 32 hexadecimal digits, either without hyphens or with hyphens exactly in the standard 8-4-4-4-12 positions, in any letter case. The whole value may be wrapped in one pair of braces `{...}`, or prefixed with `urn:uuid:` (prefix case-insensitive), but not both. No other characters are allowed (no surrounding spaces). Return the canonical form: lowercase, hyphenated 8-4-4-4-12. Raise `ValueError` for anything else.
- `uuid_version(s: str) -> int` returns the version of a UUID accepted by `normalize_uuid`: the value of the first hexadecimal digit of its third group.

""" + CODE_PY, {
    "type": "python_tests",
    "tests": r'''
C = "123e4567-e89b-12d3-a456-426614174000"
assert normalize_uuid("123E4567-E89B-12D3-A456-426614174000") == C
assert normalize_uuid("{123e4567e89b12d3a456426614174000}") == C
assert normalize_uuid("URN:UUID:123e4567-e89b-12d3-a456-426614174000") == C
assert normalize_uuid("urn:uuid:123E4567E89B12D3A456426614174000") == C
assert uuid_version(C) == 1
assert uuid_version("{F47AC10B-58CC-4372-A567-0E02B2C3D479}") == 4
for bad in ["123e4567-e89b12d3-a456-426614174000", "{123e4567-e89b-12d3-a456-426614174000",
            "123e4567-e89b-12d3-a456-42661417400g", "", "urn:uuid:{123e4567-e89b-12d3-a456-426614174000}",
            " 123e4567-e89b-12d3-a456-426614174000", "123e4567-e89b-12d3-a456-4266141740000",
            "123e4567e89b12d3a45642661417400", "123e-4567-e89b-12d3-a456-426614174000"]:
    try:
        normalize_uuid(bad)
    except ValueError:
        pass
    else:
        raise AssertionError("accepted " + repr(bad))
''',
    "reference": r'''
import re
_HEX32 = re.compile(r"[0-9a-fA-F]{32}")
_HYPH = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
def normalize_uuid(s):
    body = s
    if body[:9].lower() == "urn:uuid:":
        body = body[9:]
    elif body.startswith("{") and body.endswith("}") and len(body) >= 2:
        body = body[1:-1]
    if _HYPH.fullmatch(body):
        h = body.replace("-", "")
    elif _HEX32.fullmatch(body):
        h = body
    else:
        raise ValueError(s)
    h = h.lower()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
def uuid_version(s):
    return int(normalize_uuid(s)[14], 16)
''',
    "wrong": r'''
import re
def normalize_uuid(s):
    body = s
    if body[:9].lower() == "urn:uuid:":
        body = body[9:]
    elif body.startswith("{") and body.endswith("}"):
        body = body[1:-1]
    h = body.replace("-", "")                     # hyphens accepted anywhere
    if not re.fullmatch(r"[0-9a-fA-F]{32}", h):
        raise ValueError(s)
    h = h.lower()
    return f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}"
def uuid_version(s):
    return int(normalize_uuid(s)[14], 16)
''',
})


def sql_fixture():
    """Deterministic fixture with ties and boundary timestamps (no randomness)."""
    customers = [(1, "Avery", "east"), (2, "Blake", "east"), (3, "Casey", "east"),
                 (4, "Devon", "west"), (5, "Emery", "west"), (6, "Finley", "north"),
                 (7, "Gray", "south"), (8, "Harper", "south")]
    orders = [
        (1, 1, 5000, "2025-03-01 10:00:00"), (2, 2, 3000, "2025-06-01 09:00:00"),
        (3, 2, 2500, "2025-12-31 23:59:59"),          # Blake passes Avery only with the year's last second
        (4, 3, 9000, "2024-12-31 23:59:59"),          # 2024: not counted
        (5, 3, 1000, "2026-01-01 00:00:00"),          # 2026: not counted
        (6, 4, 7000, "2025-01-01 00:00:00"), (7, 5, 4000, "2025-02-02 12:00:00"),
        (8, 5, 2500, "2025-05-05 05:05:05"),
        (9, 6, 1200, "2024-07-07 07:07:07"),          # north: no 2025 orders
        (10, 7, 800, "2025-08-08 08:00:00"), (11, 8, 800, "2025-09-09 09:00:00"),
    ]
    return customers, orders


def sql_expected():
    customers, orders = sql_fixture()
    name = {c[0]: c for c in customers}
    totals = {}
    for _, cid, amt, ts in orders:
        if "2025-01-01 00:00:00" <= ts <= "2025-12-31 23:59:59":
            totals[cid] = totals.get(cid, 0) + amt
    best = {}
    for cid, tot in totals.items():
        region, nm = name[cid][2], name[cid][1]
        cur = best.get(region)
        if cur is None or tot > cur[1] or (tot == cur[1] and nm < cur[0]):
            best[region] = (nm, tot)
    return [[r, best[r][0], best[r][1]] for r in sorted(best)]


cust, ords = sql_fixture()
add("C08", "code", """You are given this SQLite schema:

```sql
CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT, region TEXT);
CREATE TABLE orders (id INTEGER PRIMARY KEY, customer_id INTEGER, amount_cents INTEGER, created_at TEXT);
-- created_at has the form 'YYYY-MM-DD HH:MM:SS'
```

Write one SQLite query that returns, for each region, the customer with the highest total order amount in the year 2025 (orders with `created_at` from '2025-01-01 00:00:00' to '2025-12-31 23:59:59', both inclusive).

- Output columns: `region`, `name`, `total_cents`.
- Break ties by customer name, ascending.
- Regions where no customer has a 2025 order are not listed.
- Order the result by region, ascending.

Return only the query in one SQL code block.""", {
    "type": "sql_query",
    "setup": {"customers": cust, "orders": ords},
    "expected": sql_expected(),
    "reference": r'''
WITH t AS (
  SELECT c.region, c.name, SUM(o.amount_cents) AS total_cents
  FROM orders o JOIN customers c ON c.id = o.customer_id
  WHERE o.created_at BETWEEN '2025-01-01 00:00:00' AND '2025-12-31 23:59:59'
  GROUP BY c.id
), r AS (
  SELECT region, name, total_cents,
         ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_cents DESC, name ASC) AS rn
  FROM t
)
SELECT region, name, total_cents FROM r WHERE rn = 1 ORDER BY region;
''',
    "wrong": r'''
WITH t AS (
  SELECT c.region, c.name, SUM(o.amount_cents) AS total_cents
  FROM orders o JOIN customers c ON c.id = o.customer_id
  WHERE o.created_at >= '2025-01-01' AND o.created_at < '2025-12-31'
  GROUP BY c.id
), r AS (
  SELECT region, name, total_cents,
         ROW_NUMBER() OVER (PARTITION BY region ORDER BY total_cents DESC, name ASC) AS rn
  FROM t
)
SELECT region, name, total_cents FROM r WHERE rn = 1 ORDER BY region;
''',
})

# ---------------------------------------------------------------- M: math (8), answers by program


def m01():
    # 15 + 20 t - 4.9 t^2 = 0, positive root
    return (20 + math.sqrt(20 ** 2 + 4 * 4.9 * 15)) / (2 * 4.9)


def m02():
    r = 5
    return math.pi * r * r - 3 * math.sqrt(3) / 2 * r * r


def m03():
    a = 6
    return a ** 3 / (6 * math.sqrt(2))


def m04():
    import statistics
    return statistics.stdev([12, 15, 15, 18, 21, 24, 30, 33])


def m05():
    n = 1
    while not (n % 3 == 2 and n % 5 == 3 and n % 7 == 4 and n % 11 == 0):
        n += 1
    return n


def m06():
    pts = [(1, 2), (2, 3), (3, 5), (4, 4), (5, 6), (6, 8)]
    n = len(pts)
    sx = sum(Fraction(x) for x, _ in pts)
    sy = sum(Fraction(y) for _, y in pts)
    sxy = sum(Fraction(x * y) for x, y in pts)
    sxx = sum(Fraction(x * x) for x, _ in pts)
    return (n * sxy - sx * sy) / (n * sxx - sx * sx)


def m07():
    p = 1000
    for _ in range(8):
        p = 3 * p - 500
    return p


def m08():
    # first t > 0 (in seconds, exact) at which runners at 3, 4 and 6 m/s on a 400 m loop coincide
    speeds = [3, 4, 6]
    t = Fraction(0)
    step = Fraction(1, 12)        # coincidence times are multiples of 400/d for integer speed gaps d
    while True:
        t += step
        pos = {(s * t) % 400 for s in speeds}
        if len(pos) == 1:
            return t


add("M01", "math", "A ball is thrown straight up at 20 m/s from the edge of a flat roof 15 m above the ground, and on the way down it falls past the roof edge to the ground. Taking g = 9.8 m/s^2 and ignoring air resistance, how many seconds after the throw does it hit the ground? Round to 3 decimal places.\n\n" + ANS,
    {"type": "answer", "kind": "decimal3", "value": f"{m01():.3f}"})
add("M02", "math", "A regular hexagon is inscribed in a circle of radius 5. What is the area of the part of the disk that lies outside the hexagon? Round to 4 decimal places.\n\n" + ANS,
    {"type": "answer", "kind": "decimal4", "value": f"{m02():.4f}"})
add("M03", "math", "What is the volume of a regular tetrahedron whose edges all have length 6? Round to 4 decimal places.\n\n" + ANS,
    {"type": "answer", "kind": "decimal4", "value": f"{m03():.4f}"})
add("M04", "math", "Eight measurements were taken: 12, 15, 15, 18, 21, 24, 30, 33. What is their sample standard deviation (dividing by n - 1)? Round to 4 decimal places.\n\n" + ANS,
    {"type": "answer", "kind": "decimal4", "value": f"{m04():.4f}"})
add("M05", "math", "Find the smallest positive integer that leaves a remainder of 2 when divided by 3, a remainder of 3 when divided by 5, a remainder of 4 when divided by 7, and is divisible by 11.\n\n" + ANS,
    {"type": "answer", "kind": "int", "value": str(m05())})
add("M06", "math", "Fit a straight line y = a + b x by ordinary least squares to the points (1, 2), (2, 3), (3, 5), (4, 4), (5, 6), (6, 8). What is the slope b? Give it as a reduced fraction.\n\n" + ANS,
    {"type": "answer", "kind": "fraction", "value": str(m06())})
add("M07", "math", "A bacterial culture starts with 1,000 cells. At the end of every hour the population triples, and then 500 cells are removed as a sample. How many cells are there right after the 8th sample is removed?\n\n" + ANS,
    {"type": "answer", "kind": "int", "value": str(m07())})
add("M08", "math", "Three runners start together from the same point of a 400 m loop and run in the same direction at constant speeds of 3 m/s, 4 m/s and 6 m/s. After how many seconds are all three at the same point again for the first time?\n\n" + ANS,
    {"type": "answer", "kind": "int", "value": str(m08())})

# ---------------------------------------------------------------- W: English writing (8)

W04_PASSAGE = """The town of Marlow Bend draws its water from two sources: the Kessel River and a set of six wells on the eastern ridge. For most of the twentieth century the river supplied nearly all of it, but summer flows have fallen steadily since the 1990s, and in three of the last ten summers the town had to ask residents to stop watering lawns. In 2019 the council approved a plan to rely more on the wells, which tap an aquifer that recharges slowly but holds a large reserve.

The plan had three parts. First, the two oldest wells were rebuilt with new casings and pumps, which raised their output by about forty percent. Second, the town installed meters on every household connection; before that, roughly a fifth of all homes paid a flat fee regardless of use. Third, a tiered price was introduced, so that the first ten cubic meters each month cost less than before and every cubic meter above twenty costs nearly three times as much.

The results after four years are mixed. Average household use fell by eighteen percent, most of it in the summer months, and the town has not needed a watering ban since 2021. Leak detection improved too: the meters revealed a broken main under the old market square that had been losing an estimated nine percent of the town's water. On the other hand, the aquifer level measured at the monitoring well has continued to drop, though more slowly than before, and the rebuilt pumps use more electricity than expected. Some residents with large gardens have complained that the top price tier is unfair to families who grow their own food.

The council is now debating whether to build a small reservoir to store winter river water for summer use. Supporters say it would let the wells rest during wet years; opponents point to the cost and to the farmland the reservoir would flood."""

W02_CHANGES = """- new `--json` flag on `list` and `show` commands
- `sync` now retries failed uploads up to 3 times with backoff
- config file moved from ~/.tasklyrc to ~/.config/taskly/config.toml (old location still read, with a warning)
- fixed: `export --csv` wrote dates in local time instead of UTC
- fixed: crash when a task title contained a tab character
- removed the deprecated `--legacy-format` option
- minimum supported Python is now 3.10"""

add("W01", "writing", "Explain to a new backend engineer how a write-ahead log makes a database crash-safe. Cover what is written, in what order, and what happens during recovery. Use plain language and about 300 to 400 words.",
    {"type": "writing", "language": "en", "min_words": 150, "max_words": 900})
add("W02", "writing", "Write user-facing release notes for version 2.4 of a command-line tool called `taskly`, based on this list of changes. Group them under clear headings and call out anything that might break existing setups.\n\n" + W02_CHANGES,
    {"type": "writing", "language": "en", "min_words": 80, "max_words": 700, "must_contain": ["2.4"]})
add("W03", "writing", "Write a short design document for a job queue used by a team of five engineers to run nightly data exports. Jobs must not run twice at the same time, failed jobs should be retried, and the team has one Linux server and a PostgreSQL database. Use the sections Goals, Non-goals, Design, Failure handling and Open questions. Aim for 500 to 700 words.",
    {"type": "writing", "language": "en", "min_words": 250, "max_words": 1400, "must_contain": ["Goals", "Design"]})
add("W04", "writing", "Summarize the following passage in exactly five bullet points, each one sentence long.\n\n" + W04_PASSAGE,
    {"type": "writing", "language": "en", "min_words": 40, "max_words": 300})
add("W05", "writing", "Write a polite email to a colleague named Jordan declining a meeting on Thursday at 3 pm because of a conflicting customer call, and propose two alternative times on Friday. Keep it under 150 words.",
    {"type": "writing", "language": "en", "min_words": 30, "max_words": 250, "must_contain": ["Jordan"]})
add("W06", "writing", "Compare three ways to cache data in a web application: an in-process memory cache, a shared cache server such as Redis, and a CDN. Give a Markdown table with the rows latency, consistency, operational cost and typical use, then a short paragraph recommending one for a small site with a single server.",
    {"type": "writing", "language": "en", "min_words": 120, "max_words": 900, "must_contain": ["|"]})
add("W07", "writing", "Write a short story of about 500 words about a lighthouse keeper on a remote island who finds a broken weather robot washed up on the shore and tries to repair it.",
    {"type": "writing", "language": "en", "min_words": 250, "max_words": 1000})
add("W08", "writing", "Explain the bias-variance tradeoff in machine learning to a high-school student, using an analogy from basketball practice. About 250 to 350 words.",
    {"type": "writing", "language": "en", "min_words": 120, "max_words": 700})

# ---------------------------------------------------------------- Z: Chinese (8)


def z02():
    # father = 4 * son now; father + 20 = 2 * (son + 20)
    for son in range(1, 100):
        if 4 * son + 20 == 2 * (son + 20):
            return 5 * son


def z05():
    sols = [(c, 35 - c) for c in range(36) if 2 * c + 4 * (35 - c) == 94]
    assert len(sols) == 1
    return sols[0]


def z08():
    per_side = 1200 // 25 + 1          # both ends planted
    trees = 2 * per_side
    lamps = 2 * (per_side - 1)          # one lamp in each gap between neighbouring trees
    return trees, lamps


Z04_TEXT = ("Solar panels need surprisingly little care, but a few habits keep them working well. "
            "Dust and pollen can cut output by several percent, so in dry regions it helps to rinse the panels with plain water every few months, "
            "early in the morning before the glass heats up. Avoid soap and pressure washers, which can damage the coating. "
            "Check the inverter display once a month: a sudden drop in daily output usually points to shading from a growing tree, "
            "a loose connection, or a failing panel. Finally, keep a simple log of monthly production, because slow declines are easy to miss "
            "and are often the first sign that something needs attention.")

chick, rabbit = z05()
trees, lamps = z08()
add("Z01", "chinese", "用通俗的语言给中学生解释什么是“复利”，并举一个具体的计算例子。300 字左右。",
    {"type": "writing", "language": "zh", "min_chars": 150, "max_chars": 900}, lang="zh")
add("Z02", "chinese", "今年父亲的年龄是儿子的 4 倍，20 年后父亲的年龄是儿子的 2 倍。今年父子两人的年龄之和是多少岁？\n\n" + ANS_ZH,
    {"type": "answer", "kind": "int", "value": str(z02())}, lang="zh")
add("Z03", "chinese", "以一位住户的身份，给小区物业写一封信，反映电梯最近一个月经常故障的问题，并提出三条具体的改进建议。语气礼貌、具体，400 字以内。",
    {"type": "writing", "language": "zh", "min_chars": 120, "max_chars": 900}, lang="zh")
add("Z04", "chinese", "把下面这段英文翻译成通顺、自然的中文：\n\n" + Z04_TEXT,
    {"type": "writing", "language": "zh", "min_chars": 100, "max_chars": 800}, lang="zh")
add("Z05", "chinese", "笼子里有鸡和兔共 35 只，从下面数共有 94 只脚。鸡和兔各有多少只？\n\n最后一行请写成“答案：鸡 x 只，兔 y 只”。",
    {"type": "answer", "kind": "numbers_in_order", "value": f"鸡 {chick} 只，兔 {rabbit} 只", "numbers": [chick, rabbit]}, lang="zh")
add("Z06", "chinese", "为一门面向 60 岁以上老人的智能手机入门课写一份 5 节课的大纲。每节课写明学习目标、主要内容和一个课堂练习。",
    {"type": "writing", "language": "zh", "min_chars": 200, "max_chars": 2500}, lang="zh")
add("Z07", "chinese", "很多人说冬天在中国北方的室内反而比南方暖和。请解释主要原因，至少给出三点，200 到 300 字。",
    {"type": "writing", "language": "zh", "min_chars": 120, "max_chars": 800}, lang="zh")
add("Z08", "chinese", "一条笔直的道路长 1200 米。在道路两侧，从起点到终点每隔 25 米种一棵树，两端都要种。然后在每一侧每两棵相邻的树之间正中放一盏路灯。一共要种多少棵树、放多少盏路灯？\n\n最后一行请写成“答案：树 x 棵，路灯 y 盏”。",
    {"type": "answer", "kind": "numbers_in_order", "value": f"树 {trees} 棵，路灯 {lamps} 盏", "numbers": [trees, lamps]}, lang="zh")

# ---------------------------------------------------------------- T: tool calling (8)


def fn(name, desc, props, required):
    return {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": props, "required": required}}}


WEATHER = fn("get_weather", "Get the current weather for a city.",
             {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, ["city"])
FILES = [fn("search_files", "Search file contents under a directory for a regular expression; returns matching lines with paths.",
            {"pattern": {"type": "string"}, "path": {"type": "string"}}, ["pattern", "path"]),
         fn("read_file", "Read a text file.", {"path": {"type": "string"}}, ["path"])]
CAL = fn("create_calendar_event", "Create a calendar event. Times are ISO 8601 local times without offset.",
         {"title": {"type": "string"}, "start": {"type": "string"}, "end": {"type": "string"},
          "attendees": {"type": "array", "items": {"type": "string"}}}, ["title", "start", "end"])
FX = fn("convert_currency", "Convert an amount between currencies at today's rate.",
        {"amount": {"type": "number"}, "from_currency": {"type": "string"}, "to_currency": {"type": "string"}},
        ["amount", "from_currency", "to_currency"])
SQL = fn("run_sql", "Run a read-only SQLite query and return the rows.", {"query": {"type": "string"}}, ["query"])
STOCK = fn("get_stock_price", "Get the latest price for one stock ticker symbol.", {"symbol": {"type": "string"}}, ["symbol"])
FS = [fn("list_dir", "List a directory.", {"path": {"type": "string"}}, ["path"]),
      fn("read_file", "Read a text file.", {"path": {"type": "string"}}, ["path"]),
      fn("write_file", "Write a text file, replacing its contents.",
         {"path": {"type": "string"}, "content": {"type": "string"}}, ["path", "content"])]

APP_TOML = '[server]\nport = 8080\nhost = "0.0.0.0"\n'

add("T01", "tool", "What's the weather in Lisbon right now? Use celsius.",
    {"type": "tool_call", "calls": [{"name": "get_weather", "args_equal": {"city": "Lisbon", "unit": "celsius"}}]},
    tools=[WEATHER])
add("T02", "tool", "Find where the function `load_config` is defined in the ./src directory.",
    {"type": "tool_call", "calls": [{"name": "search_files", "args_contain": {"pattern": "load_config"}}]},
    tools=FILES)
add("T03", "tool", "Schedule a 30-minute sync called 'Export review' with ana@example.com and li@example.com tomorrow at 10:00.",
    {"type": "tool_call", "calls": [{"name": "create_calendar_event",
                                     "args_prefix": {"start": "2026-12-11T10:00", "end": "2026-12-11T10:30"},
                                     "args_set": {"attendees": ["ana@example.com", "li@example.com"]}}]},
    system=SYSTEM + " Today is Thursday, 2026-12-10. The user's time zone is Europe/Berlin.", tools=[CAL])
add("T04", "tool", None,
    {"type": "final_contains", "any": ["41,237.5", "41237.5", "41 237.5", "41,237.50", "41237.50"], "no_tool_call": True},
    tools=[FX], history=[
        {"role": "user", "content": "How much is 250 EUR in Japanese yen?"},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "convert_currency", "arguments": json.dumps({"amount": 250, "from_currency": "EUR", "to_currency": "JPY"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"amount": 250, "from": "EUR", "to": "JPY", "rate": 164.95, "result": 41237.5})},
    ])
add("T05", "tool", "How many orders were placed in November 2025?",
    {"type": "tool_call", "calls": [{"name": "run_sql", "args_contain_ci": {"query": ["count", "orders", "2025-11"]}}]},
    system=SYSTEM + " The database has a table orders(id INTEGER, customer_id INTEGER, created_at TEXT) where created_at looks like '2025-11-03 14:22:05'.",
    tools=[SQL])
add("T06", "tool", "Get me the latest prices for AAPL, MSFT and NVDA.",
    {"type": "tool_call", "calls_set": {"name": "get_stock_price", "arg": "symbol", "values": ["AAPL", "MSFT", "NVDA"]}},
    tools=[STOCK])
add("T07", "tool", "What is 17 times 23? Reply with just the number.",
    {"type": "final_contains", "any": ["391"], "no_tool_call": True},
    tools=[WEATHER])
add("T08", "tool", None,
    {"type": "tool_call", "calls": [{"name": "write_file", "args_equal": {"path": "config/app.toml"},
                                     "content_check": {"arg": "content", "contains": ["port = 8080", 'host = "0.0.0.0"'],
                                                       "endswith_stripped": "debug = true"}}]},
    tools=FS, history=[
        {"role": "user", "content": "Add a line `debug = true` at the end of config/app.toml."},
        {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {
            "name": "read_file", "arguments": json.dumps({"path": "config/app.toml"})}}]},
        {"role": "tool", "tool_call_id": "call_1", "content": APP_TOML},
    ])

# ---------------------------------------------------------------- write

assert len(prompts) == 40 and len({p["id"] for p in prompts}) == 40
assert sum(p["split"] == "tune" for p in prompts) == 10
out = HERE / "prompts.jsonl"
with out.open("w", encoding="utf-8") as f:
    for p in prompts:
        f.write(json.dumps(p, ensure_ascii=False) + "\n")
print(f"wrote {out.name}: {len(prompts)} prompts (tune 10, test 30)")
for p in prompts:
    if p["check"]["type"] == "answer":
        print(p["id"], "answer =", p["check"]["value"])
