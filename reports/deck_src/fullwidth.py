"""把簡報產生器(.js)裡「含中文的字串」的標點改成全形,註解與程式碼不動。

    python fullwidth.py build_iceic_talk_zh.js          # 直接改寫檔案,印出改了幾處

規則(只作用在含中日韓文字的字串常值;模板字串的 ${…} 內不動):
  ( )    → （ ）       ,  ;  :  ?  !  → ，；：？！(英文片語中「字母 + 標點 + 空白 + 字母」保留半形,如 Electronics, Information)
  /      → ／          |  → ｜         ~  → ～          %  → ％
小數點、千分位逗號(40,000)、+、−、±、=、空白不動。
"""
import re
import sys
from pathlib import Path

CJK = re.compile(r"[　-〿㐀-鿿＀-￯]")
MAP = {"(": "（", ")": "）", ",": "，", ";": "；", ":": "：", "?": "？", "!": "！", "/": "／", "|": "｜", "~": "～", "%": "％"}


def convert(text, force=False):
    if not force and not CJK.search(text):
        return text, 0
    out, n = [], 0
    for i, ch in enumerate(text):
        if ch in MAP:
            prev = text[i - 1] if i else ""
            nxt = text[i + 1:i + 3]
            english = ch in ",;:?!" and prev.isascii() and prev.isalpha() and nxt[:1] == " " and nxt[1:2].isascii() and nxt[1:2].isalpha()
            thousands = ch == "," and prev.isdigit() and nxt[:1].isdigit()
            if not (english or thousands):
                out.append(MAP[ch])
                n += 1
                continue
        out.append(ch)
    return "".join(out), n


def process(src):
    i, out, total = 0, [], 0
    while i < len(src):
        c = src[i]
        if src.startswith("//", i):
            j = src.find("\n", i)
            j = len(src) if j < 0 else j
            out.append(src[i:j]); i = j
        elif src.startswith("/*", i):
            j = src.find("*/", i) + 2
            out.append(src[i:j]); i = j
        elif c in "\"'":
            j = i + 1
            while src[j] != c:
                j += 2 if src[j] == "\\" else 1
            s, n = convert(src[i + 1:j])
            out.append(c + s + c); total += n; i = j + 1
        elif c == "`":
            out.append("`")
            end = src.find("`", i + 1)
            has_cjk = bool(CJK.search(re.sub(r"\$\{[^}]*\}", "", src[i + 1:end])))
            j, seg = i + 1, []
            while src[j] != "`":
                if src.startswith("${", j):
                    k, depth = j + 2, 1
                    while depth:
                        depth += {"{": 1, "}": -1}.get(src[k], 0)
                        k += 1
                    s, n = convert("".join(seg), has_cjk)
                    out.append(s)
                    total += n
                    seg = []
                    out.append(src[j:k])
                    j = k
                else:
                    seg.append(src[j])
                    j += 1
            s, n = convert("".join(seg), has_cjk)
            total += n
            out.append(s + "`")
            i = j + 1
        else:
            out.append(c); i += 1
            continue
    return "".join(out), total


def main():
    for p in sys.argv[1:]:
        src = Path(p).read_text(encoding="utf-8")
        new, n = process(src)
        Path(p).write_text(new, encoding="utf-8")
        print(f"{p}:{n} 處")


if __name__ == "__main__":
    main()
