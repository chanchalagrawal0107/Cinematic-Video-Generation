"""Language handling without models: detection, word counts, clause splitting. Run: python bench/test_languages.py"""
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from engine.analyze import LANGS, detect_language, join, split_clauses, words  # noqa: E402

TEXTS = {
    "ar": "مع بزوغ الفجر، دفع الصياد العجوز قاربه الصغير إلى البحر الهادئ. اصطاد 3 أسماك قبل شروق الشمس.",
    "en": "At dawn, the old fisherman pushed his small boat into the calm sea. He caught 3 fish before the sun rose.",
    "he": "עם שחר, הדייג הזקן דחף את סירתו הקטנה אל הים השקט. הוא תפס 3 דגים לפני שהשמש זרחה.",
    "hi": "सुबह होते ही, बूढ़े मछुआरे ने अपनी छोटी नाव को शांत समुद्र में धकेल दिया। सूरज उगने से पहले उसने 3 मछलियाँ पकड़ लीं।",
    "es": "Al amanecer, el viejo pescador empujó su pequeña barca hacia el mar en calma. Pescó 3 peces antes de que saliera el sol.",
    "nl": "Bij zonsopgang duwde de oude visser zijn kleine boot de kalme zee in. Hij ving 3 vissen voordat de zon opkwam.",
    "pt": "Ao amanhecer, o velho pescador empurrou seu pequeno barco para o mar calmo. Ele pescou 3 peixes antes de o sol nascer.",
    "ur": "صبح سویرے، بوڑھے مچھیرے نے اپنی چھوٹی کشتی کو پرسکون سمندر میں دھکیل دیا۔ سورج نکلنے سے پہلے اس نے 3 مچھلیاں پکڑ لیں۔",
    "zh": "黎明时分，老渔夫把他的小船推进了平静的大海。太阳升起之前，他已经捕到了3条鱼。",
    "ja": "夜明けに、年老いた漁師は小さな舟を穏やかな海へ押し出した。日が昇る前に、彼は3匹の魚を釣り上げた。",
    "ko": "새벽에 늙은 어부는 작은 배를 잔잔한 바다로 밀어 넣었다. 해가 뜨기 전에 그는 물고기 3마리를 잡았다.",
}

assert set(TEXTS) == set(LANGS), "every config.yaml language needs a test sentence"
for lang, text in TEXTS.items():
    assert detect_language(text) == lang, (lang, detect_language(text))
    clauses = split_clauses(text)
    # narration stays verbatim: the clauses joined back are the source text (spaces between clauses only where it had them)
    assert join(clauses, lang).replace(" ", "") == text.replace(" ", ""), (lang, clauses)
    assert len(clauses) >= 2 and all(words(c) >= 3 for c in clauses[:-1]), (lang, clauses)

# the six project samples keep their detected language
for f in sorted((Path(__file__).resolve().parent.parent / "samples" / "inputs").glob("*.txt")):
    want = re.search(r"_(ar|en)\b", f.stem)
    if want:
        assert detect_language(f.read_text(encoding="utf-8")) == want.group(1), f.name

assert words("the old man") == 3 and words("老渔夫把他的") == 3.0 and words("新的 GPU 很快") == 2.0 + 1
assert join(["黎明时分，", "老渔夫"], "zh") == "黎明时分，老渔夫" and join(["a,", "b"], "en") == "a, b"
print(f"ok: {len(TEXTS)} languages")
